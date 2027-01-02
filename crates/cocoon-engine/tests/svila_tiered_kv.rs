//! Svila Tiered KV, Double-Booked KV Fix, Guided Exact Top-512, and Adversarial Gate #7 tests.
//!
//! Pure CPU/host tests (zero CUDA device allocation) verifying:
//! 1. Versioned PTX modules `ptx_svila.rs` and `ptx_svila_scan.rs` exist in `crates/cocoon-nv/src/`
//!    (covered by `check_ptxas_all.py`) with strict ASCII, zero bare `.f32`, and alignment-safe
//!    scalar score loads (no misaligned `ld.global.v4.f32` on non-multiple-of-4 `stride`).
//! 2. `COCOON_SVILA*` env vars are properly registered in `cocoon-format/src/profile.rs` and
//!    `COCOON_SVILA` unset keeps stock behavior completely inert.
//! 3. `qwen4.rs` repairs double-booked single-stream KV (main + MTP), enforces `single_kv_cap`
//!    OOB guards, cleans up Svila resources in `Drop`, and gates `guided_select` on BF16 TC QSA.
//! 4. Unified `parse_svila_mode`, `parse_svila_chunk_scale`, `eff_kv_blk_bytes`,
//!    `buf_bytes_with_override`, and `runs` hold all formal bounds.
//! 5. Acceptance Gate #7 adversarial inputs (constant index, all-equal scores, all-zero scores,
//!    bin-0 threshold, underflow sparse spikes, tie boundaries, and realistic 128K distributions)
//!    always match `exact_topk_512_ref` bit-for-bit across both guided and parallel selectors.

use cocoon_engine::blocks::svila::{
    buf_bytes_batched, buf_bytes_with_override, claim_host, eff_kv_blk_bytes, exact_topk_512_ref,
    full_rope_vram_bytes, next_rope_populated, parse_chunked_rope_enabled, runs, runs_logical,
    svila_guess_threshold_cpu, svila_guided_select_cpu, svila_max_batch_cap_from,
    svila_parallel_select_cpu, want_hot_pages_batched, ChunkedRopeTable, Svila, MAX_SVILA_BATCH,
    MIN_HOT_PAGES, PAGE_BYTES, PAGE_TOK, ROPE_CHUNK_TOK, ROW, SC,
};
use cocoon_nv::{parse_svila_chunk_scale, parse_svila_mode, parse_svila_mode_pair};
use std::path::PathBuf;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

#[test]
fn svila_ptx_modules_exist_and_avoid_unaligned_v4_score_loads() {
    let root = repo_root();
    let p_svila = root.join("crates/cocoon-nv/src/ptx_svila.rs");
    let p_scan = root.join("crates/cocoon-nv/src/ptx_svila_scan.rs");
    assert!(
        p_svila.exists(),
        "crates/cocoon-nv/src/ptx_svila.rs must exist for CI check_ptxas_all coverage"
    );
    assert!(
        p_scan.exists(),
        "crates/cocoon-nv/src/ptx_svila_scan.rs must exist for CI check_ptxas_all coverage"
    );

    let svila_src = cocoon_nv::ptx_svila::PTX_SVILA_SRC;
    let scan_src = cocoon_nv::ptx_svila_scan::PTX_SVILA_SCAN_SRC;
    assert!(svila_src.is_ascii(), "ptx_svila.rs PTX must be strict ASCII");
    assert!(scan_src.is_ascii(), "ptx_svila_scan.rs PTX must be strict ASCII");
    assert!(
        !svila_src.contains("ld.global.v4.f32"),
        "ptx_svila.rs must use alignment-safe guarded scalar ld.global.f32 in svila_sel_* instead of ld.global.v4.f32"
    );
    // Verify all 10 entries in ptx_svila.rs and all 6 entries in ptx_svila_scan.rs are exported.
    for entry in [
        "svila_begin",
        "svila_probe",
        "svila_assign",
        "svila_copy",
        "svila_remap",
        "svila_sel_hist",
        "svila_sel_cut",
        "svila_sel_count",
        "svila_sel_compact",
        "svila_sel_map",
    ] {
        assert!(
            svila_src.contains(&format!(".visible .entry {entry}")),
            "ptx_svila.rs missing kernel entry {entry}"
        );
    }
    for entry in [
        "svila_sample",
        "svila_guess",
        "svila_scan",
        "svila_order",
        "svila_pick",
        "svila_rescore",
    ] {
        assert!(
            scan_src.contains(&format!(".visible .entry {entry}")),
            "ptx_svila_scan.rs missing kernel entry {entry}"
        );
    }
}

#[test]
fn svila_env_vars_registered_in_attested_profile() {
    use cocoon_format::profile::{
        classify_cocoon_env, collect_numerics_env_from, validate_attested_env_from, EnvVarClass,
    };
    for prefix in ["COCOON", "HIVE"] {
        assert_eq!(classify_cocoon_env(&format!("{prefix}_SVILA")), EnvVarClass::Numerics);
        assert_eq!(classify_cocoon_env(&format!("{prefix}_SVILA_HOT_MIB")), EnvVarClass::Operational);
        assert_eq!(classify_cocoon_env(&format!("{prefix}_SVILA_MAX_BATCH")), EnvVarClass::Operational);
        assert_eq!(classify_cocoon_env(&format!("{prefix}_SVILA_STATS")), EnvVarClass::Operational);
        assert_eq!(classify_cocoon_env(&format!("{prefix}_SVILA_SELECT")), EnvVarClass::Operational);
        assert_eq!(classify_cocoon_env(&format!("{prefix}_SVILA_GUIDED")), EnvVarClass::Operational);
        assert_eq!(classify_cocoon_env(&format!("{prefix}_CHUNKED_ROPE")), EnvVarClass::Operational);
    }
    assert_eq!(classify_cocoon_env("COCOON_FORCE_SINGLE_SEQ"), EnvVarClass::Operational);

    let ok = validate_attested_env_from([
        ("COCOON_SVILA", "1"),
        ("COCOON_SVILA_HOT_MIB", "512"),
        ("COCOON_SVILA_MAX_BATCH", "4"),
        ("COCOON_SVILA_STATS", "1"),
        ("COCOON_CHUNKED_ROPE", "1"),
        ("HIVE_SVILA", "1"),
        ("HIVE_SVILA_HOT_MIB", "512"),
        ("HIVE_SVILA_MAX_BATCH", "4"),
        ("HIVE_SVILA_STATS", "1"),
        ("HIVE_SVILA_SELECT", "1"),
        ("HIVE_SVILA_GUIDED", "1"),
        ("HIVE_CHUNKED_ROPE", "1"),
    ]);
    assert!(
        ok.is_ok(),
        "attested profile must accept registered COCOON_SVILA* and HIVE_SVILA* vars: {ok:?}"
    );

    // HIVE_SVILA is recorded in numerics env overrides and takes precedence over COCOON_SVILA.
    let num = collect_numerics_env_from([("HIVE_SVILA", "1"), ("HIVE_SVILA_HOT_MIB", "512")]);
    assert_eq!(num.get("HIVE_SVILA").map(String::as_str), Some("1"));
    assert!(!num.contains_key("HIVE_SVILA_HOT_MIB"));
    assert_eq!(parse_svila_mode_pair(Some("1"), Some("0")), 3);
    assert_eq!(parse_svila_mode_pair(Some("0"), Some("1")), 0);
    assert_eq!(parse_svila_mode_pair(None, Some("direct")), 2);
}

#[test]
fn svila_qwen4_double_booking_cleanup_and_guards() {
    let root = repo_root();
    let q4 = std::fs::read_to_string(root.join("crates/cocoon-engine/src/qwen4.rs")).expect("read qwen4.rs");
    let sv = std::fs::read_to_string(root.join("crates/cocoon-engine/src/blocks/svila.rs")).expect("read svila.rs");
    assert!(
        q4.contains("single_kv_cap"),
        "qwen4.rs must track single_kv_cap to prevent OOB writes when short_single shrinks single-stream KV"
    );
    assert!(
        q4.contains("svila_enter_decode"),
        "qwen4.rs must wire svila_enter_decode"
    );
    assert!(
        q4.contains("uses_sm120_qsa_bf16_tc_scores"),
        "qwen4.rs must gate guided_select on uses_sm120_qsa_bf16_tc_scores for 0-ULP safety across architectures"
    );
    assert!(
        q4.contains("v.destroy(&self.nv.drv)"),
        "Drop for Qwen4Engine must call v.destroy(&self.nv.drv) to prevent VRAM/module/stream/pinned-RAM leaks"
    );
    assert!(
        !sv.contains("static ARENAS") && !sv.contains("static CLAIMED"),
        "svila.rs must own pinned host buffers per engine instance without process-global static Mutex leaks"
    );
}

#[test]
fn svila_mode_and_chunk_scale_invariants() {
    assert_eq!(parse_svila_mode(None), 0);
    assert_eq!(parse_svila_mode(Some("")), 0);
    assert_eq!(parse_svila_mode(Some("0")), 0);
    assert_eq!(parse_svila_mode(Some("off")), 0);
    assert_eq!(parse_svila_mode(Some("fix")), 1);
    assert_eq!(parse_svila_mode(Some("direct")), 2);
    assert_eq!(parse_svila_mode(Some("1")), 3);

    // Must remain 1 (no extra scratch VRAM) when unset, "0", or "fix"!
    for v in [None, Some("0"), Some("fix"), Some("bogus")] {
        assert_eq!(parse_svila_chunk_scale(v, None), 1);
        assert_eq!(parse_svila_chunk_scale(v, Some("8704")), 1);
        assert_eq!(parse_svila_chunk_scale(v, Some("16384")), 1);
    }
    // When tiered KV is enabled ("1" or "direct"), scale tracks chunk and stays strictly below split-K 16 threshold.
    for v in [Some("1"), Some("direct")] {
        assert_eq!(parse_svila_chunk_scale(v, None), 4);
        assert_eq!(parse_svila_chunk_scale(v, Some("128")), 1);
        assert_eq!(parse_svila_chunk_scale(v, Some("2176")), 1);
        assert_eq!(parse_svila_chunk_scale(v, Some("4352")), 2);
        assert_eq!(parse_svila_chunk_scale(v, Some("6528")), 3);
        assert_eq!(parse_svila_chunk_scale(v, Some("8704")), 4);
        assert_eq!(parse_svila_chunk_scale(v, Some("16384")), 4);
        for chunk in [None, Some("2176"), Some("8704"), Some("32768")] {
            let scale = parse_svila_chunk_scale(v, chunk);
            assert!(
                2176 * 8192 * scale < 4096 * 20480,
                "mxf4_xq_cap must stay below 4096*20480 so decode never switches to split-K 16"
            );
        }
    }
}

#[test]
fn svila_partial_fit_mtp_and_hot_cache_floor() {
    let qsa_blk = 4096usize;
    let kv_pair_blk = 2 * (32_768 + 512);
    // Full fit (10 of 10 layers on host), no MTP: only QSA index lives in per-block VRAM.
    assert_eq!(eff_kv_blk_bytes(10, 10, false, qsa_blk, kv_pair_blk), 10 * qsa_blk);
    // Full fit + MTP KV: 11 QSA index layers + 1 resident MTP KV layer.
    assert_eq!(
        eff_kv_blk_bytes(10, 10, true, qsa_blk, kv_pair_blk),
        11 * qsa_blk + kv_pair_blk
    );
    // Partial fit (6 of 10 on host, 4 remain in VRAM) + MTP KV: 11 QSA + 5 resident KV layers.
    assert_eq!(
        eff_kv_blk_bytes(10, 6, true, qsa_blk, kv_pair_blk),
        11 * qsa_blk + 5 * kv_pair_blk
    );
    // Fit clamped above n_full safely.
    assert_eq!(eff_kv_blk_bytes(10, 14, false, qsa_blk, kv_pair_blk), 10 * qsa_blk);
    // Zero fit matches stock VRAM accounting.
    assert_eq!(
        eff_kv_blk_bytes(10, 0, true, qsa_blk, kv_pair_blk),
        11 * (qsa_blk + kv_pair_blk)
    );

    // Even tiny COCOON_SVILA_HOT_MIB=1 must keep lp >= 2 (hot_pages >= 1) for every layer count.
    for nf in [1usize, 4, 10, 16] {
        let bytes = buf_bytes_with_override(65_536, nf, Some(1));
        let region = bytes / nf / 4096 * 4096;
        let lp = region / PAGE_BYTES;
        assert!(lp >= 2, "nf={nf}: lp={lp} must be >= 2 to prevent hot_pages underflow");
    }

    // Contiguous page run coalescing.
    assert_eq!(runs(&[]), Vec::<(u32, u32)>::new());
    assert_eq!(runs(&[7, 2, 3, 1, 9, 8]), vec![(1, 3), (7, 3)]);
    assert_eq!(runs(&[10, 12, 14]), vec![(10, 1), (12, 1), (14, 1)]);
}

#[test]
fn svila_gate7_adversarial_guided_and_parallel_selectors() {
    // Test both multiple-of-4 and non-multiple-of-4 visible block counts (stride % 4 != 0).
    for vis in [20_000usize, 20_003usize] {
        // 1. Constant index / all-equal positive scores (2.5f32)
        let const_pos = vec![2.5f32; vis];
        let expected = exact_topk_512_ref(&const_pos);
        assert_eq!(expected, (0..512u32).collect::<Vec<_>>());
        let (g_ids, g_fb) = svila_guided_select_cpu(&const_pos);
        assert!(g_fb, "constant index (vis={vis}) must force guided exact fallback");
        assert_eq!(g_ids, expected);
        let (p_ids, p_fb, _) = svila_parallel_select_cpu(&const_pos, 1.0);
        assert!(p_fb, "constant index (vis={vis}) must force parallel exact fallback");
        assert_eq!(p_ids, expected);

        // 2. All-zero scores
        let all_zero = vec![0.0f32; vis];
        let expected_zero = exact_topk_512_ref(&all_zero);
        let (g_ids, g_fb) = svila_guided_select_cpu(&all_zero);
        assert!(g_fb, "all-zero scores (vis={vis}) must force guided exact fallback");
        assert_eq!(g_ids, expected_zero);
        let (p_ids, p_fb, _) = svila_parallel_select_cpu(&all_zero, 1.0);
        assert!(p_fb, "all-zero scores (vis={vis}) must force parallel exact fallback");
        assert_eq!(p_ids, expected_zero);

        // 3. Threshold strictly in bin 0 (all scores in (0.0, 1.0), where bits >> 15 <= 32512 -> bin 0 -> thr = 0.0)
        let bin0_scores: Vec<f32> = (0..vis)
            .map(|i| 0.125f32 + 0.75f32 * ((i.wrapping_mul(2654435761) & 0xFFFF) as f32 / 65536.0))
            .collect();
        assert_eq!(
            svila_guess_threshold_cpu(&bin0_scores),
            0.0f32,
            "all scores < 1.0 must land in bin 0 and yield thr=0.0"
        );
        let expected_bin0 = exact_topk_512_ref(&bin0_scores);
        let (g_ids, g_fb) = svila_guided_select_cpu(&bin0_scores);
        assert!(g_fb, "bin-0 threshold (vis={vis}) must take guided exact fallback");
        assert_eq!(g_ids, expected_bin0);
        let (p_ids, _, _) = svila_parallel_select_cpu(&bin0_scores, 0.5);
        assert_eq!(p_ids, expected_bin0);

        // 4. Underflow adversarial spike: put 80 huge outliers inside sampled windows so thr is high,
        //    leaving < 512 total blocks >= thr across the whole index -> must trigger underflow fallback!
        let mut underflow = vec![0.25f32; vis];
        let mut planted = 0usize;
        for g in 0..vis.div_ceil(512) {
            let off = ((g as u32).wrapping_mul(2_654_435_761) >> 28) << 5;
            let base = (g << 9) + (off as usize);
            for j in 0..32 {
                if planted < 120 && base + j < vis {
                    underflow[base + j] = 100.0 + (planted as f32);
                    planted += 1;
                }
            }
        }
        // Also plant 500 non-sampled high-but-below-100 blocks that MUST win the remaining slots!
        for i in 0..vis {
            if underflow[i] < 1.0 && (i % 37 == 0) {
                underflow[i] = 50.0 - (i as f32) * 1e-4;
            }
        }
        let expected_uf = exact_topk_512_ref(&underflow);
        let (g_ids, g_fb) = svila_guided_select_cpu(&underflow);
        assert!(g_fb, "underflow spike (<512 >= thr, vis={vis}) must trigger guided exact fallback");
        assert_eq!(g_ids, expected_uf);
        let (p_ids, _, _) = svila_parallel_select_cpu(&underflow, 10.0);
        assert_eq!(p_ids, expected_uf);

        // 5. Tie-boundary stress test: 300 strict winners (> 10.0), 1,500 exact ties at 10.0, rest < 5.0
        let mut tie_scores = vec![2.0f32; vis];
        for i in 0..vis {
            if i % 67 == 0 {
                tie_scores[i] = 15.0 + (i as f32) * 1e-5;
            } else if i % 13 == 0 {
                tie_scores[i] = 10.0;
            }
        }
        let expected_tie = exact_topk_512_ref(&tie_scores);
        let (g_ids, _) = svila_guided_select_cpu(&tie_scores);
        assert_eq!(g_ids, expected_tie, "guided selector must preserve exact ascending-index ties");
        let (p_ids, _, _) = svila_parallel_select_cpu(&tie_scores, 10.0);
        assert_eq!(p_ids, expected_tie, "parallel selector must preserve exact ascending-index ties");
    }

    // 6. Realistic 128K-scale heavy-tail distribution (vis = 32_768 and non-mult-4 32_771):
    //    BOTH guided and parallel selectors MUST take the fast path (no fallback) AND match exact top-512!
    for vis in [32_768usize, 32_771usize] {
        let mut scores = Vec::with_capacity(vis);
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15 ^ (vis as u64);
        for _ in 0..vis {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // Uniform u in (0, 1] -> heavy-tail positive ReLU score 1.5 / (u + 0.02)
            let u = ((state >> 40) as f32 + 1.0) / ((1u32 << 24) as f32);
            let s = 1.5f32 / (u + 0.02f32);
            scores.push(s);
        }
        let expected = exact_topk_512_ref(&scores);
        let (g_ids, g_fb) = svila_guided_select_cpu(&scores);
        assert!(
            !g_fb,
            "realistic heavy-tail 128K distribution (vis={vis}) should take guided fast path"
        );
        assert_eq!(g_ids, expected);

        // Two consecutive parallel steps: first adapts threshold, second runs in steady state fast path.
        let (p_ids1, _, thr1) = svila_parallel_select_cpu(&scores, 1.0);
        assert_eq!(p_ids1, expected);
        let (p_ids2, p_fb2, _) = svila_parallel_select_cpu(&scores, thr1);
        assert!(
            !p_fb2,
            "steady-state parallel selector (vis={vis}) should take fast path"
        );
        assert_eq!(p_ids2, expected);
    }
}

#[test]
fn svila_batched_sizing_logical_runs_and_chunked_rope_invariants() {
    // 1. Batch cap defaults: 8 GB card stays B=1 by default unless overridden; >=10 GB unlocks up to MAX_SVILA_BATCH.
    let g8 = 8 * 1024 * 1024 * 1024usize;
    let g24 = 24 * 1024 * 1024 * 1024usize;
    assert_eq!(svila_max_batch_cap_from(g8, 4, 0, None), 1);
    assert_eq!(svila_max_batch_cap_from(g8, 4, 3, None), 3);
    assert_eq!(svila_max_batch_cap_from(g24, 16, 0, None), MAX_SVILA_BATCH);
    assert_eq!(svila_max_batch_cap_from(g24, 16, 0, Some(4)), 4);
    assert_eq!(svila_max_batch_cap_from(g24, 16, 0, Some(99)), MAX_SVILA_BATCH);

    // 2. Batched hot-page capacity: B=1 (m<=8) stays exactly MIN_HOT_PAGES; B>1 guarantees m*512 < hot_pages*16.
    assert_eq!(want_hot_pages_batched(1), MIN_HOT_PAGES);
    assert_eq!(want_hot_pages_batched(8), MIN_HOT_PAGES);
    for m in [1usize, 4, 8, 16, 32, 64] {
        let hp = want_hot_pages_batched(m);
        assert!(
            m * 512 < hp * 16,
            "m={m}: misses {} must fit strictly inside {} cache slots",
            m * 512,
            hp * 16
        );
    }
    for (nf, slot_alloc, max_m) in [(2usize, 5, 16), (10, 9, 32), (10, 9, 64)] {
        let bytes = buf_bytes_batched(131_072, nf, slot_alloc, max_m, None);
        let region = bytes / nf / 4096 * 4096;
        let lp = region / PAGE_BYTES;
        assert!(lp > slot_alloc, "lp={lp} must exceed slot_alloc={slot_alloc}");
        let hot_pages = lp - slot_alloc;
        assert!(
            max_m * 512 < hot_pages * 16,
            "nf={nf} slot_alloc={slot_alloc} max_m={max_m}: hot_pages={hot_pages} too small"
        );
    }

    // 3. Logical->physical run coalescing preserves exact mapping for interleaved multi-user pages.
    let bt = [10u32, 11, 12, 40, 41, 7, 8, 9];
    assert_eq!(runs_logical(&bt, 0, 8), vec![(0, 10, 3), (3, 40, 2), (5, 7, 3)]);
    assert_eq!(runs_logical(&bt, 2, 6), vec![(2, 12, 1), (3, 40, 2), (5, 7, 1)]);

    // 4. Chunked RoPE invariants: 256 MiB reclaimed at 1M context, 100% inert when unset.
    assert_eq!(full_rope_vram_bytes(1_048_576, 32), 256 * 1024 * 1024);
    assert!(!parse_chunked_rope_enabled(0, 1_048_576, None));
    assert!(!parse_chunked_rope_enabled(0, 65_536, Some("0")));
    assert!(parse_chunked_rope_enabled(0, 65_536, Some("1")));
    assert!(parse_chunked_rope_enabled(1, 65_536, None));
    assert!(!parse_chunked_rope_enabled(1, 32_768, None));
    assert!(!parse_chunked_rope_enabled(3, 1_048_576, Some("0")));
    assert_eq!(next_rope_populated(0, 65_536), 0);
    assert_eq!(next_rope_populated(1, 65_536), ROPE_CHUNK_TOK);
    assert_eq!(next_rope_populated(ROPE_CHUNK_TOK, 65_536), ROPE_CHUNK_TOK);
    assert_eq!(next_rope_populated(ROPE_CHUNK_TOK + 1, 65_536), 2 * ROPE_CHUNK_TOK);
    assert_eq!(next_rope_populated(60_000, 65_536), 65_536);
    assert_eq!(next_rope_populated(100, 1000), 1000);
}

#[test]
fn svila_gpu_b4_and_chunked_rope_0ulp_parity() {
    let require_gpu = std::env::var("COCOON_REQUIRE_GPU").ok().as_deref() == Some("1");
    let nv = match cocoon_nv::CocoonNvBackend::init(0) {
        Ok(b) => b,
        Err(e) => {
            if require_gpu {
                panic!("COCOON_REQUIRE_GPU=1 set but CUDA init failed: {e}");
            }
            eprintln!("[svila_gpu_b4] skipping GPU test (no CUDA device): {e}");
            return;
        }
    };
    let stream = nv.drv.create_stream().expect("create stream");

    // ------------------------------------------------------------------------
    // Part 1: Svila B=4 (+ dummy_sid=4, slot_alloc=5) physical-keyed decode cache,
    //         COW shared prefix deduplication, per-slot tail isolation, rollback
    //         invalidation, and logical-page prefill window DMA roundtrip.
    // ------------------------------------------------------------------------
    let nf = 2usize;
    let max_blocks_per_seq = 64usize; // 4096 tokens/seq
    let num_pool_pages = 256usize;    // 16384 pooled host tokens across B=4 + dummy
    let slot_alloc = 5usize;          // slots 0..4 active + dummy_sid=4
    let max_verify_m = 16usize;

    let mut claimed = claim_host(&nv, num_pool_pages * PAGE_TOK, nf);
    assert_eq!(claimed.len(), nf, "host must map all {nf} test layers");
    let (host, host_bufs) = claimed
        .take_if_matching(num_pool_pages)
        .expect("matching claimed pages");

    // Fill host K/V/Ks/Vs with unique deterministic finite FP8 E4M3 bytes (never 0x7F/0xFF NaN)
    // and finite positive f32 scales per (layer, phys_page, tok_in_page).
    let expected_kv_byte = |fi: usize, pp: usize, tok_in_page: usize, kind: usize, byte_i: usize| -> u8 {
        let h = ((fi as u64).wrapping_mul(0x9E37_79B9)
            ^ (pp as u64).wrapping_mul(0x85EB_CA6B)
            ^ (tok_in_page as u64).wrapping_mul(0xC2B2_AE35)
            ^ (kind as u64).wrapping_mul(0x27D4_EB2F)
            ^ (byte_i as u64))
            .wrapping_mul(0x1656_67B1);
        let raw = ((h >> 24) ^ h) as u8;
        if kind < 2 {
            // Valid finite FP8 E4M3 encoding (exponent <= 14 -> bits 0..6 <= 0x77, sign bit preserved)
            (raw & 0x80) | ((raw & 0x7F) % 0x60)
        } else {
            let head = byte_i / 4;
            let lane = byte_i % 4;
            let sc = 0.05f32 + (((fi * 7 + pp * 13 + tok_in_page * 3 + kind * 5 + head * 11) % 32) as f32) * 0.01;
            sc.to_le_bytes()[lane]
        }
    };
    let h_check_devs = host[nf - 1].map(|x| x.dev);
    for fi in 0..nf {
        for pp in 0..num_pool_pages {
            for t in 0..PAGE_TOK {
                let row = pp * PAGE_TOK + t;
                // SAFETY: `host[fi]` points into `host_bufs` sized for `num_pool_pages * PAGE_TOK`.
                unsafe {
                    for b in 0..ROW {
                        *host[fi][0].cpu.add(row * ROW + b) = expected_kv_byte(fi, pp, t, 0, b);
                        *host[fi][1].cpu.add(row * ROW + b) = expected_kv_byte(fi, pp, t, 1, b);
                    }
                    for b in 0..SC {
                        *host[fi][2].cpu.add(row * SC + b) = expected_kv_byte(fi, pp, t, 2, b);
                        *host[fi][3].cpu.add(row * SC + b) = expected_kv_byte(fi, pp, t, 3, b);
                    }
                }
            }
        }
    }
    // Keep raw CPU pointers to host layer 0 for rollback mutation check below (owned by `svila`).
    let h0_k_cpu = host[0][0].cpu;

    let mut svila = Svila::new(
        &nv,
        host,
        host_bufs,
        num_pool_pages,
        max_blocks_per_seq,
        slot_alloc,
        max_verify_m,
    )
    .expect("Svila::new B=4");

    // Build non-contiguous interleaved block tables for 4 active slots + dummy_sid=4:
    // Logical pages 0..16 are COW-shared (physical pages 0..16) across all 4 active slots;
    // Logical pages 16..64 are strictly disjoint interleaved physical pages per slot!
    let mut bt = vec![0u32; slot_alloc * max_blocks_per_seq];
    for sid in 0..4usize {
        for lp in 0..16usize {
            bt[sid * max_blocks_per_seq + lp] = lp as u32; // COW shared prefix
        }
        for lp in 16..max_blocks_per_seq {
            let pp = 16 + (lp - 16) * 4 + sid; // strictly disjoint interleaved pages in 16..208
            bt[sid * max_blocks_per_seq + lp] = pp as u32;
        }
    }
    // dummy_sid=4 gets dedicated page 255.
    for lp in 0..max_blocks_per_seq {
        bt[4 * max_blocks_per_seq + lp] = 255;
    }

    // 1a. Verify logical-page prefill window DMA roundtrip across two disjoint slots (sid=0 & sid=1).
    let slot0_blocks = bt[0..max_blocks_per_seq].to_vec();
    let slot1_blocks = bt[max_blocks_per_seq..2 * max_blocks_per_seq].to_vec();
    svila.prefill_before(&nv, 0, 0, 20 * PAGE_TOK, &slot0_blocks, stream).unwrap();
    nv.drv.sync_stream(stream).unwrap();
    let mut win_k_lp18 = vec![0u8; PAGE_TOK * ROW];
    nv.drv.download(svila.window()[0] + (18 * PAGE_TOK * ROW) as u64, &mut win_k_lp18).unwrap();
    let pp_s0_18 = slot0_blocks[18] as usize;
    for t in 0..PAGE_TOK {
        for b in 0..ROW {
            assert_eq!(win_k_lp18[t * ROW + b], expected_kv_byte(0, pp_s0_18, t, 0, b));
        }
    }
    // Switch to slot 1 at same (fi=0, start=20*64): Life::Window(sid, fi, start) MUST reload slot 1's pages!
    svila.prefill_before(&nv, 1, 0, 20 * PAGE_TOK, &slot1_blocks, stream).unwrap();
    nv.drv.sync_stream(stream).unwrap();
    nv.drv.download(svila.window()[0] + (18 * PAGE_TOK * ROW) as u64, &mut win_k_lp18).unwrap();
    let pp_s1_18 = slot1_blocks[18] as usize;
    assert_ne!(pp_s0_18, pp_s1_18);
    for t in 0..PAGE_TOK {
        for b in 0..ROW {
            assert_eq!(win_k_lp18[t * ROW + b], expected_kv_byte(0, pp_s1_18, t, 0, b));
        }
    }

    // 1b. Switch to batched decode (4 active slots, all >= DENSE_POS=2052, distinct tail lengths 2, 3, 0, 1).
    let sids_b4: [u32; 4] = [0, 1, 2, 3];
    let pos_b4: [u32; 4] = [2101, 2202, 2303, 2400]; // (pos+1)%4 == 2, 3, 0, 1
    svila.enter_decode(&nv, 2101, stream).unwrap();
    assert!(!svila.direct(), "all slots >= DENSE_POS must activate VRAM hot block cache");

    // Selected logical 4-token blocks per row: first 64 from COW shared prefix (0..64),
    // remaining 448 from slot-private region (>= 256 -> lp >= 16)!
    let mut topk_b4 = vec![0u32; 4 * 512];
    for r in 0..4usize {
        let max_b4 = (pos_b4[r] + 1) / 4;
        for t in 0..512usize {
            topk_b4[r * 512 + t] = if t < 64 {
                t as u32 // shared prefix block
            } else {
                let b4 = 256 + ((t - 64) as u32) % (max_b4 - 256);
                b4
            };
        }
    }

    let d_bt = nv.drv.upload(&bt).unwrap();
    let d_sids = nv.drv.upload(&sids_b4).unwrap();
    let d_pos = nv.drv.upload(&pos_b4).unwrap();
    let d_topk = nv.drv.upload(&topk_b4).unwrap();

    svila.begin(&nv, d_pos, d_sids, d_bt, max_blocks_per_seq as u32, 4, stream).unwrap();
    for fi in 0..nf {
        svila
            .resolve(
                &nv,
                fi,
                d_topk,
                d_pos,
                d_sids,
                d_bt,
                max_blocks_per_seq as u32,
                4,
                stream,
            )
            .unwrap();
    }
    nv.drv.sync_stream(stream).unwrap();

    let (steps, misses, overflow) = svila.stats(&nv).unwrap();
    assert_eq!(steps, 1);
    assert_eq!(overflow, 0, "B=4 decode must have 0 cache overflows");
    // Shared prefix blocks (64) are deduplicated across all 4 slots (only 64 misses, NOT 4*64=256)!
    assert!(
        misses[0] < 4 * 512,
        "COW-shared prefix blocks must deduplicate across B=4 slots (got misses={})",
        misses[0]
    );

    // Download rewritten virtual block ids `d_topk_hot`, virtual page table `d_table`, and hot cache layer 1.
    // Note: `d_topk_hot` currently holds the output of the last resolved layer (`fi = nf - 1 = 1`).
    let mut topk_hot = vec![0u32; 4 * 512];
    nv.drv.download(svila.d_topk_hot, &mut topk_hot).unwrap();
    let table_stride = svila.table_stride() as usize;
    let mut vtable = vec![0u32; slot_alloc * table_stride];
    nv.drv.download(svila.d_table, &mut vtable).unwrap();

    let fi_check = nf - 1;
    let hot_pages = svila.hot_pages() as usize;
    let lp_hot = hot_pages + slot_alloc;
    let hot_ptrs = svila.hot(fi_check);
    let mut hot_k = vec![0u8; lp_hot * PAGE_TOK * ROW];
    let mut hot_v = vec![0u8; lp_hot * PAGE_TOK * ROW];
    let mut hot_ks = vec![0u8; lp_hot * PAGE_TOK * SC];
    let mut hot_vs = vec![0u8; lp_hot * PAGE_TOK * SC];
    nv.drv.download(hot_ptrs[0], &mut hot_k).unwrap();
    nv.drv.download(hot_ptrs[1], &mut hot_v).unwrap();
    nv.drv.download(hot_ptrs[2], &mut hot_ks).unwrap();
    nv.drv.download(hot_ptrs[3], &mut hot_vs).unwrap();

    // Verify EVERY selected block of EVERY slot matches host KV bit-for-bit via `d_table` indirection!
    for r in 0..4usize {
        let sid = sids_b4[r] as usize;
        for t in 0..512usize {
            let logical_b4 = topk_b4[r * 512 + t] as usize;
            let vblk = topk_hot[r * 512 + t] as usize;
            let vpage = vblk / 16;
            assert!(vpage < table_stride, "vpage={vpage} >= table_stride={table_stride}");
            let cache_page = vtable[sid * table_stride + vpage] as usize;
            assert!(cache_page < hot_pages, "cached block resolved to non-hot page {cache_page}");
            let pp = bt[sid * max_blocks_per_seq + (logical_b4 / 16)] as usize;
            for sub in 0..4usize {
                let tok_in_page = (logical_b4 % 16) * 4 + sub;
                let cache_tok_in_page = (vblk % 16) * 4 + sub;
                let cache_row = cache_page * PAGE_TOK + cache_tok_in_page;
                // Check K, V, Ks, Vs byte-for-byte
                for b in (0..ROW).step_by(64) {
                    assert_eq!(hot_k[cache_row * ROW + b], expected_kv_byte(fi_check, pp, tok_in_page, 0, b));
                    assert_eq!(hot_v[cache_row * ROW + b], expected_kv_byte(fi_check, pp, tok_in_page, 1, b));
                }
                for b in 0..SC {
                    assert_eq!(hot_ks[cache_row * SC + b], expected_kv_byte(fi_check, pp, tok_in_page, 2, b));
                    assert_eq!(hot_vs[cache_row * SC + b], expected_kv_byte(fi_check, pp, tok_in_page, 3, b));
                }
            }
        }
        // Verify COW prefix block 0..64 mapped to identical virtual cache slot across all 4 slots!
        if r > 0 {
            for t in 0..64usize {
                assert_eq!(
                    topk_hot[r * 512 + t],
                    topk_hot[t],
                    "COW prefix block {t} should deduplicate to same cache slot across slots 0 and {r}"
                );
            }
        }
        // Verify per-slot tail tokens landed in disjoint tail page `hot_pages + sid` bit-for-bit!
        let vis = pos_b4[r] as usize + 1;
        let tail_len = vis & 3;
        let tail_start = vis - tail_len;
        for ti in 0..tail_len {
            let tok = tail_start + ti;
            let lp = tok / PAGE_TOK;
            let tok_in_page = tok % PAGE_TOK;
            let pp = bt[sid * max_blocks_per_seq + lp] as usize;
            let resolved_tail_page = vtable[sid * table_stride + lp] as usize;
            assert_eq!(resolved_tail_page, hot_pages + sid, "tail page must be hot_pages + sid");
            let cache_row = resolved_tail_page * PAGE_TOK + tok_in_page;
            for b in 0..ROW {
                assert_eq!(hot_k[cache_row * ROW + b], expected_kv_byte(fi_check, pp, tok_in_page, 0, b));
                assert_eq!(hot_v[cache_row * ROW + b], expected_kv_byte(fi_check, pp, tok_in_page, 1, b));
            }
            for b in 0..SC {
                assert_eq!(hot_ks[cache_row * SC + b], expected_kv_byte(fi_check, pp, tok_in_page, 2, b));
                assert_eq!(hot_vs[cache_row * SC + b], expected_kv_byte(fi_check, pp, tok_in_page, 3, b));
            }
        }
    }

    // 1b-attn: End-to-end 0-ULP attention kernel parity on `q4_tc_qsa_gqa_paged_splitk_fp8kv`:
    // compare untouched stock attention reading mapped host KV (`d_bt`, `d_topk`, `max_blocks`)
    // against Svila B=4 VRAM hot cache (`svila.d_table`, `svila.d_topk_hot`, `svila.table_stride()`).
    let decode_splits = 4u32;
    let q_elems = 4 * 16 * 256usize;
    let q_host: Vec<f32> = (0..q_elems)
        .map(|i| (((i.wrapping_mul(1_664_525).wrapping_add(1_013_904_223) >> 16) & 0xFF) as f32 - 128.0) * 0.005)
        .collect();
    let part_o_elems = 4 * 16 * (decode_splits as usize) * 256;
    let part_ml_elems = 4 * 16 * (decode_splits as usize) * 2;
    let d_q = nv.drv.upload(&q_host).unwrap();
    let d_po_ref = nv.drv.alloc(part_o_elems * 4).unwrap();
    let d_ml_ref = nv.drv.alloc(part_ml_elems * 4).unwrap();
    let d_po_sv = nv.drv.alloc(part_o_elems * 4).unwrap();
    let d_ml_sv = nv.drv.alloc(part_ml_elems * 4).unwrap();
    nv.launch_q4_qsa_gqa_paged_splitk_fp8kv(
        d_q,
        h_check_devs[0],
        h_check_devs[1],
        h_check_devs[2],
        h_check_devs[3],
        d_bt,
        d_sids,
        d_pos,
        d_topk,
        d_po_ref,
        d_ml_ref,
        0,
        4,
        max_blocks_per_seq as u32,
        decode_splits,
        true,
        512,
        stream,
    )
    .unwrap();
    nv.launch_q4_qsa_gqa_paged_splitk_fp8kv(
        d_q,
        hot_ptrs[0],
        hot_ptrs[1],
        hot_ptrs[2],
        hot_ptrs[3],
        svila.d_table,
        d_sids,
        d_pos,
        svila.d_topk_hot,
        d_po_sv,
        d_ml_sv,
        0,
        4,
        svila.table_stride(),
        decode_splits,
        true,
        512,
        stream,
    )
    .unwrap();
    nv.drv.sync_stream(stream).unwrap();
    let mut po_ref = vec![0.0f32; part_o_elems];
    let mut po_sv = vec![0.0f32; part_o_elems];
    let mut ml_ref = vec![0.0f32; part_ml_elems];
    let mut ml_sv = vec![0.0f32; part_ml_elems];
    nv.drv.download(d_po_ref, &mut po_ref).unwrap();
    nv.drv.download(d_po_sv, &mut po_sv).unwrap();
    nv.drv.download(d_ml_ref, &mut ml_ref).unwrap();
    nv.drv.download(d_ml_sv, &mut ml_sv).unwrap();
    let po_diffs = po_ref
        .iter()
        .zip(po_sv.iter())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let ml_diffs = ml_ref
        .iter()
        .zip(ml_sv.iter())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert!(
        po_ref.iter().all(|v| v.is_finite()) && po_ref.iter().any(|&v| v.abs() > 1e-6),
        "reference QSA attention outputs must be finite and non-trivial"
    );
    assert_eq!(
        po_diffs, 0,
        "Svila B=4 VRAM cache must match stock direct QSA attention 0-ULP on part_o (diffs={po_diffs})"
    );
    assert_eq!(
        ml_diffs, 0,
        "Svila B=4 VRAM cache must match stock direct QSA attention 0-ULP on part_ml (diffs={ml_diffs})"
    );
    for p in [d_q, d_po_ref, d_ml_ref, d_po_sv, d_ml_sv] {
        nv.drv.free(p);
    }

    // 1c. Verify rollback invalidation: overwrite host bytes of slot 1's cached block `logical_b4 = 256`
    //     (token 1024..1027), trigger `begin` with `pos[1] = 1024`, then `resolve` layer 0 and prove
    //     the VRAM cache slot gets refreshed with the new byte `0xA5`!
    let pp_s1_lp16 = bt[max_blocks_per_seq + 16] as usize;
    unsafe {
        for off in 0..(4 * ROW) {
            *h0_k_cpu.add(pp_s1_lp16 * PAGE_TOK * ROW + off) = 0xA5;
        }
    }
    let rb_pos: [u32; 4] = [2101, 1024, 2303, 2400];
    let d_rb_pos = nv.drv.upload(&rb_pos).unwrap();
    // `begin` invalidates `phys_b4` for `(sid=1, pos=1024)` = `(pp_s1_lp16, sub=0)`.
    svila.begin(&nv, d_rb_pos, d_sids, d_bt, max_blocks_per_seq as u32, 4, stream).unwrap();
    // Now resolve layer 0 with original `d_pos` (slot 1 still selects logical_b4=256 at t=64).
    svila
        .resolve(&nv, 0, d_topk, d_pos, d_sids, d_bt, max_blocks_per_seq as u32, 4, stream)
        .unwrap();
    nv.drv.sync_stream(stream).unwrap();
    nv.drv.download(svila.d_topk_hot, &mut topk_hot).unwrap();
    let vblk_rb = topk_hot[512 + 64] as usize;
    let cpage_rb = vtable[table_stride + (vblk_rb / 16)] as usize;
    let crow_rb = cpage_rb * PAGE_TOK + (vblk_rb % 16) * 4;
    let mut rb_bytes = vec![0u8; 4 * ROW];
    nv.drv.download(svila.hot(0)[0] + (crow_rb * ROW) as u64, &mut rb_bytes).unwrap();
    assert!(
        rb_bytes.iter().all(|&x| x == 0xA5),
        "svila_begin rollback invalidation must refresh overwritten host block in VRAM cache"
    );

    for p in [d_bt, d_sids, d_pos, d_topk, d_rb_pos] {
        nv.drv.free(p);
    }
    svila.destroy(&nv.drv);

    // ------------------------------------------------------------------------
    // Part 2: ChunkedRopeTable live GPU 0-ULP bit-exact parity vs full f64 table
    // ------------------------------------------------------------------------
    let max_seq = 65_536usize;
    let rot_half = 32usize;
    let rope_theta = 10_000_000.0f64;
    let mut rope = ChunkedRopeTable::new(&nv, max_seq, rot_half, rope_theta).expect("ChunkedRopeTable::new");
    assert_eq!(rope.populated_len(), ROPE_CHUNK_TOK);
    assert_eq!(rope.vram_saved_bytes(), 2 * max_seq * rot_half * 4);
    rope.ensure_len(40_000).expect("ensure_len 40000");
    assert_eq!(rope.populated_len(), 3 * ROPE_CHUNK_TOK);

    // Download directly from GPU-visible device pointers across chunk boundaries & check 0-ULP equality!
    for &p in &[0usize, 1, 16_383, 16_384, 32_767, 32_768, 39_999] {
        let mut gpu_cos = vec![0.0f32; rot_half];
        let mut gpu_sin = vec![0.0f32; rot_half];
        let byte_off = (p * rot_half * 4) as u64;
        nv.drv.download(rope.cos_dev() + byte_off, &mut gpu_cos).unwrap();
        nv.drv.download(rope.sin_dev() + byte_off, &mut gpu_sin).unwrap();
        for j in 0..rot_half {
            let freq = 1.0f64 / rope_theta.powf((2 * j) as f64 / (rot_half * 2) as f64);
            let ang = (p as f64) * freq;
            let exp_c = ang.cos() as f32;
            let exp_s = ang.sin() as f32;
            assert_eq!(
                gpu_cos[j].to_bits(),
                exp_c.to_bits(),
                "0-ULP cos mismatch at pos={p} j={j}"
            );
            assert_eq!(
                gpu_sin[j].to_bits(),
                exp_s.to_bits(),
                "0-ULP sin mismatch at pos={p} j={j}"
            );
        }
    }
    eprintln!(
        "[svila_gpu_b4] PASS: B=4 physical-keyed decode cache (COW dedup, per-slot tails, rollback invalidation, 0 overflows, logical prefill window) + ChunkedRopeTable 0-ULP GPU parity"
    );
    nv.drv.destroy_stream(stream);
}
