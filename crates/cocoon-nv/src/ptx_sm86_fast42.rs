//! Ampere `sm_86` fast42 `Block=256` zero-split-K router + 6-barrier `gz4`/`sk8` decode_b8 0-ULP PTX suite (`cycle3-r119`).
//! Immutable append-only PTX module loaded ONLY on Ampere (`major == 8 && minor < 9`, never on
//! Ada `sm_89`, Hopper `sm_90`, or Blackwell `sm_120/121`), leaving all other families 0-ULP untouched.
//!
//! Targets the top 3 remaining structural inefficiencies from the `r118` `COCOON_PROFILE=kernels` trace:
//! 1. `sm86_fp8_rtr_par8_nosplit_f32` (`Grid=(16, 1, 1)`, `Block=256`, `s_x[16384]`):
//!    Eliminates split-K=4 (`p_part` DRAM round-trips, `p_ctr` atomics, first `membar.gl`) from
//!    `sm86_fp8_rtr_par8_only_f32` (`0.517 ms`, `12.93 us` avg at `4.3%` peak BW!).
//!    16 CTAs (16 rows/CTA) use 2 warp-groups (`wg0: kb=0,2`, `wg1: kb=1,3`) in 2 unrolled iters,
//!    reducing `((P0+P1)+(P2+P3))` directly into `p_outr` with ONE `membar.gl` + `p_rtr_done_ctr`
//!    (`target=15`) before `par8` top-8 bucketing. Strict 0-ULP == `rtr_par8_only`.
//! 2. `sm86_nvfp4_dec_1tile_bn32_gz4_v2_f32` (`Grid=(N/32, ceil(M/8), 4)`, `Block=256`, `s_x[8192]`):
//!    Keeps `kb0` accumulators in `%fb0..3`, eliminating mid-way SMEM reduction and cutting
//!    `9 -> 6` `bar.sync 0`s per call (`-120` barriers/step across 40 layers) at `8 KiB` SMEM and
//!    `<=52` regs (100% occupancy). Strict 0-ULP == `dec_1tile_bn32_gz4_fused`.
//! 3. `sm86_nvfp4_hc_down_inj_bn32_sk8_256_v2_f32` (`Grid=(9, ceil(M/8), 8)`, `Block=256`, `s_x[8192]`):
//!    Same `9 -> 6` `bar.sync 0` elimination on proven `r118` winner `hc_down_inj_bn32_sk8_256_fused`
//!    (`-243` barriers/step across 81 HC blocks) at `8 KiB` SMEM and `<=52` regs. Strict 0-ULP == `sk16`.

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm86_fast42.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

fn emit_f16x2_to_bf16x2(out: &mut String, src: &str, dst: &str) {
    let _ = writeln!(
        out,
        "    mov.b32 {{%hs0, %hs1}}, {src};\n\
         \x20   cvt.f32.f16 %fx0, %hs0; cvt.f32.f16 %fx1, %hs1;\n\
         \x20   cvt.rn.bf16x2.f32 {dst}, %fx1, %fx0;"
    );
}

fn emit_sk4_tree_reduce_v4(out: &mut String, ptr: &str, d0: &str, d1: &str, d2: &str, d3: &str) {
    let _ = writeln!(
        out,
        "    ld.shared.v4.f32 {{{d0}, {d1}, {d2}, {d3}}}, [{ptr} +    0];\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{ptr} +  512];\n\
         \x20   add.rn.f32 {d0}, {d0}, %fx0; add.rn.f32 {d1}, {d1}, %fx1; add.rn.f32 {d2}, {d2}, %fx2; add.rn.f32 {d3}, {d3}, %fx3;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{ptr} + 1024];\n\
         \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [{ptr} + 1536];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5; add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
         \x20   add.rn.f32 {d0}, {d0}, %fx0; add.rn.f32 {d1}, {d1}, %fx1; add.rn.f32 {d2}, {d2}, %fx2; add.rn.f32 {d3}, {d3}, %fx3;"
    );
}

fn emit_smem_sx256_setup_base(out: &mut String, base_sym: &str) {
    let _ = writeln!(
        out,
        "    shr.u32 %r34, %r0, 5; and.b32 %r35, %r0, 31;\n\
         \x20   setp.lt.u32 %p_ld, %r34, %r24;\n\
         \x20   add.u32 %r36, %r6, %r34;\n\
         \x20   mul.wide.u32 %rd_xld, %r36, %r12; shl.b32 %r36, %r35, 2; cvt.u64.u32 %rd26, %r36;\n\
         \x20   add.u64 %rd_xld, %rd_xld, %rd26; shl.b64 %rd_xld, %rd_xld, 2; add.u64 %rd_xld, %rd0, %rd_xld;\n\
         \x20   and.b32 %r36, %r34, 3; shl.b32 %r36, %r36, 1;\n\
         \x20   shr.u32 %r37, %r35, 4; xor.b32 %r36, %r36, %r37;\n\
         \x20   xor.b32 %r36, %r35, %r36;\n\
         \x20   shl.b32 %r34, %r34, 10; shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35;\n\
         \x20   mov.u64 %rd26, {base_sym}; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs0, %rd26, %rd27;\n\
         \x20   shl.b32 %r34, %r3, 10; shl.b32 %r35, %r1, 8; add.u32 %r34, %r34, %r35;\n\
         \x20   shl.b32 %r35, %r4, 6; add.u32 %r34, %r34, %r35;\n\
         \x20   cvt.u64.u32 %rd27, %r34; add.u64 %rd_sx0, %rd26, %rd27;\n\
         \x20   and.b32 %r35, %r3, 3; shl.b32 %r35, %r35, 1; shr.u32 %r36, %r4, 1; xor.b32 %r_swz, %r35, %r36;"
    );
}

fn emit_smem_sx256_load(out: &mut String, kb_reg: &str, cvt_op: &str) {
    let _ = writeln!(
        out,
        "    cvt.u64.u32 %rd24, {kb_reg}; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd_xld, %rd24;"
    );
    for s in 0..4usize {
        let g_off = s * 512;
        let s_off = s * 256;
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%p_ld ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {g_off}];\n\
             \x20   @%p_ld {cvt_op} %mb0, %fx1, %fx0;\n\
             \x20   @%p_ld {cvt_op} %mb1, %fx3, %fx2;\n\
             \x20   st.shared.v2.b32 [%rd_sxs0 + {s_off}], {{%mb0, %mb1}};"
        );
    }
    out.push_str("    bar.sync 0;\n");
}

fn emit_smem_bn16_substeps_at(out: &mut String, w_pfx: &str, hsa: &str, hsb: &str, sx_ptr: &str, acc: &str) {
    let _ = writeln!(
        out,
        "    // @E4M3X2_F16X2 {hsa} %sca\n\
         \x20   // @E4M3X2_F16X2 {hsb} %scb\n\
         \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
         \x20   prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;"
    );
    for sub in 0..8usize {
        let w_idx = sub >> 1;
        let is_hi = (sub & 1) != 0;
        let wa = format!("{w_pfx}{w_idx}");
        let wb = format!("{w_pfx}{}", w_idx + 4);
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        let scb = if sub < 4 { "%scb0" } else { "%scb1" };
        if is_hi {
            let _ = writeln!(
                out,
                "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, {sx_ptr}, %rd26;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
                 \x20   shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   shr.u32 %r36, {wb}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc};"
            );
        } else {
            let _ = writeln!(
                out,
                "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, {sx_ptr}, %rd26;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc};"
            );
        }
    }
}

fn build_body() -> String {
    let mut out = String::with_capacity(96 * 1024);

    // ========================================================================
    // 1. sm86_fp8_rtr_par8_nosplit_f32
    //    Zero-split-K Router FP8 (`Grid=(16, 1, 1)`, `Block=256`, `s_x[16384]`) + `par8` top-8 bucketing!
    //    Each CTA computes 16 router rows across all K=2048 in 2 unrolled iters:
    //      wg0 (`tid<128`) handles `kb=0, 2`; wg1 (`tid>=128`) handles `kb=1, 3`.
    //    Exact `((P0+P1)+(P2+P3))` reduction directly into `p_outr` -> ZERO `p_part`, ZERO `p_ctr`,
    //    ONLY ONE `membar.gl` + `p_rtr_done_ctr` (`target=15`) -> `par8`! Strict 0-ULP == `rtr_par8_only`.
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_fp8_rtr_par8_nosplit_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wr_fp8, .param .u64 p_sr_f32, .param .u64 p_outr, .param .u32 p_nr,\n\
             .param .u32 p_M, .param .u32 p_K,\n\
             .param .u64 p_eids, .param .u64 p_weights,\n\
             .param .u64 p_bucket_pairs, .param .u64 p_bucket_wts, .param .u64 p_bucket_cnt,\n\
             .param .u32 p_max_m, .param .u32 p_norm_topk, .param .u64 p_rtr_done_ctr\n\
         )\n\
         .maxntid 256, 1, 1\n\
         {\n\
             .shared .align 16 .b8 s_x[16384];\n\
             .shared .align 4 .u32 s_done[1];\n\
             .reg .pred %p<12>, %p_ld0, %p_ld1;\n\
             .reg .b16  %hs<2>, %he0, %he1;\n\
             .reg .b32  %ma<4>, %mb<2>;\n\
             .reg .u32  %r<48>, %rw<8>, %rwn<8>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld0, %rd_xld1, %rd_sxs0, %rd_sxs1, %rd_sx0;\n\
             .reg .f32  %fg<4>, %fp<4>, %fq<4>, %fx<8>, %fv<8>, %ft<8>, %fsc_b;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r30, [p_nr];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r44, %r0, 7;\n\
             and.b32 %r41, %r0, 127;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r1, %r1, 3;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_RN_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             // 16 rows/CTA: r5 = ctaid.x * 16; r7 = r5 + r3; r8 = r7 + 8\n\
             mov.u32 %r32, %ctaid.x; shl.b32 %r5, %r32, 4;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r30; setp.lt.u32 %p10, %r8, %r30;\n\
             ld.param.u64 %rd1, [p_wr_fp8]; ld.param.u64 %rd2, [p_sr_f32];\n\
             // Iter 0 (kb = r44 = 0/1): blk0 = r44*4 + r1; byte_k = blk0*128 + r4*32\n\
             shl.b32 %r14, %r44, 2; add.u32 %r14, %r14, %r1;\n\
             shl.b32 %r9, %r14, 7; shl.b32 %r18, %r4, 5; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd5, %r7, %r12; cvt.u64.u32 %rd8, %r9; add.u64 %rd5, %rd5, %rd8; add.u64 %rd5, %rd1, %rd5;\n\
             shl.b32 %r18, %r12, 3; cvt.u64.u32 %rd16, %r18; add.u64 %rd17, %rd5, %rd16;\n\
             shr.u32 %r15, %r12, 7; shr.u32 %r13, %r7, 7;\n\
             mul.lo.u32 %r16, %r13, %r15; add.u32 %r16, %r16, %r14;\n\
             cvt.u64.u32 %rd6, %r16; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n\
             // Preload Iter 0 W + S BEFORE s_x setup!\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.u32 %rwn0, 0; mov.u32 %rwn1, 0; mov.u32 %rwn2, 0; mov.u32 %rwn3, 0;\n\
             mov.u32 %rwn4, 0; mov.u32 %rwn5, 0; mov.u32 %rwn6, 0; mov.u32 %rwn7, 0;\n\
             mov.f32 %fsc_b, 0.0;\n\
             @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd5 +  0];\n\
             @%p9  ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd5 + 16];\n\
             @%p10 ld.global.nc.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd17 +  0];\n\
             @%p10 ld.global.nc.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd17 + 16];\n\
             @%p9  ld.global.nc.f32 %fsc_b, [%rd6];\n\
             // Swizzled 128-thread per-warp-group s_x[16384] setup (proven 0-ULP layout)\n\
             shr.u32 %r21, %r41, 5; and.b32 %r22, %r41, 31;\n\
             setp.lt.u32 %p_ld0, %r21, %r24;\n\
             add.u32 %r42, %r21, 4; setp.lt.u32 %p_ld1, %r42, %r24;\n\
             add.u32 %r23, %r6, %r21;\n\
             shl.b32 %r26, %r22, 2; shl.b32 %r43, %r44, 9; add.u32 %r26, %r26, %r43;\n\
             mul.wide.u32 %rd_xld0, %r23, %r12; cvt.u64.u32 %rd8, %r26; add.u64 %rd_xld0, %rd_xld0, %rd8;\n\
             shl.b64 %rd_xld0, %rd_xld0, 2; add.u64 %rd_xld0, %rd0, %rd_xld0;\n\
             add.u32 %r23, %r6, %r42;\n\
             mul.wide.u32 %rd_xld1, %r23, %r12; cvt.u64.u32 %rd8, %r26; add.u64 %rd_xld1, %rd_xld1, %rd8;\n\
             shl.b64 %rd_xld1, %rd_xld1, 2; add.u64 %rd_xld1, %rd0, %rd_xld1;\n\
             and.b32 %r36, %r21, 3; shl.b32 %r36, %r36, 1;\n\
             shr.u32 %r37, %r22, 4; xor.b32 %r36, %r36, %r37;\n\
             xor.b32 %r36, %r22, %r36;\n\
             shl.b32 %r29, %r21, 10; shl.b32 %r35, %r36, 3; add.u32 %r29, %r29, %r35;\n\
             shl.b32 %r43, %r44, 13; add.u32 %r29, %r29, %r43;\n\
             mov.u64 %rd8, s_x; cvt.u64.u32 %rd9, %r29; add.u64 %rd_sxs0, %rd8, %rd9;\n\
             add.u64 %rd_sxs1, %rd_sxs0, 4096;\n\
             shl.b32 %r34, %r3, 10; shl.b32 %r35, %r1, 8; add.u32 %r34, %r34, %r35;\n\
             shl.b32 %r35, %r4, 6; add.u32 %r34, %r34, %r35; add.u32 %r34, %r34, %r43;\n\
             cvt.u64.u32 %rd9, %r34; add.u64 %rd_sx0, %rd8, %rd9;\n\
             and.b32 %r35, %r3, 3; shl.b32 %r35, %r35, 1; shr.u32 %r36, %r4, 1; xor.b32 %r_swz, %r35, %r36;\n",
    );
    // Iter 0 (kb=0,1) and Iter 1 (kb=2,3)
    for it in 0..2usize {
        if it == 1 {
            out.push_str(
                "    // ---- Iter 1 (kb = 2, 3): load W1 (+1024B) + S1 (+32B) BEFORE s_x! ----\n\
                     mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
                     mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
                     mov.u32 %rwn0, 0; mov.u32 %rwn1, 0; mov.u32 %rwn2, 0; mov.u32 %rwn3, 0;\n\
                     mov.u32 %rwn4, 0; mov.u32 %rwn5, 0; mov.u32 %rwn6, 0; mov.u32 %rwn7, 0;\n\
                     mov.f32 %fsc_b, 0.0;\n\
                     @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd5  + 1024];\n\
                     @%p9  ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd5  + 1040];\n\
                     @%p10 ld.global.nc.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd17 + 1024];\n\
                     @%p10 ld.global.nc.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd17 + 1040];\n\
                     @%p9  ld.global.nc.f32 %fsc_b, [%rd6 + 32];\n",
            );
        }
        let x_off = it * 4096;
        for s in 0..4usize {
            let g_off = x_off + s * 512;
            let s_off = s * 256;
            let _ = writeln!(
                out,
                "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
                 \x20   @%p_ld0 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_xld0 + {g_off}];\n\
                 \x20   @%p_ld0 cvt.rn.bf16x2.f32 %mb0, %fx1, %fx0; @%p_ld0 cvt.rn.bf16x2.f32 %mb1, %fx3, %fx2;\n\
                 \x20   st.shared.v2.b32 [%rd_sxs0 + {s_off}], {{%mb0, %mb1}};\n\
                 \x20   mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
                 \x20   @%p_ld1 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_xld1 + {g_off}];\n\
                 \x20   @%p_ld1 cvt.rn.bf16x2.f32 %mb0, %fx1, %fx0; @%p_ld1 cvt.rn.bf16x2.f32 %mb1, %fx3, %fx2;\n\
                 \x20   st.shared.v2.b32 [%rd_sxs1 + {s_off}], {{%mb0, %mb1}};"
            );
        }
        out.push_str("    bar.sync 0;\n    mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n");
        for sub in 0..8usize {
            let _ = writeln!(
                out,
                "    mov.b32 {{%he0, %he1}}, %rw{sub};\n    // @E4M3X2_F16X2 %he0 %ma0\n    // @E4M3X2_F16X2 %he1 %ma2"
            );
            emit_f16x2_to_bf16x2(&mut out, "%ma0", "%ma0");
            emit_f16x2_to_bf16x2(&mut out, "%ma2", "%ma2");
            let _ = writeln!(
                out,
                "    mov.b32 {{%he0, %he1}}, %rwn{sub};\n    // @E4M3X2_F16X2 %he0 %ma1\n    // @E4M3X2_F16X2 %he1 %ma3"
            );
            emit_f16x2_to_bf16x2(&mut out, "%ma1", "%ma1");
            emit_f16x2_to_bf16x2(&mut out, "%ma3", "%ma3");
            let _ = writeln!(
                out,
                "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fg0, %fg1, %fg2, %fg3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fg0, %fg1, %fg2, %fg3}};"
            );
        }
        out.push_str(
            "    mul.rn.f32 %fg0, %fg0, %fsc_b; mul.rn.f32 %fg1, %fg1, %fsc_b;\n\
                 mul.rn.f32 %fg2, %fg2, %fsc_b; mul.rn.f32 %fg3, %fg3, %fsc_b;\n\
                 bar.sync 0; mov.u64 %rd8, s_x;\n\
                 shl.b32 %r26, %r44, 11; shl.b32 %r47, %r1, 9; add.u32 %r26, %r26, %r47;\n\
                 shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
                 cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
                 st.shared.v4.f32 [%rd9], {%fg0, %fg1, %fg2, %fg3}; bar.sync 0;\n",
        );
        if it == 0 {
            out.push_str(
                "    setp.eq.u32 %p2, %r0, %r2; @!%p2 bra L_RN_IT1;\n\
                     cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
            );
            emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fp0", "%fp1", "%fp2", "%fp3");
            out.push_str("    add.u64 %rd10, %rd10, 2048;\n");
            emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fq0", "%fq1", "%fq2", "%fq3");
            out.push_str(
                "    add.rn.f32 %fp0, %fp0, %fq0; add.rn.f32 %fp1, %fp1, %fq1;\n\
                     add.rn.f32 %fp2, %fp2, %fq2; add.rn.f32 %fp3, %fp3, %fq3;\n\
                 L_RN_IT1:\n\
                     bar.sync 0;\n",
            );
        } else {
            out.push_str(
                "    setp.eq.u32 %p2, %r0, %r2; @!%p2 bra L_RN_BUMP;\n\
                     cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
            );
            emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fg0", "%fg1", "%fg2", "%fg3");
            out.push_str("    add.u64 %rd10, %rd10, 2048;\n");
            emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fq0", "%fq1", "%fq2", "%fq3");
            out.push_str(
                "    add.rn.f32 %fg0, %fg0, %fq0; add.rn.f32 %fg1, %fg1, %fq1;\n\
                     add.rn.f32 %fg2, %fg2, %fq2; add.rn.f32 %fg3, %fg3, %fq3;\n\
                     add.rn.f32 %fp0, %fp0, %fg0; add.rn.f32 %fp1, %fp1, %fg1;\n\
                     add.rn.f32 %fp2, %fp2, %fg2; add.rn.f32 %fp3, %fp3, %fg3;\n\
                     // Direct write to p_outr[m, n] - ZERO p_part DRAM, ZERO p_ctr!\n\
                     ld.param.u64 %rd18, [p_outr];\n\
                     shl.b32 %r28, %r4, 1; setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_RN_BUMP;\n\
                     add.u32 %r29, %r6, %r28;\n\
                     mul.wide.u32 %rd11, %r29, %r30; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
                     shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd18, %rd11;\n\
                     @%p9  st.global.f32 [%rd11 +  0], %fp0;\n\
                     @%p10 st.global.f32 [%rd11 + 32], %fp2;\n\
                     add.u32 %r28, %r28, 1; setp.lt.u32 %p5, %r28, %r24; @!%p5 bra L_RN_BUMP;\n\
                     cvt.u64.u32 %rd13, %r30; shl.b64 %rd13, %rd13, 2; add.u64 %rd11, %rd11, %rd13;\n\
                     @%p9  st.global.f32 [%rd11 +  0], %fp1;\n\
                     @%p10 st.global.f32 [%rd11 + 32], %fp3;\n",
            );
        }
    }
    // Single membar.gl + single p_rtr_done_ctr (target = nr/16 - 1 = 15) -> exact par8 top-8 bucketing!
    out.push_str(
        "L_RN_BUMP:\n\
             membar.gl;\n\
             bar.sync 0;\n\
             ld.param.u64 %rd21, [p_rtr_done_ctr];\n\
             setp.eq.u64 %p6, %rd21, 0; @%p6 bra L_RN_EXIT;\n\
             shr.u32 %r33, %r30, 4; sub.u32 %r42, %r33, 1;\n\
             setp.ne.u32 %p5, %r0, 0; @%p5 bra L_RN_PAR8_CHK;\n\
             atom.global.add.u32 %r43, [%rd21], 1; st.shared.u32 [s_done], %r43;\n\
             setp.eq.u32 %p6, %r43, %r42; @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_RN_PAR8_CHK:\n\
             bar.sync 0; ld.shared.u32 %r43, [s_done];\n\
             setp.ne.u32 %p6, %r43, %r42; @%p6 bra L_RN_EXIT;\n\
             ld.param.u64 %rd0,  [p_outr];\n\
             ld.param.u64 %rd14, [p_eids];\n\
             ld.param.u64 %rd15, [p_weights];\n\
             ld.param.u64 %rd1,  [p_bucket_pairs];\n\
             ld.param.u64 %rd2,  [p_bucket_wts];\n\
             ld.param.u64 %rd3,  [p_bucket_cnt];\n\
             ld.param.u32 %r14,  [p_M];\n\
             ld.param.u32 %r15,  [p_max_m];\n\
             ld.param.u32 %r35,  [p_norm_topk];\n\
             mov.u32 %r2, %tid.x; shr.u32 %r3, %r2, 5; and.b32 %r4, %r2, 31;\n\
             setp.eq.u32 %p0, %r4, 0;\n\
             cvt.u64.u32 %rd5, %r3; shl.b64 %rd5, %rd5, 2;\n\
             mul.wide.u32 %rd10, %r2, %r15; shl.b64 %rd10, %rd10, 2;\n\
             add.u64 %rd11, %rd1, %rd10; add.u64 %rd12, %rd2, %rd10;\n\
             mov.u32 %r16, 0;\n\
             setp.ge.u32 %p1, %r3, %r14; @%p1 bra L_RNP_SYNC1;\n\
             shl.b32 %r5, %r3, 8; add.u32 %r5, %r5, %r4;\n\
             cvt.u64.u32 %rd8, %r5; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd0, %rd8;\n",
    );
    for g in 0..8usize {
        let off = g * 128;
        let _ = writeln!(out, "    ld.global.cg.f32 %fv{g}, [%rd8 + {off}];");
    }
    out.push_str("    mov.f32 %ft0, %fv0;\n");
    for g in 1..8usize {
        let _ = writeln!(out, "    max.f32 %ft0, %ft0, %fv{g};");
    }
    for d in [16u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft2, %ft0, {d}, 0x1f, 0xffffffff; max.f32 %ft0, %ft0, %ft2;"
        );
    }
    for g in 0..8usize {
        let _ = writeln!(
            out,
            "    sub.f32 %fv{g}, %fv{g}, %ft0; mul.f32 %fv{g}, %fv{g}, 0f3FB8AA3B; ex2.approx.f32 %fv{g}, %fv{g};\n\
             \x20   mov.f32 %ft1, %fv{g};"
        );
        for d in [16u32, 8, 4, 2, 1] {
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %ft2, %ft1, {d}, 0x1f, 0xffffffff; add.f32 %ft1, %ft1, %ft2;"
            );
        }
        if g == 0 {
            out.push_str("    mov.f32 %ft3, %ft1;\n");
        } else {
            out.push_str("    add.f32 %ft3, %ft3, %ft1;\n");
        }
    }
    for g in 0..8usize {
        let _ = writeln!(out, "    div.rn.f32 %fv{g}, %fv{g}, %ft3;");
    }
    out.push_str(
        "    shl.b32 %r26, %r3, 5; cvt.u64.u32 %rd18, %r26;\n\
             mov.u64 %rd19, s_x; add.u64 %rd19, %rd19, %rd18;\n\
             add.u64 %rd20, %rd19, 256;\n",
    );
    for k in 0..8usize {
        let ko = k * 4;
        out.push_str("    mov.f32 %ft4, %fv0; mov.u32 %r7, %r4;\n");
        for g in 1..8usize {
            let go = g * 32;
            let _ = writeln!(
                out,
                "    add.u32 %r8, %r4, {go}; setp.gt.f32 %p2, %fv{g}, %ft4;\n\
                 \x20   selp.f32 %ft4, %fv{g}, %ft4, %p2; selp.u32 %r7, %r8, %r7, %p2;"
            );
        }
        for d in [16u32, 8, 4, 2, 1] {
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %ft5, %ft4, {d}, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r7, {d}, 0x1f, 0xffffffff;\n\
                 \x20   setp.gt.f32 %p2, %ft5, %ft4; setp.eq.f32 %p3, %ft5, %ft4; setp.lt.u32 %p4, %r8, %r7; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;\n\
                 \x20   selp.f32 %ft4, %ft5, %ft4, %p2; selp.u32 %r7, %r8, %r7, %p2;"
            );
        }
        for g in 0..8usize {
            let go = g * 32;
            let _ = writeln!(
                out,
                "    add.u32 %r8, %r4, {go}; setp.eq.u32 %p2, %r8, %r7; selp.f32 %fv{g}, -1.0, %fv{g}, %p2;"
            );
        }
        let _ = writeln!(
            out,
            "    @%p0 st.shared.u32 [%rd19 + {ko}], %r7; @%p0 st.shared.f32 [%rd20 + {ko}], %ft4;"
        );
    }
    out.push_str(
        "    @!%p0 bra L_RNP_SYNC1;\n\
             ld.shared.f32 %fv0, [%rd20 +  0]; ld.shared.f32 %fv1, [%rd20 +  4];\n\
             ld.shared.f32 %fv2, [%rd20 +  8]; ld.shared.f32 %fv3, [%rd20 + 12];\n\
             ld.shared.f32 %fv4, [%rd20 + 16]; ld.shared.f32 %fv5, [%rd20 + 20];\n\
             ld.shared.f32 %fv6, [%rd20 + 24]; ld.shared.f32 %fv7, [%rd20 + 28];\n\
             setp.eq.u32 %p2, %r35, 0; @%p2 bra L_RNP_WRT;\n\
             add.f32 %ft7, %fv0, %fv1; add.f32 %ft7, %ft7, %fv2; add.f32 %ft7, %ft7, %fv3;\n\
             add.f32 %ft7, %ft7, %fv4; add.f32 %ft7, %ft7, %fv5; add.f32 %ft7, %ft7, %fv6; add.f32 %ft7, %ft7, %fv7;\n",
    );
    for k in 0..8usize {
        let ko = k * 4;
        let _ = writeln!(out, "    div.rn.f32 %fv{k}, %fv{k}, %ft7; st.shared.f32 [%rd20 + {ko}], %fv{k};");
    }
    out.push_str(
        "L_RNP_WRT:\n\
             setp.eq.u64 %p3, %rd14, 0; @%p3 bra L_RNP_SYNC1;\n\
             shl.b32 %r27, %r3, 3; cvt.u64.u32 %rd8, %r27; shl.b64 %rd8, %rd8, 2;\n\
             add.u64 %rd9, %rd14, %rd8; add.u64 %rd21, %rd15, %rd8;\n",
    );
    for k in 0..8usize {
        let ko = k * 4;
        let _ = writeln!(
            out,
            "    ld.shared.u32 %r12, [%rd19 + {ko}]; st.global.u32 [%rd9 + {ko}], %r12; st.global.f32 [%rd21 + {ko}], %fv{k};"
        );
    }
    out.push_str(
        "L_RNP_SYNC1:\n\
             bar.sync 0;\n\
             shl.b32 %r28, %r14, 3;\n\
             mov.u32 %r17, 0;\n\
             mov.u64 %rd22, s_x; add.u64 %rd23, %rd22, 256;\n\
         L_RNP_SC:\n\
             setp.ge.u32 %p1, %r17, %r28; @%p1 bra L_RNP_FIN;\n\
             cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2;\n\
             add.u64 %rd8, %rd22, %rd9; ld.shared.u32 %r18, [%rd8];\n\
             setp.ne.u32 %p2, %r18, %r2; @%p2 bra L_RNP_SCN;\n\
             add.u64 %rd8, %rd23, %rd9; ld.shared.f32 %ft6, [%rd8];\n\
             st.global.u32 [%rd11], %r17; st.global.f32 [%rd12], %ft6;\n\
             add.u64 %rd11, %rd11, 4; add.u64 %rd12, %rd12, 4;\n\
             add.u32 %r16, %r16, 1;\n\
         L_RNP_SCN:\n\
             add.u32 %r17, %r17, 1; bra L_RNP_SC;\n\
         L_RNP_FIN:\n\
             cvt.u64.u32 %rd13, %r2; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd3, %rd13;\n\
             st.global.u32 [%rd13], %r16;\n\
             setp.ne.u32 %p1, %r16, 0; selp.u32 %r20, 1, 0, %p1;\n\
             mov.u32 %r23, %r20;\n\
             shfl.sync.up.b32 %r21|%p2, %r23, 1, 0, 0xffffffff; @%p2 add.u32 %r23, %r23, %r21;\n\
             shfl.sync.up.b32 %r21|%p2, %r23, 2, 0, 0xffffffff; @%p2 add.u32 %r23, %r23, %r21;\n\
             shfl.sync.up.b32 %r21|%p2, %r23, 4, 0, 0xffffffff; @%p2 add.u32 %r23, %r23, %r21;\n\
             shfl.sync.up.b32 %r21|%p2, %r23, 8, 0, 0xffffffff; @%p2 add.u32 %r23, %r23, %r21;\n\
             shfl.sync.up.b32 %r21|%p2, %r23, 16, 0, 0xffffffff; @%p2 add.u32 %r23, %r23, %r21;\n\
             sub.u32 %r23, %r23, %r20;\n\
             add.u32 %r24, %r23, %r20;\n\
             mov.u64 %rd8, s_x; add.u64 %rd8, %rd8, 512;\n\
             setp.eq.u32 %p2, %r4, 31; add.u64 %rd16, %rd8, %rd5;\n\
             @%p2 st.shared.u32 [%rd16], %r24;\n\
             add.u64 %rd8, %rd8, 64;\n\
             cvt.u64.u32 %rd9, %r2; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.u32 [%rd9], 0xffffffff;\n\
             bar.sync 0;\n\
             mov.u64 %rd16, s_x; add.u64 %rd16, %rd16, 512;\n\
             mov.u32 %r22, 0; mov.u32 %r19, 0;\n\
         L_RNP_WO:\n\
             setp.ge.u32 %p2, %r19, %r3; @%p2 bra L_RNP_WD;\n\
             cvt.u64.u32 %rd17, %r19; shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd16, %rd17;\n\
             ld.shared.u32 %r21, [%rd17]; add.u32 %r22, %r22, %r21;\n\
             add.u32 %r19, %r19, 1; bra L_RNP_WO;\n\
         L_RNP_WD:\n\
             add.u32 %r23, %r23, %r22;\n\
             @!%p1 bra L_RNP_WRA;\n\
             cvt.u64.u32 %rd17, %r23; shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd8, %rd17;\n\
             st.shared.u32 [%rd17], %r2;\n\
         L_RNP_WRA:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r18, [%rd9];\n\
             st.global.u32 [%rd13 + 1024], %r18;\n\
         L_RN_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 2. sm86_nvfp4_dec_1tile_bn32_gz4_v2_f32
    //    BN=32 256-thread gz=4 (`K=4096`, `Grid=(N/32, ceil(M/8), 4)`, `Block=256`, `s_x[8192]`).
    //    Keeps `kb0` accumulators in `%fb0..3`, eliminates mid-way SMEM reduction -> cuts
    //    `9 -> 6` `bar.sync 0`s (-120 barriers/step across 40 layers). Strict 0-ULP == `gz4_fused`!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_dec_1tile_bn32_gz4_v2_f32(\n\
             .param .u64 p_x, .param .u64 p_w, .param .u64 p_s, .param .u64 p_part, .param .u64 p_ctr,\n\
             .param .f32 p_scale2, .param .u64 p_out, .param .u64 p_accum_scale,\n\
             .param .u32 p_M, .param .u32 p_N, .param .u32 p_K\n\
         )\n\
         .maxntid 256, 1, 1\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .shared .align 4 .u32 s_done[1];\n\
             .reg .pred %p<12>, %p_ld;\n\
             .reg .b16  %hsa, %hsb, %hsan, %hsbn;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<46>, %rw<8>, %rwn<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs0, %rd_sx0;\n\
             .reg .f32  %fa<4>, %fb<4>, %fx<8>, %fr<4>, %fsc2, %fas, %fo;\n\
             ld.param.u64 %rd0, [p_x]; ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_s];\n\
             ld.param.u64 %rd3, [p_part];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r40, %r0, 7;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r1, %r1, 3;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 5;\n\
             shl.b32 %r41, %r40, 4; add.u32 %r42, %r5, %r41;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_D4V2_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r25, %ctaid.z; shl.b32 %r44, %r25, 1; add.u32 %r45, %r44, 1;\n\
             add.u32 %r7, %r42, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shr.u32 %r14, %r12, 1;\n\
             shl.b32 %r9, %r44, 8; shl.b32 %r18, %r1, 6; add.u32 %r9, %r9, %r18; shl.b32 %r18, %r4, 4; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd5, %rd5, %rd8; add.u64 %rd5, %rd1, %rd5;\n\
             shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13; add.u64 %rd20, %rd5, %rd16;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd5];\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
             shr.u32 %r13, %r12, 4;\n\
             shl.b32 %r16, %r44, 5; shl.b32 %r18, %r1, 3; add.u32 %r16, %r16, %r18; shl.b32 %r18, %r4, 1; add.u32 %r16, %r16, %r18;\n\
             mul.wide.u32 %rd6, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             shl.b32 %r17, %r13, 3; cvt.u64.u32 %rd17, %r17; add.u64 %rd19, %rd6, %rd17;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9  ld.global.nc.b16 %hsa, [%rd6];\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd19];\n",
    );
    emit_smem_sx256_setup_base(&mut out, "s_x");
    emit_smem_sx256_load(&mut out, "%r44", "cvt.rn.f16x2.f32");
    out.push_str(
        "    mov.u32 %rwn0, 0; mov.u32 %rwn1, 0; mov.u32 %rwn2, 0; mov.u32 %rwn3, 0;\n\
             mov.u32 %rwn4, 0; mov.u32 %rwn5, 0; mov.u32 %rwn6, 0; mov.u32 %rwn7, 0;\n\
             mov.b16 %hsan, 0; mov.b16 %hsbn, 0;\n\
             @%p9  ld.global.nc.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd5  + 256];\n\
             @%p10 ld.global.nc.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd20 + 256];\n\
             @%p9  ld.global.nc.b16 %hsan, [%rd6  + 32];\n\
             @%p10 ld.global.nc.b16 %hsbn, [%rd19 + 32];\n\
             mov.f32 %fb0, 0.0; mov.f32 %fb1, 0.0; mov.f32 %fb2, 0.0; mov.f32 %fb3, 0.0;\n",
    );
    emit_smem_bn16_substeps_at(&mut out, "%rw", "%hsa", "%hsb", "%rd_sx0", "{%fb0, %fb1, %fb2, %fb3}");
    // ONLY 1 bar.sync between kb0 and kb1 (skips mid-way SMEM reduction -> saves 3 bar.syncs!)
    out.push_str("    bar.sync 0;\n");
    emit_smem_sx256_load(&mut out, "%r45", "cvt.rn.f16x2.f32");
    out.push_str("    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n");
    emit_smem_bn16_substeps_at(&mut out, "%rwn", "%hsan", "%hsbn", "%rd_sx0", "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    bar.sync 0;\n\
             mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r40, 11; shl.b32 %r43, %r1, 9; add.u32 %r26, %r26, %r43;\n\
             shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9 +    0], {%fb0, %fb1, %fb2, %fb3};\n\
             st.shared.v4.f32 [%rd9 + 4096], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_D4V2_SYNC;\n\
             shl.b32 %r43, %r40, 11; add.u32 %r43, %r43, %r27;\n\
             cvt.u64.u32 %rd10, %r43; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fb0", "%fb1", "%fb2", "%fb3");
    out.push_str("    add.u64 %rd10, %rd10, 4096;\n");
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    add.rn.f32 %fa0, %fb0, %fa0; add.rn.f32 %fa1, %fb1, %fa1;\n\
             add.rn.f32 %fa2, %fb2, %fa2; add.rn.f32 %fa3, %fb3, %fa3;\n\
             mul.lo.u32 %r30, %r25, %r10;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_D4V2_W0DONE;\n\
             add.u32 %r29, %r6, %r28; add.u32 %r29, %r29, %r30;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_D4V2_W0DONE;\n\
             cvt.u64.u32 %rd13, %r11; shl.b64 %rd13, %rd13, 2; add.u64 %rd11, %rd11, %rd13;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa3;\n\
         L_D4V2_W0DONE:\n\
             membar.gl;\n\
         L_D4V2_SYNC:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p5, %r0, 0; @%p5 bra L_D4V2_CHK;\n\
             ld.param.u64 %rd21, [p_ctr];\n\
             mov.u32 %r31, %nctaid.x; mov.u32 %r32, %ctaid.y; mov.u32 %r33, %ctaid.x;\n\
             mad.lo.u32 %r31, %r32, %r31, %r33;\n\
             cvt.u64.u32 %rd22, %r31; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
             atom.global.add.u32 %r34, [%rd21], 1;\n\
             st.shared.u32 [s_done], %r34;\n\
             setp.eq.u32 %p6, %r34, 3;\n\
             @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_D4V2_CHK:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r34, [s_done];\n\
             setp.ne.u32 %p6, %r34, 3; @%p6 bra L_D4V2_EXIT;\n\
             shr.u32 %r35, %r0, 5; and.b32 %r36, %r0, 31;\n\
             setp.ge.u32 %p7, %r35, %r24; @%p7 bra L_D4V2_EXIT;\n\
             add.u32 %r37, %r5, %r36;\n\
             setp.ge.u32 %p8, %r37, %r11; @%p8 bra L_D4V2_EXIT;\n\
             add.u32 %r38, %r6, %r35;\n\
             mul.wide.u32 %rd14, %r10, %r11; shl.b64 %rd14, %rd14, 2;\n\
             mul.wide.u32 %rd15, %r38, %r11; cvt.u64.u32 %rd16, %r37; add.u64 %rd15, %rd15, %rd16; shl.b64 %rd15, %rd15, 2;\n\
             add.u64 %rd17, %rd3, %rd15;\n\
             ld.global.cg.f32 %fr0, [%rd17]; add.u64 %rd17, %rd17, %rd14;\n\
             ld.global.cg.f32 %fr1, [%rd17]; add.u64 %rd17, %rd17, %rd14;\n\
             ld.global.cg.f32 %fr2, [%rd17]; add.u64 %rd17, %rd17, %rd14;\n\
             ld.global.cg.f32 %fr3, [%rd17];\n\
             add.rn.f32 %fr0, %fr0, %fr1; add.rn.f32 %fr2, %fr2, %fr3;\n\
             add.rn.f32 %fr0, %fr0, %fr2;\n\
             ld.param.f32 %fsc2, [p_scale2]; mul.rn.f32 %fr0, %fr0, %fsc2;\n\
             ld.param.u64 %rd18, [p_out]; add.u64 %rd18, %rd18, %rd15;\n\
             ld.param.u64 %rd19, [p_accum_scale];\n\
             setp.eq.u64 %p9, %rd19, 0; @%p9 bra L_D4V2_ST;\n\
             cvt.u64.u32 %rd20, %r38; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd19, %rd20;\n\
             ld.global.nc.f32 %fas, [%rd20];\n\
             ld.global.f32 %fo, [%rd18];\n\
             fma.rn.f32 %fr0, %fr0, %fas, %fo;\n\
         L_D4V2_ST:\n\
             st.global.f32 [%rd18], %fr0;\n\
         L_D4V2_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 3. sm86_nvfp4_hc_down_inj_bn32_sk8_256_v2_f32
    //    Single-wave (`Grid=(9, ceil(M/8), 8) = 72` CTAs < 82 SMs), `Block=256`, `s_x[8192]`.
    //    Same `9 -> 6` `bar.sync 0` elimination on proven `r118` winner `sk8_256_fused`
    //    (`-243` barriers/step across 81 HC blocks). Strict 0-ULP == `sk16`!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_hc_down_inj_bn32_sk8_256_v2_f32(\n\
             .param .u64 p_x, .param .u64 p_w_u8, .param .u64 p_s_e4m3, .param .u64 p_w_inj_bf16,\n\
             .param .u64 p_part, .param .u64 p_ctr,\n\
             .param .f32 p_scale2_dn, .param .f32 p_inv_hc, .param .u64 p_out_inj, .param .u64 p_out_f16,\n\
             .param .u32 p_M, .param .u32 p_N, .param .u32 p_N_inj, .param .u32 p_K\n\
         )\n\
         .maxntid 256, 1, 1\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .shared .align 4 .u32 s_done[1];\n\
             .reg .pred %p<12>, %p_inj, %p_ld, %p_inv, %p_q1;\n\
             .reg .b16  %hsa, %hsb, %hsan, %hsbn;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<48>, %rw<8>, %rwn<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs0, %rd_sx0;\n\
             .reg .f32  %fa<4>, %fb<4>, %fx<8>, %ft0, %fv0, %fv1, %fsc2_dn, %finv;\n\
             ld.param.u64 %rd0, [p_x]; ld.param.u64 %rd1, [p_w_u8]; ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.u64 %rd4, [p_w_inj_bf16]; ld.param.u64 %rd3, [p_part];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r30, [p_N_inj]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r44, %r0, 7;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r1, %r1, 3;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_H8V2_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 5;\n\
             setp.ge.u32 %p_inj, %r5, %r11;\n\
             shl.b32 %r45, %r44, 4; add.u32 %r5, %r5, %r45;\n\
             mov.u32 %r25, %ctaid.z;\n\
             shl.b32 %r46, %r25, 1; add.u32 %r47, %r46, 1;\n\
             add.u32 %r33, %r11, %r30;\n",
    );
    emit_smem_sx256_setup_base(&mut out, "s_x");
    out.push_str(
        "    @%p_inj bra L_H8V2_INJ;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shr.u32 %r14, %r12, 1;\n\
             shl.b32 %r9, %r46, 8; shl.b32 %r18, %r1, 6; add.u32 %r9, %r9, %r18; shl.b32 %r18, %r4, 4; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd6, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd1, %rd6;\n\
             shl.b32 %r19, %r14, 3; cvt.u64.u32 %rd16, %r19; add.u64 %rd18, %rd6, %rd16;\n\
             shr.u32 %r13, %r12, 4;\n\
             shl.b32 %r16, %r46, 5; shl.b32 %r18, %r1, 3; add.u32 %r16, %r16, %r18; shl.b32 %r18, %r4, 1; add.u32 %r16, %r16, %r18;\n\
             mul.wide.u32 %rd7, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd2, %rd7;\n\
             shl.b32 %r19, %r13, 3; cvt.u64.u32 %rd17, %r19; add.u64 %rd19, %rd7, %rd17;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd6];\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd18];\n\
             @%p9  ld.global.nc.b16 %hsa, [%rd7];\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd19];\n",
    );
    emit_smem_sx256_load(&mut out, "%r46", "cvt.rn.f16x2.f32");
    out.push_str(
        "    mov.u32 %rwn0, 0; mov.u32 %rwn1, 0; mov.u32 %rwn2, 0; mov.u32 %rwn3, 0;\n\
             mov.u32 %rwn4, 0; mov.u32 %rwn5, 0; mov.u32 %rwn6, 0; mov.u32 %rwn7, 0;\n\
             mov.b16 %hsan, 0; mov.b16 %hsbn, 0;\n\
             @%p9  ld.global.nc.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd6  + 256];\n\
             @%p10 ld.global.nc.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd18 + 256];\n\
             @%p9  ld.global.nc.b16 %hsan, [%rd7  + 32];\n\
             @%p10 ld.global.nc.b16 %hsbn, [%rd19 + 32];\n\
             mov.f32 %fb0, 0.0; mov.f32 %fb1, 0.0; mov.f32 %fb2, 0.0; mov.f32 %fb3, 0.0;\n",
    );
    emit_smem_bn16_substeps_at(&mut out, "%rw", "%hsa", "%hsb", "%rd_sx0", "{%fb0, %fb1, %fb2, %fb3}");
    out.push_str("    bar.sync 0;\n");
    emit_smem_sx256_load(&mut out, "%r47", "cvt.rn.f16x2.f32");
    out.push_str("    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n");
    emit_smem_bn16_substeps_at(&mut out, "%rwn", "%hsan", "%hsbn", "%rd_sx0", "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    bra L_H8V2_RED;\n\
         L_H8V2_INJ:\n\
             setp.ne.u32 %p_q1, %r44, 0;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             add.u32 %r7, %r11, %r3; setp.lt.u32 %p9, %r3, %r30; setp.lt.u32 %p10, %r3, 0;\n\
             shl.b32 %r9, %r46, 10; shl.b32 %r18, %r1, 8; add.u32 %r9, %r9, %r18; shl.b32 %r18, %r4, 6; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd6, %r3, %r12; shl.b64 %rd6, %rd6, 1; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd4, %rd6;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd6 +  0];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd6 + 16];\n",
    );
    emit_smem_sx256_load(&mut out, "%r46", "cvt.rn.bf16x2.f32");
    out.push_str("    mov.f32 %fb0, 0.0; mov.f32 %fb1, 0.0; mov.f32 %fb2, 0.0; mov.f32 %fb3, 0.0;\n    @%p_q1 bra L_H8V2_IJ_KB1;\n");
    for loc in 0..4usize {
        let (r_lo, r_hi) = (loc * 2, loc * 2 + 1);
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {loc}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fb0, %fb1, %fb2, %fb3}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%mb0, %mb1}}, {{%fb0, %fb1, %fb2, %fb3}};"
        );
    }
    out.push_str(
        "    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd6 + 32];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd6 + 48];\n",
    );
    for loc in 0..4usize {
        let (sub, r_lo, r_hi) = (4 + loc, loc * 2, loc * 2 + 1);
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fb0, %fb1, %fb2, %fb3}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%mb0, %mb1}}, {{%fb0, %fb1, %fb2, %fb3}};"
        );
    }
    out.push_str(
        "L_H8V2_IJ_KB1:\n\
             bar.sync 0;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd6 + 1024];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd6 + 1040];\n",
    );
    emit_smem_sx256_load(&mut out, "%r47", "cvt.rn.bf16x2.f32");
    out.push_str("    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n    @%p_q1 bra L_H8V2_RED;\n");
    for loc in 0..4usize {
        let (r_lo, r_hi) = (loc * 2, loc * 2 + 1);
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {loc}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    out.push_str(
        "    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd6 + 1056];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd6 + 1072];\n",
    );
    for loc in 0..4usize {
        let (sub, r_lo, r_hi) = (4 + loc, loc * 2, loc * 2 + 1);
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    out.push_str(
        "L_H8V2_RED:\n\
             bar.sync 0;\n\
             mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r44, 11; shl.b32 %r38, %r1, 9; add.u32 %r26, %r26, %r38;\n\
             shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9 +    0], {%fb0, %fb1, %fb2, %fb3};\n\
             st.shared.v4.f32 [%rd9 + 4096], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_H8V2_SYNC;\n\
             setp.ne.u32 %p_q1, %r44, 0; and.pred %p2, %p_inj, %p_q1; @%p2 bra L_H8V2_SYNC;\n\
             shl.b32 %r38, %r44, 11; add.u32 %r38, %r38, %r27;\n\
             cvt.u64.u32 %rd10, %r38; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fb0", "%fb1", "%fb2", "%fb3");
    out.push_str("    add.u64 %rd10, %rd10, 4096;\n");
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    add.rn.f32 %fa0, %fb0, %fa0; add.rn.f32 %fa1, %fb1, %fa1;\n\
             add.rn.f32 %fa2, %fb2, %fa2; add.rn.f32 %fa3, %fb3, %fa3;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_H8V2_W0DONE;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 3; cvt.u64.u32 %rd12, %r25; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +   0], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 256], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_H8V2_W0DONE;\n\
             cvt.u64.u32 %rd13, %r33; shl.b64 %rd13, %rd13, 5; add.u64 %rd11, %rd11, %rd13;\n\
             @%p9  st.global.f32 [%rd11 +   0], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 256], %fa3;\n\
         L_H8V2_W0DONE:\n\
             membar.gl;\n\
         L_H8V2_SYNC:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p5, %r0, 0; @%p5 bra L_H8V2_CHK;\n\
             ld.param.u64 %rd21, [p_ctr];\n\
             mov.u32 %r31, %nctaid.x; mov.u32 %r32, %ctaid.y; mov.u32 %r34, %ctaid.x;\n\
             mad.lo.u32 %r31, %r32, %r31, %r34;\n\
             cvt.u64.u32 %rd22, %r31; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
             atom.global.add.u32 %r35, [%rd21], 1;\n\
             st.shared.u32 [s_done], %r35;\n\
             setp.eq.u32 %p6, %r35, 7;\n\
             @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_H8V2_CHK:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r40, [s_done];\n\
             setp.ne.u32 %p6, %r40, 7; @%p6 bra L_H8V2_EXIT;\n\
             ld.param.f32 %fsc2_dn, [p_scale2_dn]; ld.param.f32 %finv, [p_inv_hc];\n\
             mov.u32 %r38, %ctaid.y; mov.u32 %r39, %ctaid.x;\n\
             @%p_inj bra L_H8V2_RINJ;\n\
             shr.u32 %r41, %r0, 5; and.b32 %r42, %r0, 31;\n\
             shl.b32 %r43, %r39, 5; add.u32 %r43, %r43, %r42;\n\
             setp.lt.u32 %p2, %r41, %r24;\n\
             setp.gt.f32 %p_inv, %finv, 0.0;\n\
             mov.f32 %fv0, 0.0;\n\
             @!%p2 bra L_H8V2_PACK;\n\
             add.u32 %r12, %r6, %r41;\n\
             mul.lo.u32 %r13, %r12, %r33; add.u32 %r13, %r13, %r43;\n\
             cvt.u64.u32 %rd14, %r13; shl.b64 %rd14, %rd14, 5; add.u64 %rd14, %rd3, %rd14;\n\
             ld.global.cg.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd14 +  0];\n\
             ld.global.cg.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd14 + 16];\n\
             add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
             add.rn.f32 %fb0, %fb0, %fb1; add.rn.f32 %fb2, %fb2, %fb3;\n\
             add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fb0, %fb0, %fb2;\n\
             add.rn.f32 %fv0, %fa0, %fb0;\n\
             mul.rn.f32 %fv0, %fv0, %fsc2_dn;\n\
             @%p_inv mul.rn.f32 %fv0, %fv0, %finv;\n\
             @%p_inv mul.rn.f32 %ft0, %fv0, 0fBFB8AA3B;\n\
             @%p_inv ex2.approx.f32 %ft0, %ft0;\n\
             @%p_inv add.rn.f32 %ft0, %ft0, 1.0;\n\
             @%p_inv rcp.rn.f32 %ft0, %ft0;\n\
             @%p_inv mul.rn.f32 %fv0, %fv0, %ft0;\n\
         L_H8V2_PACK:\n\
             shfl.sync.down.b32 %fv1, %fv0, 1, 0x1f, 0xffffffff;\n\
             and.b32 %r14, %r42, 1; setp.ne.u32 %p3, %r14, 0; @%p3 bra L_H8V2_EXIT;\n\
             cvt.rn.f16x2.f32 %mb0, %fv1, %fv0;\n\
             shl.b32 %r14, %r38, 12; shl.b32 %r15, %r41, 9; add.u32 %r14, %r14, %r15;\n\
             shl.b32 %r15, %r43, 1; add.u32 %r14, %r14, %r15;\n\
             ld.param.u64 %rd15, [p_out_f16]; cvt.u64.u32 %rd16, %r14; add.u64 %rd15, %rd15, %rd16;\n\
             st.global.b32 [%rd15], %mb0;\n\
             ret;\n\
         L_H8V2_RINJ:\n\
             setp.ge.u32 %p2, %r0, 32; @%p2 bra L_H8V2_EXIT;\n\
             shr.u32 %r41, %r0, 2; and.b32 %r42, %r0, 3;\n\
             setp.ge.u32 %p3, %r41, %r24; @%p3 bra L_H8V2_EXIT;\n\
             setp.ge.u32 %p4, %r42, %r30; @%p4 bra L_H8V2_EXIT;\n\
             add.u32 %r12, %r6, %r41;\n\
             mul.lo.u32 %r13, %r12, %r33; add.u32 %r13, %r13, 256; add.u32 %r13, %r13, %r42;\n\
             cvt.u64.u32 %rd14, %r13; shl.b64 %rd14, %rd14, 5; add.u64 %rd14, %rd3, %rd14;\n\
             ld.global.cg.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd14 +  0];\n\
             ld.global.cg.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd14 + 16];\n\
             add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
             add.rn.f32 %fb0, %fb0, %fb1; add.rn.f32 %fb2, %fb2, %fb3;\n\
             add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fb0, %fb0, %fb2;\n\
             add.rn.f32 %fv0, %fa0, %fb0;\n\
             mul.rn.f32 %fv0, %fv0, %finv;\n\
             mul.rn.f32 %ft0, %fv0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             add.rn.f32 %fv0, %ft0, %ft0;\n\
             ld.param.u64 %rd15, [p_out_inj];\n\
             mul.lo.u32 %r14, %r12, %r30; add.u32 %r14, %r14, %r42;\n\
             cvt.u64.u32 %rd16, %r14; shl.b64 %rd16, %rd16, 2; add.u64 %rd15, %rd15, %rd16;\n\
             st.global.f32 [%rd15], %fv0;\n\
         L_H8V2_EXIT:\n\
             ret;\n}\n\n",
    );

    out
}

/// Build Ampere `sm_86` fast42 PTX with software FP8/E4M3 & E2M1 macros expanded.
pub fn build_sm86_fast42_ptx(cc_major: u32, cc_minor: u32) -> String {
    let body = build_body();
    let mut expanded = String::with_capacity(body.len() + 32768);
    let _ = writeln!(expanded, ".version 8.0\n.target sm_80\n.address_size 64\n");
    for line in body.lines() {
        let trim = line.trim();
        if let Some(rest) = trim.strip_prefix("// @SM120_E2M1X4_F16X2 ") {
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 3);
            let _ = writeln!(
                expanded,
                "    // @E2M1X4_F16X2 {} {} {} %rt0 %rt1 %rt2",
                t[0], t[1], t[2]
            );
            continue;
        }
        expanded.push_str(line);
        expanded.push('\n');
    }
    crate::build_sm80_safe_fp8_fp4_ptx(&expanded, cc_major, cc_minor)
}
