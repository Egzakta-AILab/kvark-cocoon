//! Arena B V10 Domination Suite (`ptx_sm120_fast10.rs`):
//!  1. 2-Stage `cp.async` Zero-Bank-Conflict `128M x 128N x 64K` FP16-TC NVFP4 Prefill (`sm_80`/`sm_86`/`sm_89`)
//!     + vectorized `F32 -> F16` activation converter (`reuse_prequant` across Gate+Up / Q+K+V / QKV+Z).
//!  2. Low-Register (Zero `%xb<16>` Spill) `SK=8` (`256`-thread) Zero-Shuffle `m16n8k16` TC NVFP4 Decode
//!     (`BM=8` for `M=1..8` and `BM=32` for `M=9..64`, mathematically `0-ULP` bit-identical across `M=1..64`!).
//!  3. Low-Register (Zero `%xb<16>` Spill) Dual-Mode (`slab`/`ptrtbl`) Zero-Shuffle TC MoE GU + Down
//!     with `BM=32` inner loop for `B=8` DFlash2 verification (`0-ULP` identical to `fast9` `BM=8` & placement-invariant!).
//!
//! Brand-new PTX module (never loaded on Hopper `use_hopper_wgmma`, leaving all frozen
//! Hopper and prior PTX module hashes 0-ULP untouched).

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_fast10.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

/// Emit 8 zero-shuffle `m16n8k16` substeps streaming `X` directly from L1/L2 (`v4.f32`) for `n_bm`
/// consecutive 8-token groups (`n_bm = 1` for `BM=8`, `n_bm = 4` for `BM=32`).
/// Zero `%xb<16>` register pressure; `BM=32` reuses each FP4 weight unpack across 4 MMA tiles (4x less weight BW!).
fn emit_zstc_substeps_nbm(
    out: &mut String,
    acc_pfx: &str,
    n_bm: usize,
    x_ptrs: &[&str],
    x_preds: &[&str],
) {
    for sub in 0..8usize {
        let w_idx = sub >> 1;
        let is_hi = (sub & 1) != 0;
        let wa = format!("%rw{w_idx}");
        let wb = format!("%rw{}", w_idx + 4);
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        let scb = if sub < 4 { "%scb0" } else { "%scb1" };
        let x_off = sub * 16;
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   shr.u32 %r36, {wb}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
            );
        }
        for b in 0..n_bm {
            let xp = x_ptrs[b];
            let pr = x_preds[b];
            let a0 = b * 4;
            let a1 = a0 + 1;
            let a2 = a0 + 2;
            let a3 = a0 + 3;
            let _ = writeln!(
                out,
                "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
                 \x20   @{pr} ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{xp} + {x_off}];\n\
                 \x20   @{pr} cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;\n\
                 \x20   @{pr} cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{{acc_pfx}{a0}, {acc_pfx}{a1}, {acc_pfx}{a2}, {acc_pfx}{a3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{{acc_pfx}{a0}, {acc_pfx}{a1}, {acc_pfx}{a2}, {acc_pfx}{a3}}};"
            );
        }
    }
}

/// Emit deterministic 8-warp binary tree reduction `((w0+w1)+(w2+w3)) + ((w4+w5)+(w6+w7))`
/// from `[ptr + w*512]` into `d0..d3`.
fn emit_sk8_tree_reduce(out: &mut String, ptr: &str, d0: &str, d1: &str, d2: &str, d3: &str) {
    let _ = writeln!(
        out,
        "    ld.shared.v4.f32 {{{d0}, {d1}, {d2}, {d3}}}, [{ptr} +    0];\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{ptr} +  512];\n\
         \x20   add.rn.f32 {d0}, {d0}, %fx0; add.rn.f32 {d1}, {d1}, %fx1; add.rn.f32 {d2}, {d2}, %fx2; add.rn.f32 {d3}, {d3}, %fx3;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{ptr} + 1024];\n\
         \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [{ptr} + 1536];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5; add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
         \x20   add.rn.f32 {d0}, {d0}, %fx0; add.rn.f32 {d1}, {d1}, %fx1; add.rn.f32 {d2}, {d2}, %fx2; add.rn.f32 {d3}, {d3}, %fx3;\n\
         \x20   ld.shared.v4.f32 {{%ft0, %ft1, %ft2, %ft3}}, [{ptr} + 2048];\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{ptr} + 2560];\n\
         \x20   add.rn.f32 %ft0, %ft0, %fx0; add.rn.f32 %ft1, %ft1, %fx1; add.rn.f32 %ft2, %ft2, %fx2; add.rn.f32 %ft3, %ft3, %fx3;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{ptr} + 3072];\n\
         \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [{ptr} + 3584];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5; add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
         \x20   add.rn.f32 %ft0, %ft0, %fx0; add.rn.f32 %ft1, %ft1, %fx1; add.rn.f32 %ft2, %ft2, %fx2; add.rn.f32 %ft3, %ft3, %fx3;\n\
         \x20   add.rn.f32 {d0}, {d0}, %ft0; add.rn.f32 {d1}, {d1}, %ft1; add.rn.f32 {d2}, {d2}, %ft2; add.rn.f32 {d3}, {d3}, %ft3;"
    );
}

/// Emit deterministic 4-warp binary tree reduction `((w0+w1)+(w2+w3))` from `[ptr + w*512]` into `d0..d3`.
fn emit_sk4_tree_reduce(out: &mut String, ptr: &str, d0: &str, d1: &str, d2: &str, d3: &str) {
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

/// Emit 2-stage `cp.async` loads for `sm120_nvfp4_tc_prefill_128m128n_k64_2s_f32`.
/// Stage layout: `s_x[stg*16384]` (128x64 f16, XOR swizzled on 16B chunks), `s_w[stg*4096]` (128x32B), `s_s[stg*512]` (128x4B).
fn emit_prefill_128x128_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str, lbl_sfx: &str) {
    let _ = writeln!(
        out,
        "    // Async stage load for K-block {kb_reg} into stage {stg_reg}\n\
         \x20   shl.b32 %r40, {kb_reg}, 7; cvt.u64.u32 %rd20, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 14; cvt.u64.u32 %rd21, %r41;\n\
         \x20   add.u64 %rd22, %rd10, %rd21; add.u64 %rd23, %rd6, %rd20;\n\
         \x20   cp.async.cg.shared.global [%rd22 +     0], [%rd23], 16, %r_szx0;\n\
         \x20   add.u64 %rd23, %rd23, %rd18;\n\
         \x20   cp.async.cg.shared.global [%rd22 +  4096], [%rd23], 16, %r_szx1;\n\
         \x20   add.u64 %rd23, %rd23, %rd18;\n\
         \x20   cp.async.cg.shared.global [%rd22 +  8192], [%rd23], 16, %r_szx2;\n\
         \x20   add.u64 %rd23, %rd23, %rd18;\n\
         \x20   cp.async.cg.shared.global [%rd22 + 12288], [%rd23], 16, %r_szx3;\n\
         \x20   shl.b32 %r40, {kb_reg}, 5; cvt.u64.u32 %rd20, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 12; cvt.u64.u32 %rd21, %r41;\n\
         \x20   add.u64 %rd22, %rd11, %rd21; add.u64 %rd23, %rd7, %rd20;\n\
         \x20   cp.async.cg.shared.global [%rd22], [%rd23], 16, %r_szw;\n\
         \x20   @!%p11 bra L_PF10_SKS_{lbl_sfx};\n\
         \x20   shl.b32 %r40, {kb_reg}, 2; cvt.u64.u32 %rd20, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 9; cvt.u64.u32 %rd21, %r41;\n\
         \x20   add.u64 %rd22, %rd12, %rd21; add.u64 %rd23, %rd8, %rd20;\n\
         \x20   cp.async.ca.shared.global [%rd22], [%rd23], 4, %r_szs;\n\
         L_PF10_SKS_{lbl_sfx}:\n\
         \x20   cp.async.commit_group;"
    );
}

/// Helper to emit `zstc_dec` (`n_bm = 1` or `4`, `sk = 4` or `8`).
fn emit_zstc_dec_kernel(out: &mut String, name: &str, pfx: &str, n_bm: usize, sk: usize) {
    let bm = n_bm * 8;
    let bm_shift = if n_bm == 1 { 3 } else { 5 };
    let blk_threads = sk * 32;
    let smem_bytes = sk * 512 * n_bm;
    let n_acc = n_bm * 4;
    let x_ptrs_all = ["%rd24", "%rd25", "%rd26", "%rd27"];
    let x_preds_all = ["%pr0", "%pr1", "%pr2", "%pr3"];

    let _ = writeln!(
        out,
        ".visible .entry {name}(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w,\n\
             .param .u64 p_s,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_out,\n\
             .param .u64 p_accum_scale,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K\n\
         )\n\
         {{\n\
             .shared .align 16 .b8 s_red[{smem_bytes}];\n\
             .reg .pred %p<12>, %pr<4>;\n\
             .reg .b16  %hsa, %hsb;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<38>, %rw<8>, %rt<3>;\n\
             .reg .u64  %rd<32>;\n\
             .reg .f32  %fa<{n_acc}>, %fx<8>, %ft<4>, %fsc2;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w];\n\
             ld.param.u64 %rd2, [p_s];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, {bm_shift};\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_{pfx}_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, {bm};\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;\n\
             shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             mul.wide.u32 %rd6, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             shl.b32 %r17, %r13, 3; cvt.u64.u32 %rd17, %r17;\n\
             // X row stride * 8 tokens in bytes = 8 * K * 4 = K << 5\n\
             cvt.u64.u32 %rd18, %r12; shl.b64 %rd18, %rd18, 5;\n\
             add.u32 %r18, %r6, %r3;\n\
             mul.wide.u32 %rd7, %r18, %r12; shl.b32 %r19, %r4, 5; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;"
    );
    for b in 0..n_bm {
        let off = b * 8;
        let _ = writeln!(out, "    add.u32 %r18, %r3, {off}; setp.lt.u32 %pr{b}, %r18, %r24;");
    }
    for i in 0..n_acc {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    shr.u32 %r15, %r12, 7;\n\
             mov.u32 %r25, %r1;\n\
         L_{pfx}_KB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_{pfx}_RED;\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;"
    );
    for b in 1..n_bm {
        let prev = x_ptrs_all[b - 1];
        let cur = x_ptrs_all[b];
        let _ = writeln!(out, "    add.u64 {cur}, {prev}, %rd18;");
    }
    let _ = writeln!(
        out,
        "    shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             @%p9 ld.global.nc.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd20];\n\
             add.u64 %rd20, %rd20, %rd16;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p10 ld.global.nc.v4.u32 {{%rw4, %rw5, %rw6, %rw7}}, [%rd20];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9 ld.global.nc.b16 %hsa, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd17;\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd19];\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             // @E4M3X2_F16X2 %hsb %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;"
    );
    emit_zstc_substeps_nbm(out, "%fa", n_bm, &x_ptrs_all[..n_bm], &x_preds_all[..n_bm]);
    let _ = writeln!(
        out,
        "    add.u32 %r25, %r25, {sk};\n\
             bra L_{pfx}_KB;\n\
         L_{pfx}_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;"
    );
    let blk_stride = sk * 512;
    for b in 0..n_bm {
        let so = b * blk_stride;
        let a0 = b * 4;
        let _ = writeln!(out, "    st.shared.v4.f32 [%rd9 + {so}], {{%fa{}, %fa{}, %fa{}, %fa{}}};", a0, a0 + 1, a0 + 2, a0 + 3);
    }
    let _ = writeln!(
        out,
        "    bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_{pfx}_EXIT;\n\
             setp.ne.u64 %p5, %rd4, 0;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;"
    );
    for b in 0..n_bm {
        let a0 = b * 4;
        let (f0, f1, f2, f3) = (format!("%fa{a0}"), format!("%fa{}", a0 + 1), format!("%fa{}", a0 + 2), format!("%fa{}", a0 + 3));
        if b > 0 {
            let _ = writeln!(out, "    add.u64 %rd10, %rd10, {blk_stride};");
        }
        if sk == 8 {
            emit_sk8_tree_reduce(out, "%rd10", &f0, &f1, &f2, &f3);
        } else {
            emit_sk4_tree_reduce(out, "%rd10", &f0, &f1, &f2, &f3);
        }
        let m_off = b * 8;
        let _ = writeln!(
            out,
            "    mul.rn.f32 {f0}, {f0}, %fsc2; mul.rn.f32 {f1}, {f1}, %fsc2;\n\
             \x20   mul.rn.f32 {f2}, {f2}, %fsc2; mul.rn.f32 {f3}, {f3}, %fsc2;\n\
             \x20   shl.b32 %r28, %r4, 1; add.u32 %r28, %r28, {m_off};\n\
             \x20   setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_{pfx}_E{b}_DN;\n\
             \x20   add.u32 %r29, %r6, %r28;\n\
             \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             \x20   @!%p5 bra L_{pfx}_S0_{b};\n\
             \x20   cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];\n\
             \x20   @%p9  ld.global.f32 %fx1, [%rd11];      @%p9  fma.rn.f32 {f0}, {f0}, %fx0, %fx1;\n\
             \x20   @%p10 ld.global.f32 %fx2, [%rd11 + 32]; @%p10 fma.rn.f32 {f2}, {f2}, %fx0, %fx2;\n\
             L_{pfx}_S0_{b}:\n\
             \x20   @%p9  st.global.f32 [%rd11], {f0};\n\
             \x20   @%p10 st.global.f32 [%rd11 + 32], {f2};\n\
             \x20   add.u32 %r28, %r28, 1;\n\
             \x20   setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_{pfx}_E{b}_DN;\n\
             \x20   add.u32 %r29, %r6, %r28;\n\
             \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             \x20   @!%p5 bra L_{pfx}_S1_{b};\n\
             \x20   cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];\n\
             \x20   @%p9  ld.global.f32 %fx1, [%rd11];      @%p9  fma.rn.f32 {f1}, {f1}, %fx0, %fx1;\n\
             \x20   @%p10 ld.global.f32 %fx2, [%rd11 + 32]; @%p10 fma.rn.f32 {f3}, {f3}, %fx0, %fx2;\n\
             L_{pfx}_S1_{b}:\n\
             \x20   @%p9  st.global.f32 [%rd11], {f1};\n\
             \x20   @%p10 st.global.f32 [%rd11 + 32], {f3};\n\
             L_{pfx}_E{b}_DN:"
        );
    }
    let _ = writeln!(out, "L_{pfx}_EXIT:\n    ret;\n}} // block={blk_threads}\n");
}

/// Helper to emit zero-spill `zstc_swiglu` (`n_bm = 1` or `4`, `sk = 4` or `8`).
/// Streams `X` directly from L1 cache (eliminates `%xb<16>` -> 3x higher occupancy!).
fn emit_zstc_swiglu_kernel(out: &mut String, name: &str, pfx: &str, n_bm: usize, sk: usize) {
    let bm = n_bm * 8;
    let bm_shift = if n_bm == 1 { 3 } else { 5 };
    let smem_bytes = sk * 512 * n_bm * 2;
    let n_acc = n_bm * 4;
    let x_ptrs_all = ["%rd24", "%rd28", "%rd29", "%rd30"];
    let x_preds_all = ["%pr0", "%pr1", "%pr2", "%pr3"];

    let _ = writeln!(
        out,
        ".visible .entry {name}(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wg, .param .u64 p_sg, .param .f32 p_s2g,\n\
             .param .u64 p_wu, .param .u64 p_su, .param .f32 p_s2u,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M, .param .u32 p_I, .param .u32 p_K\n\
         )\n\
         {{\n\
             .shared .align 16 .b8 s_red[{smem_bytes}];\n\
             .reg .pred %p<12>, %pr<4>;\n\
             .reg .b16  %hsa, %hsb;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<38>, %rw<8>, %rt<3>;\n\
             .reg .u64  %rd<34>;\n\
             .reg .f32  %fg<{n_acc}>, %fu<{n_acc}>, %fx<8>, %ft<4>, %fsg, %fsu;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_wg]; ld.param.u64 %rd2, [p_sg]; ld.param.f32 %fsg, [p_s2g];\n\
             ld.param.u64 %rd21, [p_wu]; ld.param.u64 %rd22, [p_su]; ld.param.f32 %fsu, [p_s2u];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, {bm_shift};\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_{pfx}_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, {bm};\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             mul.wide.u32 %rd14, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd14, %rd14, %rd8;\n\
             add.u64 %rd5, %rd1, %rd14; add.u64 %rd25, %rd21, %rd14;\n\
             shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             mul.wide.u32 %rd15, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd15, %rd15, %rd8;\n\
             add.u64 %rd6, %rd2, %rd15; add.u64 %rd26, %rd22, %rd15;\n\
             shl.b32 %r17, %r13, 3; cvt.u64.u32 %rd17, %r17;\n\
             cvt.u64.u32 %rd18, %r12; shl.b64 %rd18, %rd18, 5;\n\
             add.u32 %r18, %r6, %r3;\n\
             mul.wide.u32 %rd7, %r18, %r12; shl.b32 %r19, %r4, 5; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;"
    );
    for b in 0..n_bm {
        let off = b * 8;
        let _ = writeln!(out, "    add.u32 %r18, %r3, {off}; setp.lt.u32 %pr{b}, %r18, %r24;");
    }
    for i in 0..n_acc {
        let _ = writeln!(out, "    mov.f32 %fg{i}, 0.0; mov.f32 %fu{i}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    shr.u32 %r15, %r12, 7;\n\
             mov.u32 %r25, %r1;\n\
         L_{pfx}_KB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_{pfx}_RED;\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;"
    );
    for b in 1..n_bm {
        let prev = x_ptrs_all[b - 1];
        let cur = x_ptrs_all[b];
        let _ = writeln!(out, "    add.u64 {cur}, {prev}, %rd18;");
    }
    // Gate
    let _ = writeln!(
        out,
        "    shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             @%p9 ld.global.nc.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd20];\n\
             add.u64 %rd20, %rd20, %rd16;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p10 ld.global.nc.v4.u32 {{%rw4, %rw5, %rw6, %rw7}}, [%rd20];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9 ld.global.nc.b16 %hsa, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd17;\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd19];\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             // @E4M3X2_F16X2 %hsb %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;"
    );
    emit_zstc_substeps_nbm(out, "%fg", n_bm, &x_ptrs_all[..n_bm], &x_preds_all[..n_bm]);
    // Up (X already hot in L1!)
    let _ = writeln!(
        out,
        "    shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd25, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             @%p9 ld.global.nc.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd20];\n\
             add.u64 %rd20, %rd20, %rd16;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p10 ld.global.nc.v4.u32 {{%rw4, %rw5, %rw6, %rw7}}, [%rd20];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd26, %rd19;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9 ld.global.nc.b16 %hsa, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd17;\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd19];\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             // @E4M3X2_F16X2 %hsb %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;"
    );
    emit_zstc_substeps_nbm(out, "%fu", n_bm, &x_ptrs_all[..n_bm], &x_preds_all[..n_bm]);
    let _ = writeln!(
        out,
        "    add.u32 %r25, %r25, {sk};\n\
             bra L_{pfx}_KB;\n\
         L_{pfx}_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;"
    );
    let blk_stride = sk * 512;
    let half_smem = blk_stride * n_bm;
    for b in 0..n_bm {
        let sg = b * blk_stride;
        let su = half_smem + sg;
        let a0 = b * 4;
        let _ = writeln!(out, "    st.shared.v4.f32 [%rd9 + {sg}], {{%fg{}, %fg{}, %fg{}, %fg{}}};", a0, a0 + 1, a0 + 2, a0 + 3);
        let _ = writeln!(out, "    st.shared.v4.f32 [%rd9 + {su}], {{%fu{}, %fu{}, %fu{}, %fu{}}};", a0, a0 + 1, a0 + 2, a0 + 3);
    }
    let _ = writeln!(
        out,
        "    bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_{pfx}_EXIT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;"
    );
    for b in 0..n_bm {
        let a0 = b * 4;
        let (g0, g1, g2, g3) = (format!("%fg{a0}"), format!("%fg{}", a0 + 1), format!("%fg{}", a0 + 2), format!("%fg{}", a0 + 3));
        let (u0, u1, u2, u3) = (format!("%fu{a0}"), format!("%fu{}", a0 + 1), format!("%fu{}", a0 + 2), format!("%fu{}", a0 + 3));
        let sg = b * blk_stride;
        let su = half_smem + sg;
        let _ = writeln!(out, "    add.u64 %rd11, %rd10, {sg};");
        if sk == 8 { emit_sk8_tree_reduce(out, "%rd11", &g0, &g1, &g2, &g3); } else { emit_sk4_tree_reduce(out, "%rd11", &g0, &g1, &g2, &g3); }
        let _ = writeln!(out, "    add.u64 %rd11, %rd10, {su};");
        if sk == 8 { emit_sk8_tree_reduce(out, "%rd11", &u0, &u1, &u2, &u3); } else { emit_sk4_tree_reduce(out, "%rd11", &u0, &u1, &u2, &u3); }
        let m_off = b * 8;
        let _ = writeln!(
            out,
            "    mul.rn.f32 {g0}, {g0}, %fsg; mul.rn.f32 {g1}, {g1}, %fsg; mul.rn.f32 {g2}, {g2}, %fsg; mul.rn.f32 {g3}, {g3}, %fsg;\n\
             \x20   mul.rn.f32 {u0}, {u0}, %fsu; mul.rn.f32 {u1}, {u1}, %fsu; mul.rn.f32 {u2}, {u2}, %fsu; mul.rn.f32 {u3}, {u3}, %fsu;\n\
             \x20   mul.rn.f32 %ft0, {g0}, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 {g0}, {g0}, %ft0; mul.rn.f32 {g0}, {g0}, {u0};\n\
             \x20   mul.rn.f32 %ft1, {g1}, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 {g1}, {g1}, %ft1; mul.rn.f32 {g1}, {g1}, {u1};\n\
             \x20   mul.rn.f32 %ft2, {g2}, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 {g2}, {g2}, %ft2; mul.rn.f32 {g2}, {g2}, {u2};\n\
             \x20   mul.rn.f32 %ft3, {g3}, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 {g3}, {g3}, %ft3; mul.rn.f32 {g3}, {g3}, {u3};\n\
             \x20   shl.b32 %r28, %r4, 1; add.u32 %r28, %r28, {m_off};\n\
             \x20   setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_{pfx}_E{b}_DN;\n\
             \x20   add.u32 %r29, %r6, %r28;\n\
             \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             \x20   @%p9  st.global.f32 [%rd11 +  0], {g0};\n\
             \x20   @%p10 st.global.f32 [%rd11 + 32], {g2};\n\
             \x20   add.u32 %r28, %r28, 1;\n\
             \x20   setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_{pfx}_E{b}_DN;\n\
             \x20   add.u32 %r29, %r6, %r28;\n\
             \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             \x20   @%p9  st.global.f32 [%rd11 +  0], {g1};\n\
             \x20   @%p10 st.global.f32 [%rd11 + 32], {g3};\n\
             L_{pfx}_E{b}_DN:"
        );
    }
    let _ = writeln!(out, "L_{pfx}_EXIT:\n    ret;\n}}\n");
}

/// Helper to emit `zstc_multi3` (`n_bm = 1` or `4`, `sk = 4` or `8`, 0-ULP identical to `zstc_dec`).
fn emit_zstc_multi3_kernel(out: &mut String, name: &str, pfx: &str, n_bm: usize, sk: usize) {
    let bm = n_bm * 8;
    let bm_shift = if n_bm == 1 { 3 } else { 5 };
    let smem_bytes = sk * 512 * n_bm;
    let n_acc = n_bm * 4;
    let x_ptrs_all = ["%rd24", "%rd25", "%rd26", "%rd27"];
    let x_preds_all = ["%pr0", "%pr1", "%pr2", "%pr3"];

    let _ = writeln!(
        out,
        ".visible .entry {name}(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w0, .param .u64 p_s0, .param .f32 p_sc0, .param .u64 p_o0, .param .u32 p_n0, .param .u32 p_t0,\n\
             .param .u64 p_w1, .param .u64 p_s1, .param .f32 p_sc1, .param .u64 p_o1, .param .u32 p_n1, .param .u32 p_t1,\n\
             .param .u64 p_w2, .param .u64 p_s2, .param .f32 p_sc2, .param .u64 p_o2, .param .u32 p_n2,\n\
             .param .u32 p_M,  .param .u32 p_K\n\
         )\n\
         {{\n\
             .shared .align 16 .b8 s_red[{smem_bytes}];\n\
             .reg .pred %p<12>, %pr<4>;\n\
             .reg .b16  %hsa, %hsb;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<40>, %rw<8>, %rt<3>;\n\
             .reg .u64  %rd<32>;\n\
             .reg .f32  %fa<{n_acc}>, %fx<8>, %ft<4>, %fsc2;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r30, [p_t0]; ld.param.u32 %r31, [p_t1];\n\
             mov.u32 %r32, %ctaid.x;\n\
             setp.lt.u32 %p0, %r32, %r30; @%p0 bra L_{pfx}_M0;\n\
             sub.u32 %r32, %r32, %r30;\n\
             setp.lt.u32 %p0, %r32, %r31; @%p0 bra L_{pfx}_M1;\n\
             sub.u32 %r32, %r32, %r31;\n\
             ld.param.u64 %rd1, [p_w2]; ld.param.u64 %rd2, [p_s2]; ld.param.f32 %fsc2, [p_sc2]; ld.param.u64 %rd3, [p_o2]; ld.param.u32 %r11, [p_n2];\n\
             bra L_{pfx}_SEL_OK;\n\
         L_{pfx}_M0:\n\
             ld.param.u64 %rd1, [p_w0]; ld.param.u64 %rd2, [p_s0]; ld.param.f32 %fsc2, [p_sc0]; ld.param.u64 %rd3, [p_o0]; ld.param.u32 %r11, [p_n0];\n\
             bra L_{pfx}_SEL_OK;\n\
         L_{pfx}_M1:\n\
             ld.param.u64 %rd1, [p_w1]; ld.param.u64 %rd2, [p_s1]; ld.param.f32 %fsc2, [p_sc1]; ld.param.u64 %rd3, [p_o1]; ld.param.u32 %r11, [p_n1];\n\
         L_{pfx}_SEL_OK:\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shl.b32 %r5, %r32, 4;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, {bm_shift};\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_{pfx}_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, {bm};\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;\n\
             shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             mul.wide.u32 %rd6, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             shl.b32 %r17, %r13, 3; cvt.u64.u32 %rd17, %r17;\n\
             cvt.u64.u32 %rd18, %r12; shl.b64 %rd18, %rd18, 5;\n\
             add.u32 %r18, %r6, %r3;\n\
             mul.wide.u32 %rd7, %r18, %r12; shl.b32 %r19, %r4, 5; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;"
    );
    for b in 0..n_bm {
        let off = b * 8;
        let _ = writeln!(out, "    add.u32 %r18, %r3, {off}; setp.lt.u32 %pr{b}, %r18, %r24;");
    }
    for i in 0..n_acc {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    shr.u32 %r15, %r12, 7;\n\
             mov.u32 %r25, %r1;\n\
         L_{pfx}_KB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_{pfx}_RED;\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;"
    );
    for b in 1..n_bm {
        let prev = x_ptrs_all[b - 1];
        let cur = x_ptrs_all[b];
        let _ = writeln!(out, "    add.u64 {cur}, {prev}, %rd18;");
    }
    let _ = writeln!(
        out,
        "    shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             @%p9 ld.global.nc.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd20];\n\
             add.u64 %rd20, %rd20, %rd16;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p10 ld.global.nc.v4.u32 {{%rw4, %rw5, %rw6, %rw7}}, [%rd20];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9 ld.global.nc.b16 %hsa, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd17;\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd19];\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             // @E4M3X2_F16X2 %hsb %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;"
    );
    emit_zstc_substeps_nbm(out, "%fa", n_bm, &x_ptrs_all[..n_bm], &x_preds_all[..n_bm]);
    let _ = writeln!(
        out,
        "    add.u32 %r25, %r25, {sk};\n\
             bra L_{pfx}_KB;\n\
         L_{pfx}_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;"
    );
    let blk_stride = sk * 512;
    for b in 0..n_bm {
        let so = b * blk_stride;
        let a0 = b * 4;
        let _ = writeln!(out, "    st.shared.v4.f32 [%rd9 + {so}], {{%fa{}, %fa{}, %fa{}, %fa{}}};", a0, a0 + 1, a0 + 2, a0 + 3);
    }
    let _ = writeln!(
        out,
        "    bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_{pfx}_EXIT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;"
    );
    for b in 0..n_bm {
        let a0 = b * 4;
        let (f0, f1, f2, f3) = (format!("%fa{a0}"), format!("%fa{}", a0 + 1), format!("%fa{}", a0 + 2), format!("%fa{}", a0 + 3));
        if b > 0 {
            let _ = writeln!(out, "    add.u64 %rd10, %rd10, {blk_stride};");
        }
        if sk == 8 { emit_sk8_tree_reduce(out, "%rd10", &f0, &f1, &f2, &f3); } else { emit_sk4_tree_reduce(out, "%rd10", &f0, &f1, &f2, &f3); }
        let m_off = b * 8;
        let _ = writeln!(
            out,
            "    mul.rn.f32 {f0}, {f0}, %fsc2; mul.rn.f32 {f1}, {f1}, %fsc2;\n\
             \x20   mul.rn.f32 {f2}, {f2}, %fsc2; mul.rn.f32 {f3}, {f3}, %fsc2;\n\
             \x20   shl.b32 %r28, %r4, 1; add.u32 %r28, %r28, {m_off};\n\
             \x20   setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_{pfx}_E{b}_DN;\n\
             \x20   add.u32 %r29, %r6, %r28;\n\
             \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             \x20   @%p9  st.global.f32 [%rd11 +  0], {f0};\n\
             \x20   @%p10 st.global.f32 [%rd11 + 32], {f2};\n\
             \x20   add.u32 %r28, %r28, 1;\n\
             \x20   setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_{pfx}_E{b}_DN;\n\
             \x20   add.u32 %r29, %r6, %r28;\n\
             \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             \x20   @%p9  st.global.f32 [%rd11 +  0], {f1};\n\
             \x20   @%p10 st.global.f32 [%rd11 + 32], {f3};\n\
             L_{pfx}_E{b}_DN:"
        );
    }
    let _ = writeln!(out, "L_{pfx}_EXIT:\n    ret;\n}}\n");
}

fn build_raw_ptx() -> String {
    let mut out = String::with_capacity(96_000);
    out.push_str(
        ".version 8.0\n\
         .target sm_80\n\
         .address_size 64\n\n",
    );

    // ========================================================================
    // 1. sm120_f32_to_f16_vec
    //    Vectorized F32 -> F16 converter (`n4 = (M * K) / 4`, 4 elements/thread).
    //    Grid: (ceil(n4 / 128), 1, 1), Block: (128, 1, 1).
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_f32_to_f16_vec(\n\
             .param .u64 p_in,\n\
             .param .u64 p_out,\n\
             .param .u32 p_n4\n\
         )\n\
         {\n\
             .reg .pred %p0;\n\
             .reg .u32 %r0, %r1, %r2, %rn;\n\
             .reg .u64 %rd0, %rd1, %rd2, %rd3;\n\
             .reg .f32 %f0, %f1, %f2, %f3;\n\
             .reg .b32 %h0, %h1;\n\
             ld.param.u64 %rd0, [p_in];\n\
             ld.param.u64 %rd1, [p_out];\n\
             ld.param.u32 %rn, [p_n4];\n\
             mov.u32 %r0, %ctaid.x; shl.b32 %r0, %r0, 7; mov.u32 %r1, %tid.x; add.u32 %r2, %r0, %r1;\n\
             setp.ge.u32 %p0, %r2, %rn; @%p0 bra L_F2H_EXIT;\n\
             cvt.u64.u32 %rd2, %r2;\n\
             shl.b64 %rd3, %rd2, 4; add.u64 %rd3, %rd0, %rd3;\n\
             ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd3];\n\
             cvt.rn.f16x2.f32 %h0, %f1, %f0;\n\
             cvt.rn.f16x2.f32 %h1, %f3, %f2;\n\
             shl.b64 %rd3, %rd2, 3; add.u64 %rd3, %rd1, %rd3;\n\
             st.global.v2.b32 [%rd3], {%h0, %h1};\n\
         L_F2H_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 2. sm120_nvfp4_tc_prefill_128m128n_k64_2s_f32
    //    2-Stage cp.async Zero-Bank-Conflict 128M x 128N x 64K FP16-TC NVFP4 Prefill.
    //    Reads pre-converted F16 activations `p_xh [M, K]` (reusable across Gate+Up / Q+K+V).
    //    Grid: (ceil(N/128), ceil(M/128), 1), Block: (256, 1, 1), SMEM: 41,984 B, K % 64 == 0.
    //    0-ULP identical to fast8/ptx_qwen4 TC prefill!
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_tc_prefill_128m128n_k64_2s_f32(\n\
             .param .u64 p_xh,\n\
             .param .u64 p_w,\n\
             .param .u64 p_s,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_out,\n\
             .param .u64 p_accum_scale,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[32768];\n\
             .shared .align 16 .b8 s_w[8192];\n\
             .shared .align 16 .b8 s_s[1024];\n\
             .reg .pred %p<14>;\n\
             .reg .u32 %r<48>, %rt<3>, %r_szx<4>, %r_szw, %r_szs, %r_xo<8>;\n\
             .reg .u64 %rd<34>;\n\
             .reg .f32 %fa<64>, %fx<4>, %fsc2;\n\
             .reg .b16 %he0;\n\
             .reg .b32 %ma<4>, %mb<2>, %sc0, %sc1, %sc2, %u0, %u1;\n\
             ld.param.u64 %rd0, [p_xh];\n\
             ld.param.u64 %rd1, [p_w];\n\
             ld.param.u64 %rd2, [p_s];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             and.b32 %r34, %r1, 3; shr.u32 %r35, %r1, 2;\n\
             mul.lo.u32 %r45, %r4, 0x0011; add.u32 %r45, %r45, 0x0040;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 7;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 7;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_PF10_EXIT;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_PF10_EXIT;\n\
             // Global X cp.async base: r_base = tid >> 3 (0..31), c16 = tid & 7 (0..7)\n\
             shr.u32 %r14, %r0, 3; and.b32 %r15, %r0, 7;\n\
             shl.b32 %r16, %r12, 1; // K * 2 bytes/row in p_xh\n\
             shl.b32 %r17, %r16, 5; cvt.u64.u32 %rd18, %r17; // 32 rows stride in p_xh\n\
             add.u32 %r18, %r6, %r14; mul.wide.u32 %rd6, %r18, %r16;\n\
             shl.b32 %r19, %r15, 4; cvt.u64.u32 %rd9, %r19; add.u64 %rd6, %rd6, %rd9; add.u64 %rd6, %rd0, %rd6;\n\
             // SMEM s_x store offset (XOR swizzled: c16_swz = c16 ^ (row & 7), identical across +32 row passes!)\n\
             and.b32 %r20, %r14, 7; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 7; add.u32 %r20, %r20, %r21;\n\
             mov.u64 %rd10, s_x; cvt.u64.u32 %rd9, %r20; add.u64 %rd10, %rd10, %rd9;\n\
             // OOB sizes for 4 X row passes\n\
             setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx0, 16, 0, %p1;\n\
             add.u32 %r18, %r18, 32; setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx1, 16, 0, %p1;\n\
             add.u32 %r18, %r18, 32; setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx2, 16, 0, %p1;\n\
             add.u32 %r18, %r18, 32; setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx3, 16, 0, %p1;\n\
             // Global W cp.async base: w_row = tid >> 1 (0..127), w_c16 = tid & 1 (0..1)\n\
             shr.u32 %r22, %r0, 1; and.b32 %r23, %r0, 1;\n\
             add.u32 %r24, %r5, %r22; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szw, 16, 0, %p2;\n\
             shr.u32 %r13, %r12, 1; mul.wide.u32 %rd7, %r24, %r13;\n\
             shl.b32 %r19, %r23, 4; cvt.u64.u32 %rd9, %r19; add.u64 %rd7, %rd7, %rd9; add.u64 %rd7, %rd1, %rd7;\n\
             shl.b32 %r20, %r22, 5; add.u32 %r20, %r20, %r19;\n\
             mov.u64 %rd11, s_w; cvt.u64.u32 %rd9, %r20; add.u64 %rd11, %rd11, %rd9;\n\
             // Global S cp.async base: tid < 128 loads 4B (4 E4M3 scales)\n\
             setp.lt.u32 %p11, %r0, 128;\n\
             add.u32 %r24, %r5, %r0; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szs, 4, 0, %p2;\n\
             shr.u32 %r25, %r12, 4; mul.wide.u32 %rd8, %r24, %r25; add.u64 %rd8, %rd2, %rd8;\n\
             shl.b32 %r20, %r0, 2; mov.u64 %rd12, s_s; cvt.u64.u32 %rd9, %r20; add.u64 %rd12, %rd12, %rd9;\n\
             // Precompute 8 swizzled s_x byte offsets for this lane's (g=%r3, t=%r4) across ks=0..3, hi=0..1\n\
             shl.b32 %r26, %r4, 2;\n"
    );
    for c in 0..8usize {
        let _ = writeln!(
            out,
            "    xor.b32 %r_xo{c}, %r3, {c}; shl.b32 %r_xo{c}, %r_xo{c}, 4; add.u32 %r_xo{c}, %r_xo{c}, %r26;"
        );
    }
    out.push_str(
        "    // Warp read base into s_x (stage 0): (wm*64 + g) * 128\n\
             shl.b32 %r26, %r35, 6; add.u32 %r26, %r26, %r3; shl.b32 %r26, %r26, 7;\n\
             mov.u64 %rd13, s_x; cvt.u64.u32 %rd9, %r26; add.u64 %rd13, %rd13, %rd9;\n\
             // Warp read base into s_w (stage 0): (wn*32 + g) * 32\n\
             shl.b32 %r27, %r34, 5; add.u32 %r27, %r27, %r3;\n\
             shl.b32 %r28, %r27, 5; mov.u64 %rd14, s_w; cvt.u64.u32 %rd9, %r28; add.u64 %rd14, %rd14, %rd9;\n\
             // Warp read base into s_s (stage 0): (wn*32 + g) * 4\n\
             shl.b32 %r28, %r27, 2; mov.u64 %rd15, s_s; cvt.u64.u32 %rd9, %r28; add.u64 %rd15, %rd15, %rd9;\n"
    );
    for i in 0..64 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str(
        "    shr.u32 %r29, %r12, 6;\n\
             mov.u32 %r30, 0;\n\
             mov.u32 %r31, 0;\n"
    );
    // Prologue: load stage 0
    emit_prefill_128x128_cp_async(&mut out, "%r30", "%r31", "PRO");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_PF10_KL:\n\
             add.u32 %r32, %r30, 1;\n\
             setp.lt.u32 %p12, %r32, %r29;\n\
             and.b32 %r33, %r32, 1;\n\
             @!%p12 bra L_PF10_COMP;\n"
    );
    emit_prefill_128x128_cp_async(&mut out, "%r32", "%r33", "LP");
    out.push_str(
        "L_PF10_COMP:\n\
             and.b32 %r36, %r30, 1;\n\
             shl.b32 %r37, %r36, 14; cvt.u64.u32 %rd24, %r37; add.u64 %rd24, %rd13, %rd24;\n\
             shl.b32 %r37, %r36, 12; cvt.u64.u32 %rd25, %r37; add.u64 %rd25, %rd14, %rd25;\n\
             shl.b32 %r37, %r36,  9; cvt.u64.u32 %rd26, %r37; add.u64 %rd26, %rd15, %rd26;\n"
    );
    // 4 k-substeps x 2 bn (each 16N) x 8 bm (each 8M) = 64 MMAs/warp!
    for ks in 0..4usize {
        let w_koff = ks * 8;
        let xo0 = ks * 2;
        let xo1 = xo0 + 1;
        let _ = writeln!(
            out,
            "    cvt.u64.u32 %rd27, %r_xo{xo0}; add.u64 %rd27, %rd24, %rd27;\n\
             \x20   cvt.u64.u32 %rd28, %r_xo{xo1}; add.u64 %rd28, %rd24, %rd28;"
        );
        for bn in 0..2usize {
            let w_boff = bn * 16 * 32 + w_koff;
            let s_boff = bn * 16 * 4 + ks;
            let _ = writeln!(
                out,
                "    ld.shared.u8 %r38, [%rd26 + {}]; ld.shared.u8 %r39, [%rd26 + {}];\n\
                 \x20   shl.b32 %r39, %r39, 8; or.b32 %r38, %r38, %r39; cvt.u16.u32 %he0, %r38;\n\
                 \x20   // @E4M3X2_F16X2 %he0 %sc0\n\
                 \x20   prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;\n\
                 \x20   ld.shared.v2.u32 {{%u0, %u1}}, [%rd25 + {}];\n\
                 \x20   prmt.b32 %r38, %u0, %u1, %r45;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r38 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;\n\
                 \x20   ld.shared.v2.u32 {{%u0, %u1}}, [%rd25 + {}];\n\
                 \x20   prmt.b32 %r38, %u0, %u1, %r45;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r38 %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;",
                s_boff,
                s_boff + 8 * 4,
                w_boff,
                w_boff + 8 * 32
            );
            for bm in 0..8usize {
                let x_boff = bm * 1024;
                let a = (bn * 8 + bm) * 4;
                let _ = writeln!(
                    out,
                    "    ld.shared.b32 %mb0, [%rd27 + {x_boff}]; ld.shared.b32 %mb1, [%rd28 + {x_boff}];\n\
                     \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa{}, %fa{}, %fa{}, %fa{}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa{}, %fa{}, %fa{}, %fa{}}};",
                    a, a + 1, a + 2, a + 3, a, a + 1, a + 2, a + 3
                );
            }
        }
    }
    out.push_str(
        "    @!%p12 bra L_PF10_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             bra L_PF10_KL;\n\
         L_PF10_EPI:\n\
             setp.ne.u64 %p5, %rd4, 0;\n\
             shl.b32 %r36, %r35, 6; add.u32 %r36, %r6, %r36;\n\
             shl.b32 %r37, %r34, 5; add.u32 %r37, %r5, %r37; add.u32 %r37, %r37, %r3;\n"
    );
    for bn in 0..2usize {
        let n_add = bn * 16;
        let _ = writeln!(
            out,
            "    add.u32 %r38, %r37, {n_add}; add.u32 %r39, %r38, 8;\n\
             \x20   setp.lt.u32 %p6, %r38, %r11; setp.lt.u32 %p7, %r39, %r11;"
        );
        for bm in 0..8usize {
            let a = (bn * 8 + bm) * 4;
            let (f0, f1, f2, f3) = (format!("%fa{a}"), format!("%fa{}", a + 1), format!("%fa{}", a + 2), format!("%fa{}", a + 3));
            let m_add = bm * 8;
            let _ = writeln!(
                out,
                "    mul.rn.f32 {f0}, {f0}, %fsc2; mul.rn.f32 {f1}, {f1}, %fsc2;\n\
                 \x20   mul.rn.f32 {f2}, {f2}, %fsc2; mul.rn.f32 {f3}, {f3}, %fsc2;\n\
                 \x20   shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_add};\n\
                 \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_PF10_W_{bn}_{bm}_DN;\n\
                 \x20   mul.wide.u32 %rd29, %r40, %r11; cvt.u64.u32 %rd30, %r38; add.u64 %rd29, %rd29, %rd30;\n\
                 \x20   shl.b64 %rd29, %rd29, 2; add.u64 %rd29, %rd3, %rd29;\n\
                 \x20   @!%p5 bra L_PF10_S0_{bn}_{bm};\n\
                 \x20   cvt.u64.u32 %rd31, %r40; shl.b64 %rd31, %rd31, 2; add.u64 %rd31, %rd4, %rd31; ld.global.nc.f32 %fx0, [%rd31];\n\
                 \x20   @%p6 ld.global.f32 %fx1, [%rd29 +  0]; @%p6 fma.rn.f32 {f0}, {f0}, %fx0, %fx1;\n\
                 \x20   @%p7 ld.global.f32 %fx2, [%rd29 + 32]; @%p7 fma.rn.f32 {f2}, {f2}, %fx0, %fx2;\n\
                 L_PF10_S0_{bn}_{bm}:\n\
                 \x20   @%p6 st.global.f32 [%rd29 +  0], {f0};\n\
                 \x20   @%p7 st.global.f32 [%rd29 + 32], {f2};\n\
                 \x20   add.u32 %r40, %r40, 1;\n\
                 \x20   setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_PF10_W_{bn}_{bm}_DN;\n\
                 \x20   mul.wide.u32 %rd29, %r40, %r11; cvt.u64.u32 %rd30, %r38; add.u64 %rd29, %rd29, %rd30;\n\
                 \x20   shl.b64 %rd29, %rd29, 2; add.u64 %rd29, %rd3, %rd29;\n\
                 \x20   @!%p5 bra L_PF10_S1_{bn}_{bm};\n\
                 \x20   cvt.u64.u32 %rd31, %r40; shl.b64 %rd31, %rd31, 2; add.u64 %rd31, %rd4, %rd31; ld.global.nc.f32 %fx0, [%rd31];\n\
                 \x20   @%p6 ld.global.f32 %fx1, [%rd29 +  0]; @%p6 fma.rn.f32 {f1}, {f1}, %fx0, %fx1;\n\
                 \x20   @%p7 ld.global.f32 %fx2, [%rd29 + 32]; @%p7 fma.rn.f32 {f3}, {f3}, %fx0, %fx2;\n\
                 L_PF10_S1_{bn}_{bm}:\n\
                 \x20   @%p6 st.global.f32 [%rd29 +  0], {f1};\n\
                 \x20   @%p7 st.global.f32 [%rd29 + 32], {f3};\n\
                 L_PF10_W_{bn}_{bm}_DN:"
            );
        }
    }
    out.push_str("L_PF10_EXIT:\n    ret;\n}\n\n");

    // ========================================================================
    // 3..8. Low-Register SK=8 (BM=8 & BM=32) + SK=4 (BM=8 zero-spill SwiGLU & BM=32)
    //       Zero-Shuffle m16n8k16 TC Decode/SwiGLU/Multi3 (0-ULP M=1..64!)
    // ========================================================================
    emit_zstc_dec_kernel(&mut out, "sm120_nvfp4_zstc_dec_bm8_bn16_sk8_f32", "ZD10_8", 1, 8);
    emit_zstc_dec_kernel(&mut out, "sm120_nvfp4_zstc_dec_bm32_bn16_sk8_f32", "ZD10_32", 4, 8);
    emit_zstc_dec_kernel(&mut out, "sm120_nvfp4_zstc_dec_bm32_bn16_sk4_f32", "ZD10_32S4", 4, 4);

    emit_zstc_swiglu_kernel(&mut out, "sm120_nvfp4_zstc_swiglu_bm8_bn16_sk8_f32", "ZS10_8", 1, 8);
    emit_zstc_swiglu_kernel(&mut out, "sm120_nvfp4_zstc_swiglu_bm32_bn16_sk8_f32", "ZS10_32", 4, 8);
    emit_zstc_swiglu_kernel(&mut out, "sm120_nvfp4_zstc_swiglu_bm8_bn16_sk4_l1_f32", "ZS10_8S4", 1, 4);
    emit_zstc_swiglu_kernel(&mut out, "sm120_nvfp4_zstc_swiglu_bm32_bn16_sk4_f32", "ZS10_32S4", 4, 4);

    emit_zstc_multi3_kernel(&mut out, "sm120_nvfp4_zstc_multi3_bm8_bn16_sk8_f32", "ZM10_8", 1, 8);
    emit_zstc_multi3_kernel(&mut out, "sm120_nvfp4_zstc_multi3_bm32_bn16_sk8_f32", "ZM10_32", 4, 8);
    emit_zstc_multi3_kernel(&mut out, "sm120_nvfp4_zstc_multi3_bm32_bn16_sk4_f32", "ZM10_32S4", 4, 4);

    // ========================================================================
    // 9. sm120_nvfp4_moe_ptrtbl_zstc_gu_l1_f32
    //    Zero-spill (no %xb<16>!) dual-mode (slab/ptrtbl) zero-shuffle TC MoE GU+SwiGLU.
    //    0-ULP identical to fast9 moe_ptrtbl_zstc_gu, placement-invariant & M=1..64!
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_moe_ptrtbl_zstc_gu_l1_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_ptrs,\n\
             .param .u64 p_scale2,\n\
             .param .u64 p_bucket_pairs,\n\
             .param .u64 p_bucket_cnt,\n\
             .param .u64 p_act_out,\n\
             .param .u64 p_stride,\n\
             .param .u32 p_off_gw, .param .u32 p_off_gs,\n\
             .param .u32 p_off_uw, .param .u32 p_off_us,\n\
             .param .u32 p_H, .param .u32 p_I, .param .u32 p_max_m\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_red[4096];\n\
             .reg .pred %p<12>, %pr0;\n\
             .reg .b16  %hsa, %hsb;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<40>, %rw<8>, %rt<3>;\n\
             .reg .u64  %rd<34>;\n\
             .reg .f32  %fg<4>, %fu<4>, %fx<8>, %ft<4>, %fgsc2, %fusc2;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_slab];\n\
             ld.param.u64 %rd32, [p_ptrs];\n\
             ld.param.u64 %rd2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_bucket_pairs];\n\
             ld.param.u64 %rd13, [p_bucket_cnt];\n\
             ld.param.u64 %rd17, [p_act_out];\n\
             ld.param.u64 %rd18, [p_stride];\n\
             ld.param.u32 %r26, [p_off_gw]; ld.param.u32 %r27, [p_off_gs];\n\
             ld.param.u32 %r32, [p_off_uw]; ld.param.u32 %r33, [p_off_us];\n\
             ld.param.u32 %r12, [p_H]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r34, [p_max_m];\n\
             mov.u32 %r35, %ctaid.y; add.u32 %r35, %r35, 256;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r35, [%rd8];\n\
             setp.eq.u32 %p0, %r35, 0xffffffff; @%p0 bra L_ZM10G_EXIT;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_ZM10G_EXIT;\n\
             setp.ne.u64 %p0, %rd32, 0; @%p0 bra L_ZM10G_PTRS;\n\
             cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd18; add.u64 %rd8, %rd1, %rd8;\n\
             bra L_ZM10G_BOK;\n\
         L_ZM10G_PTRS:\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd32, %rd8;\n\
             ld.global.nc.u64 %rd8, [%rd8];\n\
             setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_ZM10G_EXIT;\n\
         L_ZM10G_BOK:\n\
             mul.lo.u32 %r37, %r35, 3;\n\
             cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;\n\
             ld.global.nc.f32 %fgsc2, [%rd9 + 0];\n\
             ld.global.nc.f32 %fusc2, [%rd9 + 4];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             add.u32 %r7, %r5, %r3;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             mul.wide.u32 %rd9, %r7, %r14; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;\n\
             cvt.u64.u32 %rd5, %r26; add.u64 %rd5, %rd8, %rd5; add.u64 %rd5, %rd5, %rd9;\n\
             cvt.u64.u32 %rd26, %r32; add.u64 %rd26, %rd8, %rd26; add.u64 %rd26, %rd26, %rd9;\n\
             shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             mul.wide.u32 %rd9, %r7, %r13; cvt.u64.u32 %rd10, %r16; add.u64 %rd9, %rd9, %rd10;\n\
             cvt.u64.u32 %rd6, %r27; add.u64 %rd6, %rd8, %rd6; add.u64 %rd6, %rd6, %rd9;\n\
             cvt.u64.u32 %rd27, %r33; add.u64 %rd27, %rd8, %rd27; add.u64 %rd27, %rd27, %rd9;\n\
             shl.b32 %r19, %r13, 3; cvt.u64.u32 %rd28, %r19;\n\
             mul.wide.u32 %rd9, %r35, %r34; shl.b64 %rd9, %rd9, 2; add.u64 %rd14, %rd3, %rd9;\n\
             shr.u32 %r15, %r12, 7;\n\
             mov.u32 %r6, 0;\n\
         L_ZM10G_T0:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_ZM10G_EXIT;\n\
             add.u32 %r17, %r6, %r3;\n\
             setp.lt.u32 %pr0, %r17, %r10;\n\
             mov.u64 %rd7, %rd0;\n\
             @!%pr0 bra L_ZM10G_XOK;\n\
             cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd14, %rd9;\n\
             ld.global.nc.u32 %r17, [%rd9];\n\
             shr.u32 %r17, %r17, 3;\n\
             mul.wide.u32 %rd7, %r17, %r12; shl.b32 %r18, %r4, 5; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         L_ZM10G_XOK:\n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
             mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;\n\
             mov.u32 %r25, %r1;\n\
         L_ZM10G_KB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_ZM10G_RED;\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             add.u64 %rd20, %rd20, %rd16;\n\
             ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             ld.global.nc.b16 %hsa, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd28;\n\
             ld.global.nc.b16 %hsb, [%rd19];\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             // @E4M3X2_F16X2 %hsb %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n"
    );
    emit_zstc_substeps_nbm(&mut out, "%fg", 1, &["%rd24"], &["%pr0"]);
    out.push_str(
        "    shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd26, %rd20;\n\
             ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             add.u64 %rd20, %rd20, %rd16;\n\
             ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd27, %rd19;\n\
             ld.global.nc.b16 %hsa, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd28;\n\
             ld.global.nc.b16 %hsb, [%rd19];\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             // @E4M3X2_F16X2 %hsb %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n"
    );
    emit_zstc_substeps_nbm(&mut out, "%fu", 1, &["%rd24"], &["%pr0"]);
    out.push_str(
        "    add.u32 %r25, %r25, 4;\n\
             bra L_ZM10G_KB;\n\
         L_ZM10G_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r28, %r1, 9; shl.b32 %r29, %r2, 4; add.u32 %r28, %r28, %r29;\n\
             cvt.u64.u32 %rd9, %r28; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9 +    0], {%fg0, %fg1, %fg2, %fg3};\n\
             st.shared.v4.f32 [%rd9 + 2048], {%fu0, %fu1, %fu2, %fu3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_ZM10G_NT0;\n\
             cvt.u64.u32 %rd10, %r29; add.u64 %rd10, %rd8, %rd10;\n"
    );
    emit_sk4_tree_reduce(&mut out, "%rd10", "%fg0", "%fg1", "%fg2", "%fg3");
    out.push_str(
        "    mul.rn.f32 %fg0, %fg0, %fgsc2; mul.rn.f32 %fg1, %fg1, %fgsc2;\n\
             mul.rn.f32 %fg2, %fg2, %fgsc2; mul.rn.f32 %fg3, %fg3, %fgsc2;\n\
             add.u64 %rd10, %rd10, 2048;\n"
    );
    emit_sk4_tree_reduce(&mut out, "%rd10", "%fu0", "%fu1", "%fu2", "%fu3");
    out.push_str(
        "    mul.rn.f32 %fu0, %fu0, %fusc2; mul.rn.f32 %fu1, %fu1, %fusc2;\n\
             mul.rn.f32 %fu2, %fu2, %fusc2; mul.rn.f32 %fu3, %fu3, %fusc2;\n\
             mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;\n\
             mul.rn.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fg1, %fg1, %ft1; mul.rn.f32 %fg1, %fg1, %fu1;\n\
             mul.rn.f32 %ft2, %fg2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 %fg2, %fg2, %ft2; mul.rn.f32 %fg2, %fg2, %fu2;\n\
             mul.rn.f32 %ft3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 %fg3, %fg3, %ft3; mul.rn.f32 %fg3, %fg3, %fu3;\n\
             shl.b32 %r28, %r4, 1; add.u32 %r28, %r6, %r28;\n\
             setp.lt.u32 %p3, %r28, %r10; @!%p3 bra L_ZM10G_NT0;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;\n\
             ld.global.nc.u32 %r29, [%rd11];\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fg0;\n\
             st.global.f32 [%rd11 + 32], %fg2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r10; @!%p4 bra L_ZM10G_NT0;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;\n\
             ld.global.nc.u32 %r29, [%rd11];\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fg1;\n\
             st.global.f32 [%rd11 + 32], %fg3;\n\
         L_ZM10G_NT0:\n\
             add.u32 %r6, %r6, 8;\n\
             setp.ge.u32 %p7, %r6, %r10; @%p7 bra L_ZM10G_EXIT;\n\
             bar.sync 0;\n\
             bra L_ZM10G_T0;\n\
         L_ZM10G_EXIT:\n\
             ret;\n}\n",
    );
    out
}

/// Build native Blackwell PTX 8.7 (`sm_120a` or `sm_121a`) with hardware FP4/FP8 converts.
pub fn build_native_blackwell_ptx(target_arch: &str) -> String {
    let raw = build_raw_ptx();
    let mut out = String::with_capacity(raw.len() + 8192);
    for line in raw.lines() {
        let trim = line.trim();
        if trim == ".version 8.0" {
            out.push_str(".version 8.7\n");
            continue;
        }
        if trim == ".target sm_80" {
            let _ = writeln!(out, ".target {target_arch}");
            continue;
        }
        if let Some(rest) = trim.strip_prefix("// @E4M3X2_F16X2 ") {
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 2);
            let _ = writeln!(out, "    cvt.rn.f16x2.e4m3x2 {}, {};", t[1], t[0]);
            continue;
        }
        if let Some(rest) = trim.strip_prefix("// @SM120_E2M1X4_F16X2 ") {
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 3);
            let (src, dlo, dhi) = (t[0], t[1], t[2]);
            let _ = writeln!(
                out,
                "    {{\n\
                 \x20       .reg .b8 %_b0, %_b1, %_b2, %_b3;\n\
                 \x20       mov.b32 {{%_b0, %_b1, %_b2, %_b3}}, {src};\n\
                 \x20       cvt.rn.f16x2.e2m1x2 {dlo}, %_b0;\n\
                 \x20       cvt.rn.f16x2.e2m1x2 {dhi}, %_b1;\n\
                 \x20   }}"
            );
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// Build portable SM80/SM86/SM89 fallback PTX (bit-exact PRMT decode on Ampere/Ada).
pub fn build_portable_ptx(cc_major: u32, cc_minor: u32) -> String {
    let raw = build_raw_ptx();
    let mut pre = String::with_capacity(raw.len() + 8192);
    for line in raw.lines() {
        let trim = line.trim();
        if let Some(rest) = trim.strip_prefix("// @SM120_E2M1X4_F16X2 ") {
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 3);
            let _ = writeln!(
                pre,
                "    // @E2M1X4_F16X2 {} {} {} %rt0 %rt1 %rt2",
                t[0], t[1], t[2]
            );
            continue;
        }
        pre.push_str(line);
        pre.push('\n');
    }
    crate::build_sm80_safe_fp8_fp4_ptx(&pre, cc_major, cc_minor)
}
