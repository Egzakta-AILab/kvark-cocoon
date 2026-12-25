//! Ampere `sm_86` fast45 decode_b8 0-ULP PTX suite (`cycle3-r122`).
//! Immutable append-only PTX module loaded ONLY on Ampere (`major == 8 && minor < 9`, never on
//! Ada `sm_89`, Hopper `sm_90`, or Blackwell `sm_120/121`), leaving all other families 0-ULP untouched.
//!
//! Targets all high-headroom `sm_86` decode_b8 bottlenecks identified in the live RTX 3090 audit
//! while strictly obeying Ampere register occupancy ceilings (`<= 48` regs for `Block=256` -> 6 CTAs/SM;
//! `<= 64` regs for `Block=256` -> 4 CTAs/SM or `Block=128` -> 8 CTAs/SM) and strict `0-ULP`:
//!
//! 0. `sm86_q4_ple_dequant_fp8_to_f32`:
//!    Coalesced GPU E4M3 LUT dequant of raw 16 KB (B=8) host-staged FP8 PLE rows inside the CUDA Graph,
//!    replacing scalar CPU FP8->FP32 conversion + 64 KB PCIe upload + out-of-graph `embed_gather`.
//! 1. `sm86_nvfp4_moe_ptrtbl_zstc_gu_bn32_256_v7_f32`:
//!    `BN=32`, `Block=256`, `s_x[8192]` (`<= 64` regs -> 4 CTAs/SM = 2x occupancy vs `v5` at 80 regs!),
//!    2x active CTAs, unrolled `H==2048` with full cross-K-iter `Up(k) -> Gate(k+1)` W+S prefetch and
//!    rolling paired `s_x` loads. Strict `0-ULP == gu_bn64_256_v5`.
//! 2. `sm86_nvfp4_smem_bn32_multi3_sk4_v3_f32`:
//!    `<= 48` regs (`6` CTAs/SM = 100% occ, no `%rwn<8>`!), unrolled `K==2048` + rolling 2-deep paired
//!    `s_x` loads. Strict `0-ULP == fast28 multi3_sk4`.
//! 3. `sm86_nvfp4_hc_down_inj_bn32_sk8_256_v3_f32`:
//!    `<= 48` regs (`6` CTAs/SM = 100% occ, no `%rwn<8>`!), keeps `%fb0..3` to eliminate 3 mid-way
//!    `bar.sync 0`s (-243 barriers/step across 81 HC blocks) + rolling 2-deep paired `s_x` loads.
//!    Strict `0-ULP == sk16`.
//! 4. `sm86_nvfp4_dec_1tile_bn32_gz4_v3_f32`:
//!    `<= 48` regs (`6` CTAs/SM = 100% occ, no `%rwn<8>`!), 6-barrier reduction + rolling 2-deep paired
//!    `s_x` loads. Strict `0-ULP == dec_1tile_bn32_gz4_v2`.
//! 5. `sm86_fp8_rtr_par8_1bar_v2_f32`:
//!    `Grid=(64, 1, 1)` (`8` N-tiles x `8` K-splits -> 2x active SMs vs 32 CTAs!), `Block=128`,
//!    `s_x[4096]`, direct integer `E4M3x2 -> BF16x2` conversion (zero FP16/FP32 converts), paired
//!    `s_x` loads, exact 8-slice binary tree `((Q0+Q1)+(Q2+Q3))+((Q4+Q5)+(Q6+Q7))`, and `v4.u32`
//!    vectorized bucket scatter. Strict `0-ULP == rtr_par8_1bar`.
//! 6. `sm86_nvfp4_moe_ptrtbl_zstc_down_bn64_v5_f32`:
//!    `<= 64` regs (`8` CTAs/SM = 67% occ vs 76 regs = 50% occ in `v4`!) via 32-bit SMEM offsets +
//!    lazy epilogue param loads + rolling 2-deep paired `X` loads. Strict `0-ULP == down_bn64_v4`.

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm86_fast45.rs")
        .replace("\r\n", "\n")
        .into_bytes()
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

fn emit_smem_sx256_setup_u32(out: &mut String, base_sym: &str) {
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
         \x20   mov.u32 %r36, {base_sym}; add.u32 %r_sxs0, %r36, %r35;\n\
         \x20   shl.b32 %r34, %r3, 10; shl.b32 %r35, %r1, 8; add.u32 %r34, %r34, %r35;\n\
         \x20   shl.b32 %r35, %r4, 6; add.u32 %r34, %r34, %r35;\n\
         \x20   add.u32 %r_sx0, %r36, %r34;\n\
         \x20   and.b32 %r35, %r3, 3; shl.b32 %r35, %r35, 1; shr.u32 %r36, %r4, 1; xor.b32 %r_swz, %r35, %r36;"
    );
}

/// Compact 4-reg (`%fx0..3`) `v4.f32` global loads for 256-thread cooperative `s_x[8192]` staging
/// when `%rw0..7` weights are hoisted before `s_x` under tight `.minnctapersm` register budgets.
fn emit_smem_sx256_load_compact_reg(out: &mut String, kb_reg: &str, cvt_op: &str) {
    let _ = writeln!(
        out,
        "    cvt.u64.u32 %rd24, {kb_reg}; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd_xld, %rd24;"
    );
    for (g_off, s_off) in [(0usize, 0usize), (512, 256), (1024, 512), (1536, 768)] {
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%p_ld ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {g_off}];\n\
             \x20   @%p_ld {cvt_op} %mb0, %fx1, %fx0; @%p_ld {cvt_op} %mb1, %fx3, %fx2;\n\
             \x20   st.shared.v2.b32 [%r_sxs0 + {s_off}], {{%mb0, %mb1}};"
        );
    }
    out.push_str("    bar.sync 0;\n");
}

/// Rolling 2-deep concurrent `v4.f32` global loads into `%fx0..7` for 256-thread cooperative
/// `s_x[8192]` staging at dynamic K-block `kb_reg`.
fn emit_smem_sx256_load_paired_reg(out: &mut String, kb_reg: &str, cvt_op: &str) {
    let _ = writeln!(
        out,
        "    cvt.u64.u32 %rd24, {kb_reg}; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd_xld, %rd24;\n\
         \x20   mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
         \x20   @%p_ld ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 +    0];\n\
         \x20   @%p_ld ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd24 +  512];\n\
         \x20   @%p_ld {cvt_op} %mb0, %fx1, %fx0; @%p_ld {cvt_op} %mb1, %fx3, %fx2;\n\
         \x20   st.shared.v2.b32 [%r_sxs0 +   0], {{%mb0, %mb1}};\n\
         \x20   mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
         \x20   @%p_ld ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + 1024];\n\
         \x20   @%p_ld {cvt_op} %mb0, %fx5, %fx4; @%p_ld {cvt_op} %mb1, %fx7, %fx6;\n\
         \x20   st.shared.v2.b32 [%r_sxs0 + 256], {{%mb0, %mb1}};\n\
         \x20   mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
         \x20   @%p_ld ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd24 + 1536];\n\
         \x20   @%p_ld {cvt_op} %mb0, %fx1, %fx0; @%p_ld {cvt_op} %mb1, %fx3, %fx2;\n\
         \x20   st.shared.v2.b32 [%r_sxs0 + 512], {{%mb0, %mb1}};\n\
         \x20   mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
         \x20   @%p_ld {cvt_op} %mb0, %fx5, %fx4; @%p_ld {cvt_op} %mb1, %fx7, %fx6;\n\
         \x20   st.shared.v2.b32 [%r_sxs0 + 768], {{%mb0, %mb1}};\n\
         \x20   bar.sync 0;"
    );
}

fn emit_smem_bn16_substeps_u32(
    out: &mut String,
    w_pfx: &str,
    hsa: &str,
    hsb: &str,
    sx_ptr: &str,
    acc_tuple: &str,
) {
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
                "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; add.u32 %r36, {sx_ptr}, %r36;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%r36];\n\
                 \x20   shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   shr.u32 %r36, {wb}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc_tuple}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc_tuple};"
            );
        } else {
            let _ = writeln!(
                out,
                "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; add.u32 %r36, {sx_ptr}, %r36;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%r36];\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc_tuple}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc_tuple};"
            );
        }
    }
}

fn emit_moe_sx_substeps(out: &mut String, w_pfx: &str, acc: &str) {
    for sub in 0..8usize {
        let wa = format!("{w_pfx}{}", sub >> 1);
        let wb = format!("{w_pfx}{}", 4 + (sub >> 1));
        let is_hi = (sub & 1) != 0;
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        let scb = if sub < 4 { "%scb0" } else { "%scb1" };
        let sx_off = sub * 256;
        let _ = writeln!(
            out,
            "    ld.shared.v2.b32 {{%mb0, %mb1}}, [%r_sxp + {sx_off}];"
        );
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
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
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc};"
            );
        }
    }
}

fn emit_moe_xb_substeps(out: &mut String, w_pfx: &str, acc: &str) {
    for sub in 0..8usize {
        let wa = format!("{w_pfx}{}", sub >> 1);
        let wb = format!("{w_pfx}{}", 4 + (sub >> 1));
        let is_hi = (sub & 1) != 0;
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        let scb = if sub < 4 { "%scb0" } else { "%scb1" };
        let (xb0, xb1) = (sub * 2, sub * 2 + 1);
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   shr.u32 %r36, {wb}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{xb0}, %xb{xb1}}}, {acc};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{xb0}, %xb{xb1}}}, {acc};"
            );
        }
    }
}

/// Pure-integer direct `E4M3FNx2 -> BF16x2` unpack from 32-bit packed E4M3x4 word `src_u32`.
/// Bit-exact across all 65,536 `u16` inputs (including subnormals & canonical `0x7FC0` NaN),
/// eliminating all `FP16 -> FP32 -> BF16` converts on Ampere `sm_86`.
fn emit_e4m3_pair_to_bf16x2(out: &mut String, src_u32: &str, prmt_sel: &str, dst: &str) {
    let _ = writeln!(
        out,
        "    {{\n\
         \x20       .reg .u32 %_u, %_s, %_a, %_n, %_c, %_ch, %_slo, %_shi, %_sub, %_t, %_m, %_d;\n\
         \x20       prmt.b32 %_u, {src_u32}, 0, {prmt_sel};\n\
         \x20       and.b32 %_s, %_u, 0x00800080; shl.b32 %_s, %_s, 8;\n\
         \x20       and.b32 %_a, %_u, 0x007F007F;\n\
         \x20       shl.b32 %_n, %_a, 4; add.u32 %_n, %_n, 0x3C003C00;\n\
         \x20       shr.u32 %_c, %_a, 8; or.b32 %_c, %_c, %_a; and.b32 %_c, %_c, 0x0707;\n\
         \x20       shl.b32 %_ch, %_c, 4;\n\
         \x20       prmt.b32 %_slo, 0xC0800000, 0x60402000, %_c;\n\
         \x20       prmt.b32 %_shi, 0x3B3B3B00, 0x3C3C3C3C, %_ch;\n\
         \x20       or.b32 %_sub, %_slo, %_shi;\n\
         \x20       add.u32 %_t, %_a, 0x00780078; and.b32 %_t, %_t, 0x00800080;\n\
         \x20       shl.b32 %_m, %_t, 8; shr.u32 %_t, %_t, 7; sub.u32 %_m, %_m, %_t;\n\
         \x20       lop3.b32 %_d, %_m, %_n, %_sub, 0xCA;\n\
         \x20       or.b32 %_d, %_d, %_s;\n\
         \x20       add.u32 %_t, %_a, 0x00010001; and.b32 %_t, %_t, 0x00800080;\n\
         \x20       shl.b32 %_m, %_t, 8; shr.u32 %_ch, %_t, 7; sub.u32 %_m, %_m, %_ch;\n\
         \x20       shl.b32 %_t, %_t, 8; or.b32 %_m, %_m, %_t;\n\
         \x20       lop3.b32 {dst}, %_m, 0x7FC07FC0, %_d, 0xCA;\n\
         \x20   }}"
    );
}

fn build_body() -> String {
    let mut out = String::with_capacity(128 * 1024);

    // ========================================================================
    // 0. sm86_q4_ple_dequant_fp8_to_f32
    //    Coalesced GPU E4M3 LUT dequant of raw host-staged FP8 PLE bytes [M, 2048] -> F32 [M, 2048].
    //    Grid: (M, 1, 1), Block: (256, 1, 1). 100% coalesced 4B reads & 16B v4.f32 stores. 0-ULP!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_q4_ple_dequant_fp8_to_f32(\n\
             .param .u64 p_raw_u8,\n\
             .param .u64 p_e4m3_lut,\n\
             .param .u64 p_out_f32,\n\
             .param .f32 p_weight_scale\n\
         )\n\
         .maxntid 256, 1, 1\n\
         {\n\
             .reg .u32 %r<12>;\n\
             .reg .u64 %rd<12>;\n\
             .reg .f32 %f<6>;\n\
             ld.param.u64 %rd0, [p_raw_u8];\n\
             ld.param.u64 %rd1, [p_e4m3_lut];\n\
             ld.param.u64 %rd2, [p_out_f32];\n\
             ld.param.f32 %f4,  [p_weight_scale];\n\
             mov.u32 %r0, %ctaid.x;\n\
             mov.u32 %r1, %tid.x;\n\
             shl.b32 %r2, %r0, 11;\n\
             shl.b32 %r3, %r1, 2;\n\
             add.u32 %r4, %r2, %r3;\n\
             cvt.u64.u32 %rd3, %r4;\n\
             add.u64 %rd4, %rd0, %rd3;\n\
             shl.b64 %rd5, %rd3, 2;\n\
             add.u64 %rd6, %rd2, %rd5;\n",
    );
    for half in 0..2usize {
        let in_off = half * 1024;
        let out_off = half * 4096;
        let _ = writeln!(
            out,
            "    ld.global.nc.u32 %r5, [%rd4 + {in_off}];\n\
             \x20   and.b32 %r6, %r5, 255;\n\
             \x20   shr.u32 %r7, %r5, 8;  and.b32 %r7, %r7, 255;\n\
             \x20   shr.u32 %r8, %r5, 16; and.b32 %r8, %r8, 255;\n\
             \x20   shr.u32 %r9, %r5, 24;\n\
             \x20   cvt.u64.u32 %rd7,  %r6; shl.b64 %rd7,  %rd7,  2; add.u64 %rd7,  %rd1, %rd7;  ld.global.nc.f32 %f0, [%rd7];\n\
             \x20   cvt.u64.u32 %rd8,  %r7; shl.b64 %rd8,  %rd8,  2; add.u64 %rd8,  %rd1, %rd8;  ld.global.nc.f32 %f1, [%rd8];\n\
             \x20   cvt.u64.u32 %rd9,  %r8; shl.b64 %rd9,  %rd9,  2; add.u64 %rd9,  %rd1, %rd9;  ld.global.nc.f32 %f2, [%rd9];\n\
             \x20   cvt.u64.u32 %rd10, %r9; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd1, %rd10; ld.global.nc.f32 %f3, [%rd10];\n\
             \x20   mul.rn.f32 %f0, %f0, %f4; mul.rn.f32 %f1, %f1, %f4;\n\
             \x20   mul.rn.f32 %f2, %f2, %f4; mul.rn.f32 %f3, %f3, %f4;\n\
             \x20   st.global.v4.f32 [%rd6 + {out_off}], {{%f0, %f1, %f2, %f3}};"
        );
    }
    out.push_str("    ret;\n}\n\n");

    // ========================================================================
    // 1. sm86_nvfp4_moe_ptrtbl_zstc_gu_bn32_256_v7_f32
    //    256-thread 2-quad BN=32 MoE Gate+Up+SwiGLU sharing cooperative s_x[8192]!
    //    Drops %fg4..7/%fu4..7 (-8 acc regs) -> <= 64 regs (4 CTAs/SM = 2x occ vs v5 at 80r!),
    //    2x active CTAs (Grid=(I/32, grid_y, 1)), unrolled H==2048 with full cross-K-iter
    //    Up(k) -> Gate(k+1) W+S prefetch + rolling paired s_x loads. Strict 0-ULP == v5!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_moe_ptrtbl_zstc_gu_bn32_256_v7_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_ptrs,\n\
             .param .u64 p_scale2,\n\
             .param .u64 p_bucket_pairs,\n\
             .param .u64 p_bucket_cnt,\n\
             .param .u64 p_act_out,\n\
             .param .u64 p_stride,\n\
             .param .u32 p_off_gw,\n\
             .param .u32 p_off_gs,\n\
             .param .u32 p_off_uw,\n\
             .param .u32 p_off_us,\n\
             .param .u32 p_H,\n\
             .param .u32 p_I,\n\
             .param .u32 p_max_m\n\
         )\n\
         .maxntid 256, 1, 1\n\
         .minnctapersm 4\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .reg .pred %p<10>, %pr0;\n\
             .reg .b16  %hs0, %hs1;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<44>, %rw<8>, %rt<3>, %r_sxp, %r_sxs, %r_sr;\n\
             .reg .u64  %rd<28>;\n\
             .reg .f32  %fg<4>, %fu<4>, %fx<8>, %ft<4>, %fgsc2, %fusc2;\n\
             ld.param.u64 %rd13, [p_bucket_cnt];\n\
             mov.u32 %r35, %ctaid.y; add.u32 %r35, %r35, 256;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r35, [%rd8];\n\
             setp.eq.u32 %p0, %r35, 0xffffffff; @%p0 bra L_MG7_EXIT;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_MG7_EXIT;\n\
             ld.param.u64 %rd20, [p_ptrs];\n\
             setp.ne.u64 %p0, %rd20, 0; @%p0 bra L_MG7_PTRS;\n\
             ld.param.u64 %rd1, [p_slab]; ld.param.u64 %rd18, [p_stride];\n\
             cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd18; add.u64 %rd8, %rd1, %rd8;\n\
             bra L_MG7_BASE_OK;\n\
         L_MG7_PTRS:\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd20, %rd8;\n\
             ld.global.nc.u64 %rd8, [%rd8];\n\
             setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_MG7_EXIT;\n\
         L_MG7_BASE_OK:\n\
             ld.param.u32 %r12, [p_H];\n\
             ld.param.u32 %r26, [p_off_gw]; ld.param.u32 %r27, [p_off_gs];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r40, %r0, 7;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r1, %r1, 3;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 5;\n\
             shl.b32 %r41, %r40, 4; add.u32 %r5, %r5, %r41;\n\
             add.u32 %r7, %r5, %r3;\n\
             // Include warp-slice offset (+r1*64 for W, +r1*8 for S) once in Gate base pointers!\n\
             // Single %rw<8> bank + lazy Up offset keeps <= 64 regs with 0B spill -> 4 CTAs/SM (2x occ vs v5)!\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r1, 6; shl.b32 %r16, %r4, 4; add.u32 %r9, %r9, %r16;\n\
             mul.wide.u32 %rd9, %r7, %r14; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;\n\
             cvt.u64.u32 %rd5,  %r26; add.u64 %rd5,  %rd8, %rd5;  add.u64 %rd5,  %rd5,  %rd9;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r1, 3; shl.b32 %r19, %r4, 1; add.u32 %r16, %r16, %r19;\n\
             mul.wide.u32 %rd9, %r7, %r13; cvt.u64.u32 %rd10, %r16; add.u64 %rd9, %rd9, %rd10;\n\
             cvt.u64.u32 %rd6,  %r27; add.u64 %rd6,  %rd8, %rd6;  add.u64 %rd6,  %rd6,  %rd9;\n\
             mov.u32 %r_sxp, s_x;\n\
             shl.b32 %r16, %r1, 11; add.u32 %r_sxp, %r_sxp, %r16;\n\
             shl.b32 %r16, %r2, 3;  add.u32 %r_sxp, %r_sxp, %r16;\n\
             shl.b32 %r42, %r40, 10; add.u32 %r_sxs, %r_sxp, %r42;\n\
             mov.u32 %r6, 0;\n\
         L_MG7_T0:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_MG7_EXIT;\n\
             add.u32 %r17, %r6, %r3; setp.lt.u32 %pr0, %r17, %r10;\n\
             ld.param.u64 %rd7, [p_x];\n\
             @!%pr0 bra L_MG7_XP_OK;\n\
             ld.param.u64 %rd3, [p_bucket_pairs]; ld.param.u32 %r34, [p_max_m];\n\
             mul.wide.u32 %rd9, %r35, %r34; cvt.u64.u32 %rd10, %r17; add.u64 %rd9, %rd9, %rd10;\n\
             shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd3, %rd9;\n\
             ld.global.nc.u32 %r17, [%rd9]; shr.u32 %r17, %r17, 3;\n\
             ld.param.u32 %r12, [p_H];\n\
             mul.wide.u32 %rd9, %r17, %r12; shl.b32 %r18, %r4, 5; shl.b32 %r43, %r40, 4; add.u32 %r18, %r18, %r43;\n\
             shl.b32 %r19, %r1, 7; add.u32 %r18, %r18, %r19;\n\
             cvt.u64.u32 %rd10, %r18; add.u64 %rd9, %rd9, %rd10;\n\
             shl.b64 %rd9, %rd9, 2; add.u64 %rd7, %rd7, %rd9;\n\
         L_MG7_XP_OK:\n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
             mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;\n\
             mov.u32 %r25, 0;\n\
         L_MG7_KB:\n\
             ld.param.u32 %r12, [p_H]; shr.u32 %r15, %r12, 7;\n\
             add.u32 %r28, %r25, %r1;\n\
             setp.ge.u32 %p1, %r28, %r15; @%p1 bra L_MG7_RED;\n\
             // Hoist Gate W+S loads BEFORE rolling paired s_x staging (compact single loop -> 0B spill!)\n\
             shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd5, %rd19;\n\
             ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd19];\n\
             shl.b32 %r29, %r12, 2; cvt.u64.u32 %rd21, %r29; add.u64 %rd19, %rd19, %rd21;\n\
             ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             ld.global.nc.b16 %hs0, [%rd19];\n\
             shr.u32 %r29, %r12, 1; cvt.u64.u32 %rd22, %r29; add.u64 %rd19, %rd19, %rd22;\n\
             ld.global.nc.b16 %hs1, [%rd19];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             @%pr0 ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd24 +  0];\n\
             @%pr0 cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; @%pr0 cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
             st.shared.v2.b32 [%r_sxs +   0], {%mb0, %mb1};\n\
             mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             @%pr0 ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd24 + 16];\n\
             @%pr0 cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; @%pr0 cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
             st.shared.v2.b32 [%r_sxs + 256], {%mb0, %mb1};\n\
             mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             @%pr0 ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd24 + 32];\n\
             @%pr0 cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; @%pr0 cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
             st.shared.v2.b32 [%r_sxs + 512], {%mb0, %mb1};\n\
             mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             @%pr0 ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd24 + 48];\n\
             @%pr0 cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; @%pr0 cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
             st.shared.v2.b32 [%r_sxs + 768], {%mb0, %mb1};\n\
             bar.sync 0;\n\
             // @E4M3X2_F16X2 %hs0 %sca\n\
             // @E4M3X2_F16X2 %hs1 %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_moe_sx_substeps(&mut out, "%rw", "{%fg0, %fg1, %fg2, %fg3}");
    out.push_str(
        "    ld.param.u32 %r12, [p_H];\n\
             ld.param.u32 %r26, [p_off_gw]; ld.param.u32 %r32, [p_off_uw]; sub.u32 %r32, %r32, %r26;\n\
             shl.b32 %r28, %r25, 6; add.u32 %r32, %r32, %r28; cvt.u64.u32 %rd19, %r32; add.u64 %rd19, %rd5, %rd19;\n\
             ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd19];\n\
             shl.b32 %r29, %r12, 2; cvt.u64.u32 %rd21, %r29; add.u64 %rd19, %rd19, %rd21;\n\
             ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];\n\
             ld.param.u32 %r27, [p_off_gs]; ld.param.u32 %r33, [p_off_us]; sub.u32 %r33, %r33, %r27;\n\
             shl.b32 %r28, %r25, 3; add.u32 %r33, %r33, %r28; cvt.u64.u32 %rd19, %r33; add.u64 %rd19, %rd6, %rd19;\n\
             ld.global.nc.b16 %hs0, [%rd19];\n\
             shr.u32 %r29, %r12, 1; cvt.u64.u32 %rd22, %r29; add.u64 %rd19, %rd19, %rd22;\n\
             ld.global.nc.b16 %hs1, [%rd19];\n\
             // @E4M3X2_F16X2 %hs0 %sca\n\
             // @E4M3X2_F16X2 %hs1 %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_moe_sx_substeps(&mut out, "%rw", "{%fu0, %fu1, %fu2, %fu3}");
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r25, %r25, 4;\n\
             bra L_MG7_KB;\n\
         L_MG7_RED:\n\
             mov.u32 %r_sr, s_x;\n\
             shl.b32 %r42, %r40, 11;\n\
             shl.b32 %r28, %r1, 9; shl.b32 %r29, %r2, 4; add.u32 %r28, %r28, %r29; add.u32 %r28, %r28, %r42;\n\
             add.u32 %r38, %r_sr, %r28;\n\
             st.shared.v4.f32 [%r38 +    0], {%fg0, %fg1, %fg2, %fg3};\n\
             st.shared.v4.f32 [%r38 + 4096], {%fu0, %fu1, %fu2, %fu3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_MG7_NEXT;\n\
             add.u32 %r38, %r_sr, %r42; add.u32 %r38, %r38, %r29;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%r38", "%fg0", "%fg1", "%fg2", "%fg3");
    out.push_str("    add.u32 %r38, %r38, 4096;\n");
    emit_sk4_tree_reduce_v4(&mut out, "%r38", "%fu0", "%fu1", "%fu2", "%fu3");
    out.push_str(
        "    ld.param.u64 %rd2, [p_scale2];\n\
             mul.lo.u32 %r37, %r35, 3;\n\
             cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;\n\
             ld.global.nc.f32 %fgsc2, [%rd9 + 0];\n\
             ld.global.nc.f32 %fusc2, [%rd9 + 4];\n\
             mul.rn.f32 %fg0, %fg0, %fgsc2; mul.rn.f32 %fg1, %fg1, %fgsc2;\n\
             mul.rn.f32 %fg2, %fg2, %fgsc2; mul.rn.f32 %fg3, %fg3, %fgsc2;\n\
             mul.rn.f32 %fu0, %fu0, %fusc2; mul.rn.f32 %fu1, %fu1, %fusc2;\n\
             mul.rn.f32 %fu2, %fu2, %fusc2; mul.rn.f32 %fu3, %fu3, %fusc2;\n\
             mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;\n\
             mul.rn.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fg1, %fg1, %ft1; mul.rn.f32 %fg1, %fg1, %fu1;\n\
             mul.rn.f32 %ft2, %fg2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 %fg2, %fg2, %ft2; mul.rn.f32 %fg2, %fg2, %fu2;\n\
             mul.rn.f32 %ft3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 %fg3, %fg3, %ft3; mul.rn.f32 %fg3, %fg3, %fu3;\n\
             ld.param.u64 %rd3, [p_bucket_pairs]; ld.param.u32 %r34, [p_max_m];\n\
             mul.wide.u32 %rd9, %r35, %r34; shl.b64 %rd9, %rd9, 2; add.u64 %rd14, %rd3, %rd9;\n\
             ld.param.u64 %rd17, [p_act_out]; ld.param.u32 %r11, [p_I];\n\
             shl.b32 %r28, %r4, 1; add.u32 %r28, %r6, %r28;\n\
             setp.lt.u32 %p3, %r28, %r10; @!%p3 bra L_MG7_NEXT;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;\n\
             ld.global.nc.u32 %r29, [%rd11];\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fg0;\n\
             st.global.f32 [%rd11 + 32], %fg2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r10; @!%p4 bra L_MG7_NEXT;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;\n\
             ld.global.nc.u32 %r29, [%rd11];\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fg1;\n\
             st.global.f32 [%rd11 + 32], %fg3;\n\
         L_MG7_NEXT:\n\
             add.u32 %r6, %r6, 8;\n\
             setp.ge.u32 %p7, %r6, %r10; @%p7 bra L_MG7_EXIT;\n\
             bar.sync 0;\n\
             bra L_MG7_T0;\n\
         L_MG7_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 2. sm86_nvfp4_smem_bn32_multi3_sk4_v3_f32
    //    NO %rwn<8>, 32-bit SMEM ptrs + constant +8192/+1024 offsets on K==2048
    //    (keeps <= 48 regs -> 6 CTAs/SM = 100% occ!) + rolling 2-deep paired s_x loads.
    //    Strict 0-ULP == fast28 multi3_sk4!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_smem_bn32_multi3_sk4_v3_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w0, .param .u64 p_s0, .param .f32 p_sc0, .param .u64 p_o0, .param .u32 p_n0, .param .u32 p_t0,\n\
             .param .u64 p_w1, .param .u64 p_s1, .param .f32 p_sc1, .param .u64 p_o1, .param .u32 p_n1, .param .u32 p_t1,\n\
             .param .u64 p_w2, .param .u64 p_s2, .param .f32 p_sc2, .param .u64 p_o2, .param .u32 p_n2,\n\
             .param .u32 p_M,  .param .u32 p_K\n\
         )\n\
         .maxntid 256, 1, 1\n\
         .minnctapersm 5\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .reg .pred %p<12>, %p_ld;\n\
             .reg .b16  %hsa, %hsb;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<42>, %rw<8>, %rt<3>, %r_swz, %r_sxs0, %r_sx0;\n\
             .reg .u64  %rd<28>, %rd_xld;\n\
             .reg .f32  %fa<4>, %fx<8>, %fsc2;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r30, [p_t0]; ld.param.u32 %r31, [p_t1];\n\
             mov.u32 %r32, %ctaid.x;\n\
             setp.lt.u32 %p0, %r32, %r30; @%p0 bra L_M3V3_M0;\n\
             sub.u32 %r32, %r32, %r30;\n\
             setp.lt.u32 %p0, %r32, %r31; @%p0 bra L_M3V3_M1;\n\
             sub.u32 %r32, %r32, %r31;\n\
             ld.param.u64 %rd1, [p_w2]; ld.param.u64 %rd2, [p_s2]; ld.param.u32 %r11, [p_n2];\n\
             bra L_M3V3_SEL;\n\
         L_M3V3_M0:\n\
             ld.param.u64 %rd1, [p_w0]; ld.param.u64 %rd2, [p_s0]; ld.param.u32 %r11, [p_n0];\n\
             bra L_M3V3_SEL;\n\
         L_M3V3_M1:\n\
             ld.param.u64 %rd1, [p_w1]; ld.param.u64 %rd2, [p_s1]; ld.param.u32 %r11, [p_n1];\n\
         L_M3V3_SEL:\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r33, %r0, 7;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r1, %r1, 3;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shl.b32 %r5, %r32, 5; shl.b32 %r38, %r33, 4; add.u32 %r5, %r5, %r38;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_M3V3_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;\n\
             shl.b32 %r18, %r1, 6; cvt.u64.u32 %rd8, %r18; add.u64 %rd5, %rd5, %rd8;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             mul.wide.u32 %rd6, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             shl.b32 %r18, %r1, 3; cvt.u64.u32 %rd8, %r18; add.u64 %rd6, %rd6, %rd8;\n",
    );
    emit_smem_sx256_setup_u32(&mut out, "s_x");
    out.push_str(
        "    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.u32 %r25, 0;\n\
         L_M3V3_KB:\n\
             ld.param.u32 %r12, [p_K]; shr.u32 %r15, %r12, 9;\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_M3V3_RED;\n\
             shl.b32 %r28, %r25, 8; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             shl.b32 %r28, %r12, 2; cvt.u64.u32 %rd16, %r28; add.u64 %rd20, %rd20, %rd16;\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
             shl.b32 %r28, %r25, 5; cvt.u64.u32 %rd21, %r28; add.u64 %rd21, %rd6, %rd21;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9  ld.global.nc.b16 %hsa, [%rd21];\n\
             shr.u32 %r28, %r12, 1; cvt.u64.u32 %rd17, %r28; add.u64 %rd21, %rd21, %rd17;\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd21];\n",
    );
    emit_smem_sx256_load_compact_reg(&mut out, "%r25", "cvt.rn.f16x2.f32");
    emit_smem_bn16_substeps_u32(&mut out, "%rw", "%hsa", "%hsb", "%r_sx0", "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r25, %r25, 1;\n\
             bra L_M3V3_KB;\n\
         L_M3V3_RED:\n\
             mov.u32 %r36, s_x;\n\
             shl.b32 %r26, %r33, 11; shl.b32 %r38, %r1, 9; add.u32 %r26, %r26, %r38;\n\
             shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27; add.u32 %r26, %r36, %r26;\n\
             st.shared.v4.f32 [%r26], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_M3V3_EXIT;\n\
             shl.b32 %r38, %r33, 11; add.u32 %r38, %r38, %r27; add.u32 %r38, %r36, %r38;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%r38", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    // Lazy epilogue matrix select (frees %rd3, %fsc2, %r11 across entire K-loop -> 48 regs, 0B spill!)\n\
             ld.param.u32 %r30, [p_t0]; ld.param.u32 %r31, [p_t1]; mov.u32 %r32, %ctaid.x;\n\
             setp.lt.u32 %p0, %r32, %r30; @%p0 bra L_M3V3_E0;\n\
             sub.u32 %r32, %r32, %r30;\n\
             setp.lt.u32 %p0, %r32, %r31; @%p0 bra L_M3V3_E1;\n\
             ld.param.f32 %fsc2, [p_sc2]; ld.param.u64 %rd3, [p_o2]; ld.param.u32 %r11, [p_n2]; bra L_M3V3_EOK;\n\
         L_M3V3_E0:\n\
             ld.param.f32 %fsc2, [p_sc0]; ld.param.u64 %rd3, [p_o0]; ld.param.u32 %r11, [p_n0]; bra L_M3V3_EOK;\n\
         L_M3V3_E1:\n\
             ld.param.f32 %fsc2, [p_sc1]; ld.param.u64 %rd3, [p_o1]; ld.param.u32 %r11, [p_n1];\n\
         L_M3V3_EOK:\n\
             mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_M3V3_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_M3V3_EXIT;\n\
             cvt.u64.u32 %rd13, %r11; shl.b64 %rd13, %rd13, 2; add.u64 %rd11, %rd11, %rd13;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa3;\n\
         L_M3V3_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 3. sm86_nvfp4_hc_down_inj_bn32_sk8_256_v3_f32
    //    NO %rwn<8>, 32-bit SMEM ptrs, lazy p_part & on-demand +8-row offsets
    //    (keeps <= 48 regs -> 6 CTAs/SM = 100% occ!), 6-barrier reduction (-243 bar.syncs/step)
    //    + rolling 2-deep paired s_x loads. Strict 0-ULP == sk16!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_hc_down_inj_bn32_sk8_256_v3_f32(\n\
             .param .u64 p_x, .param .u64 p_w_u8, .param .u64 p_s_e4m3, .param .u64 p_w_inj_bf16,\n\
             .param .u64 p_part, .param .u64 p_ctr,\n\
             .param .f32 p_scale2_dn, .param .f32 p_inv_hc, .param .u64 p_out_inj, .param .u64 p_out_f16,\n\
             .param .u32 p_M, .param .u32 p_N, .param .u32 p_N_inj, .param .u32 p_K\n\
         )\n\
         .maxntid 256, 1, 1\n\
         .minnctapersm 5\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .shared .align 4 .u32 s_done[1];\n\
             .reg .pred %p<12>, %p_inj, %p_ld, %p_inv, %p_q1;\n\
             .reg .b16  %hsa, %hsb;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<48>, %rw<8>, %rt<3>, %r_swz, %r_sxs0, %r_sx0;\n\
             .reg .u64  %rd<28>, %rd_xld;\n\
             .reg .f32  %fa<4>, %fb<4>, %fx<8>, %ft0, %fv0, %fv1, %fsc2_dn, %finv;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r30, [p_N_inj]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r44, %r0, 7;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r1, %r1, 3;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_H8V3_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 5;\n\
             setp.ge.u32 %p_inj, %r5, %r11;\n\
             shl.b32 %r45, %r44, 4; add.u32 %r5, %r5, %r45;\n\
             mov.u32 %r25, %ctaid.z;\n\
             shl.b32 %r46, %r25, 1;\n\
             add.u32 %r33, %r11, %r30;\n",
    );
    emit_smem_sx256_setup_u32(&mut out, "s_x");
    out.push_str(
        "    @%p_inj bra L_H8V3_INJ;\n\
             ld.param.u64 %rd1, [p_w_u8]; ld.param.u64 %rd2, [p_s_e4m3];\n\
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
    emit_smem_sx256_load_paired_reg(&mut out, "%r46", "cvt.rn.f16x2.f32");
    out.push_str("    mov.f32 %fb0, 0.0; mov.f32 %fb1, 0.0; mov.f32 %fb2, 0.0; mov.f32 %fb3, 0.0;\n");
    emit_smem_bn16_substeps_u32(&mut out, "%rw", "%hsa", "%hsb", "%r_sx0", "{%fb0, %fb1, %fb2, %fb3}");
    out.push_str(
        "    bar.sync 0;\n\
             shl.b32 %r19, %r12, 2; cvt.u64.u32 %rd16, %r19; add.u64 %rd18, %rd6, %rd16;\n\
             shr.u32 %r19, %r12, 1; cvt.u64.u32 %rd17, %r19; add.u64 %rd19, %rd7, %rd17;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd6  + 256];\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd18 + 256];\n\
             @%p9  ld.global.nc.b16 %hsa, [%rd7  + 32];\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd19 + 32];\n\
             add.u32 %r46, %r46, 1;\n",
    );
    emit_smem_sx256_load_paired_reg(&mut out, "%r46", "cvt.rn.f16x2.f32");
    out.push_str("    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n");
    emit_smem_bn16_substeps_u32(&mut out, "%rw", "%hsa", "%hsb", "%r_sx0", "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    bra L_H8V3_RED;\n\
         L_H8V3_INJ:\n\
             ld.param.u64 %rd4, [p_w_inj_bf16];\n\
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
    emit_smem_sx256_load_paired_reg(&mut out, "%r46", "cvt.rn.bf16x2.f32");
    out.push_str("    mov.f32 %fb0, 0.0; mov.f32 %fb1, 0.0; mov.f32 %fb2, 0.0; mov.f32 %fb3, 0.0;\n    @%p_q1 bra L_H8V3_IJ_KB1;\n");
    for loc in 0..4usize {
        let (r_lo, r_hi) = (loc * 2, loc * 2 + 1);
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {loc}; shl.b32 %r36, %r36, 3; add.u32 %r36, %r_sx0, %r36;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%r36];\n\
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
            "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; add.u32 %r36, %r_sx0, %r36;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%r36];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fb0, %fb1, %fb2, %fb3}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%mb0, %mb1}}, {{%fb0, %fb1, %fb2, %fb3}};"
        );
    }
    out.push_str(
        "L_H8V3_IJ_KB1:\n\
             bar.sync 0;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd6 + 1024];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd6 + 1040];\n\
             add.u32 %r46, %r46, 1;\n",
    );
    emit_smem_sx256_load_paired_reg(&mut out, "%r46", "cvt.rn.bf16x2.f32");
    out.push_str("    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n    @%p_q1 bra L_H8V3_RED;\n");
    for loc in 0..4usize {
        let (r_lo, r_hi) = (loc * 2, loc * 2 + 1);
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {loc}; shl.b32 %r36, %r36, 3; add.u32 %r36, %r_sx0, %r36;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%r36];\n\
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
            "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; add.u32 %r36, %r_sx0, %r36;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%r36];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    out.push_str(
        "L_H8V3_RED:\n\
             bar.sync 0;\n\
             mov.u32 %r36, s_x;\n\
             shl.b32 %r26, %r44, 11; shl.b32 %r38, %r1, 9; add.u32 %r26, %r26, %r38;\n\
             shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27; add.u32 %r26, %r36, %r26;\n\
             st.shared.v4.f32 [%r26 +    0], {%fb0, %fb1, %fb2, %fb3};\n\
             st.shared.v4.f32 [%r26 + 4096], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_H8V3_SYNC;\n\
             setp.ne.u32 %p_q1, %r44, 0; and.pred %p2, %p_inj, %p_q1; @%p2 bra L_H8V3_SYNC;\n\
             shl.b32 %r38, %r44, 11; add.u32 %r38, %r38, %r27; add.u32 %r38, %r36, %r38;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%r38", "%fb0", "%fb1", "%fb2", "%fb3");
    out.push_str("    add.u32 %r38, %r38, 4096;\n");
    emit_sk4_tree_reduce_v4(&mut out, "%r38", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    add.rn.f32 %fa0, %fb0, %fa0; add.rn.f32 %fa1, %fb1, %fa1;\n\
             add.rn.f32 %fa2, %fb2, %fa2; add.rn.f32 %fa3, %fb3, %fa3;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_H8V3_W0DONE;\n\
             ld.param.u64 %rd3, [p_part];\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 3; cvt.u64.u32 %rd12, %r25; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +   0], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 256], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_H8V3_W0DONE;\n\
             cvt.u64.u32 %rd13, %r33; shl.b64 %rd13, %rd13, 5; add.u64 %rd11, %rd11, %rd13;\n\
             @%p9  st.global.f32 [%rd11 +   0], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 256], %fa3;\n\
         L_H8V3_W0DONE:\n\
             membar.gl;\n\
         L_H8V3_SYNC:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p5, %r0, 0; @%p5 bra L_H8V3_CHK;\n\
             ld.param.u64 %rd21, [p_ctr];\n\
             mov.u32 %r31, %nctaid.x; mov.u32 %r32, %ctaid.y; mov.u32 %r34, %ctaid.x;\n\
             mad.lo.u32 %r31, %r32, %r31, %r34;\n\
             cvt.u64.u32 %rd22, %r31; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
             atom.global.add.u32 %r35, [%rd21], 1;\n\
             st.shared.u32 [s_done], %r35;\n\
             setp.eq.u32 %p6, %r35, 7;\n\
             @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_H8V3_CHK:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r40, [s_done];\n\
             setp.ne.u32 %p6, %r40, 7; @%p6 bra L_H8V3_EXIT;\n\
             ld.param.u64 %rd3, [p_part];\n\
             ld.param.f32 %fsc2_dn, [p_scale2_dn]; ld.param.f32 %finv, [p_inv_hc];\n\
             mov.u32 %r38, %ctaid.y; mov.u32 %r39, %ctaid.x;\n\
             @%p_inj bra L_H8V3_RINJ;\n\
             shr.u32 %r41, %r0, 5; and.b32 %r42, %r0, 31;\n\
             shl.b32 %r43, %r39, 5; add.u32 %r43, %r43, %r42;\n\
             setp.lt.u32 %p2, %r41, %r24;\n\
             setp.gt.f32 %p_inv, %finv, 0.0;\n\
             mov.f32 %fv0, 0.0;\n\
             @!%p2 bra L_H8V3_PACK;\n\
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
         L_H8V3_PACK:\n\
             shfl.sync.down.b32 %fv1, %fv0, 1, 0x1f, 0xffffffff;\n\
             and.b32 %r14, %r42, 1; setp.ne.u32 %p3, %r14, 0; @%p3 bra L_H8V3_EXIT;\n\
             cvt.rn.f16x2.f32 %mb0, %fv1, %fv0;\n\
             shl.b32 %r14, %r38, 12; shl.b32 %r15, %r41, 9; add.u32 %r14, %r14, %r15;\n\
             shl.b32 %r15, %r43, 1; add.u32 %r14, %r14, %r15;\n\
             ld.param.u64 %rd15, [p_out_f16]; cvt.u64.u32 %rd16, %r14; add.u64 %rd15, %rd15, %rd16;\n\
             st.global.b32 [%rd15], %mb0;\n\
             ret;\n\
         L_H8V3_RINJ:\n\
             setp.ge.u32 %p2, %r0, 32; @%p2 bra L_H8V3_EXIT;\n\
             shr.u32 %r41, %r0, 2; and.b32 %r42, %r0, 3;\n\
             setp.ge.u32 %p3, %r41, %r24; @%p3 bra L_H8V3_EXIT;\n\
             setp.ge.u32 %p4, %r42, %r30; @%p4 bra L_H8V3_EXIT;\n\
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
         L_H8V3_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 4. sm86_nvfp4_dec_1tile_bn32_gz4_v3_f32
    //    NO %rwn<8>, 32-bit SMEM ptrs, lazy p_part & on-demand +8-row offsets
    //    (keeps <= 48 regs -> 6 CTAs/SM = 100% occ!), 6-barrier reduction
    //    + rolling 2-deep paired s_x loads. Strict 0-ULP == dec_1tile_bn32_gz4_v2!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_dec_1tile_bn32_gz4_v3_f32(\n\
             .param .u64 p_x, .param .u64 p_w, .param .u64 p_s, .param .u64 p_part, .param .u64 p_ctr,\n\
             .param .f32 p_scale2, .param .u64 p_out, .param .u64 p_accum_scale,\n\
             .param .u32 p_M, .param .u32 p_N, .param .u32 p_K\n\
         )\n\
         .maxntid 256, 1, 1\n\
         .minnctapersm 5\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .shared .align 4 .u32 s_done[1];\n\
             .reg .pred %p<12>, %p_ld;\n\
             .reg .b16  %hsa, %hsb;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<46>, %rw<8>, %rt<3>, %r_swz, %r_sxs0, %r_sx0;\n\
             .reg .u64  %rd<28>, %rd_xld;\n\
             .reg .f32  %fa<4>, %fb<4>, %fx<8>, %fr<4>, %fsc2, %fas, %fo;\n\
             ld.param.u64 %rd0, [p_x]; ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_s];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r40, %r0, 7;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r1, %r1, 3;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 5;\n\
             shl.b32 %r41, %r40, 4; add.u32 %r42, %r5, %r41;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_D4V3_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r25, %ctaid.z; shl.b32 %r44, %r25, 1;\n\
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
    emit_smem_sx256_setup_u32(&mut out, "s_x");
    emit_smem_sx256_load_paired_reg(&mut out, "%r44", "cvt.rn.f16x2.f32");
    out.push_str("    mov.f32 %fb0, 0.0; mov.f32 %fb1, 0.0; mov.f32 %fb2, 0.0; mov.f32 %fb3, 0.0;\n");
    emit_smem_bn16_substeps_u32(&mut out, "%rw", "%hsa", "%hsb", "%r_sx0", "{%fb0, %fb1, %fb2, %fb3}");
    out.push_str(
        "    bar.sync 0;\n\
             shl.b32 %r13, %r12, 2; cvt.u64.u32 %rd16, %r13; add.u64 %rd20, %rd5, %rd16;\n\
             shr.u32 %r17, %r12, 1; cvt.u64.u32 %rd17, %r17; add.u64 %rd19, %rd6, %rd17;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd5  + 256];\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20 + 256];\n\
             @%p9  ld.global.nc.b16 %hsa, [%rd6  + 32];\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd19 + 32];\n\
             add.u32 %r44, %r44, 1;\n",
    );
    emit_smem_sx256_load_paired_reg(&mut out, "%r44", "cvt.rn.f16x2.f32");
    out.push_str("    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n");
    emit_smem_bn16_substeps_u32(&mut out, "%rw", "%hsa", "%hsb", "%r_sx0", "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    bar.sync 0;\n\
             mov.u32 %r36, s_x;\n\
             shl.b32 %r26, %r40, 11; shl.b32 %r43, %r1, 9; add.u32 %r26, %r26, %r43;\n\
             shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27; add.u32 %r26, %r36, %r26;\n\
             st.shared.v4.f32 [%r26 +    0], {%fb0, %fb1, %fb2, %fb3};\n\
             st.shared.v4.f32 [%r26 + 4096], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_D4V3_SYNC;\n\
             shl.b32 %r43, %r40, 11; add.u32 %r43, %r43, %r27; add.u32 %r43, %r36, %r43;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%r43", "%fb0", "%fb1", "%fb2", "%fb3");
    out.push_str("    add.u32 %r43, %r43, 4096;\n");
    emit_sk4_tree_reduce_v4(&mut out, "%r43", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    add.rn.f32 %fa0, %fb0, %fa0; add.rn.f32 %fa1, %fb1, %fa1;\n\
             add.rn.f32 %fa2, %fb2, %fa2; add.rn.f32 %fa3, %fb3, %fa3;\n\
             mul.lo.u32 %r30, %r25, %r10;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_D4V3_W0DONE;\n\
             ld.param.u64 %rd3, [p_part];\n\
             add.u32 %r29, %r6, %r28; add.u32 %r29, %r29, %r30;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_D4V3_W0DONE;\n\
             cvt.u64.u32 %rd13, %r11; shl.b64 %rd13, %rd13, 2; add.u64 %rd11, %rd11, %rd13;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa3;\n\
         L_D4V3_W0DONE:\n\
             membar.gl;\n\
         L_D4V3_SYNC:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p5, %r0, 0; @%p5 bra L_D4V3_CHK;\n\
             ld.param.u64 %rd21, [p_ctr];\n\
             mov.u32 %r31, %nctaid.x; mov.u32 %r32, %ctaid.y; mov.u32 %r33, %ctaid.x;\n\
             mad.lo.u32 %r31, %r32, %r31, %r33;\n\
             cvt.u64.u32 %rd22, %r31; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
             atom.global.add.u32 %r34, [%rd21], 1;\n\
             st.shared.u32 [s_done], %r34;\n\
             setp.eq.u32 %p6, %r34, 3;\n\
             @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_D4V3_CHK:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r34, [s_done];\n\
             setp.ne.u32 %p6, %r34, 3; @%p6 bra L_D4V3_EXIT;\n\
             ld.param.u64 %rd3, [p_part];\n\
             shr.u32 %r35, %r0, 5; and.b32 %r36, %r0, 31;\n\
             setp.ge.u32 %p7, %r35, %r24; @%p7 bra L_D4V3_EXIT;\n\
             add.u32 %r37, %r5, %r36;\n\
             setp.ge.u32 %p8, %r37, %r11; @%p8 bra L_D4V3_EXIT;\n\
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
             setp.eq.u64 %p9, %rd19, 0; @%p9 bra L_D4V3_ST;\n\
             cvt.u64.u32 %rd20, %r38; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd19, %rd20;\n\
             ld.global.nc.f32 %fas, [%rd20];\n\
             ld.global.f32 %fo, [%rd18];\n\
             fma.rn.f32 %fr0, %fr0, %fas, %fo;\n\
         L_D4V3_ST:\n\
             st.global.f32 [%rd18], %fr0;\n\
         L_D4V3_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 5. sm86_fp8_rtr_par8_1bar_v2_f32
    //    64-CTA (8 N-tiles x 8 K-splits) FP8 Router + direct-from-p_part par8!
    //    2x active SMs (64 vs 32), Block=128, s_x[4096], direct E4M3x2->BF16x2,
    //    rolling paired s_x loads, exact 8-slice binary tree, and v4.u32 bucket scatter.
    //    Grid=(64, 1, 1), Block=(128, 1, 1). Strict 0-ULP == sm86_fp8_rtr_par8_1bar_f32!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_fp8_rtr_par8_1bar_v2_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wr_fp8, .param .u64 p_sr_f32, .param .u32 p_nr,\n\
             .param .u64 p_part,\n\
             .param .u32 p_M, .param .u32 p_K,\n\
             .param .u64 p_eids, .param .u64 p_weights,\n\
             .param .u64 p_bucket_pairs, .param .u64 p_bucket_wts, .param .u64 p_bucket_cnt,\n\
             .param .u32 p_max_m, .param .u32 p_norm_topk, .param .u64 p_rtr_done_ctr\n\
         )\n\
         .maxntid 128, 1, 1\n\
         {\n\
             .shared .align 16 .b8 s_x[4096];\n\
             .shared .align 4 .u32 s_done[1];\n\
             .reg .pred %p<12>, %p_ld;\n\
             .reg .b32  %ma<4>, %mb<2>;\n\
             .reg .u32  %r<50>, %rw<8>, %rwn<8>, %r_swz, %r_sxs0, %r_sxs1, %r_sx0;\n\
             .reg .u64  %rd<28>, %rd_xld;\n\
             .reg .f32  %fg<4>, %fx<8>, %fv<8>, %ft<8>, %fsc_b;\n\
             ld.param.u64 %rd0, [p_x]; ld.param.u64 %rd3, [p_part];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r30, [p_nr];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r44, %r0, 6;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r1, %r1, 1;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_R2B_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r32, %ctaid.x; shr.u32 %r32, %r32, 3;\n\
             mov.u32 %r25, %ctaid.x; and.b32 %r25, %r25, 7;\n\
             mov.u32 %r40, %r30;\n\
             mul.lo.u32 %r41, %r25, %r10;\n\
             ld.param.u64 %rd1, [p_wr_fp8]; ld.param.u64 %rd2, [p_sr_f32];\n\
             shl.b32 %r5, %r32, 5; shl.b32 %r45, %r44, 4; add.u32 %r46, %r5, %r45;\n\
             add.u32 %r7, %r46, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r30; setp.lt.u32 %p10, %r8, %r30;\n\
             // blk = ksplit * 2 + w (0..15)\n\
             shl.b32 %r14, %r25, 1; add.u32 %r14, %r14, %r1;\n\
             shl.b32 %r9, %r14, 7; shl.b32 %r18, %r4, 5; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd5, %r7, %r12; cvt.u64.u32 %rd8, %r9; add.u64 %rd5, %rd5, %rd8; add.u64 %rd5, %rd1, %rd5;\n\
             shl.b32 %r18, %r12, 3; cvt.u64.u32 %rd16, %r18; add.u64 %rd17, %rd5, %rd16;\n\
             shr.u32 %r15, %r12, 7; shr.u32 %r13, %r7, 7;\n\
             mul.lo.u32 %r16, %r13, %r15; add.u32 %r16, %r16, %r14;\n\
             cvt.u64.u32 %rd6, %r16; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n\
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
             // Cooperative s_x[4096] setup for 128 threads (8 rows x 256 bf16, 0 bank conflicts!)\n\
             shr.u32 %r34, %r0, 4; and.b32 %r35, %r0, 15;\n\
             setp.lt.u32 %p_ld, %r34, %r24;\n\
             add.u32 %r36, %r6, %r34;\n\
             shl.b32 %r37, %r25, 8; shl.b32 %r38, %r35, 2; add.u32 %r37, %r37, %r38;\n\
             mul.wide.u32 %rd_xld, %r36, %r12; cvt.u64.u32 %rd26, %r37; add.u64 %rd_xld, %rd_xld, %rd26;\n\
             shl.b64 %rd_xld, %rd_xld, 2; add.u64 %rd_xld, %rd0, %rd_xld;\n\
             and.b32 %r36, %r34, 3; shl.b32 %r36, %r36, 1;\n\
             and.b32 %r37, %r35, 7; and.b32 %r38, %r35, 8;\n\
             xor.b32 %r39, %r37, %r36;\n\
             shl.b32 %r34, %r34, 9; shl.b32 %r38, %r38, 3; add.u32 %r34, %r34, %r38;\n\
             mov.u32 %r48, s_x;\n\
             shl.b32 %r35, %r39, 3; add.u32 %r_sxs0, %r34, %r35; add.u32 %r_sxs0, %r48, %r_sxs0;\n\
             xor.b32 %r39, %r39, 1;\n\
             shl.b32 %r35, %r39, 3; add.u32 %r_sxs1, %r34, %r35; add.u32 %r_sxs1, %r48, %r_sxs1;\n\
             shl.b32 %r34, %r3, 9; shl.b32 %r35, %r1, 8; add.u32 %r34, %r34, %r35;\n\
             shl.b32 %r35, %r4, 6; add.u32 %r34, %r34, %r35; add.u32 %r_sx0, %r48, %r34;\n\
             and.b32 %r35, %r3, 3; shl.b32 %r35, %r35, 1; shr.u32 %r36, %r4, 1; xor.b32 %r_swz, %r35, %r36;\n\
             // Rolling 2-deep paired s_x[4096] load (s=0..3: g_off=0, 256, 512, 768; s_off=0, 128, 256, 384)\n\
             mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             @%p_ld ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_xld +   0];\n\
             @%p_ld ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd_xld + 256];\n\
             @%p_ld cvt.rn.bf16x2.f32 %mb0, %fx1, %fx0; @%p_ld cvt.rn.bf16x2.f32 %mb1, %fx3, %fx2;\n\
             st.shared.v2.b32 [%r_sxs0 +   0], {%mb0, %mb1};\n\
             mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             @%p_ld ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_xld + 512];\n\
             @%p_ld cvt.rn.bf16x2.f32 %mb0, %fx5, %fx4; @%p_ld cvt.rn.bf16x2.f32 %mb1, %fx7, %fx6;\n\
             st.shared.v2.b32 [%r_sxs1 + 128], {%mb0, %mb1};\n\
             mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             @%p_ld ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd_xld + 768];\n\
             @%p_ld cvt.rn.bf16x2.f32 %mb0, %fx1, %fx0; @%p_ld cvt.rn.bf16x2.f32 %mb1, %fx3, %fx2;\n\
             st.shared.v2.b32 [%r_sxs0 + 256], {%mb0, %mb1};\n\
             mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             @%p_ld cvt.rn.bf16x2.f32 %mb0, %fx5, %fx4; @%p_ld cvt.rn.bf16x2.f32 %mb1, %fx7, %fx6;\n\
             st.shared.v2.b32 [%r_sxs1 + 384], {%mb0, %mb1};\n\
             bar.sync 0;\n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n",
    );
    for sub in 0..8usize {
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; add.u32 %r36, %r_sx0, %r36;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%r36];"
        );
        emit_e4m3_pair_to_bf16x2(&mut out, &format!("%rw{sub}"), "0x4140", "%ma0");
        emit_e4m3_pair_to_bf16x2(&mut out, &format!("%rw{sub}"), "0x4342", "%ma2");
        emit_e4m3_pair_to_bf16x2(&mut out, &format!("%rwn{sub}"), "0x4140", "%ma1");
        emit_e4m3_pair_to_bf16x2(&mut out, &format!("%rwn{sub}"), "0x4342", "%ma3");
        out.push_str(
            "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fg0, %fg1, %fg2, %fg3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fg0, %fg1, %fg2, %fg3};\n",
        );
    }
    out.push_str(
        "    mul.rn.f32 %fg0, %fg0, %fsc_b; mul.rn.f32 %fg1, %fg1, %fsc_b;\n\
             mul.rn.f32 %fg2, %fg2, %fsc_b; mul.rn.f32 %fg3, %fg3, %fsc_b;\n\
             bar.sync 0;\n\
             // 2-warp quad reduction: warp 1 writes s_x[q*512 + lane*16], warp 0 loads & adds!\n\
             mov.u32 %r48, s_x;\n\
             shl.b32 %r26, %r44, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27; add.u32 %r26, %r48, %r26;\n\
             setp.ne.u32 %p3, %r1, 0;\n\
             @%p3 st.shared.v4.f32 [%r26], {%fg0, %fg1, %fg2, %fg3};\n\
             bar.sync 0;\n\
             @%p3 bra L_R2B_S;\n\
             ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%r26];\n\
             add.rn.f32 %fg0, %fg0, %fx0; add.rn.f32 %fg1, %fg1, %fx1;\n\
             add.rn.f32 %fg2, %fg2, %fx2; add.rn.f32 %fg3, %fg3, %fx3;\n\
             shl.b32 %r28, %r4, 1; setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_R2B_W0;\n\
             add.u32 %r29, %r6, %r28; add.u32 %r29, %r29, %r41;\n\
             mul.wide.u32 %rd11, %r29, %r40; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fg0;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fg2;\n\
             add.u32 %r28, %r28, 1; setp.lt.u32 %p5, %r28, %r24; @!%p5 bra L_R2B_W0;\n\
             cvt.u64.u32 %rd13, %r40; shl.b64 %rd13, %rd13, 2; add.u64 %rd11, %rd11, %rd13;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fg1;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fg3;\n\
         L_R2B_W0:\n\
             membar.gl;\n\
         L_R2B_S:\n\
             bar.sync 0;\n\
             // SINGLE global barrier across all 64 CTAs (target = nctaid.x - 1 = 63)!\n\
             mov.u32 %r42, %nctaid.x; sub.u32 %r42, %r42, 1;\n\
             setp.ne.u32 %p5, %r0, 0; @%p5 bra L_R2B_CHK;\n\
             ld.param.u64 %rd21, [p_rtr_done_ctr];\n\
             atom.global.add.u32 %r43, [%rd21], 1; st.shared.u32 [s_done], %r43;\n\
             setp.eq.u32 %p6, %r43, %r42; @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_R2B_CHK:\n\
             bar.sync 0; ld.shared.u32 %r43, [s_done];\n\
             setp.ne.u32 %p6, %r43, %r42; @%p6 bra L_R2B_EXIT;\n\
             // 64th CTA (Block=128 = 4 warps) runs exact 8-slice binary tree + softmax/top8 (2 toks/warp max)\n\
             ld.param.u64 %rd14, [p_eids];\n\
             ld.param.u64 %rd15, [p_weights];\n\
             ld.param.u32 %r14,  [p_M];\n\
             ld.param.u32 %r35,  [p_norm_topk];\n\
             mov.u32 %r2, %tid.x; shr.u32 %r3, %r2, 5; and.b32 %r4, %r2, 31;\n\
             setp.eq.u32 %p0, %r4, 0;\n\
             // slice stride in bytes = M * 256 * 4 = M << 10\n\
             shl.b32 %r9, %r14, 10; cvt.u64.u32 %rd25, %r9;\n\
             mov.u32 %r49, %r3;\n\
         L_R2P_TOK:\n\
             setp.ge.u32 %p1, %r49, %r14; @%p1 bra L_R2P_SYNC1;\n\
             shl.b32 %r5, %r49, 8; add.u32 %r5, %r5, %r4;\n\
             cvt.u64.u32 %rd8, %r5; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd3, %rd8;\n\
             add.u64 %rd26, %rd8,  %rd25;\n\
             add.u64 %rd27, %rd26, %rd25;\n\
             add.u64 %rd6,  %rd27, %rd25;\n\
             add.u64 %rd7,  %rd6,  %rd25;\n\
             add.u64 %rd16, %rd7,  %rd25;\n\
             add.u64 %rd17, %rd16, %rd25;\n\
             add.u64 %rd22, %rd17, %rd25;\n",
    );
    for g in 0..8usize {
        let off = g * 128;
        let _ = writeln!(
            out,
            "    ld.global.cg.f32 %fx0, [%rd8  + {off}]; ld.global.cg.f32 %fx1, [%rd26 + {off}];\n\
             \x20   ld.global.cg.f32 %fx2, [%rd27 + {off}]; ld.global.cg.f32 %fx3, [%rd6  + {off}];\n\
             \x20   ld.global.cg.f32 %fx4, [%rd7  + {off}]; ld.global.cg.f32 %fx5, [%rd16 + {off}];\n\
             \x20   ld.global.cg.f32 %fx6, [%rd17 + {off}]; ld.global.cg.f32 %fx7, [%rd22 + {off}];\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3;\n\
             \x20   add.rn.f32 %fx4, %fx4, %fx5; add.rn.f32 %fx6, %fx6, %fx7;\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx2; add.rn.f32 %fx4, %fx4, %fx6;\n\
             \x20   add.rn.f32 %fv{g}, %fx0, %fx4;"
        );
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
        "    shl.b32 %r26, %r49, 5; cvt.u64.u32 %rd18, %r26;\n\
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
        "    @!%p0 bra L_R2P_NEXT_TOK;\n\
             ld.shared.f32 %fv0, [%rd20 +  0]; ld.shared.f32 %fv1, [%rd20 +  4];\n\
             ld.shared.f32 %fv2, [%rd20 +  8]; ld.shared.f32 %fv3, [%rd20 + 12];\n\
             ld.shared.f32 %fv4, [%rd20 + 16]; ld.shared.f32 %fv5, [%rd20 + 20];\n\
             ld.shared.f32 %fv6, [%rd20 + 24]; ld.shared.f32 %fv7, [%rd20 + 28];\n\
             setp.eq.u32 %p2, %r35, 0; @%p2 bra L_R2P_WRT;\n\
             add.f32 %ft7, %fv0, %fv1; add.f32 %ft7, %ft7, %fv2; add.f32 %ft7, %ft7, %fv3;\n\
             add.f32 %ft7, %ft7, %fv4; add.f32 %ft7, %ft7, %fv5; add.f32 %ft7, %ft7, %fv6; add.f32 %ft7, %ft7, %fv7;\n",
    );
    for k in 0..8usize {
        let ko = k * 4;
        let _ = writeln!(out, "    div.rn.f32 %fv{k}, %fv{k}, %ft7; st.shared.f32 [%rd20 + {ko}], %fv{k};");
    }
    out.push_str(
        "L_R2P_WRT:\n\
             setp.eq.u64 %p3, %rd14, 0; @%p3 bra L_R2P_NEXT_TOK;\n\
             shl.b32 %r27, %r49, 3; cvt.u64.u32 %rd8, %r27; shl.b64 %rd8, %rd8, 2;\n\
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
        "L_R2P_NEXT_TOK:\n\
             add.u32 %r49, %r49, 4;\n\
             bra L_R2P_TOK;\n\
         L_R2P_SYNC1:\n\
             bar.sync 0;\n\
             // Vectorized v4.u32 bucket scatter: 128 threads cover experts e0=tid (0..127) and e1=tid+128 (128..255)!\n\
             ld.param.u64 %rd1,  [p_bucket_pairs];\n\
             ld.param.u64 %rd2,  [p_bucket_wts];\n\
             ld.param.u64 %rd24, [p_bucket_cnt];\n\
             ld.param.u32 %r15,  [p_max_m];\n\
             add.u32 %r30, %r2, 128;\n\
             mul.wide.u32 %rd10, %r2,  %r15; shl.b64 %rd10, %rd10, 2;\n\
             add.u64 %rd11, %rd1, %rd10; add.u64 %rd12, %rd2, %rd10;\n\
             mul.wide.u32 %rd10, %r30, %r15; shl.b64 %rd10, %rd10, 2;\n\
             add.u64 %rd14, %rd1, %rd10; add.u64 %rd15, %rd2, %rd10;\n\
             mov.u32 %r16, 0; mov.u32 %r31, 0;\n\
             shl.b32 %r28, %r14, 3;\n\
             mov.u32 %r17, 0;\n\
             mov.u32 %r48, s_x;\n\
         L_R2P_SC:\n\
             setp.ge.u32 %p1, %r17, %r28; @%p1 bra L_R2P_FIN;\n\
             shl.b32 %r36, %r17, 2; add.u32 %r37, %r48, %r36;\n\
             ld.shared.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%r37];\n",
    );
    for j in 0..4usize {
        let woff = 256 + j * 4;
        let _ = writeln!(
            out,
            "    setp.eq.u32 %p2, %rw{j}, %r2; @!%p2 bra L_R2P_C0_{j};\n\
             \x20   ld.shared.f32 %ft6, [%r37 + {woff}];\n\
             \x20   add.u32 %r38, %r17, {j};\n\
             \x20   st.global.u32 [%rd11], %r38; st.global.f32 [%rd12], %ft6;\n\
             \x20   add.u64 %rd11, %rd11, 4; add.u64 %rd12, %rd12, 4; add.u32 %r16, %r16, 1;\n\
             L_R2P_C0_{j}:\n\
             \x20   setp.eq.u32 %p2, %rw{j}, %r30; @!%p2 bra L_R2P_C1_{j};\n\
             \x20   ld.shared.f32 %ft6, [%r37 + {woff}];\n\
             \x20   add.u32 %r38, %r17, {j};\n\
             \x20   st.global.u32 [%rd14], %r38; st.global.f32 [%rd15], %ft6;\n\
             \x20   add.u64 %rd14, %rd14, 4; add.u64 %rd15, %rd15, 4; add.u32 %r31, %r31, 1;\n\
             L_R2P_C1_{j}:"
        );
    }
    out.push_str(
        "    add.u32 %r17, %r17, 4; bra L_R2P_SC;\n\
         L_R2P_FIN:\n\
             cvt.u64.u32 %rd13, %r2; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd24, %rd13;\n\
             st.global.u32 [%rd13 +   0], %r16;\n\
             st.global.u32 [%rd13 + 512], %r31;\n\
             // Exact ascending active-expert list (0..127 then 128..255) into d_bucket_cnt[256..512]!\n\
             // Warp prefix sum for e0 (0..127) and e1 (128..255)\n\
             setp.ne.u32 %p1, %r16, 0; selp.u32 %r20, 1, 0, %p1;\n\
             mov.u32 %r23, %r20;\n\
             shfl.sync.up.b32 %r21|%p2, %r23, 1, 0, 0xffffffff; @%p2 add.u32 %r23, %r23, %r21;\n\
             shfl.sync.up.b32 %r21|%p2, %r23, 2, 0, 0xffffffff; @%p2 add.u32 %r23, %r23, %r21;\n\
             shfl.sync.up.b32 %r21|%p2, %r23, 4, 0, 0xffffffff; @%p2 add.u32 %r23, %r23, %r21;\n\
             shfl.sync.up.b32 %r21|%p2, %r23, 8, 0, 0xffffffff; @%p2 add.u32 %r23, %r23, %r21;\n\
             shfl.sync.up.b32 %r21|%p2, %r23, 16, 0, 0xffffffff; @%p2 add.u32 %r23, %r23, %r21;\n\
             sub.u32 %r23, %r23, %r20; add.u32 %r24, %r23, %r20;\n\
             setp.ne.u32 %p3, %r31, 0; selp.u32 %r32, 1, 0, %p3;\n\
             mov.u32 %r33, %r32;\n\
             shfl.sync.up.b32 %r21|%p2, %r33, 1, 0, 0xffffffff; @%p2 add.u32 %r33, %r33, %r21;\n\
             shfl.sync.up.b32 %r21|%p2, %r33, 2, 0, 0xffffffff; @%p2 add.u32 %r33, %r33, %r21;\n\
             shfl.sync.up.b32 %r21|%p2, %r33, 4, 0, 0xffffffff; @%p2 add.u32 %r33, %r33, %r21;\n\
             shfl.sync.up.b32 %r21|%p2, %r33, 8, 0, 0xffffffff; @%p2 add.u32 %r33, %r33, %r21;\n\
             shfl.sync.up.b32 %r21|%p2, %r33, 16, 0, 0xffffffff; @%p2 add.u32 %r33, %r33, %r21;\n\
             sub.u32 %r33, %r33, %r32; add.u32 %r34, %r33, %r32;\n\
             // Store 8 warp totals at s_x+512: [w0..w3 for e0], [w0..w3 for e1]\n\
             add.u32 %r36, %r48, 512; shl.b32 %r37, %r3, 2; add.u32 %r38, %r36, %r37;\n\
             setp.eq.u32 %p2, %r4, 31;\n\
             @%p2 st.shared.u32 [%r38 +  0], %r24;\n\
             @%p2 st.shared.u32 [%r38 + 16], %r34;\n\
             // Init active list at s_x+576..1600 to 0xffffffff\n\
             add.u32 %r39, %r48, 576; shl.b32 %r40, %r2, 2; add.u32 %r40, %r39, %r40;\n\
             st.shared.u32 [%r40 +   0], 0xffffffff;\n\
             st.shared.u32 [%r40 + 512], 0xffffffff;\n\
             bar.sync 0;\n\
             // Compute warp base offsets for e0 (sum of 0..r3-1) and e1 (sum of 0..3 + 4..4+r3-1)\n\
             ld.shared.u32 %rw0, [%r36 +  0]; ld.shared.u32 %rw1, [%r36 +  4];\n\
             ld.shared.u32 %rw2, [%r36 +  8]; ld.shared.u32 %rw3, [%r36 + 12];\n\
             ld.shared.u32 %rw4, [%r36 + 16]; ld.shared.u32 %rw5, [%r36 + 20];\n\
             ld.shared.u32 %rw6, [%r36 + 24];\n\
             mov.u32 %r22, 0;\n\
             setp.gt.u32 %p2, %r3, 0; @%p2 add.u32 %r22, %r22, %rw0;\n\
             setp.gt.u32 %p2, %r3, 1; @%p2 add.u32 %r22, %r22, %rw1;\n\
             setp.gt.u32 %p2, %r3, 2; @%p2 add.u32 %r22, %r22, %rw2;\n\
             add.u32 %r23, %r23, %r22;\n\
             add.u32 %r25, %rw0, %rw1; add.u32 %r25, %r25, %rw2; add.u32 %r25, %r25, %rw3;\n\
             setp.gt.u32 %p2, %r3, 0; @%p2 add.u32 %r25, %r25, %rw4;\n\
             setp.gt.u32 %p2, %r3, 1; @%p2 add.u32 %r25, %r25, %rw5;\n\
             setp.gt.u32 %p2, %r3, 2; @%p2 add.u32 %r25, %r25, %rw6;\n\
             add.u32 %r33, %r33, %r25;\n\
             @!%p1 bra L_R2P_W1;\n\
             shl.b32 %r37, %r23, 2; add.u32 %r37, %r39, %r37; st.shared.u32 [%r37], %r2;\n\
         L_R2P_W1:\n\
             @!%p3 bra L_R2P_WD;\n\
             shl.b32 %r37, %r33, 2; add.u32 %r37, %r39, %r37; st.shared.u32 [%r37], %r30;\n\
         L_R2P_WD:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r18, [%r40 +   0]; st.global.u32 [%rd13 + 1024], %r18;\n\
             ld.shared.u32 %r19, [%r40 + 512]; st.global.u32 [%rd13 + 1536], %r19;\n\
         L_R2B_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 6. sm86_nvfp4_moe_ptrtbl_zstc_down_bn64_v5_f32
    //    <= 64 regs (8 CTAs/SM = 67% occ vs 76 regs = 50% occ in v4!) via 32-bit SMEM
    //    offsets + lazy epilogue param loads + rolling 2-deep paired X loads!
    //    Grid: (H/64, grid_y, 1), Block: (128, 1, 1). Strict 0-ULP == down_bn64_v4!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_moe_ptrtbl_zstc_down_bn64_v5_f32(\n\
             .param .u64 p_act_in,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_ptrs,\n\
             .param .u64 p_scale2,\n\
             .param .u64 p_bucket_pairs,\n\
             .param .u64 p_bucket_wts,\n\
             .param .u64 p_bucket_cnt,\n\
             .param .u64 p_tmp_out,\n\
             .param .u64 p_stride,\n\
             .param .u32 p_off_dw,\n\
             .param .u32 p_off_ds,\n\
             .param .u32 p_H,\n\
             .param .u32 p_I,\n\
             .param .u32 p_max_m\n\
         )\n\
         .maxntid 128, 1, 1\n\
         {\n\
             .shared .align 16 .b8 s_red[8192];\n\
             .reg .pred %p<10>, %pr0;\n\
             .reg .b16  %hsa0, %hsa1, %hsna0, %hsna1;\n\
             .reg .b32  %ma<4>, %xb<16>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<40>, %rw<8>, %rwn<8>, %rt<3>, %r_srw, %r_srr;\n\
             .reg .u64  %rd<16>;\n\
             .reg .f32  %fa<4>, %fx<8>, %fsc2, %fw;\n\
             ld.param.u64 %rd13, [p_bucket_cnt];\n\
             mov.u32 %r35, %ctaid.y; add.u32 %r35, %r35, 256;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r35, [%rd8];\n\
             setp.eq.u32 %p0, %r35, 0xffffffff; @%p0 bra L_MDN45_EXIT;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_MDN45_EXIT;\n\
             ld.param.u64 %rd1, [p_ptrs];\n\
             setp.ne.u64 %p0, %rd1, 0; @%p0 bra L_MDN45_PTRS;\n\
             ld.param.u64 %rd2, [p_slab]; ld.param.u64 %rd3, [p_stride];\n\
             cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd3; add.u64 %rd8, %rd2, %rd8;\n\
             bra L_MDN45_BASE_OK;\n\
         L_MDN45_PTRS:\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd1, %rd8;\n\
             ld.global.nc.u64 %rd8, [%rd8];\n\
             setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_MDN45_EXIT;\n\
         L_MDN45_BASE_OK:\n\
             ld.param.u32 %r26, [p_off_dw]; ld.param.u32 %r27, [p_off_ds];\n\
             ld.param.u32 %r11, [p_H]; ld.param.u32 %r34, [p_max_m];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;\n\
             add.u32 %r7, %r5, %r3;\n\
             shl.b32 %r8, %r1, 4; add.u32 %r8, %r7, %r8;\n\
             shl.b32 %r9, %r1, 6; shl.b32 %r16, %r4, 4; add.u32 %r9, %r9, %r16;\n\
             mul.wide.u32 %rd9, %r7, 256; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;\n\
             cvt.u64.u32 %rd5, %r26; add.u64 %rd5, %rd8, %rd5; add.u64 %rd5, %rd5, %rd9;\n\
             shl.b32 %r9, %r1, 3; shl.b32 %r16, %r4, 1; add.u32 %r9, %r9, %r16;\n\
             mul.wide.u32 %rd9, %r7, 32; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;\n\
             cvt.u64.u32 %rd6, %r27; add.u64 %rd6, %rd8, %rd6; add.u64 %rd6, %rd6, %rd9;\n\
             ld.param.u64 %rd3, [p_bucket_pairs];\n\
             mul.wide.u32 %rd9, %r35, %r34; shl.b64 %rd9, %rd9, 2;\n\
             add.u64 %rd14, %rd3, %rd9;\n\
             mov.u32 %r28, s_red;\n\
             shl.b32 %r29, %r2, 4;\n\
             shl.b32 %r30, %r1, 9;  add.u32 %r_srw, %r28, %r30; add.u32 %r_srw, %r_srw, %r29;\n\
             shl.b32 %r30, %r1, 11; add.u32 %r_srr, %r28, %r30; add.u32 %r_srr, %r_srr, %r29;\n\
             ld.param.u64 %rd0, [p_act_in];\n\
             mov.u32 %r6, 0;\n\
         L_MDN45_T0:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_MDN45_EXIT;\n\
             ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd5 +    0];\n\
             ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd5 + 2048];\n\
             ld.global.nc.b16 %hsa0, [%rd6 +   0];\n\
             ld.global.nc.b16 %hsa1, [%rd6 + 256];\n\
             add.u32 %r17, %r6, %r3; setp.lt.u32 %pr0, %r17, %r10;\n\
             mov.u64 %rd7, %rd0;\n\
             @!%pr0 bra L_MDN45_XLD;\n\
             cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd14, %rd9;\n\
             ld.global.nc.u32 %r17, [%rd9];\n\
             shl.b32 %r18, %r4, 5; shl.b32 %r19, %r1, 7; add.u32 %r18, %r18, %r19;\n\
             mul.wide.u32 %rd7, %r17, 512; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         L_MDN45_XLD:\n\
             mov.b32 %xb0,  0; mov.b32 %xb1,  0; mov.b32 %xb2,  0; mov.b32 %xb3,  0;\n\
             mov.b32 %xb4,  0; mov.b32 %xb5,  0; mov.b32 %xb6,  0; mov.b32 %xb7,  0;\n\
             mov.b32 %xb8,  0; mov.b32 %xb9,  0; mov.b32 %xb10, 0; mov.b32 %xb11, 0;\n\
             mov.b32 %xb12, 0; mov.b32 %xb13, 0; mov.b32 %xb14, 0; mov.b32 %xb15, 0;\n\
             @!%pr0 bra L_MDN45_TILES;\n\
             // Rolling 2-deep concurrent X loads (sub=0..7) hiding all 8 load-to-use stalls!\n\
             ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd7 +  0];\n\
             ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd7 + 16];\n\
             cvt.rn.f16x2.f32 %xb0,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb1,  %fx3, %fx2;\n\
             ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd7 + 32];\n\
             cvt.rn.f16x2.f32 %xb2,  %fx5, %fx4; cvt.rn.f16x2.f32 %xb3,  %fx7, %fx6;\n\
             ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd7 + 48];\n\
             cvt.rn.f16x2.f32 %xb4,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb5,  %fx3, %fx2;\n\
             ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd7 + 64];\n\
             cvt.rn.f16x2.f32 %xb6,  %fx5, %fx4; cvt.rn.f16x2.f32 %xb7,  %fx7, %fx6;\n\
             ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd7 + 80];\n\
             cvt.rn.f16x2.f32 %xb8,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb9,  %fx3, %fx2;\n\
             ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd7 + 96];\n\
             cvt.rn.f16x2.f32 %xb10, %fx5, %fx4; cvt.rn.f16x2.f32 %xb11, %fx7, %fx6;\n\
             ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd7 + 112];\n\
             cvt.rn.f16x2.f32 %xb12, %fx1, %fx0; cvt.rn.f16x2.f32 %xb13, %fx3, %fx2;\n\
             cvt.rn.f16x2.f32 %xb14, %fx5, %fx4; cvt.rn.f16x2.f32 %xb15, %fx7, %fx6;\n\
         L_MDN45_TILES:\n",
    );
    for tile in 0..4usize {
        let sr = tile * 2048;
        let (cw, ch0, ch1, nw, nh0, nh1) = if (tile & 1) == 0 {
            ("%rw", "%hsa0", "%hsa1", "%rwn", "%hsna0", "%hsna1")
        } else {
            ("%rwn", "%hsna0", "%hsna1", "%rw", "%hsa0", "%hsa1")
        };
        if tile < 3 {
            let nw0 = (tile + 1) * 4096;
            let nw8 = nw0 + 2048;
            let ns0 = (tile + 1) * 512;
            let ns8 = ns0 + 256;
            let _ = writeln!(
                out,
                "    ld.global.nc.v4.u32 {{{nw}0, {nw}1, {nw}2, {nw}3}}, [%rd5 + {nw0}];\n\
                 \x20   ld.global.nc.v4.u32 {{{nw}4, {nw}5, {nw}6, {nw}7}}, [%rd5 + {nw8}];\n\
                 \x20   ld.global.nc.b16 {nh0}, [%rd6 + {ns0}];\n\
                 \x20   ld.global.nc.b16 {nh1}, [%rd6 + {ns8}];"
            );
        }
        let _ = writeln!(
            out,
            "    // @E4M3X2_F16X2 {ch0} %sca\n\
             \x20   // @E4M3X2_F16X2 {ch1} %scb\n\
             \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             \x20   prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n\
             \x20   mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;"
        );
        emit_moe_xb_substeps(&mut out, cw, "{%fa0, %fa1, %fa2, %fa3}");
        let _ = writeln!(
            out,
            "    st.shared.v4.f32 [%r_srw + {sr}], {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    out.push_str("    bar.sync 0;\n");
    emit_sk4_tree_reduce_v4(&mut out, "%r_srr", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    ld.param.u64 %rd2, [p_scale2];\n\
             mul.lo.u32 %r37, %r35, 3;\n\
             cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;\n\
             ld.global.nc.f32 %fsc2, [%rd9 + 8];\n\
             mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             shl.b32 %r28, %r4, 1; add.u32 %r28, %r6, %r28;\n\
             setp.lt.u32 %p3, %r28, %r10; @!%p3 bra L_MDN45_NEXT;\n\
             ld.param.u64 %rd4, [p_bucket_wts];\n\
             mul.wide.u32 %rd9, %r35, %r34; shl.b64 %rd9, %rd9, 2; add.u64 %rd15, %rd4, %rd9;\n\
             ld.param.u64 %rd10, [p_tmp_out];\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2;\n\
             add.u64 %rd12, %rd14, %rd11; ld.global.nc.u32 %r29, [%rd12];\n\
             add.u64 %rd12, %rd15, %rd11; ld.global.nc.f32 %fw,  [%rd12];\n\
             mul.rn.f32 %fa0, %fa0, %fw; mul.rn.f32 %fa2, %fa2, %fw;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd10, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fa0;\n\
             st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r10; @!%p4 bra L_MDN45_NEXT;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2;\n\
             add.u64 %rd12, %rd14, %rd11; ld.global.nc.u32 %r29, [%rd12];\n\
             add.u64 %rd12, %rd15, %rd11; ld.global.nc.f32 %fw,  [%rd12];\n\
             mul.rn.f32 %fa1, %fa1, %fw; mul.rn.f32 %fa3, %fa3, %fw;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd10, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fa1;\n\
             st.global.f32 [%rd11 + 32], %fa3;\n\
         L_MDN45_NEXT:\n\
             add.u32 %r6, %r6, 8;\n\
             setp.ge.u32 %p7, %r6, %r10; @%p7 bra L_MDN45_EXIT;\n\
             bar.sync 0;\n\
             bra L_MDN45_T0;\n\
         L_MDN45_EXIT:\n\
             ret;\n}\n\n",
    );

    out
}

/// Build Ampere `sm_86` fast45 PTX with software FP8/E4M3 & E2M1 macros expanded.
pub fn build_sm86_fast45_ptx(cc_major: u32, cc_minor: u32) -> String {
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
