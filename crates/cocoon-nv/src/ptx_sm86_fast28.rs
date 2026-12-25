//! Ampere `sm_86` Arena B Wave 1 Decode Suite (`ptx_sm86_fast28.rs`, v2):
//! Brand-new PTX module loaded ONLY on Ampere (`major == 8 && minor < 9`, never on
//! Ada `sm_89`, Hopper `sm_90`, or Blackwell `sm_120/121`), leaving all other families
//! 100% 0-ULP untouched. Every kernel is 100% `0-ULP` batch-invariant across `M=1..64`.
//!
//! Driven directly by RTX 3090 `ncu 2026.4.1` `B=8` hardware counters (`cycle3-r103`):
//!  1. `sm86_nvfp4_dec_1tile_bn16_gz_f32` + `sm86_sk8_reduce_f32`:
//!     Fixes `out_proj` (`N=2048, K=4096`): `grid=(128,1,1)` had only `12.96%` active warps
//!     (`22%` DRAM, `77.7%` long_scoreboard). Launching `grid=(128, ceil(M/8), 8)` (`1,024 CTAs`,
//!     zero K-loop, 8 KiB SMEM reusing `s_x` as `s_red`, hoisted `W+S` before `s_x`) saturates
//!     all 82 SMs, followed by coalesced deterministic 8-way binary-tree reduce (`M=1..64` 0-ULP).
//!  2. `sm86_nvfp4_hc_down_inj_bn8_sk16_f32` + `sm86_hc_sk16_reduce_silu_f16_f32`
//!     + `sm86_nvfp4_hc_up_gate_mix_from_f16_zstc_bm8_f32`:
//!     Fixes `hc_down_inj` (`grid=(17,1,8)=136 CTAs`, `13.5%` active warps, `18.5%` DRAM) via
//!     `grid=(33, ceil(M/8), 16)` (`528 CTAs`, zero K-loop, 8 KiB SMEM), multi-CTA parallel
//!     `grid=(17, ceil(M/8), 1)` 16-way reduce+SiLU->f16, and vectorized `v4.b32` `s_d` `hc_up`.
//!  3. `sm86_fp8_rtr_nvfp4_shgu_shs_1tile_gz4_f32` + `sm86_rtr_shgu_sk4_reduce_swiglu_f32`:
//!     Fixes `fp8_rtr_shgu_shs` (`grid=97`, `9.56%` active warps, `16.9%` DRAM, `13x` L1TEX
//!     overfetch) via `grid=(97, ceil(M/8), 4)` (`388 CTAs`, zero K-loop, shared `8 KiB` `s_x`
//!     across Gate & Up) + coalesced deterministic 4-way reduce+SwiGLU.
//!  4. `sm86_nvfp4_smem_bn32_multi3_sk4_f32` (`M=2..8` only; `M=1` stays on `fast17 coal`):
//!     Fixes `multi3` (`49 MB` `X` L2 traffic, `44%` long_scoreboard, `17%` MIO throttle) via
//!     `256`-thread `BN=32` (`2` warp-quads sharing 1 `8 KiB` `s_x` = 2x fewer CTAs & 2x less
//!     `X` L2 reads, hoisted `W+S` before `s_x`, 0-ULP identical to `fast12`).

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm86_fast28.rs")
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

fn emit_sk4_tree_reduce_v2(out: &mut String, ptr: &str, d0: &str, d1: &str) {
    let _ = writeln!(
        out,
        "    ld.shared.v2.f32 {{{d0}, {d1}}}, [{ptr} +   0];\n\
         \x20   ld.shared.v2.f32 {{%fx0, %fx1}}, [{ptr} + 256];\n\
         \x20   add.rn.f32 {d0}, {d0}, %fx0; add.rn.f32 {d1}, {d1}, %fx1;\n\
         \x20   ld.shared.v2.f32 {{%fx0, %fx1}}, [{ptr} + 512];\n\
         \x20   ld.shared.v2.f32 {{%fx2, %fx3}}, [{ptr} + 768];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx2; add.rn.f32 %fx1, %fx1, %fx3;\n\
         \x20   add.rn.f32 {d0}, {d0}, %fx0; add.rn.f32 {d1}, {d1}, %fx1;"
    );
}

/// 0-bank-conflict `s_x[8192]` setup for 128-thread CTA (8 rows x 512 f16/bf16).
fn emit_smem_sx128_setup(out: &mut String) {
    out.push_str(
        "    shr.u32 %r34, %r0, 4; and.b32 %r35, %r0, 15;\n\
         \x20   setp.lt.u32 %p_ld, %r34, %r24;\n\
         \x20   add.u32 %r36, %r6, %r34;\n\
         \x20   mul.wide.u32 %rd_xld, %r36, %r12; shl.b32 %r36, %r35, 2; cvt.u64.u32 %rd26, %r36;\n\
         \x20   add.u64 %rd_xld, %rd_xld, %rd26; shl.b64 %rd_xld, %rd_xld, 2; add.u64 %rd_xld, %rd0, %rd_xld;\n\
         \x20   and.b32 %r36, %r34, 3; shl.b32 %r36, %r36, 1; xor.b32 %r36, %r35, %r36;\n\
         \x20   shl.b32 %r34, %r34, 10;\n\
         \x20   mov.u64 %rd26, s_x;\n\
         \x20   shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs0, %rd26, %rd27;\n\
         \x20   xor.b32 %r36, %r36, 1; shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs1, %rd26, %rd27;\n\
         \x20   shl.b32 %r34, %r3, 10; shl.b32 %r35, %r1, 8; add.u32 %r34, %r34, %r35;\n\
         \x20   shl.b32 %r35, %r4, 6; add.u32 %r34, %r34, %r35;\n\
         \x20   cvt.u64.u32 %rd27, %r34; add.u64 %rd_sx0, %rd26, %rd27;\n\
         \x20   and.b32 %r35, %r3, 3; shl.b32 %r35, %r35, 1; shr.u32 %r36, %r4, 1; xor.b32 %r_swz, %r35, %r36;\n",
    );
}

/// Cooperative load of 8x512 f32 -> f16x2 (or bf16x2) into `s_x[8192]` for 128 threads at K-block `kb_reg`.
fn emit_smem_sx128_load(out: &mut String, kb_reg: &str, cvt_op: &str) {
    let _ = writeln!(
        out,
        "    cvt.u64.u32 %rd24, {kb_reg}; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd_xld, %rd24;"
    );
    for s in 0..8usize {
        let g_off = s * 256;
        let s_off = s * 128;
        let sptr = if (s & 1) == 0 { "%rd_sxs0" } else { "%rd_sxs1" };
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%p_ld ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {g_off}];\n\
             \x20   @%p_ld {cvt_op} %mb0, %fx1, %fx0;\n\
             \x20   @%p_ld {cvt_op} %mb1, %fx3, %fx2;\n\
             \x20   st.shared.v2.b32 [{sptr} + {s_off}], {{%mb0, %mb1}};"
        );
    }
    out.push_str("    bar.sync 0;\n");
}

/// 0-bank-conflict `s_x[8192]` setup for 256-thread CTA (8 rows x 32 thr/row, 4 v4 loads/thr!).
/// Uses `%r1 = warp_in_quad (0..3)`, `%r3 = lane>>2`, `%r4 = lane&3`.
fn emit_smem_sx256_setup(out: &mut String) {
    out.push_str(
        "    shr.u32 %r34, %r0, 5; and.b32 %r35, %r0, 31;\n\
         \x20   setp.lt.u32 %p_ld, %r34, %r24;\n\
         \x20   add.u32 %r36, %r6, %r34;\n\
         \x20   mul.wide.u32 %rd_xld, %r36, %r12; shl.b32 %r36, %r35, 2; cvt.u64.u32 %rd26, %r36;\n\
         \x20   add.u64 %rd_xld, %rd_xld, %rd26; shl.b64 %rd_xld, %rd_xld, 2; add.u64 %rd_xld, %rd0, %rd_xld;\n\
         \x20   // slot_swz = slot_logical ^ ((row & 3) << 1) ^ ((slot_logical >> 4) & 1)\n\
         \x20   and.b32 %r36, %r34, 3; shl.b32 %r36, %r36, 1;\n\
         \x20   shr.u32 %r37, %r35, 4; xor.b32 %r36, %r36, %r37;\n\
         \x20   xor.b32 %r36, %r35, %r36;\n\
         \x20   shl.b32 %r34, %r34, 10; shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35;\n\
         \x20   mov.u64 %rd26, s_x; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs0, %rd26, %rd27;\n\
         \x20   // MMA read base %rd_sx0 = &s_x[r3*1024 + warp*256 + t*64], swizzle mask %r_swz\n\
         \x20   shl.b32 %r34, %r3, 10; shl.b32 %r35, %r1, 8; add.u32 %r34, %r34, %r35;\n\
         \x20   shl.b32 %r35, %r4, 6; add.u32 %r34, %r34, %r35;\n\
         \x20   cvt.u64.u32 %rd27, %r34; add.u64 %rd_sx0, %rd26, %rd27;\n\
         \x20   and.b32 %r35, %r3, 3; shl.b32 %r35, %r35, 1; shr.u32 %r36, %r4, 1; xor.b32 %r_swz, %r35, %r36;\n",
    );
}

/// Cooperative load of 8x512 f32 -> f16x2 into `s_x[8192]` for 256 threads (ONLY 4 loads/thr!).
/// Notice `slot_logical = (tid & 31) + s*32` has `(slot >> 4) & 1 == ((tid & 31) >> 4)` (invariant across s=0..3!),
/// so `st.shared.v2.b32 [%rd_sxs0 + s*256]` is 100% 0-bank-conflict and needs ONLY ONE store pointer!
fn emit_smem_sx256_load(out: &mut String, kb_reg: &str) {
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
             \x20   @%p_ld cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;\n\
             \x20   @%p_ld cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
             \x20   st.shared.v2.b32 [%rd_sxs0 + {s_off}], {{%mb0, %mb1}};"
        );
    }
    out.push_str("    bar.sync 0;\n");
}

fn emit_smem_bn16_substeps(out: &mut String, acc_tuple: &str) {
    out.push_str(
        "    // @E4M3X2_F16X2 %hsa %sca\n\
         \x20   // @E4M3X2_F16X2 %hsb %scb\n\
         \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
         \x20   prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    for sub in 0..8usize {
        let w_idx = sub >> 1;
        let is_hi = (sub & 1) != 0;
        let wa = format!("%rw{w_idx}");
        let wb = format!("%rw{}", w_idx + 4);
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        let scb = if sub < 4 { "%scb0" } else { "%scb1" };
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   shr.u32 %r36, {wb}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc_tuple}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc_tuple};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc_tuple}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc_tuple};"
            );
        }
    }
}

fn emit_smem_bn8_substeps(out: &mut String, w_base: usize, hs: &str, acc_tuple: &str) {
    let _ = writeln!(
        out,
        "    // @E4M3X2_F16X2 {hs} %sca\n\
         \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;"
    );
    for sub in 0..8usize {
        let w_idx = w_base + (sub >> 1);
        let is_hi = (sub & 1) != 0;
        let wa = format!("%rw{w_idx}");
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc_tuple}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc_tuple};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc_tuple}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc_tuple};"
            );
        }
    }
}

fn emit_f16x2_to_bf16x2(out: &mut String, dst: &str, src: &str) {
    let _ = writeln!(
        out,
        "    mov.b32 {{%hs0, %hs1}}, {src}; cvt.f32.f16 %ft0, %hs0; cvt.f32.f16 %ft1, %hs1; cvt.rn.bf16x2.f32 {dst}, %ft1, %ft0;"
    );
}

fn emit_warp_reduce_f32(out: &mut String, reg: &str) {
    let _ = writeln!(
        out,
        "    shfl.sync.bfly.b32 %ft0, {reg}, 16, 0x1f, 0xffffffff; add.rn.f32 {reg}, {reg}, %ft0;\n\
         \x20   shfl.sync.bfly.b32 %ft0, {reg},  8, 0x1f, 0xffffffff; add.rn.f32 {reg}, {reg}, %ft0;\n\
         \x20   shfl.sync.bfly.b32 %ft0, {reg},  4, 0x1f, 0xffffffff; add.rn.f32 {reg}, {reg}, %ft0;\n\
         \x20   shfl.sync.bfly.b32 %ft0, {reg},  2, 0x1f, 0xffffffff; add.rn.f32 {reg}, {reg}, %ft0;\n\
         \x20   shfl.sync.bfly.b32 %ft0, {reg},  1, 0x1f, 0xffffffff; add.rn.f32 {reg}, {reg}, %ft0;"
    );
}

fn build_body() -> String {
    let mut out = String::with_capacity(96 * 1024);

    // ========================================================================
    // 1a. sm86_nvfp4_dec_1tile_bn16_gz_f32
    //     1-tile-per-CTA grid.z split-K NVFP4 decode (`K = gz * 512`, e.g. K=4096 -> gz=8 -> 1,024 CTAs!).
    //     ZERO K-loop, 8 KiB SMEM (s_x reused as s_red), hoisted W+S BEFORE s_x load!
    //     Writes coalesced `d_part[(bz * M + m) * N + n]`.
    //     Grid: (ceil(N/16), ceil(M/8), K/512), Block: (128, 1, 1).
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_dec_1tile_bn16_gz_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w,\n\
             .param .u64 p_s,\n\
             .param .u64 p_part,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .reg .pred %p<12>, %p_ld;\n\
             .reg .b16  %hsa, %hsb;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<40>, %rw<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs<2>, %rd_sx0;\n\
             .reg .f32  %fa<4>, %fx<8>;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w];\n\
             ld.param.u64 %rd2, [p_s];\n\
             ld.param.u64 %rd3, [p_part];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_D1T_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r25, %ctaid.z;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             // Hoist W + S global loads AT THE VERY TOP before s_x staging!\n\
             shr.u32 %r14, %r12, 1;\n\
             shl.b32 %r9, %r25, 8; shl.b32 %r18, %r1, 6; add.u32 %r9, %r9, %r18; shl.b32 %r18, %r4, 4; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd5, %rd5, %rd8; add.u64 %rd5, %rd1, %rd5;\n\
             shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13; add.u64 %rd20, %rd5, %rd16;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd5];\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
             shr.u32 %r13, %r12, 4;\n\
             shl.b32 %r16, %r25, 5; shl.b32 %r18, %r1, 3; add.u32 %r16, %r16, %r18; shl.b32 %r18, %r4, 1; add.u32 %r16, %r16, %r18;\n\
             mul.wide.u32 %rd6, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             shl.b32 %r17, %r13, 3; cvt.u64.u32 %rd17, %r17; add.u64 %rd19, %rd6, %rd17;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9  ld.global.nc.b16 %hsa, [%rd6];\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd19];\n",
    );
    emit_smem_sx128_setup(&mut out);
    emit_smem_sx128_load(&mut out, "%r25", "cvt.rn.f16x2.f32");
    out.push_str("    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n");
    emit_smem_bn16_substeps(&mut out, "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    bar.sync 0;\n\
             mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_D1T_EXIT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    // Store coalesced d_part[(bz * M + m) * N + n]\n\
             mul.lo.u32 %r30, %r25, %r10;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_D1T_EXIT;\n\
             add.u32 %r29, %r6, %r28; add.u32 %r29, %r29, %r30;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_D1T_EXIT;\n\
             cvt.u64.u32 %rd13, %r11; shl.b64 %rd13, %rd13, 2; add.u64 %rd11, %rd11, %rd13;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa3;\n\
         L_D1T_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 1b. sm86_sk8_reduce_f32
    //     Deterministic 8-way binary tree reduce of `d_part[(bz * M + m) * N + n]`
    //     with `scale2` and optional `d_accum_scale` FMA (`M=1..64` 0-ULP invariant!).
    //     Grid: (ceil(N/32), M, 1), Block: (32, 1, 1).
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_sk8_reduce_f32(\n\
             .param .u64 p_part,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_out,\n\
             .param .u64 p_accum_scale,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N\n\
         )\n\
         {\n\
             .reg .pred %p<4>;\n\
             .reg .u32  %r<8>;\n\
             .reg .u64  %rd<10>;\n\
             .reg .f32  %f<10>, %fsc2, %fas, %fo;\n\
             ld.param.u64 %rd0, [p_part];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd1, [p_out];\n\
             ld.param.u64 %rd2, [p_accum_scale];\n\
             ld.param.u32 %r0, [p_M]; ld.param.u32 %r1, [p_N];\n\
             mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 5; mov.u32 %r3, %tid.x; add.u32 %r2, %r2, %r3;\n\
             mov.u32 %r4, %ctaid.y;\n\
             setp.ge.u32 %p0, %r2, %r1; @%p0 bra L_SK8R_EXIT;\n\
             setp.ge.u32 %p1, %r4, %r0; @%p1 bra L_SK8R_EXIT;\n\
             mul.wide.u32 %rd3, %r0, %r1; shl.b64 %rd3, %rd3, 2;\n\
             mul.wide.u32 %rd4, %r4, %r1; cvt.u64.u32 %rd5, %r2; add.u64 %rd4, %rd4, %rd5; shl.b64 %rd4, %rd4, 2;\n\
             add.u64 %rd6, %rd0, %rd4;\n\
             ld.global.f32 %f0, [%rd6]; add.u64 %rd6, %rd6, %rd3;\n\
             ld.global.f32 %f1, [%rd6]; add.u64 %rd6, %rd6, %rd3;\n\
             ld.global.f32 %f2, [%rd6]; add.u64 %rd6, %rd6, %rd3;\n\
             ld.global.f32 %f3, [%rd6]; add.u64 %rd6, %rd6, %rd3;\n\
             ld.global.f32 %f4, [%rd6]; add.u64 %rd6, %rd6, %rd3;\n\
             ld.global.f32 %f5, [%rd6]; add.u64 %rd6, %rd6, %rd3;\n\
             ld.global.f32 %f6, [%rd6]; add.u64 %rd6, %rd6, %rd3;\n\
             ld.global.f32 %f7, [%rd6];\n\
             add.rn.f32 %f0, %f0, %f1; add.rn.f32 %f2, %f2, %f3;\n\
             add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f6, %f6, %f7;\n\
             add.rn.f32 %f0, %f0, %f2; add.rn.f32 %f4, %f4, %f6;\n\
             add.rn.f32 %f0, %f0, %f4;\n\
             mul.rn.f32 %f0, %f0, %fsc2;\n\
             add.u64 %rd7, %rd1, %rd4;\n\
             setp.eq.u64 %p2, %rd2, 0; @%p2 bra L_SK8R_ST;\n\
             cvt.u64.u32 %rd8, %r4; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;\n\
             ld.global.nc.f32 %fas, [%rd8];\n\
             ld.global.f32 %fo, [%rd7];\n\
             fma.rn.f32 %f0, %f0, %fas, %fo;\n\
         L_SK8R_ST:\n\
             st.global.f32 [%rd7], %f0;\n\
         L_SK8R_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 2a. sm86_nvfp4_hc_down_inj_bn8_sk16_f32
    //     1-tile-per-CTA BN=8 SK=16 fused NVFP4 hc.down + BF16 hc.inject (`K=8192 -> 16 tiles of 512`).
    //     Grid: (256/8 + (n_inj>0?1:0), ceil(M/8), 16) = (33, ceil(M/8), 16) = 528 CTAs (4x occ!).
    //     SMEM = 8 KiB (s_x reused as s_red), ZERO K-loop, hoisted W+S before s_x load!
    //     Writes `d_part[(m * (N + N_inj) + col) * 16 + bz]`.
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_hc_down_inj_bn8_sk16_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w_u8,\n\
             .param .u64 p_s_e4m3,\n\
             .param .u64 p_w_inj_bf16,\n\
             .param .u64 p_part,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_N_inj,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .reg .pred %p<12>, %p_inj, %p_ld;\n\
             .reg .b16  %hsa;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1;\n\
             .reg .u32  %r<40>, %rw<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs<2>, %rd_sx0;\n\
             .reg .f32  %fa<4>, %fx<4>;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.u64 %rd4, [p_w_inj_bf16];\n\
             ld.param.u64 %rd3, [p_part];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N];\n\
             ld.param.u32 %r30, [p_N_inj]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_HCD28_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3;\n\
             setp.ge.u32 %p_inj, %r5, %r11;\n\
             mov.u32 %r25, %ctaid.z;\n\
             add.u32 %r33, %r11, %r30;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n",
    );
    emit_smem_sx128_setup(&mut out);
    out.push_str(
        "    @%p_inj bra L_HCD28_INJ;\n\
             add.u32 %r7, %r5, %r3; setp.lt.u32 %p9, %r7, %r11;\n\
             shr.u32 %r14, %r12, 1;\n\
             shl.b32 %r9, %r25, 8; shl.b32 %r18, %r1, 6; add.u32 %r9, %r9, %r18; shl.b32 %r18, %r4, 4; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd6, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd1, %rd6;\n\
             shr.u32 %r13, %r12, 4;\n\
             shl.b32 %r16, %r25, 5; shl.b32 %r18, %r1, 3; add.u32 %r16, %r16, %r18; shl.b32 %r18, %r4, 1; add.u32 %r16, %r16, %r18;\n\
             mul.wide.u32 %rd7, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd2, %rd7;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0; mov.b16 %hsa, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd6];\n\
             @%p9 ld.global.nc.b16 %hsa, [%rd7];\n",
    );
    emit_smem_sx128_load(&mut out, "%r25", "cvt.rn.f16x2.f32");
    emit_smem_bn8_substeps(&mut out, 0, "%hsa", "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    bra L_HCD28_RED;\n\
         L_HCD28_INJ:\n\
             add.u32 %r7, %r11, %r3; setp.lt.u32 %p9, %r3, %r30;\n\
             shl.b32 %r9, %r25, 10; shl.b32 %r18, %r1, 8; add.u32 %r9, %r9, %r18; shl.b32 %r18, %r4, 6; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd6, %r3, %r12; shl.b64 %rd6, %rd6, 1; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd4, %rd6;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd6 +  0];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd6 + 16];\n",
    );
    emit_smem_sx128_load(&mut out, "%r25", "cvt.rn.bf16x2.f32");
    for loc in 0..4usize {
        let r_lo = loc * 2;
        let r_hi = r_lo + 1;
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
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd6 + 32];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd6 + 48];\n",
    );
    for loc in 0..4usize {
        let sub = 4 + loc;
        let r_lo = loc * 2;
        let r_hi = r_lo + 1;
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    out.push_str(
        "L_HCD28_RED:\n\
             bar.sync 0;\n\
             mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v2.f32 [%rd9], {%fa0, %fa1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_HCD28_EXIT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v2(&mut out, "%rd10", "%fa0", "%fa1");
    out.push_str(
        "    shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_HCD28_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 4; cvt.u64.u32 %rd12, %r25; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fa0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_HCD28_EXIT;\n\
             cvt.u64.u32 %rd13, %r33; shl.b64 %rd13, %rd13, 6; add.u64 %rd11, %rd11, %rd13;\n\
             @%p9 st.global.f32 [%rd11], %fa1;\n\
         L_HCD28_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 2b. sm86_hc_sk16_reduce_silu_f16_f32 (MULTI-CTA PARALLEL: 17 SMs!)
    //     Grid: (17, ceil(M/8), 1), Block: (128, 1, 1).
    //     bx=0..15: each thread reduces 1 (row=tid>>4, col=bx*16+(tid&15)) across 16 partials
    //               via 4x coalesced ld.global.v4.f32, applies scale2_dn/inv_hc/SiLU, packs
    //               pair via shfl.sync.down.b32(1) -> st.global.b32 to d_out_f16 (0-padded!).
    //     bx=16:    tid<32 reduces (row=tid>>2, col=tid&3) inject cols -> 2*sigmoid -> d_out_inj.
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_hc_sk16_reduce_silu_f16_f32(\n\
             .param .u64 p_part,\n\
             .param .f32 p_scale2_dn,\n\
             .param .f32 p_inv_hc,\n\
             .param .u64 p_out_inj,\n\
             .param .u32 p_n_inj,\n\
             .param .u64 p_out_f16,\n\
             .param .u32 p_M\n\
         )\n\
         {\n\
             .reg .pred %p<8>, %p_inv;\n\
             .reg .b32  %mb0;\n\
             .reg .u32  %r<16>;\n\
             .reg .u64  %rd<10>;\n\
             .reg .f32  %fa<4>, %fb<4>, %fc<4>, %fd<4>, %ft0, %fv0, %fv1, %fsc2_dn, %finv;\n\
             ld.param.u64 %rd0, [p_part];\n\
             ld.param.f32 %fsc2_dn, [p_scale2_dn];\n\
             ld.param.f32 %finv, [p_inv_hc];\n\
             ld.param.u64 %rd1, [p_out_inj];\n\
             ld.param.u32 %r1, [p_n_inj];\n\
             ld.param.u64 %rd2, [p_out_f16];\n\
             ld.param.u32 %r2, [p_M];\n\
             mov.u32 %r3, %ctaid.y; shl.b32 %r4, %r3, 3;\n\
             setp.ge.u32 %p0, %r4, %r2; @%p0 bra L_HSR16_EXIT;\n\
             sub.u32 %r5, %r2, %r4; min.u32 %r5, %r5, 8;\n\
             mov.u32 %r0, %tid.x;\n\
             mov.u32 %r8, %ctaid.x;\n\
             add.u32 %r6, %r1, 256;\n\
             setp.ge.u32 %p1, %r8, 16; @%p1 bra L_HSR16_INJ;\n\
             // Main 256 cols: row = tid >> 4 (0..7), col = bx*16 + (tid & 15)\n\
             shr.u32 %r9, %r0, 4; and.b32 %r10, %r0, 15;\n\
             shl.b32 %r11, %r8, 4; add.u32 %r11, %r11, %r10;\n\
             setp.lt.u32 %p2, %r9, %r5;\n\
             setp.gt.f32 %p_inv, %finv, 0.0;\n\
             mov.f32 %fv0, 0.0;\n\
             @!%p2 bra L_HSR16_PACK;\n\
             add.u32 %r12, %r4, %r9;\n\
             mul.lo.u32 %r13, %r12, %r6; add.u32 %r13, %r13, %r11;\n\
             cvt.u64.u32 %rd4, %r13; shl.b64 %rd4, %rd4, 6; add.u64 %rd4, %rd0, %rd4;\n\
             ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd4 +  0];\n\
             ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd4 + 16];\n\
             ld.global.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd4 + 32];\n\
             ld.global.v4.f32 {%fd0, %fd1, %fd2, %fd3}, [%rd4 + 48];\n\
             add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
             add.rn.f32 %fb0, %fb0, %fb1; add.rn.f32 %fb2, %fb2, %fb3;\n\
             add.rn.f32 %fc0, %fc0, %fc1; add.rn.f32 %fc2, %fc2, %fc3;\n\
             add.rn.f32 %fd0, %fd0, %fd1; add.rn.f32 %fd2, %fd2, %fd3;\n\
             add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fb0, %fb0, %fb2;\n\
             add.rn.f32 %fc0, %fc0, %fc2; add.rn.f32 %fd0, %fd0, %fd2;\n\
             add.rn.f32 %fa0, %fa0, %fb0; add.rn.f32 %fc0, %fc0, %fd0;\n\
             add.rn.f32 %fv0, %fa0, %fc0;\n\
             mul.rn.f32 %fv0, %fv0, %fsc2_dn;\n\
             @%p_inv mul.rn.f32 %fv0, %fv0, %finv;\n\
             @%p_inv mul.rn.f32 %ft0, %fv0, 0fBFB8AA3B;\n\
             @%p_inv ex2.approx.f32 %ft0, %ft0;\n\
             @%p_inv add.rn.f32 %ft0, %ft0, 1.0;\n\
             @%p_inv rcp.rn.f32 %ft0, %ft0;\n\
             @%p_inv mul.rn.f32 %fv0, %fv0, %ft0;\n\
         L_HSR16_PACK:\n\
             shfl.sync.down.b32 %fv1, %fv0, 1, 0x1f, 0xffffffff;\n\
             and.b32 %r14, %r10, 1; setp.ne.u32 %p3, %r14, 0; @%p3 bra L_HSR16_EXIT;\n\
             cvt.rn.f16x2.f32 %mb0, %fv1, %fv0;\n\
             // Offset in d_out_f16: ctaid.y * 4096 + row * 512 + col * 2\n\
             shl.b32 %r14, %r3, 12; shl.b32 %r15, %r9, 9; add.u32 %r14, %r14, %r15;\n\
             shl.b32 %r15, %r11, 1; add.u32 %r14, %r14, %r15;\n\
             cvt.u64.u32 %rd5, %r14; add.u64 %rd5, %rd2, %rd5;\n\
             st.global.b32 [%rd5], %mb0;\n\
             ret;\n\
         L_HSR16_INJ:\n\
             setp.ge.u32 %p2, %r0, 32; @%p2 bra L_HSR16_EXIT;\n\
             shr.u32 %r9, %r0, 2; and.b32 %r10, %r0, 3;\n\
             setp.ge.u32 %p3, %r9, %r5; @%p3 bra L_HSR16_EXIT;\n\
             setp.ge.u32 %p4, %r10, %r1; @%p4 bra L_HSR16_EXIT;\n\
             add.u32 %r12, %r4, %r9;\n\
             mul.lo.u32 %r13, %r12, %r6; add.u32 %r13, %r13, 256; add.u32 %r13, %r13, %r10;\n\
             cvt.u64.u32 %rd4, %r13; shl.b64 %rd4, %rd4, 6; add.u64 %rd4, %rd0, %rd4;\n\
             ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd4 +  0];\n\
             ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd4 + 16];\n\
             ld.global.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd4 + 32];\n\
             ld.global.v4.f32 {%fd0, %fd1, %fd2, %fd3}, [%rd4 + 48];\n\
             add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
             add.rn.f32 %fb0, %fb0, %fb1; add.rn.f32 %fb2, %fb2, %fb3;\n\
             add.rn.f32 %fc0, %fc0, %fc1; add.rn.f32 %fc2, %fc2, %fc3;\n\
             add.rn.f32 %fd0, %fd0, %fd1; add.rn.f32 %fd2, %fd2, %fd3;\n\
             add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fb0, %fb0, %fb2;\n\
             add.rn.f32 %fc0, %fc0, %fc2; add.rn.f32 %fd0, %fd0, %fd2;\n\
             add.rn.f32 %fa0, %fa0, %fb0; add.rn.f32 %fc0, %fc0, %fd0;\n\
             add.rn.f32 %fv0, %fa0, %fc0;\n\
             mul.rn.f32 %fv0, %fv0, %finv;\n\
             mul.rn.f32 %ft0, %fv0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             add.rn.f32 %fv0, %ft0, %ft0;\n\
             mul.lo.u32 %r14, %r12, %r1; add.u32 %r14, %r14, %r10;\n\
             cvt.u64.u32 %rd6, %r14; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd1, %rd6;\n\
             st.global.f32 [%rd6], %fv0;\n\
         L_HSR16_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 2c. sm86_nvfp4_hc_up_gate_mix_from_f16_zstc_bm8_f32
    //     Hoisted K=256 NVFP4 W+S loads + vectorized 2x v4.b32 L2-hot s_d staging (4x fewer loads!).
    //     Grid: (ceil(H/8), ceil(M/8), 1), Block: (128, 1, 1).
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_hc_up_gate_mix_from_f16_zstc_bm8_f32(\n\
             .param .u64 p_in_f16,\n\
             .param .u64 p_w_u8,\n\
             .param .u64 p_s_e4m3,\n\
             .param .f32 p_scale2_up,\n\
             .param .u64 p_xn,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_H,\n\
             .param .u32 p_hc_count\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_d[4096];\n\
             .shared .align 16 .b8 s_mix[1024];\n\
             .reg .pred %p<10>, %p_v;\n\
             .reg .b16  %hsa0, %hsa1;\n\
             .reg .b32  %ma<4>, %mb<4>, %sca, %sca0, %sca1;\n\
             .reg .u32  %r<38>, %rw<8>, %rt<3>;\n\
             .reg .u64  %rd<26>, %rd_sd0;\n\
             .reg .f32  %fa<4>, %fx<4>, %ft<2>, %fsc2, %fxv;\n\
             ld.param.u64 %rd0, [p_in_f16];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.f32 %fsc2, [p_scale2_up];\n\
             ld.param.u64 %rd3, [p_xn];\n\
             ld.param.u64 %rd4, [p_out];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_H]; ld.param.u32 %r12, [p_hc_count];\n\
             mov.u32 %r13, %ctaid.y; shl.b32 %r6, %r13, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_HCU28_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3; add.u32 %r7, %r5, %r3;\n\
             setp.lt.u32 %p_v, %r7, %r11;\n\
             mul.lo.u32 %r18, %r1, %r11; add.u32 %r18, %r18, %r7;\n\
             shl.b32 %r19, %r4, 4;\n\
             cvt.u64.u32 %rd8, %r18; shl.b64 %rd8, %rd8, 7; cvt.u64.u32 %rd9, %r19; add.u64 %rd8, %rd1, %rd8; add.u64 %rd8, %rd8, %rd9;\n\
             shl.b32 %r20, %r4, 1;\n\
             cvt.u64.u32 %rd10, %r18; shl.b64 %rd10, %rd10, 4; cvt.u64.u32 %rd9, %r20; add.u64 %rd10, %rd2, %rd10; add.u64 %rd10, %rd10, %rd9;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.b16 %hsa0, 0; mov.b16 %hsa1, 0;\n\
             @%p_v ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd8 +  0];\n\
             @%p_v ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd8 + 64];\n\
             @%p_v ld.global.nc.b16 %hsa0, [%rd10 + 0];\n\
             @%p_v ld.global.nc.b16 %hsa1, [%rd10 + 8];\n\
             // Vectorized 2x v4.b32 cooperative load of 4 KiB f16 tile into s_d[4096]\n\
             // 8 rows x 16 thr/row: r14=row (0..7), r15=col_blk (0..15, 2 slots of 8B each per half)\n\
             shr.u32 %r14, %r0, 4; and.b32 %r15, %r0, 15;\n\
             shl.b32 %r16, %r13, 12; shl.b32 %r17, %r14, 9; add.u32 %r16, %r16, %r17;\n\
             shl.b32 %r17, %r15, 4; add.u32 %r16, %r16, %r17;\n\
             cvt.u64.u32 %rd5, %r16; add.u64 %rd5, %rd0, %rd5;\n\
             mov.u64 %rd6, s_d; shl.b32 %r23, %r14, 9;\n\
             // Half 0 (slots 2*r15, 2*r15+1)\n\
             ld.global.nc.v4.b32 {%mb0, %mb1, %mb2, %mb3}, [%rd5 +   0];\n\
             shl.b32 %r16, %r15, 1; xor.b32 %r17, %r16, %r14; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r23;\n\
             cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.v2.b32 [%rd7], {%mb0, %mb1};\n\
             add.u32 %r16, %r16, 1; xor.b32 %r17, %r16, %r14; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r23;\n\
             cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.v2.b32 [%rd7], {%mb2, %mb3};\n\
             // Half 1 (slots 32+2*r15, 32+2*r15+1)\n\
             ld.global.nc.v4.b32 {%mb0, %mb1, %mb2, %mb3}, [%rd5 + 256];\n\
             shl.b32 %r16, %r15, 1; add.u32 %r16, %r16, 32; xor.b32 %r17, %r16, %r14; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r23;\n\
             cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.v2.b32 [%rd7], {%mb0, %mb1};\n\
             add.u32 %r16, %r16, 1; xor.b32 %r17, %r16, %r14; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r23;\n\
             cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.v2.b32 [%rd7], {%mb2, %mb3};\n\
             bar.sync 0;\n\
             shl.b32 %r21, %r3, 9; cvt.u64.u32 %rd_sd0, %r21; add.u64 %rd_sd0, %rd6, %rd_sd0;\n\
             shl.b32 %r22, %r4, 3;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n",
    );
    for ch in 0..2usize {
        let hsa = if ch == 0 { "%hsa0" } else { "%hsa1" };
        let w_base = ch * 4;
        let sl_base = ch * 32;
        let _ = writeln!(
            out,
            "    // @E4M3X2_F16X2 {hsa} %sca\n\
             \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;"
        );
        for sub in 0..8usize {
            let w_idx = w_base + (sub >> 1);
            let is_hi = (sub & 1) != 0;
            let wa = format!("%rw{w_idx}");
            let sca = if sub < 4 { "%sca0" } else { "%sca1" };
            let sl_c = sl_base + sub;
            if is_hi {
                let _ = writeln!(
                    out,
                    "    shr.u32 %r36, {wa}, 16;\n\
                     \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};"
                );
            }
            let _ = writeln!(
                out,
                "    add.u32 %r36, %r22, {sl_c}; xor.b32 %r36, %r36, %r3; shl.b32 %r36, %r36, 3;\n\
                 \x20   cvt.u64.u32 %rd12, %r36; add.u64 %rd12, %rd_sd0, %rd12;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd12];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
            );
        }
    }
    out.push_str(
        "    shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p2, %r28, %r24; and.pred %p2, %p2, %p_v;\n\
             shl.b32 %r25, %r11, 2;\n\
             mul.rn.f32 %fa0, %fa0, %fsc2;\n\
             mul.rn.f32 %ft0, %fa0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd14, %r29, %r25; cvt.u64.u32 %rd15, %r18; add.u64 %rd14, %rd14, %rd15;\n\
             shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd3, %rd14;\n\
             mov.f32 %fxv, 0.0; @%p2 ld.global.nc.f32 %fxv, [%rd14];\n\
             mul.rn.f32 %fa0, %ft0, %fxv;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; and.pred %p3, %p3, %p_v;\n\
             mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %ft1, %fa1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1;\n\
             cvt.u64.u32 %rd16, %r25; shl.b64 %rd16, %rd16, 2; add.u64 %rd14, %rd14, %rd16;\n\
             mov.f32 %fxv, 0.0; @%p3 ld.global.nc.f32 %fxv, [%rd14];\n\
             mul.rn.f32 %fa1, %ft1, %fxv;\n\
             mov.u64 %rd18, s_mix;\n\
             shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd19, %r26; add.u64 %rd19, %rd18, %rd19;\n\
             st.shared.v2.f32 [%rd19], {%fa0, %fa1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p4, %r1, 0; @%p4 bra L_HCU28_EXIT;\n\
             cvt.u64.u32 %rd20, %r27; add.u64 %rd20, %rd18, %rd20;\n\
             ld.shared.v2.f32 {%fa0, %fa1}, [%rd20 +   0];\n\
             ld.shared.v2.f32 {%fx0, %fx1}, [%rd20 + 256];\n\
             add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
             ld.shared.v2.f32 {%fx0, %fx1}, [%rd20 + 512];\n\
             ld.shared.v2.f32 {%fx2, %fx3}, [%rd20 + 768];\n\
             add.rn.f32 %fx0, %fx0, %fx2; add.rn.f32 %fx1, %fx1, %fx3;\n\
             add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
             mul.rn.f32 %fa0, %fa0, 0.25; mul.rn.f32 %fa1, %fa1, 0.25;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p2, %r28, %r24; @!%p2 bra L_HCU28_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd21, %r29, %r11; cvt.u64.u32 %rd22, %r7; add.u64 %rd21, %rd21, %rd22;\n\
             shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;\n\
             @%p_v st.global.f32 [%rd21], %fa0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_HCU28_EXIT;\n\
             cvt.u64.u32 %rd22, %r11; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
             @%p_v st.global.f32 [%rd21], %fa1;\n\
         L_HCU28_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 3a. sm86_fp8_rtr_nvfp4_shgu_shs_1tile_gz4_f32
    //     1-tile-per-CTA grid.z=4 fused FP8 Router + NVFP4 Shared Gate/Up + BF16 Scalar (`K=2048`).
    //     Grid: (nr/8 + ish/8 + 1, ceil(M/8), 4) = 388 CTAs (4x occ!), SMEM=8 KiB (s_x shared across G&U!).
    //     Partials layout inside `p_part` (stride S_col = nr + 2*ish + 1):
    //       `p_part[(bz * M + m) * S_col + off]` where rtr=[0..nr), g=[nr..nr+ish), u=[nr+ish..nr+2*ish), sc=nr+2*ish.
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_fp8_rtr_nvfp4_shgu_shs_1tile_gz4_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wr_fp8,\n\
             .param .u64 p_sr_f32,\n\
             .param .u32 p_nr,\n\
             .param .u64 p_wg,\n\
             .param .u64 p_sg,\n\
             .param .u64 p_wu,\n\
             .param .u64 p_su,\n\
             .param .u32 p_ish,\n\
             .param .u64 p_wsc_bf16,\n\
             .param .u64 p_part,\n\
             .param .u32 p_M,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .reg .pred %p<12>, %p_ld;\n\
             .reg .b16  %hsa, %hsb, %hs<2>, %he0, %he1;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1;\n\
             .reg .u32  %r<42>, %rw<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs<2>, %rd_sx0;\n\
             .reg .f32  %fg<4>, %fu<4>, %fs<8>, %fw<8>, %fx<8>, %ft<2>, %fsc_b;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd3, [p_part];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r30, [p_nr]; ld.param.u32 %r31, [p_ish];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_RS28_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r25, %ctaid.z;\n\
             mov.u32 %r32, %ctaid.x;\n\
             shr.u32 %r33, %r30, 3;\n\
             shr.u32 %r38, %r31, 3;\n\
             add.u32 %r39, %r33, %r38;\n\
             // S_col = nr + 2*ish + 1\n\
             shl.b32 %r40, %r31, 1; add.u32 %r40, %r40, %r30; add.u32 %r40, %r40, 1;\n\
             mul.lo.u32 %r41, %r25, %r10;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             setp.lt.u32 %p1, %r32, %r33; @%p1 bra L_RS28_RTR;\n\
             setp.lt.u32 %p2, %r32, %r39; @%p2 bra L_RS28_SHGU;\n\
             bra L_RS28_SCALAR;\n\
         \n\
         L_RS28_RTR:\n\
             ld.param.u64 %rd1, [p_wr_fp8]; ld.param.u64 %rd2, [p_sr_f32];\n\
             shl.b32 %r5, %r32, 3; add.u32 %r7, %r5, %r3; setp.lt.u32 %p9, %r7, %r30;\n\
             // kb128 = bz*4 + warp\n\
             shl.b32 %r14, %r25, 2; add.u32 %r14, %r14, %r1;\n\
             shl.b32 %r9, %r14, 7; shl.b32 %r18, %r4, 5; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd5, %r7, %r12; cvt.u64.u32 %rd8, %r9; add.u64 %rd5, %rd5, %rd8; add.u64 %rd5, %rd1, %rd5;\n\
             shr.u32 %r15, %r12, 7; shr.u32 %r13, %r7, 7;\n\
             mul.lo.u32 %r16, %r13, %r15; add.u32 %r16, %r16, %r14;\n\
             cvt.u64.u32 %rd6, %r16; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.f32 %fsc_b, 0.0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd5 +  0];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd5 + 16];\n\
             @%p9 ld.global.nc.f32 %fsc_b, [%rd6];\n",
    );
    emit_smem_sx128_setup(&mut out);
    emit_smem_sx128_load(&mut out, "%r25", "cvt.rn.bf16x2.f32");
    out.push_str("    mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n");
    for sub in 0..8usize {
        let _ = writeln!(
            out,
            "    mov.b32 {{%he0, %he1}}, %rw{sub};\n\
             \x20   // @E4M3X2_F16X2 %he0 %ma0\n\
             \x20   // @E4M3X2_F16X2 %he1 %ma2"
        );
        emit_f16x2_to_bf16x2(&mut out, "%ma0", "%ma0");
        emit_f16x2_to_bf16x2(&mut out, "%ma2", "%ma2");
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fg0, %fg1, %fg2, %fg3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fg0, %fg1, %fg2, %fg3}};"
        );
    }
    out.push_str(
        "    mul.rn.f32 %fg0, %fg0, %fsc_b; mul.rn.f32 %fg1, %fg1, %fsc_b;\n\
             bar.sync 0;\n\
             mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v2.f32 [%rd9], {%fg0, %fg1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p3, %r1, 0; @%p3 bra L_RS28_EXIT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v2(&mut out, "%rd10", "%fg0", "%fg1");
    out.push_str(
        "    shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_RS28_EXIT;\n\
             add.u32 %r29, %r6, %r28; add.u32 %r29, %r29, %r41;\n\
             mul.wide.u32 %rd11, %r29, %r40; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fg0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p5, %r28, %r24; @!%p5 bra L_RS28_EXIT;\n\
             cvt.u64.u32 %rd13, %r40; shl.b64 %rd13, %rd13, 2; add.u64 %rd11, %rd11, %rd13;\n\
             @%p9 st.global.f32 [%rd11], %fg1;\n\
             ret;\n\
         \n\
         L_RS28_SHGU:\n\
             ld.param.u64 %rd1, [p_wg]; ld.param.u64 %rd2, [p_sg];\n\
             ld.param.u64 %rd21, [p_wu]; ld.param.u64 %rd22, [p_su];\n\
             sub.u32 %r5, %r32, %r33; shl.b32 %r5, %r5, 3; add.u32 %r7, %r5, %r3;\n\
             setp.lt.u32 %p9, %r7, %r31;\n\
             shr.u32 %r14, %r12, 1;\n\
             shl.b32 %r9, %r25, 8; shl.b32 %r18, %r1, 6; add.u32 %r9, %r9, %r18; shl.b32 %r18, %r4, 4; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd14, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd14, %rd14, %rd8;\n\
             add.u64 %rd5, %rd1, %rd14; add.u64 %rd25, %rd21, %rd14;\n\
             shr.u32 %r13, %r12, 4;\n\
             shl.b32 %r16, %r25, 5; shl.b32 %r18, %r1, 3; add.u32 %r16, %r16, %r18; shl.b32 %r18, %r4, 1; add.u32 %r16, %r16, %r18;\n\
             mul.wide.u32 %rd15, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd15, %rd15, %rd8;\n\
             add.u64 %rd6, %rd2, %rd15; add.u64 %rd20, %rd22, %rd15;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd5];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd25];\n\
             @%p9 ld.global.nc.b16 %hsa, [%rd6];\n\
             @%p9 ld.global.nc.b16 %hsb, [%rd20];\n",
    );
    emit_smem_sx128_setup(&mut out);
    emit_smem_sx128_load(&mut out, "%r25", "cvt.rn.f16x2.f32");
    out.push_str(
        "    mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
             mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;\n",
    );
    emit_smem_bn8_substeps(&mut out, 0, "%hsa", "{%fg0, %fg1, %fg2, %fg3}");
    emit_smem_bn8_substeps(&mut out, 4, "%hsb", "{%fu0, %fu1, %fu2, %fu3}");
    out.push_str(
        "    bar.sync 0;\n\
             mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v2.f32 [%rd9 +    0], {%fg0, %fg1};\n\
             st.shared.v2.f32 [%rd9 + 1024], {%fu0, %fu1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p3, %r1, 0; @%p3 bra L_RS28_EXIT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v2(&mut out, "%rd10", "%fg0", "%fg1");
    out.push_str("    add.u64 %rd10, %rd10, 1024;\n");
    emit_sk4_tree_reduce_v2(&mut out, "%rd10", "%fu0", "%fu1");
    out.push_str(
        "    shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_RS28_EXIT;\n\
             add.u32 %r29, %r6, %r28; add.u32 %r29, %r29, %r41;\n\
             add.u32 %r18, %r30, %r7;\n\
             mul.wide.u32 %rd11, %r29, %r40; cvt.u64.u32 %rd12, %r18; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             cvt.u64.u32 %rd14, %r31; shl.b64 %rd14, %rd14, 2;\n\
             add.u64 %rd15, %rd11, %rd14;\n\
             @%p9 st.global.f32 [%rd11], %fg0;\n\
             @%p9 st.global.f32 [%rd15], %fu0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p5, %r28, %r24; @!%p5 bra L_RS28_EXIT;\n\
             cvt.u64.u32 %rd13, %r40; shl.b64 %rd13, %rd13, 2;\n\
             add.u64 %rd11, %rd11, %rd13; add.u64 %rd15, %rd15, %rd13;\n\
             @%p9 st.global.f32 [%rd11], %fg1;\n\
             @%p9 st.global.f32 [%rd15], %fu1;\n\
             ret;\n\
         \n\
         L_RS28_SCALAR:\n\
             ld.param.u64 %rd4, [p_wsc_bf16];\n\
             setp.eq.u64 %p0, %rd4, 0; @%p0 bra L_RS28_EXIT;\n\
             // 128 threads x 4 bf16 = 512 elems for tile bz\n\
             shl.b32 %r18, %r25, 9; shl.b32 %r19, %r0, 2; add.u32 %r18, %r18, %r19;\n\
             cvt.u64.u32 %rd14, %r18; shl.b64 %rd15, %rd14, 1; add.u64 %rd15, %rd4, %rd15;\n\
             ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd15];\n\
             shl.b32 %r26, %rw0, 16; mov.b32 %fw0, %r26; and.b32 %r26, %rw0, 0xFFFF0000; mov.b32 %fw1, %r26;\n\
             shl.b32 %r26, %rw1, 16; mov.b32 %fw2, %r26; and.b32 %r26, %rw1, 0xFFFF0000; mov.b32 %fw3, %r26;\n\
             cvt.u64.u32 %rd16, %r12; shl.b64 %rd16, %rd16, 2;\n\
             mul.wide.u32 %rd7, %r6, %r12; add.u64 %rd7, %rd7, %rd14; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n",
    );
    for r in 0..8usize {
        let _ = writeln!(out, "    mov.f32 %fs{r}, 0.0;");
    }
    for r in 0..8usize {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p2, {r}, %r24; @!%p2 bra L_RS28_SCRED;");
            out.push_str("    add.u64 %rd7, %rd7, %rd16;\n");
        }
        let _ = writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd7];\n\
             \x20   fma.rn.f32 %fs{r}, %fw0, %fx0, %fs{r}; fma.rn.f32 %fs{r}, %fw1, %fx1, %fs{r};\n\
             \x20   fma.rn.f32 %fs{r}, %fw2, %fx2, %fs{r}; fma.rn.f32 %fs{r}, %fw3, %fx3, %fs{r};"
        );
    }
    out.push_str("L_RS28_SCRED:\n    mov.u64 %rd8, s_x; setp.eq.u32 %p3, %r2, 0;\n");
    for r in 0..8usize {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p2, {r}, %r24; @!%p2 bra L_RS28_SCSYNC;");
        }
        emit_warp_reduce_f32(&mut out, &format!("%fs{r}"));
        let base = r * 4;
        let _ = writeln!(
            out,
            "    add.u32 %r26, %r1, {base}; cvt.u64.u32 %rd9, %r26; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd8, %rd9;\n\
             \x20   @%p3 st.shared.f32 [%rd9], %fs{r};"
        );
    }
    out.push_str(
        "L_RS28_SCSYNC:\n\
             bar.sync 0;\n\
             setp.ge.u32 %p4, %r0, %r24; @%p4 bra L_RS28_EXIT;\n\
             shl.b32 %r26, %r0, 4; cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9];\n\
             add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;\n\
             add.u32 %r29, %r6, %r0; add.u32 %r29, %r29, %r41;\n\
             sub.u32 %r18, %r40, 1;\n\
             mul.wide.u32 %rd11, %r29, %r40; cvt.u64.u32 %rd12, %r18; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             st.global.f32 [%rd11], %fx0;\n\
         L_RS28_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 3b. sm86_rtr_shgu_sk4_reduce_swiglu_f32
    //     Deterministic 4-way binary tree reduce + SwiGLU + scalar sigmoid (`M=1..64` 0-ULP!).
    //     Grid: (nr/32 + ish/32 + has_sc, M, 1), Block: (32, 1, 1).
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_rtr_shgu_sk4_reduce_swiglu_f32(\n\
             .param .u64 p_part,\n\
             .param .u64 p_outr,\n\
             .param .u32 p_nr,\n\
             .param .f32 p_s2g,\n\
             .param .f32 p_s2u,\n\
             .param .u64 p_outsh,\n\
             .param .u32 p_ish,\n\
             .param .u64 p_outsc,\n\
             .param .u32 p_M\n\
         )\n\
         {\n\
             .reg .pred %p<6>;\n\
             .reg .u32  %r<14>;\n\
             .reg .u64  %rd<12>;\n\
             .reg .f32  %fg<4>, %fu<4>, %ft0, %fsg, %fsu;\n\
             ld.param.u64 %rd0, [p_part];\n\
             ld.param.u64 %rd1, [p_outr];\n\
             ld.param.u32 %r1, [p_nr];\n\
             ld.param.f32 %fsg, [p_s2g]; ld.param.f32 %fsu, [p_s2u];\n\
             ld.param.u64 %rd2, [p_outsh];\n\
             ld.param.u32 %r2, [p_ish];\n\
             ld.param.u64 %rd3, [p_outsc];\n\
             ld.param.u32 %r0, [p_M];\n\
             mov.u32 %r3, %ctaid.y; setp.ge.u32 %p0, %r3, %r0; @%p0 bra L_RSR_EXIT;\n\
             mov.u32 %r4, %ctaid.x; mov.u32 %r5, %tid.x;\n\
             shr.u32 %r6, %r1, 5; shr.u32 %r7, %r2, 5; add.u32 %r8, %r6, %r7;\n\
             shl.b32 %r9, %r2, 1; add.u32 %r9, %r9, %r1; add.u32 %r9, %r9, 1;\n\
             mul.wide.u32 %rd4, %r0, %r9; shl.b64 %rd4, %rd4, 2;\n\
             mul.wide.u32 %rd5, %r3, %r9; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd0, %rd5;\n\
             setp.lt.u32 %p1, %r4, %r6; @%p1 bra L_RSR_RTR;\n\
             setp.lt.u32 %p2, %r4, %r8; @%p2 bra L_RSR_SH;\n\
             // Scalar CTA\n\
             setp.ne.u32 %p3, %r5, 0; @%p3 bra L_RSR_EXIT;\n\
             setp.eq.u64 %p4, %rd3, 0; @%p4 bra L_RSR_EXIT;\n\
             sub.u32 %r10, %r9, 1; cvt.u64.u32 %rd6, %r10; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd5, %rd6;\n\
             ld.global.f32 %fg0, [%rd6]; add.u64 %rd6, %rd6, %rd4;\n\
             ld.global.f32 %fg1, [%rd6]; add.u64 %rd6, %rd6, %rd4;\n\
             ld.global.f32 %fg2, [%rd6]; add.u64 %rd6, %rd6, %rd4;\n\
             ld.global.f32 %fg3, [%rd6];\n\
             add.rn.f32 %fg0, %fg0, %fg1; add.rn.f32 %fg2, %fg2, %fg3; add.rn.f32 %fg0, %fg0, %fg2;\n\
             mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0;\n\
             cvt.u64.u32 %rd7, %r3; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd3, %rd7;\n\
             st.global.f32 [%rd7], %ft0;\n\
             ret;\n\
         L_RSR_RTR:\n\
             shl.b32 %r10, %r4, 5; add.u32 %r10, %r10, %r5;\n\
             setp.ge.u32 %p3, %r10, %r1; @%p3 bra L_RSR_EXIT;\n\
             cvt.u64.u32 %rd6, %r10; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd5, %rd6;\n\
             ld.global.f32 %fg0, [%rd6]; add.u64 %rd6, %rd6, %rd4;\n\
             ld.global.f32 %fg1, [%rd6]; add.u64 %rd6, %rd6, %rd4;\n\
             ld.global.f32 %fg2, [%rd6]; add.u64 %rd6, %rd6, %rd4;\n\
             ld.global.f32 %fg3, [%rd6];\n\
             add.rn.f32 %fg0, %fg0, %fg1; add.rn.f32 %fg2, %fg2, %fg3; add.rn.f32 %fg0, %fg0, %fg2;\n\
             mul.wide.u32 %rd7, %r3, %r1; cvt.u64.u32 %rd8, %r10; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd1, %rd7;\n\
             st.global.f32 [%rd7], %fg0;\n\
             ret;\n\
         L_RSR_SH:\n\
             sub.u32 %r10, %r4, %r6; shl.b32 %r10, %r10, 5; add.u32 %r10, %r10, %r5;\n\
             setp.ge.u32 %p3, %r10, %r2; @%p3 bra L_RSR_EXIT;\n\
             add.u32 %r11, %r1, %r10;\n\
             cvt.u64.u32 %rd6, %r11; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd5, %rd6;\n\
             cvt.u64.u32 %rd9, %r2; shl.b64 %rd9, %rd9, 2; add.u64 %rd10, %rd6, %rd9;\n\
             ld.global.f32 %fg0, [%rd6];  add.u64 %rd6,  %rd6,  %rd4;\n\
             ld.global.f32 %fg1, [%rd6];  add.u64 %rd6,  %rd6,  %rd4;\n\
             ld.global.f32 %fg2, [%rd6];  add.u64 %rd6,  %rd6,  %rd4;\n\
             ld.global.f32 %fg3, [%rd6];\n\
             ld.global.f32 %fu0, [%rd10]; add.u64 %rd10, %rd10, %rd4;\n\
             ld.global.f32 %fu1, [%rd10]; add.u64 %rd10, %rd10, %rd4;\n\
             ld.global.f32 %fu2, [%rd10]; add.u64 %rd10, %rd10, %rd4;\n\
             ld.global.f32 %fu3, [%rd10];\n\
             add.rn.f32 %fg0, %fg0, %fg1; add.rn.f32 %fg2, %fg2, %fg3; add.rn.f32 %fg0, %fg0, %fg2;\n\
             add.rn.f32 %fu0, %fu0, %fu1; add.rn.f32 %fu2, %fu2, %fu3; add.rn.f32 %fu0, %fu0, %fu2;\n\
             mul.rn.f32 %fg0, %fg0, %fsg; mul.rn.f32 %fu0, %fu0, %fsu;\n\
             mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0;\n\
             mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;\n\
             mul.wide.u32 %rd7, %r3, %r2; cvt.u64.u32 %rd8, %r10; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd2, %rd7;\n\
             st.global.f32 [%rd7], %fg0;\n\
         L_RSR_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 4. sm86_nvfp4_smem_bn32_multi3_sk4_f32
    //    256-thread (2 warp-quads = BN=32) fused 2/3-matrix decode sharing ONE 8 KiB s_x!
    //    Halves X L2 traffic (49 MB -> 24.5 MB), hoists W+S BEFORE s_x load, 0 extra regs,
    //    8 KiB SMEM (s_x reused as s_red[2][2048]=4096 B), 100% 0-ULP == fast12!
    //    Grid: (t0 + t1 + n2/32, ceil(M/8), 1), Block: (256, 1, 1), n0/n1/n2 % 32 == 0, K % 512 == 0.
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_smem_bn32_multi3_sk4_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w0, .param .u64 p_s0, .param .f32 p_sc0, .param .u64 p_o0, .param .u32 p_n0, .param .u32 p_t0,\n\
             .param .u64 p_w1, .param .u64 p_s1, .param .f32 p_sc1, .param .u64 p_o1, .param .u32 p_n1, .param .u32 p_t1,\n\
             .param .u64 p_w2, .param .u64 p_s2, .param .f32 p_sc2, .param .u64 p_o2, .param .u32 p_n2,\n\
             .param .u32 p_M,  .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .reg .pred %p<12>, %p_ld;\n\
             .reg .b16  %hsa, %hsb;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<42>, %rw<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs0, %rd_sx0;\n\
             .reg .f32  %fa<4>, %fx<8>, %fsc2;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r30, [p_t0]; ld.param.u32 %r31, [p_t1];\n\
             mov.u32 %r32, %ctaid.x;\n\
             setp.lt.u32 %p0, %r32, %r30; @%p0 bra L_M3B32_M0;\n\
             sub.u32 %r32, %r32, %r30;\n\
             setp.lt.u32 %p0, %r32, %r31; @%p0 bra L_M3B32_M1;\n\
             sub.u32 %r32, %r32, %r31;\n\
             ld.param.u64 %rd1, [p_w2]; ld.param.u64 %rd2, [p_s2]; ld.param.f32 %fsc2, [p_sc2]; ld.param.u64 %rd3, [p_o2]; ld.param.u32 %r11, [p_n2];\n\
             bra L_M3B32_SEL;\n\
         L_M3B32_M0:\n\
             ld.param.u64 %rd1, [p_w0]; ld.param.u64 %rd2, [p_s0]; ld.param.f32 %fsc2, [p_sc0]; ld.param.u64 %rd3, [p_o0]; ld.param.u32 %r11, [p_n0];\n\
             bra L_M3B32_SEL;\n\
         L_M3B32_M1:\n\
             ld.param.u64 %rd1, [p_w1]; ld.param.u64 %rd2, [p_s1]; ld.param.f32 %fsc2, [p_sc1]; ld.param.u64 %rd3, [p_o1]; ld.param.u32 %r11, [p_n1];\n\
         L_M3B32_SEL:\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r33, %r0, 7;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r1, %r1, 3;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             // n_base = ctaid.x * 32 + quad * 16\n\
             shl.b32 %r5, %r32, 5; shl.b32 %r38, %r33, 4; add.u32 %r5, %r5, %r38;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_M3B32_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;\n\
             shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             mul.wide.u32 %rd6, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             shl.b32 %r17, %r13, 3; cvt.u64.u32 %rd17, %r17;\n\
             shl.b32 %r18, %r1, 6; cvt.u64.u32 %rd8, %r18; add.u64 %rd5, %rd5, %rd8;\n\
             shl.b32 %r18, %r1, 3; cvt.u64.u32 %rd8, %r18; add.u64 %rd6, %rd6, %rd8;\n",
    );
    emit_smem_sx256_setup(&mut out);
    out.push_str(
        "    shr.u32 %r15, %r12, 9;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.u32 %r25, 0;\n\
         L_M3B32_KB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_M3B32_RED;\n\
             // Hoist W + S global loads BEFORE 4-load s_x staging!\n\
             shl.b32 %r28, %r25, 8; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             add.u64 %rd20, %rd20, %rd16;\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
             shl.b32 %r28, %r25, 5; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9  ld.global.nc.b16 %hsa, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd17;\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd19];\n",
    );
    emit_smem_sx256_load(&mut out, "%r25");
    emit_smem_bn16_substeps(&mut out, "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r25, %r25, 1;\n\
             bra L_M3B32_KB;\n\
         L_M3B32_RED:\n\
             mov.u64 %rd8, s_x;\n\
             // quad 0 uses [0..2048), quad 1 uses [2048..4096)\n\
             shl.b32 %r26, %r33, 11; shl.b32 %r38, %r1, 9; add.u32 %r26, %r26, %r38;\n\
             shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_M3B32_EXIT;\n\
             shl.b32 %r38, %r33, 11; add.u32 %r38, %r38, %r27;\n\
             cvt.u64.u32 %rd10, %r38; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_M3B32_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_M3B32_EXIT;\n\
             cvt.u64.u32 %rd13, %r11; shl.b64 %rd13, %rd13, 2; add.u64 %rd11, %rd11, %rd13;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa3;\n\
         L_M3B32_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 5. sm86_nvfp4_hc_down_inj_bn16_sk16_f32 (v3)
    //    BN=16 SK=16 fused NVFP4 hc.down + BF16 hc.inject (272 CTAs vs 528 for BN=8:
    //    2x fewer s_x global reads & 2x fewer MMAs; 0-ULP identical to bn8_sk16!).
    //    Grid: (N/16 + (N_inj>0?1:0), ceil(M/8), 16) = (17, ceil(M/8), 16).
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_hc_down_inj_bn16_sk16_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w_u8,\n\
             .param .u64 p_s_e4m3,\n\
             .param .u64 p_w_inj_bf16,\n\
             .param .u64 p_part,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_N_inj,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .reg .pred %p<12>, %p_inj, %p_ld;\n\
             .reg .b16  %hsa, %hsb;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<40>, %rw<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs<2>, %rd_sx0;\n\
             .reg .f32  %fa<4>, %fx<8>;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.u64 %rd4, [p_w_inj_bf16];\n\
             ld.param.u64 %rd3, [p_part];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N];\n\
             ld.param.u32 %r30, [p_N_inj]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_HCD16_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             setp.ge.u32 %p_inj, %r5, %r11;\n\
             mov.u32 %r25, %ctaid.z;\n\
             add.u32 %r33, %r11, %r30;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n",
    );
    emit_smem_sx128_setup(&mut out);
    out.push_str(
        "    @%p_inj bra L_HCD16_INJ;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shr.u32 %r14, %r12, 1;\n\
             shl.b32 %r9, %r25, 8; shl.b32 %r18, %r1, 6; add.u32 %r9, %r9, %r18; shl.b32 %r18, %r4, 4; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd6, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd1, %rd6;\n\
             shl.b32 %r19, %r14, 3; cvt.u64.u32 %rd16, %r19;\n\
             shr.u32 %r13, %r12, 4;\n\
             shl.b32 %r16, %r25, 5; shl.b32 %r18, %r1, 3; add.u32 %r16, %r16, %r18; shl.b32 %r18, %r4, 1; add.u32 %r16, %r16, %r18;\n\
             mul.wide.u32 %rd7, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd2, %rd7;\n\
             shl.b32 %r19, %r13, 3; cvt.u64.u32 %rd17, %r19;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd6];\n\
             add.u64 %rd18, %rd6, %rd16;\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd18];\n\
             @%p9  ld.global.nc.b16 %hsa, [%rd7];\n\
             add.u64 %rd18, %rd7, %rd17;\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd18];\n",
    );
    emit_smem_sx128_load(&mut out, "%r25", "cvt.rn.f16x2.f32");
    emit_smem_bn16_substeps(&mut out, "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    bra L_HCD16_RED;\n\
         L_HCD16_INJ:\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             add.u32 %r7, %r11, %r3; setp.lt.u32 %p9, %r3, %r30; setp.lt.u32 %p10, %r3, 0;\n\
             shl.b32 %r9, %r25, 10; shl.b32 %r18, %r1, 8; add.u32 %r9, %r9, %r18; shl.b32 %r18, %r4, 6; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd6, %r3, %r12; shl.b64 %rd6, %rd6, 1; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd4, %rd6;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd6 +  0];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd6 + 16];\n",
    );
    emit_smem_sx128_load(&mut out, "%r25", "cvt.rn.bf16x2.f32");
    for loc in 0..4usize {
        let r_lo = loc * 2;
        let r_hi = r_lo + 1;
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
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd6 + 32];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd6 + 48];\n",
    );
    for loc in 0..4usize {
        let sub = 4 + loc;
        let r_lo = loc * 2;
        let r_hi = r_lo + 1;
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    out.push_str(
        "L_HCD16_RED:\n\
             bar.sync 0;\n\
             mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_HCD16_EXIT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_HCD16_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 4; cvt.u64.u32 %rd12, %r25; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +   0], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 512], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_HCD16_EXIT;\n\
             cvt.u64.u32 %rd13, %r33; shl.b64 %rd13, %rd13, 6; add.u64 %rd11, %rd11, %rd13;\n\
             @%p9  st.global.f32 [%rd11 +   0], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 512], %fa3;\n\
         L_HCD16_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 6. sm86_nvfp4_moe_ptrtbl_zstc_down_bn64_f32 (v3, I==512 fast path)
    //    4x fewer CTAs (grid=(H/64, grid_y, 1)), hoists act_in (%xb0..15) ONCE
    //    across all 4 BN=16 tiles, ONE bar.sync 0, ALL 4 warps reduce & write
    //    their own 16-col tile in parallel! <= 56 regs (66.7% occ), 0-ULP == fast19!
    // ========================================================================
    let emit_moe_xb_substeps = |out: &mut String, acc: &str| {
        for sub in 0..8usize {
            let wa = format!("%rw{}", sub >> 1);
            let wb = format!("%rw{}", 4 + (sub >> 1));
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
    };

    out.push_str(
        ".visible .entry sm86_nvfp4_moe_ptrtbl_zstc_down_bn64_f32(\n\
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
         {\n\
             .shared .align 16 .b8 s_red[8192];\n\
             .reg .pred %p<10>, %pr0;\n\
             .reg .b16  %hsa0, %hsa1;\n\
             .reg .b32  %ma<4>, %xb<16>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<40>, %rw<8>, %rt<3>;\n\
             .reg .u64  %rd<24>;\n\
             .reg .f32  %fa<4>, %fx<8>, %fsc2, %fw;\n\
             ld.param.u64 %rd0,  [p_act_in];\n\
             ld.param.u64 %rd1,  [p_slab];\n\
             ld.param.u64 %rd20, [p_ptrs];\n\
             ld.param.u64 %rd2,  [p_scale2];\n\
             ld.param.u64 %rd3,  [p_bucket_pairs];\n\
             ld.param.u64 %rd4,  [p_bucket_wts];\n\
             ld.param.u64 %rd13, [p_bucket_cnt];\n\
             ld.param.u64 %rd17, [p_tmp_out];\n\
             ld.param.u64 %rd18, [p_stride];\n\
             ld.param.u32 %r26,  [p_off_dw]; ld.param.u32 %r27, [p_off_ds];\n\
             ld.param.u32 %r11,  [p_H]; ld.param.u32 %r12, [p_I]; ld.param.u32 %r34, [p_max_m];\n\
             mov.u32 %r35, %ctaid.y; add.u32 %r35, %r35, 256;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r35, [%rd8];\n\
             setp.eq.u32 %p0, %r35, 0xffffffff; @%p0 bra L_MDN28_EXIT;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_MDN28_EXIT;\n\
             setp.ne.u64 %p0, %rd20, 0; @%p0 bra L_MDN28_PTRS;\n\
             cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd18; add.u64 %rd8, %rd1, %rd8;\n\
             bra L_MDN28_BASE_OK;\n\
         L_MDN28_PTRS:\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd20, %rd8;\n\
             ld.global.nc.u64 %rd8, [%rd8];\n\
             setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_MDN28_EXIT;\n\
         L_MDN28_BASE_OK:\n\
             mul.lo.u32 %r37, %r35, 3;\n\
             cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;\n\
             ld.global.nc.f32 %fsc2, [%rd9 + 8];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;\n\
             add.u32 %r7, %r5, %r3;\n\
             // Output col owned by this warp during parallel reduce: n_base + warp*16 + r3\n\
             shl.b32 %r8, %r1, 4; add.u32 %r8, %r7, %r8;\n\
             // I==512: row_w=256B, kb=warp*64B, r4*16B; row_s=32B, kb=warp*8B, r4*2B\n\
             shl.b32 %r9, %r1, 6; shl.b32 %r16, %r4, 4; add.u32 %r9, %r9, %r16;\n\
             mul.wide.u32 %rd9, %r7, 256; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;\n\
             cvt.u64.u32 %rd5, %r26; add.u64 %rd5, %rd8, %rd5; add.u64 %rd5, %rd5, %rd9;\n\
             shl.b32 %r9, %r1, 3; shl.b32 %r16, %r4, 1; add.u32 %r9, %r9, %r16;\n\
             mul.wide.u32 %rd9, %r7, 32; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;\n\
             cvt.u64.u32 %rd6, %r27; add.u64 %rd6, %rd8, %rd6; add.u64 %rd6, %rd6, %rd9;\n\
             mul.wide.u32 %rd9, %r35, %r34; shl.b64 %rd9, %rd9, 2;\n\
             add.u64 %rd14, %rd3, %rd9; add.u64 %rd15, %rd4, %rd9;\n\
             // Precompute s_red write ptr (%rd21 = s_red + warp*512 + lane*16) and read ptr (%rd22 = s_red + warp*2048 + lane*16)\n\
             mov.u64 %rd19, s_red;\n\
             shl.b32 %r28, %r1, 9; shl.b32 %r29, %r2, 4; add.u32 %r28, %r28, %r29;\n\
             cvt.u64.u32 %rd21, %r28; add.u64 %rd21, %rd19, %rd21;\n\
             shl.b32 %r28, %r1, 11; add.u32 %r28, %r28, %r29;\n\
             cvt.u64.u32 %rd22, %r28; add.u64 %rd22, %rd19, %rd22;\n\
             mov.u32 %r6, 0;\n\
         L_MDN28_T0:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_MDN28_EXIT;\n\
             add.u32 %r17, %r6, %r3; setp.lt.u32 %pr0, %r17, %r10;\n\
             mov.u64 %rd7, %rd0;\n\
             @!%pr0 bra L_MDN28_XLD;\n\
             cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd14, %rd9;\n\
             ld.global.nc.u32 %r17, [%rd9];\n\
             shl.b32 %r18, %r4, 5; shl.b32 %r19, %r1, 7; add.u32 %r18, %r18, %r19;\n\
             mul.wide.u32 %rd7, %r17, 512; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         L_MDN28_XLD:\n\
             mov.b32 %xb0,  0; mov.b32 %xb1,  0; mov.b32 %xb2,  0; mov.b32 %xb3,  0;\n\
             mov.b32 %xb4,  0; mov.b32 %xb5,  0; mov.b32 %xb6,  0; mov.b32 %xb7,  0;\n\
             mov.b32 %xb8,  0; mov.b32 %xb9,  0; mov.b32 %xb10, 0; mov.b32 %xb11, 0;\n\
             mov.b32 %xb12, 0; mov.b32 %xb13, 0; mov.b32 %xb14, 0; mov.b32 %xb15, 0;\n\
             @!%pr0 bra L_MDN28_TILES;\n",
    );
    for sub in 0..8usize {
        let off = sub * 16;
        let (b0, b1) = (sub * 2, sub * 2 + 1);
        let _ = writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd7 + {off}];\n\
             \x20   cvt.rn.f16x2.f32 %xb{b0}, %fx1, %fx0; cvt.rn.f16x2.f32 %xb{b1}, %fx3, %fx2;"
        );
    }
    out.push_str("L_MDN28_TILES:\n");
    for tile in 0..4usize {
        let w0 = tile * 4096;
        let w8 = w0 + 2048;
        let s0 = tile * 512;
        let s8 = s0 + 256;
        let sr = tile * 2048;
        let _ = writeln!(
            out,
            "    ld.global.nc.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd5 + {w0}];\n\
             \x20   ld.global.nc.v4.u32 {{%rw4, %rw5, %rw6, %rw7}}, [%rd5 + {w8}];\n\
             \x20   ld.global.nc.b16 %hsa0, [%rd6 + {s0}];\n\
             \x20   ld.global.nc.b16 %hsa1, [%rd6 + {s8}];\n\
             \x20   // @E4M3X2_F16X2 %hsa0 %sca\n\
             \x20   // @E4M3X2_F16X2 %hsa1 %scb\n\
             \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             \x20   prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n\
             \x20   mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;"
        );
        emit_moe_xb_substeps(&mut out, "{%fa0, %fa1, %fa2, %fa3}");
        let _ = writeln!(
            out,
            "    st.shared.v4.f32 [%rd21 + {sr}], {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    out.push_str("    bar.sync 0;\n");
    emit_sk4_tree_reduce_v4(&mut out, "%rd22", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             shl.b32 %r28, %r4, 1; add.u32 %r28, %r6, %r28;\n\
             setp.lt.u32 %p3, %r28, %r10; @!%p3 bra L_MDN28_NEXT;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2;\n\
             add.u64 %rd12, %rd14, %rd11; ld.global.nc.u32 %r29, [%rd12];\n\
             add.u64 %rd12, %rd15, %rd11; ld.global.nc.f32 %fw,  [%rd12];\n\
             mul.rn.f32 %fa0, %fa0, %fw; mul.rn.f32 %fa2, %fa2, %fw;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fa0;\n\
             st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r10; @!%p4 bra L_MDN28_NEXT;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2;\n\
             add.u64 %rd12, %rd14, %rd11; ld.global.nc.u32 %r29, [%rd12];\n\
             add.u64 %rd12, %rd15, %rd11; ld.global.nc.f32 %fw,  [%rd12];\n\
             mul.rn.f32 %fa1, %fa1, %fw; mul.rn.f32 %fa3, %fa3, %fw;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fa1;\n\
             st.global.f32 [%rd11 + 32], %fa3;\n\
         L_MDN28_NEXT:\n\
             add.u32 %r6, %r6, 8;\n\
             setp.ge.u32 %p7, %r6, %r10; @%p7 bra L_MDN28_EXIT;\n\
             bar.sync 0;\n\
             bra L_MDN28_T0;\n\
         L_MDN28_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 7a & 7b. sm86_nvfp4_moe_ptrtbl_zstc_gu_bn16_lowreg_f32 (m<4)
    //        & sm86_nvfp4_moe_ptrtbl_zstc_gu_bn32_lowreg_f32 (m>=4)
    //    Stages per-thread X in 0-conflict s_x[8192] (0 bar.sync, frees 16 %xb regs!),
    //    cuts %rw<16>->%rw<8> and 8 ptrs->4 ptrs => <= 60 regs (66.7% occ = 2x fast19!).
    //    bn32 reuses s_x across Gate0, Up0, Gate1, Up1 (4x reuse, 2x fewer CTAs,
    //    parallel warp 0+1 epilogue). BOTH 0-ULP bit-identical to fast19!
    // ========================================================================
    let emit_moe_sx_substeps = |out: &mut String, acc: &str| {
        for sub in 0..8usize {
            let wa = format!("%rw{}", sub >> 1);
            let wb = format!("%rw{}", 4 + (sub >> 1));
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
    };

    for (kname, tag, bn_shift, ntiles) in [
        ("sm86_nvfp4_moe_ptrtbl_zstc_gu_bn16_lowreg_f32", "G16", 4usize, 1usize),
        ("sm86_nvfp4_moe_ptrtbl_zstc_gu_bn32_lowreg_f32", "G32", 5usize, 2usize),
    ] {
        let acc_decl = if ntiles == 1 {
            ".reg .f32  %fg<4>, %fu<4>, %fx<8>, %ft<4>, %fgsc2, %fusc2;"
        } else {
            ".reg .f32  %fg<8>, %fu<8>, %fx<8>, %ft<4>, %fgsc2, %fusc2;"
        };
        let _ = writeln!(
            out,
            ".visible .entry {kname}(\n\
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
             {{\n\
                 .shared .align 16 .b8 s_x[8192];\n\
                 .reg .pred %p<10>, %pr0;\n\
                 .reg .b16  %hs0, %hs1;\n\
                 .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
                 .reg .u32  %r<40>, %rw<8>, %rt<3>, %r_sxp;\n\
                 .reg .u64  %rd<28>, %rd_w8, %rd_s8;\n\
                 {acc_decl}\n\
                 ld.param.u64 %rd0,  [p_x];\n\
                 ld.param.u64 %rd1,  [p_slab];\n\
                 ld.param.u64 %rd20, [p_ptrs];\n\
                 ld.param.u64 %rd2,  [p_scale2];\n\
                 ld.param.u64 %rd3,  [p_bucket_pairs];\n\
                 ld.param.u64 %rd13, [p_bucket_cnt];\n\
                 ld.param.u64 %rd17, [p_act_out];\n\
                 ld.param.u64 %rd18, [p_stride];\n\
                 ld.param.u32 %r26,  [p_off_gw]; ld.param.u32 %r27, [p_off_gs];\n\
                 ld.param.u32 %r32,  [p_off_uw]; ld.param.u32 %r33, [p_off_us];\n\
                 ld.param.u32 %r12,  [p_H]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r34, [p_max_m];\n\
                 mov.u32 %r35, %ctaid.y; add.u32 %r35, %r35, 256;\n\
                 cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
                 ld.global.nc.u32 %r35, [%rd8];\n\
                 setp.eq.u32 %p0, %r35, 0xffffffff; @%p0 bra L_M{tag}_EXIT;\n\
                 cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
                 ld.global.nc.u32 %r10, [%rd8];\n\
                 setp.eq.u32 %p0, %r10, 0; @%p0 bra L_M{tag}_EXIT;\n\
                 setp.ne.u64 %p0, %rd20, 0; @%p0 bra L_M{tag}_PTRS;\n\
                 cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd18; add.u64 %rd8, %rd1, %rd8;\n\
                 bra L_M{tag}_BASE_OK;\n\
             L_M{tag}_PTRS:\n\
                 cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd20, %rd8;\n\
                 ld.global.nc.u64 %rd8, [%rd8];\n\
                 setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_M{tag}_EXIT;\n\
             L_M{tag}_BASE_OK:\n\
                 mul.lo.u32 %r37, %r35, 3;\n\
                 cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;\n\
                 ld.global.nc.f32 %fgsc2, [%rd9 + 0];\n\
                 ld.global.nc.f32 %fusc2, [%rd9 + 4];\n\
                 mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
                 shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
                 mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, {bn_shift};\n\
                 add.u32 %r7, %r5, %r3;\n\
                 shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
                 shl.b32 %r16, %r14, 3; cvt.u64.u32 %rd_w8, %r16;\n\
                 mul.wide.u32 %rd9, %r7, %r14; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;\n\
                 cvt.u64.u32 %rd5,  %r26; add.u64 %rd5,  %rd8, %rd5;  add.u64 %rd5,  %rd5,  %rd9;\n\
                 cvt.u64.u32 %rd26, %r32; add.u64 %rd26, %rd8, %rd26; add.u64 %rd26, %rd26, %rd9;\n\
                 shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
                 shl.b32 %r19, %r13, 3; cvt.u64.u32 %rd_s8, %r19;\n\
                 mul.wide.u32 %rd9, %r7, %r13; cvt.u64.u32 %rd10, %r16; add.u64 %rd9, %rd9, %rd10;\n\
                 cvt.u64.u32 %rd6,  %r27; add.u64 %rd6,  %rd8, %rd6;  add.u64 %rd6,  %rd6,  %rd9;\n\
                 cvt.u64.u32 %rd27, %r33; add.u64 %rd27, %rd8, %rd27; add.u64 %rd27, %rd27, %rd9;\n\
                 mul.wide.u32 %rd9, %r35, %r34; shl.b64 %rd9, %rd9, 2; add.u64 %rd14, %rd3, %rd9;\n\
                 mov.u32 %r_sxp, s_x;\n\
                 shl.b32 %r16, %r1, 11; add.u32 %r_sxp, %r_sxp, %r16;\n\
                 shl.b32 %r16, %r2, 3;  add.u32 %r_sxp, %r_sxp, %r16;\n\
                 shr.u32 %r15, %r12, 7;\n\
                 mov.u32 %r6, 0;\n\
             L_M{tag}_T0:\n\
                 setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_M{tag}_EXIT;\n\
                 add.u32 %r17, %r6, %r3; setp.lt.u32 %pr0, %r17, %r10;\n\
                 mov.u64 %rd7, %rd0;\n\
                 @!%pr0 bra L_M{tag}_XP_OK;\n\
                 cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd14, %rd9;\n\
                 ld.global.nc.u32 %r17, [%rd9]; shr.u32 %r17, %r17, 3;\n\
                 mul.wide.u32 %rd7, %r17, %r12; shl.b32 %r18, %r4, 5; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;\n\
                 shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             L_M{tag}_XP_OK:\n\
                 mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
                 mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;"
        );
        if ntiles == 2 {
            out.push_str(
                "    mov.f32 %fg4, 0.0; mov.f32 %fg5, 0.0; mov.f32 %fg6, 0.0; mov.f32 %fg7, 0.0;\n\
                     mov.f32 %fu4, 0.0; mov.f32 %fu5, 0.0; mov.f32 %fu6, 0.0; mov.f32 %fu7, 0.0;\n",
            );
        }
        let _ = writeln!(
            out,
            "    mov.u32 %r25, %r1;\n\
             L_M{tag}_KB:\n\
                 setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_M{tag}_RED;\n\
                 cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;"
        );
        for sub in 0..8usize {
            let off = sub * 16;
            let sx_off = sub * 256;
            let _ = writeln!(
                out,
                "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
                 \x20   @%pr0 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {off}];\n\
                 \x20   @%pr0 cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; @%pr0 cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
                 \x20   st.shared.v2.b32 [%r_sxp + {sx_off}], {{%mb0, %mb1}};"
            );
        }
        // Compute Gate & Up for tile 0 (and tile 1 if bn32)
        for t in 0..ntiles {
            let fg_acc = if t == 0 { "{%fg0, %fg1, %fg2, %fg3}" } else { "{%fg4, %fg5, %fg6, %fg7}" };
            let fu_acc = if t == 0 { "{%fu0, %fu1, %fu2, %fu3}" } else { "{%fu4, %fu5, %fu6, %fu7}" };
            let _ = writeln!(
                out,
                "    shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd21, %r28; add.u64 %rd19, %rd5, %rd21;"
            );
            if t == 1 {
                out.push_str("    add.u64 %rd19, %rd19, %rd_w8; add.u64 %rd19, %rd19, %rd_w8;\n");
            }
            out.push_str(
                "    ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd19];\n\
                     add.u64 %rd19, %rd19, %rd_w8;\n\
                     ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];\n\
                     shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd22, %r28; add.u64 %rd19, %rd6, %rd22;\n",
            );
            if t == 1 {
                out.push_str("    add.u64 %rd19, %rd19, %rd_s8; add.u64 %rd19, %rd19, %rd_s8;\n");
            }
            out.push_str(
                "    ld.global.nc.b16 %hs0, [%rd19];\n\
                     add.u64 %rd19, %rd19, %rd_s8;\n\
                     ld.global.nc.b16 %hs1, [%rd19];\n\
                     // @E4M3X2_F16X2 %hs0 %sca\n\
                     // @E4M3X2_F16X2 %hs1 %scb\n\
                     prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
                     prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
            );
            emit_moe_sx_substeps(&mut out, fg_acc);
            out.push_str("    add.u64 %rd19, %rd26, %rd21;\n");
            if t == 1 {
                out.push_str("    add.u64 %rd19, %rd19, %rd_w8; add.u64 %rd19, %rd19, %rd_w8;\n");
            }
            out.push_str(
                "    ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd19];\n\
                     add.u64 %rd19, %rd19, %rd_w8;\n\
                     ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];\n\
                     add.u64 %rd19, %rd27, %rd22;\n",
            );
            if t == 1 {
                out.push_str("    add.u64 %rd19, %rd19, %rd_s8; add.u64 %rd19, %rd19, %rd_s8;\n");
            }
            out.push_str(
                "    ld.global.nc.b16 %hs0, [%rd19];\n\
                     add.u64 %rd19, %rd19, %rd_s8;\n\
                     ld.global.nc.b16 %hs1, [%rd19];\n\
                     // @E4M3X2_F16X2 %hs0 %sca\n\
                     // @E4M3X2_F16X2 %hs1 %scb\n\
                     prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
                     prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
            );
            emit_moe_sx_substeps(&mut out, fu_acc);
        }
        let _ = writeln!(
            out,
            "    add.u32 %r25, %r25, 4;\n\
                 bra L_M{tag}_KB;\n\
             L_M{tag}_RED:\n\
                 bar.sync 0;\n\
                 mov.u64 %rd8, s_x;\n\
                 shl.b32 %r28, %r1, 9; shl.b32 %r29, %r2, 4; add.u32 %r28, %r28, %r29;\n\
                 cvt.u64.u32 %rd9, %r28; add.u64 %rd9, %rd8, %rd9;\n\
                 st.shared.v4.f32 [%rd9 +    0], {{%fg0, %fg1, %fg2, %fg3}};\n\
                 st.shared.v4.f32 [%rd9 + 2048], {{%fu0, %fu1, %fu2, %fu3}};"
        );
        if ntiles == 2 {
            out.push_str(
                "    st.shared.v4.f32 [%rd9 + 4096], {%fg4, %fg5, %fg6, %fg7};\n\
                     st.shared.v4.f32 [%rd9 + 6144], {%fu4, %fu5, %fu6, %fu7};\n",
            );
        }
        if ntiles == 1 {
            let _ = writeln!(
                out,
                "    bar.sync 0;\n\
                     setp.ne.u32 %p2, %r1, 0; @%p2 bra L_M{tag}_NEXT;\n\
                     cvt.u64.u32 %rd10, %r29; add.u64 %rd10, %rd8, %rd10;\n\
                     mov.u32 %r8, %r7;"
            );
        } else {
            let _ = writeln!(
                out,
                "    bar.sync 0;\n\
                     setp.ge.u32 %p2, %r1, 2; @%p2 bra L_M{tag}_NEXT;\n\
                     shl.b32 %r38, %r1, 12; add.u32 %r38, %r38, %r29;\n\
                     cvt.u64.u32 %rd10, %r38; add.u64 %rd10, %rd8, %rd10;\n\
                     shl.b32 %r38, %r1, 4; add.u32 %r8, %r7, %r38;"
            );
        }
        emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fg0", "%fg1", "%fg2", "%fg3");
        out.push_str(
            "    mul.rn.f32 %fg0, %fg0, %fgsc2; mul.rn.f32 %fg1, %fg1, %fgsc2;\n\
                 mul.rn.f32 %fg2, %fg2, %fgsc2; mul.rn.f32 %fg3, %fg3, %fgsc2;\n\
                 add.u64 %rd10, %rd10, 2048;\n",
        );
        emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fu0", "%fu1", "%fu2", "%fu3");
        let _ = writeln!(
            out,
            "    mul.rn.f32 %fu0, %fu0, %fusc2; mul.rn.f32 %fu1, %fu1, %fusc2;\n\
                 mul.rn.f32 %fu2, %fu2, %fusc2; mul.rn.f32 %fu3, %fu3, %fusc2;\n\
                 mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;\n\
                 mul.rn.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fg1, %fg1, %ft1; mul.rn.f32 %fg1, %fg1, %fu1;\n\
                 mul.rn.f32 %ft2, %fg2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 %fg2, %fg2, %ft2; mul.rn.f32 %fg2, %fg2, %fu2;\n\
                 mul.rn.f32 %ft3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 %fg3, %fg3, %ft3; mul.rn.f32 %fg3, %fg3, %fu3;\n\
                 shl.b32 %r28, %r4, 1; add.u32 %r28, %r6, %r28;\n\
                 setp.lt.u32 %p3, %r28, %r10; @!%p3 bra L_M{tag}_NEXT;\n\
                 cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;\n\
                 ld.global.nc.u32 %r29, [%rd11];\n\
                 mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
                 shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
                 st.global.f32 [%rd11 +  0], %fg0;\n\
                 st.global.f32 [%rd11 + 32], %fg2;\n\
                 add.u32 %r28, %r28, 1;\n\
                 setp.lt.u32 %p4, %r28, %r10; @!%p4 bra L_M{tag}_NEXT;\n\
                 cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;\n\
                 ld.global.nc.u32 %r29, [%rd11];\n\
                 mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
                 shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
                 st.global.f32 [%rd11 +  0], %fg1;\n\
                 st.global.f32 [%rd11 + 32], %fg3;\n\
             L_M{tag}_NEXT:\n\
                 add.u32 %r6, %r6, 8;\n\
                 setp.ge.u32 %p7, %r6, %r10; @%p7 bra L_M{tag}_EXIT;\n\
                 bar.sync 0;\n\
                 bra L_M{tag}_T0;\n\
             L_M{tag}_EXIT:\n\
                 ret;\n}}\n\n"
        );
    }

    // ========================================================================
    // 8a, 8b, 8c. High-Accuracy Pre-Unpacked S8-g64 Prefill Family (v3)
    //    Reuses existing sm86_f32_to_s8_g64_vec (fast18) for activations!
    //    Unpacks NVFP4 g16 -> S8 g64 at full [-127, 127] weight resolution
    //    (12x finer than s8tc_v2 q in 0..10; 2x finer group than s8_g128),
    //    then runs BK=128 double-buffered cp.async + ldmatrix.x4 + 2-half g64
    //    m16n8k32 INT8-TC with ZERO inner-loop SWAR unpacking!
    // ========================================================================
    let ws_mul_hex = format!("0f{:08X}", (6.0f32 / 127.0f32).to_bits());
    let inv_half_mul_hex = format!("0f{:08X}", (127.0f32 / 12.0f32).to_bits());
    let emit_unpack_8nib_to_2s8x4 = |out: &mut String, w_reg: &str, sc_reg: &str, dst0: &str, dst1: &str| {
        for (half, dst) in [(0usize, dst0), (1usize, dst1)] {
            if half == 0 {
                let _ = writeln!(out, "    and.b32 %r_hw, {w_reg}, 0xffff;");
            } else {
                let _ = writeln!(out, "    shr.u32 %r_hw, {w_reg}, 16;");
            }
            let _ = writeln!(
                out,
                "    and.b32 %r_hm, %r_hw, 0x7777;\n\
                 \x20   prmt.b32 %r_hm, %rc_m0, %rc_m1, %r_hm;\n\
                 \x20   and.b32 %r_t0, %r_hm, 0xff; cvt.rn.f32.u32 %fv0, %r_t0;\n\
                 \x20   bfe.u32 %r_t1, %r_hm,  8, 8; cvt.rn.f32.u32 %fv1, %r_t1;\n\
                 \x20   bfe.u32 %r_t2, %r_hm, 16, 8; cvt.rn.f32.u32 %fv2, %r_t2;\n\
                 \x20   shr.u32 %r_t3, %r_hm, 24;    cvt.rn.f32.u32 %fv3, %r_t3;\n\
                 \x20   and.b32 %r_t0, %r_hw, 0x0008; shl.b32 %r_t0, %r_t0, 28; mov.b32 %r_b0, %fv0; xor.b32 %r_b0, %r_b0, %r_t0; mov.b32 %fv0, %r_b0;\n\
                 \x20   and.b32 %r_t1, %r_hw, 0x0080; shl.b32 %r_t1, %r_t1, 24; mov.b32 %r_b0, %fv1; xor.b32 %r_b0, %r_b0, %r_t1; mov.b32 %fv1, %r_b0;\n\
                 \x20   and.b32 %r_t2, %r_hw, 0x0800; shl.b32 %r_t2, %r_t2, 20; mov.b32 %r_b0, %fv2; xor.b32 %r_b0, %r_b0, %r_t2; mov.b32 %fv2, %r_b0;\n\
                 \x20   and.b32 %r_t3, %r_hw, 0x8000; shl.b32 %r_t3, %r_t3, 16; mov.b32 %r_b0, %fv3; xor.b32 %r_b0, %r_b0, %r_t3; mov.b32 %fv3, %r_b0;\n\
                 \x20   mul.rn.f32 %fv0, %fv0, {sc_reg}; mul.rn.f32 %fv1, %fv1, {sc_reg};\n\
                 \x20   mul.rn.f32 %fv2, %fv2, {sc_reg}; mul.rn.f32 %fv3, %fv3, {sc_reg};\n\
                 \x20   cvt.rni.s32.f32 %i0, %fv0; max.s32 %i0, %i0, -127; min.s32 %i0, %i0, 127;\n\
                 \x20   cvt.rni.s32.f32 %i1, %fv1; max.s32 %i1, %i1, -127; min.s32 %i1, %i1, 127;\n\
                 \x20   cvt.rni.s32.f32 %i2, %fv2; max.s32 %i2, %i2, -127; min.s32 %i2, %i2, 127;\n\
                 \x20   cvt.rni.s32.f32 %i3, %fv3; max.s32 %i3, %i3, -127; min.s32 %i3, %i3, 127;\n\
                 \x20   and.b32 {dst}, %i0, 0xff;\n\
                 \x20   and.b32 %r_t1, %i1, 0xff; shl.b32 %r_t1, %r_t1,  8; or.b32 {dst}, {dst}, %r_t1;\n\
                 \x20   and.b32 %r_t2, %i2, 0xff; shl.b32 %r_t2, %r_t2, 16; or.b32 {dst}, {dst}, %r_t2;\n\
                 \x20   and.b32 %r_t3, %i3, 0xff; shl.b32 %r_t3, %r_t3, 24; or.b32 {dst}, {dst}, %r_t3;"
            );
        }
    };

    // 8a. sm86_nvfp4_unpack_to_s8_g64_vec: 2 threads per g64 block, 64 blocks/CTA (block=128).
    let _ = writeln!(
        out,
        ".visible .entry sm86_nvfp4_unpack_to_s8_g64_vec(\n\
             .param .u64 p_w_u8,\n\
             .param .u64 p_s_e4m3,\n\
             .param .u64 p_w_s8,\n\
             .param .u64 p_ws_f32,\n\
             .param .u32 p_n_g64\n\
         )\n\
         {{\n\
             .reg .pred %p<4>;\n\
             .reg .b16 %he0, %he1;\n\
             .reg .b32 %hw0, %r_b0;\n\
             .reg .u32 %r<12>, %rc_m0, %rc_m1, %r_hw, %r_hm, %r_t<4>, %rw<4>, %ro<8>;\n\
             .reg .s32 %i<4>;\n\
             .reg .u64 %rd<10>;\n\
             .reg .f32 %fs0, %fs1, %fmx, %ft, %finv, %fws, %fsc0, %fsc1, %fv<4>;\n\
             mov.u32 %rc_m0, 0x03020100; mov.u32 %rc_m1, 0x0C080604;\n\
             ld.param.u64 %rd0, [p_w_u8];\n\
             ld.param.u64 %rd1, [p_s_e4m3];\n\
             ld.param.u64 %rd2, [p_w_s8];\n\
             ld.param.u64 %rd3, [p_ws_f32];\n\
             ld.param.u32 %r0, [p_n_g64];\n\
             mov.u32 %r1, %tid.x; shr.u32 %r2, %r1, 1; and.b32 %r3, %r1, 1;\n\
             mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 6; add.u32 %r4, %r4, %r2;\n\
             setp.ge.u32 %p0, %r4, %r0; @%p0 bra L_UNPG64_EXIT;\n\
             // 2 threads per g64: each loads 2 E4M3 scales (1 u16) + 16 B W_u8 (32 nibbles)\n\
             shl.b32 %r5, %r4, 2; shl.b32 %r6, %r3, 1; add.u32 %r5, %r5, %r6;\n\
             cvt.u64.u32 %rd4, %r5; add.u64 %rd4, %rd1, %rd4;\n\
             ld.global.nc.u16 %he0, [%rd4];\n\
             // @E4M3X2_F16X2 %he0 %hw0\n\
             mov.b32 {{%he0, %he1}}, %hw0; cvt.f32.f16 %fs0, %he0; cvt.f32.f16 %fs1, %he1;\n\
             abs.f32 %fmx, %fs0; abs.f32 %ft, %fs1; max.f32 %fmx, %fmx, %ft;\n\
             shfl.sync.bfly.b32 %ft, %fmx, 1, 0x1f, 0xffffffff; max.f32 %fmx, %fmx, %ft;\n\
             setp.gt.f32 %p1, %fmx, 0.0;\n\
             mov.f32 %fws, 0.0; mov.f32 %finv, 0.0;\n\
             @%p1 mul.rn.f32 %fws, %fmx, {ws_mul_hex};\n\
             @%p1 rcp.approx.f32 %finv, %fmx;\n\
             mul.rn.f32 %finv, %finv, {inv_half_mul_hex};\n\
             mul.rn.f32 %fsc0, %fs0, %finv; mul.rn.f32 %fsc1, %fs1, %finv;\n\
             setp.eq.u32 %p2, %r3, 0; @!%p2 bra L_UNPG64_W;\n\
             cvt.u64.u32 %rd5, %r4; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd3, %rd5;\n\
             st.global.f32 [%rd5], %fws;\n\
         L_UNPG64_W:\n\
             shl.b32 %r7, %r4, 5; shl.b32 %r8, %r3, 4; add.u32 %r7, %r7, %r8;\n\
             cvt.u64.u32 %rd6, %r7; add.u64 %rd6, %rd0, %rd6;\n\
             ld.global.nc.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd6];"
    );
    emit_unpack_8nib_to_2s8x4(&mut out, "%rw0", "%fsc0", "%ro0", "%ro1");
    emit_unpack_8nib_to_2s8x4(&mut out, "%rw1", "%fsc0", "%ro2", "%ro3");
    emit_unpack_8nib_to_2s8x4(&mut out, "%rw2", "%fsc1", "%ro4", "%ro5");
    emit_unpack_8nib_to_2s8x4(&mut out, "%rw3", "%fsc1", "%ro6", "%ro7");
    out.push_str(
        "    shl.b32 %r9, %r4, 6; shl.b32 %r10, %r3, 5; add.u32 %r9, %r9, %r10;\n\
             cvt.u64.u32 %rd7, %r9; add.u64 %rd7, %rd2, %rd7;\n\
             st.global.v4.u32 [%rd7 +  0], {%ro0, %ro1, %ro2, %ro3};\n\
             st.global.v4.u32 [%rd7 + 16], {%ro4, %ro5, %ro6, %ro7};\n\
         L_UNPG64_EXIT:\n\
             ret;\n}\n\n",
    );

    // 8b. sm86_s8_g64_gemm_128m64n_k128_2s_f32 (v3b: hoisted v2.f32 scale prefetch!)
    //     BK=128 double-buffered cp.async (48 KiB SMEM, Swizzle<3,4,3>),
    //     two g64 halves per K=128 tile; BOTH halves' scales prefetched via 64-bit
    //     ld.global.nc.v2.f32 BEFORE half=0 MMAs (hides 100% scale latency, 0-ULP identical!).
    out.push_str(
        ".visible .entry sm86_s8_g64_gemm_128m64n_k128_2s_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_wq,\n\
             .param .u64 p_ws,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_out,\n\
             .param .u64 p_accum_scale,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K,\n\
             .param .u32 p_out_stride\n\
         )\n\
         {\n\
             .shared .align 128 .b8 s_x[32768];\n\
             .shared .align 128 .b8 s_w[16384];\n\
             .reg .pred %p<14>, %prw<4>, %prx<8>;\n\
             .reg .u32 %r<48>, %r_szx<4>, %r_szw<2>;\n\
             .reg .u32 %r_sx_st, %r_sw_st, %r_sx_rd<4>, %r_sw_rd<4>;\n\
             .reg .u32 %r_cx, %r_cw, %r_stgx, %r_stgx_n, %r_stgw, %r_stgw_n, %r_ngk128, %r_ngk64;\n\
             .reg .s32 %id<32>;\n\
             .reg .u64 %rd<16>, %rd_x32, %rd_w32, %rd_ws<4>, %rd_xs<8>;\n\
             .reg .f32 %fa<32>, %fsc2, %fwsa<4>, %fwsb<4>, %fxsa<8>, %fxsb<8>, %fd<4>, %fx<4>;\n\
             .reg .b32 %ma<4>, %mb<8>;\n\
             ld.param.u64 %rd0, [p_xq];\n\
             ld.param.u64 %rd5, [p_xs];\n\
             ld.param.u64 %rd1, [p_wq];\n\
             ld.param.u64 %rd2, [p_ws];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K]; ld.param.u32 %r13, [p_out_stride];\n\
             shr.u32 %r_ngk128, %r12, 7;\n\
             shr.u32 %r_ngk64,  %r12, 6;\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shr.u32 %r34, %r1, 2; and.b32 %r35, %r1, 3;\n\
             mov.u32 %r36, %nctaid.x; mov.u32 %r37, %nctaid.y;\n\
             mov.u32 %r38, %ctaid.y; mul.lo.u32 %r38, %r38, %r36; mov.u32 %r39, %ctaid.x; add.u32 %r38, %r38, %r39;\n\
             shl.b32 %r39, %r37, 3; div.u32 %r40, %r38, %r39;\n\
             mul.lo.u32 %r41, %r40, %r39; sub.u32 %r42, %r38, %r41;\n\
             shl.b32 %r43, %r40, 3; sub.u32 %r44, %r36, %r43; min.u32 %r44, %r44, 8;\n\
             rem.u32 %r46, %r42, %r44; add.u32 %r6, %r43, %r46; shl.b32 %r6, %r6, 7;\n\
             div.u32 %r5, %r42, %r44; shl.b32 %r5, %r5, 6;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_S8G64_EXIT;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_S8G64_EXIT;\n\
             shr.u32 %r14, %r0, 3; and.b32 %r15, %r0, 7;\n\
             shl.b32 %r17, %r12, 5; cvt.u64.u32 %rd_x32, %r17; mov.u64 %rd_w32, %rd_x32;\n\
             and.b32 %r20, %r14, 7; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 7; add.u32 %r20, %r20, %r21;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             mov.u32 %r22, s_w; add.u32 %r_sw_st, %r22, %r20;\n\
             add.u32 %r18, %r6, %r14;\n\
             setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx0, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 32; setp.lt.u32 %p1, %r21, %r10; selp.u32 %r_szx1, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 64; setp.lt.u32 %p1, %r21, %r10; selp.u32 %r_szx2, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 96; setp.lt.u32 %p1, %r21, %r10; selp.u32 %r_szx3, 16, 0, %p1;\n\
             sub.u32 %r25, %r10, 1; min.u32 %r18, %r18, %r25;\n\
             mul.wide.u32 %rd6, %r18, %r12; shl.b32 %r19, %r15, 4; cvt.u64.u32 %rd10, %r19;\n\
             add.u64 %rd6, %rd6, %rd10; add.u64 %rd6, %rd0, %rd6;\n\
             add.u32 %r18, %r5, %r14;\n\
             setp.lt.u32 %p1, %r18, %r11; selp.u32 %r_szw0, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 32; setp.lt.u32 %p1, %r21, %r11; selp.u32 %r_szw1, 16, 0, %p1;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r18, %r18, %r25;\n\
             mul.wide.u32 %rd7, %r18, %r12; add.u64 %rd7, %rd7, %rd10; add.u64 %rd7, %rd1, %rd7;\n\
             shr.u32 %r26, %r2, 3; and.b32 %r27, %r2, 7;\n\
             and.b32 %r28, %r26, 1; shl.b32 %r28, %r28, 3; add.u32 %r28, %r28, %r27;\n\
             shr.u32 %r29, %r26, 1; and.b32 %r30, %r28, 7;\n\
             shl.b32 %r31, %r34, 5; add.u32 %r31, %r31, %r28; shl.b32 %r31, %r31, 7;\n\
             mov.u32 %r22, s_w; add.u32 %r31, %r22, %r31;\n",
    );
    for ks in 0..4usize {
        let c_xor = ks * 2;
        let _ = writeln!(
            out,
            "    xor.b32 %r32, %r29, {c_xor}; xor.b32 %r32, %r32, %r30; shl.b32 %r32, %r32, 4; add.u32 %r_sw_rd{ks}, %r31, %r32;"
        );
    }
    out.push_str(
        "    and.b32 %r28, %r26, 2; shl.b32 %r28, %r28, 2; add.u32 %r28, %r28, %r27;\n\
             and.b32 %r29, %r26, 1; and.b32 %r30, %r28, 7;\n\
             shl.b32 %r31, %r35, 5; add.u32 %r31, %r31, %r28; shl.b32 %r31, %r31, 7;\n\
             mov.u32 %r22, s_x; add.u32 %r31, %r22, %r31;\n",
    );
    for ks in 0..4usize {
        let c_xor = ks * 2;
        let _ = writeln!(
            out,
            "    xor.b32 %r32, %r29, {c_xor}; xor.b32 %r32, %r32, %r30; shl.b32 %r32, %r32, 4; add.u32 %r_sx_rd{ks}, %r31, %r32;"
        );
    }
    for i in 0..32usize {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str(
        "    shl.b32 %r36, %r35, 5; add.u32 %r36, %r6, %r36;\n\
             shl.b32 %r37, %r34, 5; add.u32 %r37, %r5, %r37; add.u32 %r37, %r37, %r3;\n",
    );
    // Hoist scale pointers & predicates ONCE before K-loop!
    for ni in 0..2usize {
        let off = ni * 16;
        let (w0, w1) = (ni * 2, ni * 2 + 1);
        let _ = writeln!(
            out,
            "    add.u32 %r38, %r37, {off}; add.u32 %r39, %r38, 8;\n\
             \x20   setp.lt.u32 %prw{w0}, %r38, %r11; setp.lt.u32 %prw{w1}, %r39, %r11;\n\
             \x20   mul.wide.u32 %rd_ws{w0}, %r38, %r_ngk64; shl.b64 %rd_ws{w0}, %rd_ws{w0}, 2; add.u64 %rd_ws{w0}, %rd2, %rd_ws{w0};\n\
             \x20   mul.wide.u32 %rd_ws{w1}, %r39, %r_ngk64; shl.b64 %rd_ws{w1}, %rd_ws{w1}, 2; add.u64 %rd_ws{w1}, %rd2, %rd_ws{w1};"
        );
    }
    for mi in 0..4usize {
        let m_off = mi * 8;
        let (x0, x1) = (mi * 2, mi * 2 + 1);
        let _ = writeln!(
            out,
            "    shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off}; add.u32 %r41, %r40, 1;\n\
             \x20   setp.lt.u32 %prx{x0}, %r40, %r10; setp.lt.u32 %prx{x1}, %r41, %r10;\n\
             \x20   mul.wide.u32 %rd_xs{x0}, %r40, %r_ngk64; shl.b64 %rd_xs{x0}, %rd_xs{x0}, 2; add.u64 %rd_xs{x0}, %rd5, %rd_xs{x0};\n\
             \x20   mul.wide.u32 %rd_xs{x1}, %r41, %r_ngk64; shl.b64 %rd_xs{x1}, %rd_xs{x1}, 2; add.u64 %rd_xs{x1}, %rd5, %rd_xs{x1};"
        );
    }
    out.push_str("    mov.u32 %r30, 0; mov.u32 %r_stgx, 0; mov.u32 %r_stgw, 0;\n");
    let emit_cp128_g64 = |out: &mut String, kb: &str, sx: &str, sw: &str| {
        let _ = writeln!(
            out,
            "    shl.b32 %r40, {kb}, 7; cvt.u64.u32 %rd12, %r40;\n\
             \x20   add.u64 %rd13, %rd6, %rd12; add.u32 %r42, %r_sx_st, {sx};\n\
             \x20   cp.async.cg.shared.global [%r42 +     0], [%rd13], 16, %r_szx0;\n\
             \x20   add.u64 %rd13, %rd13, %rd_x32;\n\
             \x20   cp.async.cg.shared.global [%r42 +  4096], [%rd13], 16, %r_szx1;\n\
             \x20   add.u64 %rd13, %rd13, %rd_x32;\n\
             \x20   cp.async.cg.shared.global [%r42 +  8192], [%rd13], 16, %r_szx2;\n\
             \x20   add.u64 %rd13, %rd13, %rd_x32;\n\
             \x20   cp.async.cg.shared.global [%r42 + 12288], [%rd13], 16, %r_szx3;\n\
             \x20   add.u64 %rd13, %rd7, %rd12; add.u32 %r42, %r_sw_st, {sw};\n\
             \x20   cp.async.cg.shared.global [%r42 +     0], [%rd13], 16, %r_szw0;\n\
             \x20   add.u64 %rd13, %rd13, %rd_w32;\n\
             \x20   cp.async.cg.shared.global [%r42 +  4096], [%rd13], 16, %r_szw1;\n\
             \x20   cp.async.commit_group;"
        );
    };
    emit_cp128_g64(&mut out, "%r30", "%r_stgx", "%r_stgw");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_S8G64_KL:\n\
             add.u32 %r32, %r30, 1;\n\
             setp.lt.u32 %p12, %r32, %r_ngk128;\n\
             xor.b32 %r_stgx_n, %r_stgx, 16384;\n\
             xor.b32 %r_stgw_n, %r_stgw, 8192;\n\
             @!%p12 bra L_S8G64_NOCP;\n",
    );
    emit_cp128_g64(&mut out, "%r32", "%r_stgx_n", "%r_stgw_n");
    out.push_str("L_S8G64_NOCP:\n");
    // Prefetch BOTH g64 halves' scales via 64-bit ld.global.nc.v2.f32 BEFORE half=0 MMAs!
    for w in 0..4usize {
        let _ = writeln!(
            out,
            "    mov.f32 %fwsa{w}, 0.0; mov.f32 %fwsb{w}, 0.0; @%prw{w} ld.global.nc.v2.f32 {{%fwsa{w}, %fwsb{w}}}, [%rd_ws{w}]; add.u64 %rd_ws{w}, %rd_ws{w}, 8;"
        );
    }
    for x in 0..8usize {
        let _ = writeln!(
            out,
            "    mov.f32 %fxsa{x}, 0.0; mov.f32 %fxsb{x}, 0.0; @%prx{x} ld.global.nc.v2.f32 {{%fxsa{x}, %fxsb{x}}}, [%rd_xs{x}]; add.u64 %rd_xs{x}, %rd_xs{x}, 8;"
        );
    }
    for half in 0..2usize {
        let ws_pfx = if half == 0 { "%fwsa" } else { "%fwsb" };
        let xs_pfx = if half == 0 { "%fxsa" } else { "%fxsb" };
        for i in 0..32usize {
            let _ = writeln!(out, "    mov.s32 %id{i}, 0;");
        }
        for ks in (half * 2)..(half * 2 + 2) {
            let _ = writeln!(
                out,
                "    add.u32 %r_cx, %r_sx_rd{ks}, %r_stgx;\n\
                 \x20   add.u32 %r_cw, %r_sw_rd{ks}, %r_stgw;\n\
                 \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0, %mb1, %mb2, %mb3}}, [%r_cx +    0];\n\
                 \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb4, %mb5, %mb6, %mb7}}, [%r_cx + 2048];"
            );
            for ni in 0..2usize {
                let w_off = ni * 2048;
                let _ = writeln!(
                    out,
                    "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%ma0, %ma1, %ma2, %ma3}}, [%r_cw + {w_off}];"
                );
                for mi in 0..4usize {
                    let d0 = (ni * 4 + mi) * 4;
                    let (d1, d2, d3) = (d0 + 1, d0 + 2, d0 + 3);
                    let (b0, b1) = (mi * 2, mi * 2 + 1);
                    let _ = writeln!(
                        out,
                        "    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%id{d0}, %id{d1}, %id{d2}, %id{d3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb{b0}, %mb{b1}}}, {{%id{d0}, %id{d1}, %id{d2}, %id{d3}}};"
                    );
                }
            }
        }
        for ni in 0..2usize {
            let (w0, w1) = (ni * 2, ni * 2 + 1);
            for mi in 0..4usize {
                let d0 = (ni * 4 + mi) * 4;
                let (d1, d2, d3) = (d0 + 1, d0 + 2, d0 + 3);
                let (x0, x1) = (mi * 2, mi * 2 + 1);
                let _ = writeln!(
                    out,
                    "    cvt.rn.f32.s32 %fd0, %id{d0}; cvt.rn.f32.s32 %fd1, %id{d1}; cvt.rn.f32.s32 %fd2, %id{d2}; cvt.rn.f32.s32 %fd3, %id{d3};\n\
                     \x20   mul.rn.f32 %fx0, {ws_pfx}{w0}, {xs_pfx}{x0}; fma.rn.f32 %fa{d0}, %fd0, %fx0, %fa{d0};\n\
                     \x20   mul.rn.f32 %fx1, {ws_pfx}{w0}, {xs_pfx}{x1}; fma.rn.f32 %fa{d1}, %fd1, %fx1, %fa{d1};\n\
                     \x20   mul.rn.f32 %fx2, {ws_pfx}{w1}, {xs_pfx}{x0}; fma.rn.f32 %fa{d2}, %fd2, %fx2, %fa{d2};\n\
                     \x20   mul.rn.f32 %fx3, {ws_pfx}{w1}, {xs_pfx}{x1}; fma.rn.f32 %fa{d3}, %fd3, %fx3, %fa{d3};"
                );
            }
        }
    }
    out.push_str(
        "    @!%p12 bra L_S8G64_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             mov.u32 %r_stgx, %r_stgx_n; mov.u32 %r_stgw, %r_stgw_n;\n\
             bra L_S8G64_KL;\n\
         L_S8G64_EPI:\n\
             setp.ne.u64 %p5, %rd4, 0;\n",
    );
    for ni in 0..2usize {
        let n_off = ni * 16;
        let _ = writeln!(
            out,
            "    add.u32 %r38, %r37, {n_off}; add.u32 %r39, %r38, 8;\n\
             \x20   setp.lt.u32 %p6, %r38, %r11; setp.lt.u32 %p7, %r39, %r11;"
        );
        for mi in 0..4usize {
            let m_off = mi * 8;
            let d0 = (ni * 4 + mi) * 4;
            let (d1, d2, d3) = (d0 + 1, d0 + 2, d0 + 3);
            let _ = writeln!(
                out,
                "    mul.rn.f32 %fa{d0}, %fa{d0}, %fsc2; mul.rn.f32 %fa{d1}, %fa{d1}, %fsc2;\n\
                 \x20   mul.rn.f32 %fa{d2}, %fa{d2}, %fsc2; mul.rn.f32 %fa{d3}, %fa{d3}, %fsc2;\n\
                 \x20   shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off};\n\
                 \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_S8G64_W_{ni}_{mi}_DN;\n\
                 \x20   mul.wide.u32 %rd12, %r40, %r13; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
                 \x20   @!%p5 bra L_S8G64_S0_{ni}_{mi};\n\
                 \x20   cvt.u64.u32 %rd14, %r40; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd4, %rd14; ld.global.nc.f32 %fx0, [%rd14];\n\
                 \x20   @%p6 ld.global.f32 %fx1, [%rd12 +  0]; @%p6 fma.rn.f32 %fa{d0}, %fa{d0}, %fx0, %fx1;\n\
                 \x20   @%p7 ld.global.f32 %fx2, [%rd12 + 32]; @%p7 fma.rn.f32 %fa{d2}, %fa{d2}, %fx0, %fx2;\n\
                 L_S8G64_S0_{ni}_{mi}:\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fa{d0}; @%p7 st.global.f32 [%rd12 + 32], %fa{d2};\n\
                 \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_S8G64_W_{ni}_{mi}_DN;\n\
                 \x20   mul.wide.u32 %rd12, %r40, %r13; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
                 \x20   @!%p5 bra L_S8G64_S1_{ni}_{mi};\n\
                 \x20   cvt.u64.u32 %rd14, %r40; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd4, %rd14; ld.global.nc.f32 %fx0, [%rd14];\n\
                 \x20   @%p6 ld.global.f32 %fx1, [%rd12 +  0]; @%p6 fma.rn.f32 %fa{d1}, %fa{d1}, %fx0, %fx1;\n\
                 \x20   @%p7 ld.global.f32 %fx2, [%rd12 + 32]; @%p7 fma.rn.f32 %fa{d3}, %fa{d3}, %fx0, %fx2;\n\
                 L_S8G64_S1_{ni}_{mi}:\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fa{d1}; @%p7 st.global.f32 [%rd12 + 32], %fa{d3};\n\
                 L_S8G64_W_{ni}_{mi}_DN:"
            );
        }
    }
    out.push_str("L_S8G64_EXIT:\n    ret;\n}\n\n");

    // 8c. sm86_s8_g64_hc_up_gate_mix_128m16h_k128_2s_f32 (v3b: hoisted v2.f32 scale prefetch!)
    out.push_str(
        ".visible .entry sm86_s8_g64_hc_up_gate_mix_128m16h_k128_2s_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_wq,\n\
             .param .u64 p_ws,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_xn,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_H,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 128 .b8 s_x[32768];\n\
             .shared .align 128 .b8 s_w[16384];\n\
             .reg .pred %p<14>, %prx<4>;\n\
             .reg .u32 %r<48>, %r_szx<4>, %r_szw0;\n\
             .reg .u32 %r_sx_st, %r_sw_st, %r_sx_rd<4>, %r_sw_rd<4>;\n\
             .reg .u32 %r_cx, %r_cw, %r_stgx, %r_stgx_n, %r_stgw, %r_stgw_n, %r_ngk128, %r_ngk64;\n\
             .reg .s32 %id<32>;\n\
             .reg .u64 %rd<16>, %rd_x32, %rd_w2h, %rd_h4, %rd_ws<8>, %rd_xs<4>;\n\
             .reg .f32 %fa<32>, %fsc2, %fwsa<8>, %fwsb<8>, %fxsa<4>, %fxsb<4>, %fd<4>, %fx<4>, %fs<4>, %fg<2>, %ft<2>;\n\
             .reg .b32 %ma<4>, %mb<4>;\n\
             ld.param.u64 %rd0, [p_xq];\n\
             ld.param.u64 %rd5, [p_xs];\n\
             ld.param.u64 %rd1, [p_wq];\n\
             ld.param.u64 %rd2, [p_ws];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd4, [p_xn];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_H]; ld.param.u32 %r12, [p_K];\n\
             shr.u32 %r_ngk128, %r12, 7;\n\
             shr.u32 %r_ngk64,  %r12, 6;\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r36, %nctaid.x; mov.u32 %r37, %nctaid.y;\n\
             mov.u32 %r38, %ctaid.y; mul.lo.u32 %r38, %r38, %r36; mov.u32 %r39, %ctaid.x; add.u32 %r38, %r38, %r39;\n\
             shl.b32 %r39, %r37, 3; div.u32 %r40, %r38, %r39;\n\
             mul.lo.u32 %r41, %r40, %r39; sub.u32 %r42, %r38, %r41;\n\
             shl.b32 %r43, %r40, 3; sub.u32 %r44, %r36, %r43; min.u32 %r44, %r44, 8;\n\
             rem.u32 %r46, %r42, %r44; add.u32 %r6, %r43, %r46; shl.b32 %r6, %r6, 7;\n\
             div.u32 %r5, %r42, %r44; shl.b32 %r5, %r5, 4;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_S8G64HC_EXIT;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_S8G64HC_EXIT;\n\
             shr.u32 %r14, %r0, 3; and.b32 %r15, %r0, 7;\n\
             shl.b32 %r17, %r12, 5; cvt.u64.u32 %rd_x32, %r17;\n\
             shl.b32 %r17, %r11, 1; mul.wide.u32 %rd_w2h, %r17, %r12;\n\
             cvt.u64.u32 %rd_h4, %r11; shl.b64 %rd_h4, %rd_h4, 2;\n\
             and.b32 %r20, %r14, 7; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 7; add.u32 %r20, %r20, %r21;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             mov.u32 %r22, s_w; add.u32 %r_sw_st, %r22, %r20;\n\
             add.u32 %r18, %r6, %r14;\n\
             setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx0, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 32; setp.lt.u32 %p1, %r21, %r10; selp.u32 %r_szx1, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 64; setp.lt.u32 %p1, %r21, %r10; selp.u32 %r_szx2, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 96; setp.lt.u32 %p1, %r21, %r10; selp.u32 %r_szx3, 16, 0, %p1;\n\
             sub.u32 %r25, %r10, 1; min.u32 %r18, %r18, %r25;\n\
             mul.wide.u32 %rd6, %r18, %r12; shl.b32 %r19, %r15, 4; cvt.u64.u32 %rd10, %r19;\n\
             add.u64 %rd6, %rd6, %rd10; add.u64 %rd6, %rd0, %rd6;\n\
             shr.u32 %r23, %r14, 4; and.b32 %r24, %r14, 15;\n\
             add.u32 %r18, %r5, %r24;\n\
             setp.lt.u32 %p1, %r18, %r11; selp.u32 %r_szw0, 16, 0, %p1;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r18, %r18, %r25;\n\
             mad.lo.u32 %r18, %r23, %r11, %r18;\n\
             mul.wide.u32 %rd7, %r18, %r12; add.u64 %rd7, %rd7, %rd10; add.u64 %rd7, %rd1, %rd7;\n\
             shr.u32 %r26, %r2, 3; and.b32 %r27, %r2, 7;\n\
             and.b32 %r28, %r26, 1; shl.b32 %r28, %r28, 3; add.u32 %r28, %r28, %r27;\n\
             shr.u32 %r29, %r26, 1; and.b32 %r30, %r28, 7;\n\
             shl.b32 %r31, %r28, 7; mov.u32 %r22, s_w; add.u32 %r31, %r22, %r31;\n",
    );
    for ks in 0..4usize {
        let c_xor = ks * 2;
        let _ = writeln!(
            out,
            "    xor.b32 %r32, %r29, {c_xor}; xor.b32 %r32, %r32, %r30; shl.b32 %r32, %r32, 4; add.u32 %r_sw_rd{ks}, %r31, %r32;"
        );
    }
    out.push_str(
        "    and.b32 %r28, %r26, 2; shl.b32 %r28, %r28, 2; add.u32 %r28, %r28, %r27;\n\
             and.b32 %r29, %r26, 1; and.b32 %r30, %r28, 7;\n\
             shl.b32 %r31, %r1, 4; add.u32 %r31, %r31, %r28; shl.b32 %r31, %r31, 7;\n\
             mov.u32 %r22, s_x; add.u32 %r31, %r22, %r31;\n",
    );
    for ks in 0..4usize {
        let c_xor = ks * 2;
        let _ = writeln!(
            out,
            "    xor.b32 %r32, %r29, {c_xor}; xor.b32 %r32, %r32, %r30; shl.b32 %r32, %r32, 4; add.u32 %r_sx_rd{ks}, %r31, %r32;"
        );
    }
    for i in 0..32usize {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str(
        "    shl.b32 %r36, %r1, 4; add.u32 %r36, %r6, %r36;\n\
             add.u32 %r37, %r5, %r3; add.u32 %r38, %r37, 8;\n\
             setp.lt.u32 %p6, %r37, %r11; setp.lt.u32 %p7, %r38, %r11;\n",
    );
    for c in 0..4usize {
        let (w0, w1) = (c * 2, c * 2 + 1);
        let _ = writeln!(
            out,
            "    mad.lo.u32 %r39, {c}, %r11, %r37; add.u32 %r40, %r39, 8;\n\
             \x20   mul.wide.u32 %rd_ws{w0}, %r39, %r_ngk64; shl.b64 %rd_ws{w0}, %rd_ws{w0}, 2; add.u64 %rd_ws{w0}, %rd2, %rd_ws{w0};\n\
             \x20   mul.wide.u32 %rd_ws{w1}, %r40, %r_ngk64; shl.b64 %rd_ws{w1}, %rd_ws{w1}, 2; add.u64 %rd_ws{w1}, %rd2, %rd_ws{w1};"
        );
    }
    for mi in 0..2usize {
        let m_off = mi * 8;
        let (x0, x1) = (mi * 2, mi * 2 + 1);
        let _ = writeln!(
            out,
            "    shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off}; add.u32 %r41, %r40, 1;\n\
             \x20   setp.lt.u32 %prx{x0}, %r40, %r10; setp.lt.u32 %prx{x1}, %r41, %r10;\n\
             \x20   mul.wide.u32 %rd_xs{x0}, %r40, %r_ngk64; shl.b64 %rd_xs{x0}, %rd_xs{x0}, 2; add.u64 %rd_xs{x0}, %rd5, %rd_xs{x0};\n\
             \x20   mul.wide.u32 %rd_xs{x1}, %r41, %r_ngk64; shl.b64 %rd_xs{x1}, %rd_xs{x1}, 2; add.u64 %rd_xs{x1}, %rd5, %rd_xs{x1};"
        );
    }
    out.push_str("    mov.u32 %r30, 0; mov.u32 %r_stgx, 0; mov.u32 %r_stgw, 0;\n");
    let emit_cphc128_g64 = |out: &mut String, kb: &str, sx: &str, sw: &str| {
        let _ = writeln!(
            out,
            "    shl.b32 %r40, {kb}, 7; cvt.u64.u32 %rd12, %r40;\n\
             \x20   add.u64 %rd13, %rd6, %rd12; add.u32 %r42, %r_sx_st, {sx};\n\
             \x20   cp.async.cg.shared.global [%r42 +     0], [%rd13], 16, %r_szx0;\n\
             \x20   add.u64 %rd13, %rd13, %rd_x32;\n\
             \x20   cp.async.cg.shared.global [%r42 +  4096], [%rd13], 16, %r_szx1;\n\
             \x20   add.u64 %rd13, %rd13, %rd_x32;\n\
             \x20   cp.async.cg.shared.global [%r42 +  8192], [%rd13], 16, %r_szx2;\n\
             \x20   add.u64 %rd13, %rd13, %rd_x32;\n\
             \x20   cp.async.cg.shared.global [%r42 + 12288], [%rd13], 16, %r_szx3;\n\
             \x20   add.u64 %rd13, %rd7, %rd12; add.u32 %r42, %r_sw_st, {sw};\n\
             \x20   cp.async.cg.shared.global [%r42 +     0], [%rd13], 16, %r_szw0;\n\
             \x20   add.u64 %rd13, %rd13, %rd_w2h;\n\
             \x20   cp.async.cg.shared.global [%r42 +  4096], [%rd13], 16, %r_szw0;\n\
             \x20   cp.async.commit_group;"
        );
    };
    emit_cphc128_g64(&mut out, "%r30", "%r_stgx", "%r_stgw");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_S8G64HC_KL:\n\
             add.u32 %r32, %r30, 1;\n\
             setp.lt.u32 %p12, %r32, %r_ngk128;\n\
             xor.b32 %r_stgx_n, %r_stgx, 16384;\n\
             xor.b32 %r_stgw_n, %r_stgw, 8192;\n\
             @!%p12 bra L_S8G64HC_NOCP;\n",
    );
    emit_cphc128_g64(&mut out, "%r32", "%r_stgx_n", "%r_stgw_n");
    out.push_str("L_S8G64HC_NOCP:\n");
    for c in 0..4usize {
        let (w0, w1) = (c * 2, c * 2 + 1);
        let _ = writeln!(
            out,
            "    mov.f32 %fwsa{w0}, 0.0; mov.f32 %fwsb{w0}, 0.0; @%p6 ld.global.nc.v2.f32 {{%fwsa{w0}, %fwsb{w0}}}, [%rd_ws{w0}]; add.u64 %rd_ws{w0}, %rd_ws{w0}, 8;\n\
             \x20   mov.f32 %fwsa{w1}, 0.0; mov.f32 %fwsb{w1}, 0.0; @%p7 ld.global.nc.v2.f32 {{%fwsa{w1}, %fwsb{w1}}}, [%rd_ws{w1}]; add.u64 %rd_ws{w1}, %rd_ws{w1}, 8;"
        );
    }
    for x in 0..4usize {
        let _ = writeln!(
            out,
            "    mov.f32 %fxsa{x}, 0.0; mov.f32 %fxsb{x}, 0.0; @%prx{x} ld.global.nc.v2.f32 {{%fxsa{x}, %fxsb{x}}}, [%rd_xs{x}]; add.u64 %rd_xs{x}, %rd_xs{x}, 8;"
        );
    }
    for half in 0..2usize {
        let ws_pfx = if half == 0 { "%fwsa" } else { "%fwsb" };
        let xs_pfx = if half == 0 { "%fxsa" } else { "%fxsb" };
        for i in 0..32usize {
            let _ = writeln!(out, "    mov.s32 %id{i}, 0;");
        }
        for ks in (half * 2)..(half * 2 + 2) {
            let _ = writeln!(
                out,
                "    add.u32 %r_cx, %r_sx_rd{ks}, %r_stgx;\n\
                 \x20   add.u32 %r_cw, %r_sw_rd{ks}, %r_stgw;\n\
                 \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0, %mb1, %mb2, %mb3}}, [%r_cx];"
            );
            for c in 0..4usize {
                let w_off = c * 2048;
                let _ = writeln!(
                    out,
                    "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%ma0, %ma1, %ma2, %ma3}}, [%r_cw + {w_off}];"
                );
                for mi in 0..2usize {
                    let d0 = (c * 2 + mi) * 4;
                    let (d1, d2, d3) = (d0 + 1, d0 + 2, d0 + 3);
                    let (b0, b1) = (mi * 2, mi * 2 + 1);
                    let _ = writeln!(
                        out,
                        "    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%id{d0}, %id{d1}, %id{d2}, %id{d3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb{b0}, %mb{b1}}}, {{%id{d0}, %id{d1}, %id{d2}, %id{d3}}};"
                    );
                }
            }
        }
        for c in 0..4usize {
            let (w0, w1) = (c * 2, c * 2 + 1);
            for mi in 0..2usize {
                let d0 = (c * 2 + mi) * 4;
                let (d1, d2, d3) = (d0 + 1, d0 + 2, d0 + 3);
                let (x0, x1) = (mi * 2, mi * 2 + 1);
                let _ = writeln!(
                    out,
                    "    cvt.rn.f32.s32 %fd0, %id{d0}; cvt.rn.f32.s32 %fd1, %id{d1}; cvt.rn.f32.s32 %fd2, %id{d2}; cvt.rn.f32.s32 %fd3, %id{d3};\n\
                     \x20   mul.rn.f32 %fx0, {ws_pfx}{w0}, {xs_pfx}{x0}; fma.rn.f32 %fa{d0}, %fd0, %fx0, %fa{d0};\n\
                     \x20   mul.rn.f32 %fx1, {ws_pfx}{w0}, {xs_pfx}{x1}; fma.rn.f32 %fa{d1}, %fd1, %fx1, %fa{d1};\n\
                     \x20   mul.rn.f32 %fx2, {ws_pfx}{w1}, {xs_pfx}{x0}; fma.rn.f32 %fa{d2}, %fd2, %fx2, %fa{d2};\n\
                     \x20   mul.rn.f32 %fx3, {ws_pfx}{w1}, {xs_pfx}{x1}; fma.rn.f32 %fa{d3}, %fd3, %fx3, %fa{d3};"
                );
            }
        }
    }
    out.push_str(
        "    @!%p12 bra L_S8G64HC_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             mov.u32 %r_stgx, %r_stgx_n; mov.u32 %r_stgw, %r_stgw_n;\n\
             bra L_S8G64HC_KL;\n\
         L_S8G64HC_EPI:\n",
    );
    for mi in 0..2usize {
        let m_off = mi * 8;
        let _ = writeln!(
            out,
            "    shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off};\n\
             \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_S8G64HC_M_{mi}_DN;\n\
             \x20   shl.b32 %r41, %r40, 2; mul.wide.u32 %rd12, %r41, %r11; cvt.u64.u32 %rd13, %r37; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd4, %rd12;\n\
             \x20   mov.f32 %fs0, 0.0; mov.f32 %fs2, 0.0;"
        );
        for c in 0..4usize {
            let d0 = (c * 2 + mi) * 4;
            let d2 = d0 + 2;
            if c > 0 {
                out.push_str("    add.u64 %rd12, %rd12, %rd_h4;\n");
            }
            let _ = writeln!(
                out,
                "    mul.rn.f32 %fg0, %fa{d0}, %fsc2; mul.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0;\n\
                 \x20   mov.f32 %fx0, 0.0; @%p6 ld.global.nc.f32 %fx0, [%rd12 +  0]; fma.rn.f32 %fs0, %ft0, %fx0, %fs0;\n\
                 \x20   mul.rn.f32 %fg1, %fa{d2}, %fsc2; mul.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1;\n\
                 \x20   mov.f32 %fx1, 0.0; @%p7 ld.global.nc.f32 %fx1, [%rd12 + 32]; fma.rn.f32 %fs2, %ft1, %fx1, %fs2;"
            );
        }
        let _ = writeln!(
            out,
            "    mul.rn.f32 %fs0, %fs0, 0.25; mul.rn.f32 %fs2, %fs2, 0.25;\n\
             \x20   mul.wide.u32 %rd14, %r40, %r11; add.u64 %rd14, %rd14, %rd13; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd3, %rd14;\n\
             \x20   @%p6 st.global.f32 [%rd14 +  0], %fs0; @%p7 st.global.f32 [%rd14 + 32], %fs2;\n\
             \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_S8G64HC_M_{mi}_DN;\n\
             \x20   shl.b32 %r41, %r40, 2; mul.wide.u32 %rd12, %r41, %r11; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd4, %rd12;\n\
             \x20   mov.f32 %fs1, 0.0; mov.f32 %fs3, 0.0;"
        );
        for c in 0..4usize {
            let d1 = (c * 2 + mi) * 4 + 1;
            let d3 = d1 + 2;
            if c > 0 {
                out.push_str("    add.u64 %rd12, %rd12, %rd_h4;\n");
            }
            let _ = writeln!(
                out,
                "    mul.rn.f32 %fg0, %fa{d1}, %fsc2; mul.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0;\n\
                 \x20   mov.f32 %fx0, 0.0; @%p6 ld.global.nc.f32 %fx0, [%rd12 +  0]; fma.rn.f32 %fs1, %ft0, %fx0, %fs1;\n\
                 \x20   mul.rn.f32 %fg1, %fa{d3}, %fsc2; mul.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1;\n\
                 \x20   mov.f32 %fx1, 0.0; @%p7 ld.global.nc.f32 %fx1, [%rd12 + 32]; fma.rn.f32 %fs3, %ft1, %fx1, %fs3;"
            );
        }
        let _ = writeln!(
            out,
            "    mul.rn.f32 %fs1, %fs1, 0.25; mul.rn.f32 %fs3, %fs3, 0.25;\n\
             \x20   mul.wide.u32 %rd14, %r40, %r11; add.u64 %rd14, %rd14, %rd13; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd3, %rd14;\n\
             \x20   @%p6 st.global.f32 [%rd14 +  0], %fs1; @%p7 st.global.f32 [%rd14 + 32], %fs3;\n\
             L_S8G64HC_M_{mi}_DN:"
        );
    }
    out.push_str("L_S8G64HC_EXIT:\n    ret;\n}\n\n");

    // ========================================================================
    // 9. sm86_hc_combine_norm_s8g64_inj_f32 (v3b: 0-SMEM fused HC-combine + RMSNorm + S8-g64 + hc.inject)
    //    Eliminates 32 KiB s_xn SMEM (4x occupancy) and 81 standalone sm86_f32_to_s8_g64_vec launches!
    //    0-ULP bit-identical to sm120_hc_combine_norm_s8row_inj_f32 + sm86_f32_to_s8_g64_vec!
    //    Grid: (M, 1, 1), Block: (128, 1, 1), H = 2048, hc_count = 4 (hc_h = 8192 = 128 * 64).
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_hc_combine_norm_s8g64_inj_f32(\n\
             .param .u64 p_h,\n\
             .param .u64 p_blk,\n\
             .param .u64 p_inj_in,\n\
             .param .u64 p_w_bf16,\n\
             .param .u64 p_xn,\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_w_inj,\n\
             .param .u64 p_o_inj,\n\
             .param .f32 p_eps,\n\
             .param .u32 p_do_combine,\n\
             .param .u32 p_has_inj\n\
         ) {\n\
             .shared .align 16 .f32 s_warp[16];\n\
             .reg .pred %p<10>, %p_nz, %p_hw0;\n\
             .reg .u32 %r<24>, %ru0;\n\
             .reg .s32 %i<4>;\n\
             .reg .u64 %rd<28>;\n\
             .reg .f32 %fh<16>, %fb<16>, %fi<4>, %fw<4>, %f<10>;\n\
             .reg .f32 %famax, %ft, %fsc, %finv, %fq<4>;\n\
             ld.param.u64 %rd0, [p_h];\n\
             ld.param.u64 %rd1, [p_blk];\n\
             ld.param.u64 %rd2, [p_inj_in];\n\
             ld.param.u64 %rd3, [p_w_bf16];\n\
             ld.param.u64 %rd4, [p_xn];\n\
             ld.param.u64 %rd5, [p_xq];\n\
             ld.param.u64 %rd6, [p_xs];\n\
             ld.param.u64 %rd7, [p_w_inj];\n\
             ld.param.u64 %rd8, [p_o_inj];\n\
             ld.param.f32 %f9, [p_eps];\n\
             ld.param.u32 %r2, [p_do_combine];\n\
             ld.param.u32 %r3, [p_has_inj];\n\
             mov.u32 %r5, %ctaid.x;\n\
             mov.u32 %r6, %tid.x;\n\
             shr.u32 %r7, %r6, 5;\n\
             and.b32 %r8, %r6, 31;\n\
             and.b32 %r9, %r6, 15; setp.eq.u32 %p_hw0, %r9, 0;\n\
             shr.u32 %r10, %r6, 4;\n\
             setp.ne.u32 %p0, %r2, 0;\n\
             setp.ne.u32 %p1, %r3, 0;\n\
             setp.ne.u64 %p5, %rd7, 0;\n\
             setp.ne.u64 %p6, %rd5, 0;\n\
             mov.f32 %fi0, 0.0; mov.f32 %fi1, 0.0; mov.f32 %fi2, 0.0; mov.f32 %fi3, 0.0;\n\
             @!%p0 bra L_F28CN_NOBLK;\n\
             cvt.u64.u32 %rd10, %r5; shl.b64 %rd10, %rd10, 13;\n\
             cvt.u64.u32 %rd11, %r6; shl.b64 %rd11, %rd11, 4;\n\
             add.u64 %rd10, %rd10, %rd11; add.u64 %rd10, %rd1, %rd10;\n\
             ld.global.nc.v4.f32 {%fb0,  %fb1,  %fb2,  %fb3},  [%rd10 +    0];\n\
             ld.global.nc.v4.f32 {%fb4,  %fb5,  %fb6,  %fb7},  [%rd10 + 2048];\n\
             ld.global.nc.v4.f32 {%fb8,  %fb9,  %fb10, %fb11}, [%rd10 + 4096];\n\
             ld.global.nc.v4.f32 {%fb12, %fb13, %fb14, %fb15}, [%rd10 + 6144];\n\
         L_F28CN_NOBLK:\n\
             cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 15;\n\
             cvt.u64.u32 %rd13, %r6; shl.b64 %rd13, %rd13, 4;\n\
             add.u64 %rd12, %rd12, %rd13;\n\
             add.u64 %rd14, %rd0, %rd12;\n\
             add.u64 %rd15, %rd4, %rd12;\n\
             cvt.u64.u32 %rd16, %r6; shl.b64 %rd16, %rd16, 3;\n\
             add.u64 %rd17, %rd3, %rd16;\n\
             cvt.u64.u32 %rd19, %r5; shl.b64 %rd19, %rd19, 13;\n\
             cvt.u64.u32 %rd20, %r6; shl.b64 %rd20, %rd20, 2;\n\
             add.u64 %rd19, %rd19, %rd20; add.u64 %rd19, %rd5, %rd19;\n\
             cvt.u64.u32 %rd21, %r5; shl.b64 %rd21, %rd21, 9;\n\
             cvt.u64.u32 %rd20, %r10; shl.b64 %rd20, %rd20, 2;\n\
             add.u64 %rd21, %rd21, %rd20; add.u64 %rd21, %rd6, %rd21;\n\
             cvt.u64.u32 %rd22, %r5; shl.b64 %rd22, %rd22, 4; add.u64 %rd22, %rd2, %rd22;\n\
             add.u64 %rd23, %rd7, %rd16;\n\
             mov.u32 %r4, 0;\n\
         L_F28CN_LOOP:\n\
             setp.ge.u32 %p2, %r4, 4;\n\
             @%p2 bra L_F28CN_DO_INJ;\n\
             mov.f32 %f8, 1.0;\n\
             @!%p0 bra L_F28CN_NOINJ;\n\
             @!%p1 bra L_F28CN_NOINJ;\n\
             ld.global.nc.f32 %f8, [%rd22];\n\
         L_F28CN_NOINJ:\n\
             ld.global.v4.f32 {%fh0,  %fh1,  %fh2,  %fh3},  [%rd14 +    0];\n\
             ld.global.v4.f32 {%fh4,  %fh5,  %fh6,  %fh7},  [%rd14 + 2048];\n\
             ld.global.v4.f32 {%fh8,  %fh9,  %fh10, %fh11}, [%rd14 + 4096];\n\
             ld.global.v4.f32 {%fh12, %fh13, %fh14, %fh15}, [%rd14 + 6144];\n\
             @!%p0 bra L_F28CN_SQ;\n\
             fma.rn.f32 %fh0,  %f8, %fb0,  %fh0;  fma.rn.f32 %fh1,  %f8, %fb1,  %fh1;\n\
             fma.rn.f32 %fh2,  %f8, %fb2,  %fh2;  fma.rn.f32 %fh3,  %f8, %fb3,  %fh3;\n\
             st.global.v4.f32 [%rd14 +    0], {%fh0,  %fh1,  %fh2,  %fh3};\n\
             fma.rn.f32 %fh4,  %f8, %fb4,  %fh4;  fma.rn.f32 %fh5,  %f8, %fb5,  %fh5;\n\
             fma.rn.f32 %fh6,  %f8, %fb6,  %fh6;  fma.rn.f32 %fh7,  %f8, %fb7,  %fh7;\n\
             st.global.v4.f32 [%rd14 + 2048], {%fh4,  %fh5,  %fh6,  %fh7};\n\
             fma.rn.f32 %fh8,  %f8, %fb8,  %fh8;  fma.rn.f32 %fh9,  %f8, %fb9,  %fh9;\n\
             fma.rn.f32 %fh10, %f8, %fb10, %fh10; fma.rn.f32 %fh11, %f8, %fb11, %fh11;\n\
             st.global.v4.f32 [%rd14 + 4096], {%fh8,  %fh9,  %fh10, %fh11};\n\
             fma.rn.f32 %fh12, %f8, %fb12, %fh12; fma.rn.f32 %fh13, %f8, %fb13, %fh13;\n\
             fma.rn.f32 %fh14, %f8, %fb14, %fh14; fma.rn.f32 %fh15, %f8, %fb15, %fh15;\n\
             st.global.v4.f32 [%rd14 + 6144], {%fh12, %fh13, %fh14, %fh15};\n\
         L_F28CN_SQ:\n\
             mul.f32 %f0, %fh0, %fh0;\n\
             fma.rn.f32 %f0, %fh1,  %fh1,  %f0; fma.rn.f32 %f0, %fh2,  %fh2,  %f0; fma.rn.f32 %f0, %fh3,  %fh3,  %f0;\n\
             fma.rn.f32 %f0, %fh4,  %fh4,  %f0; fma.rn.f32 %f0, %fh5,  %fh5,  %f0; fma.rn.f32 %f0, %fh6,  %fh6,  %f0; fma.rn.f32 %f0, %fh7,  %fh7,  %f0;\n\
             fma.rn.f32 %f0, %fh8,  %fh8,  %f0; fma.rn.f32 %f0, %fh9,  %fh9,  %f0; fma.rn.f32 %f0, %fh10, %fh10, %f0; fma.rn.f32 %f0, %fh11, %fh11, %f0;\n\
             fma.rn.f32 %f0, %fh12, %fh12, %f0; fma.rn.f32 %f0, %fh13, %fh13, %f0; fma.rn.f32 %f0, %fh14, %fh14, %f0; fma.rn.f32 %f0, %fh15, %fh15, %f0;\n\
             shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             setp.eq.u32 %p3, %r8, 0;\n\
             mov.u64 %rd24, s_warp; cvt.u64.u32 %rd25, %r7; shl.b64 %rd25, %rd25, 2; add.u64 %rd24, %rd24, %rd25;\n\
             @%p3 st.shared.f32 [%rd24], %f0;\n\
             bar.sync 0;\n\
             ld.shared.f32 %f3, [s_warp];     ld.shared.f32 %f4, [s_warp + 4];\n\
             ld.shared.f32 %f5, [s_warp + 8]; ld.shared.f32 %f6, [s_warp + 12];\n\
             add.f32 %f3, %f3, %f4; add.f32 %f5, %f5, %f6; add.f32 %f3, %f3, %f5;\n\
             mul.f32 %f3, %f3, 0f3A000000;\n\
             add.f32 %f3, %f3, %f9;\n\
             rsqrt.approx.f32 %f7, %f3;\n",
    );
    for (c, (b_off, xn_off)) in [(0usize, 0usize), (1024, 2048), (2048, 4096), (3072, 6144)].iter().enumerate() {
        let (i0, i1, i2, i3) = (c * 4, c * 4 + 1, c * 4 + 2, c * 4 + 3);
        let q_off = c * 512;
        let s_off = c * 32;
        let _ = writeln!(
            out,
            "    ld.global.nc.v2.u32 {{%r11, %r12}}, [%rd17 + {b_off}];\n\
             \x20   shl.b32 %r13, %r11, 16; mov.b32 %fw0, %r13; add.f32 %fw0, %fw0, 1.0; mul.f32 %fh{i0}, %fh{i0}, %f7; mul.f32 %fh{i0}, %fh{i0}, %fw0;\n\
             \x20   and.b32 %r13, %r11, 0xFFFF0000; mov.b32 %fw1, %r13; add.f32 %fw1, %fw1, 1.0; mul.f32 %fh{i1}, %fh{i1}, %f7; mul.f32 %fh{i1}, %fh{i1}, %fw1;\n\
             \x20   shl.b32 %r13, %r12, 16; mov.b32 %fw2, %r13; add.f32 %fw2, %fw2, 1.0; mul.f32 %fh{i2}, %fh{i2}, %f7; mul.f32 %fh{i2}, %fh{i2}, %fw2;\n\
             \x20   and.b32 %r13, %r12, 0xFFFF0000; mov.b32 %fw3, %r13; add.f32 %fw3, %fw3, 1.0; mul.f32 %fh{i3}, %fh{i3}, %f7; mul.f32 %fh{i3}, %fh{i3}, %fw3;\n\
             \x20   st.global.v4.f32 [%rd15 + {xn_off}], {{%fh{i0}, %fh{i1}, %fh{i2}, %fh{i3}}};\n\
             \x20   @!%p6 bra L_F28CN_SKQ_{c};\n\
             \x20   abs.f32 %famax, %fh{i0}; abs.f32 %ft, %fh{i1}; max.f32 %famax, %famax, %ft;\n\
             \x20   abs.f32 %fq0, %fh{i2}; abs.f32 %fq1, %fh{i3}; max.f32 %fq0, %fq0, %fq1; max.f32 %famax, %famax, %fq0;\n\
             \x20   shfl.sync.bfly.b32 %ft, %famax, 8, 0x1f, 0xffffffff; max.f32 %famax, %famax, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %famax, 4, 0x1f, 0xffffffff; max.f32 %famax, %famax, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %famax, 2, 0x1f, 0xffffffff; max.f32 %famax, %famax, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %famax, 1, 0x1f, 0xffffffff; max.f32 %famax, %famax, %ft;\n\
             \x20   setp.gt.f32 %p_nz, %famax, 0.0; mov.f32 %fsc, 0.0; mov.f32 %finv, 0.0;\n\
             \x20   @%p_nz mul.rn.f32 %fsc, %famax, 0f3C010204;\n\
             \x20   @%p_nz rcp.approx.f32 %finv, %famax;\n\
             \x20   mul.rn.f32 %finv, %finv, 0f42FE0000;\n\
             \x20   mul.rn.f32 %fq0, %fh{i0}, %finv; mul.rn.f32 %fq1, %fh{i1}, %finv;\n\
             \x20   mul.rn.f32 %fq2, %fh{i2}, %finv; mul.rn.f32 %fq3, %fh{i3}, %finv;\n\
             \x20   cvt.rni.s32.f32 %i0, %fq0; max.s32 %i0, %i0, -127; min.s32 %i0, %i0, 127;\n\
             \x20   cvt.rni.s32.f32 %i1, %fq1; max.s32 %i1, %i1, -127; min.s32 %i1, %i1, 127;\n\
             \x20   cvt.rni.s32.f32 %i2, %fq2; max.s32 %i2, %i2, -127; min.s32 %i2, %i2, 127;\n\
             \x20   cvt.rni.s32.f32 %i3, %fq3; max.s32 %i3, %i3, -127; min.s32 %i3, %i3, 127;\n\
             \x20   and.b32 %ru0, %i0, 0xff;\n\
             \x20   and.b32 %r14, %i1, 0xff; shl.b32 %r14, %r14,  8; or.b32 %ru0, %ru0, %r14;\n\
             \x20   and.b32 %r14, %i2, 0xff; shl.b32 %r14, %r14, 16; or.b32 %ru0, %ru0, %r14;\n\
             \x20   and.b32 %r14, %i3, 0xff; shl.b32 %r14, %r14, 24; or.b32 %ru0, %ru0, %r14;\n\
             \x20   st.global.u32 [%rd19 + {q_off}], %ru0;\n\
             \x20   @%p_hw0 st.global.f32 [%rd21 + {s_off}], %fsc;\n\
             L_F28CN_SKQ_{c}:"
        );
    }
    out.push_str("    @!%p5 bra L_F28CN_SKIP_INJ;\n");
    for oc in 0..4usize {
        let row_byte = oc * 16384;
        let _ = writeln!(out, "    add.u64 %rd24, %rd23, {row_byte};");
        for (c, b_off) in [0usize, 1024, 2048, 3072].iter().enumerate() {
            let (i0, i1, i2, i3) = (c * 4, c * 4 + 1, c * 4 + 2, c * 4 + 3);
            let _ = writeln!(
                out,
                "    ld.global.nc.v2.u32 {{%r11, %r12}}, [%rd24 + {b_off}];\n\
                 \x20   shl.b32 %r13, %r11, 16; mov.b32 %fw0, %r13; fma.rn.f32 %fi{oc}, %fw0, %fh{i0}, %fi{oc};\n\
                 \x20   and.b32 %r13, %r11, 0xFFFF0000; mov.b32 %fw1, %r13; fma.rn.f32 %fi{oc}, %fw1, %fh{i1}, %fi{oc};\n\
                 \x20   shl.b32 %r13, %r12, 16; mov.b32 %fw2, %r13; fma.rn.f32 %fi{oc}, %fw2, %fh{i2}, %fi{oc};\n\
                 \x20   and.b32 %r13, %r12, 0xFFFF0000; mov.b32 %fw3, %r13; fma.rn.f32 %fi{oc}, %fw3, %fh{i3}, %fi{oc};"
            );
        }
    }
    out.push_str(
        "L_F28CN_SKIP_INJ:\n\
             bar.sync 0;\n\
             add.u64 %rd14, %rd14, 8192;\n\
             add.u64 %rd15, %rd15, 8192;\n\
             add.u64 %rd17, %rd17, 4096;\n\
             add.u64 %rd19, %rd19, 2048;\n\
             add.u64 %rd21, %rd21, 128;\n\
             add.u64 %rd22, %rd22, 4;\n\
             add.u64 %rd23, %rd23, 4096;\n\
             add.u32 %r4, %r4, 1;\n\
             bra L_F28CN_LOOP;\n\
         L_F28CN_DO_INJ:\n\
             @!%p5 bra L_F28CN_EXIT;\n",
    );
    for oc in 0..4usize {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft, %fi{oc}, 16, 0x1f, 0xffffffff; add.f32 %fi{oc}, %fi{oc}, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %fi{oc},  8, 0x1f, 0xffffffff; add.f32 %fi{oc}, %fi{oc}, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %fi{oc},  4, 0x1f, 0xffffffff; add.f32 %fi{oc}, %fi{oc}, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %fi{oc},  2, 0x1f, 0xffffffff; add.f32 %fi{oc}, %fi{oc}, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %fi{oc},  1, 0x1f, 0xffffffff; add.f32 %fi{oc}, %fi{oc}, %ft;"
        );
    }
    out.push_str(
        "    setp.eq.u32 %p3, %r8, 0;\n\
             @!%p3 bra L_F28CN_INJSYNC;\n\
             mov.u64 %rd24, s_warp; cvt.u64.u32 %rd25, %r7; shl.b64 %rd25, %rd25, 4; add.u64 %rd24, %rd24, %rd25;\n\
             st.shared.v4.f32 [%rd24], {%fi0, %fi1, %fi2, %fi3};\n\
         L_F28CN_INJSYNC:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p4, %r6, 0;\n\
             @%p4 bra L_F28CN_EXIT;\n\
             ld.shared.v4.f32 {%fi0, %fi1, %fi2, %fi3}, [s_warp +  0];\n\
             ld.shared.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [s_warp + 16];\n\
             add.f32 %fi0, %fi0, %fw0; add.f32 %fi1, %fi1, %fw1; add.f32 %fi2, %fi2, %fw2; add.f32 %fi3, %fi3, %fw3;\n\
             ld.shared.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [s_warp + 32];\n\
             add.f32 %fi0, %fi0, %fw0; add.f32 %fi1, %fi1, %fw1; add.f32 %fi2, %fi2, %fw2; add.f32 %fi3, %fi3, %fw3;\n\
             ld.shared.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [s_warp + 48];\n\
             add.f32 %fi0, %fi0, %fw0; add.f32 %fi1, %fi1, %fw1; add.f32 %fi2, %fi2, %fw2; add.f32 %fi3, %fi3, %fw3;\n\
             cvt.u64.u32 %rd24, %r5; shl.b64 %rd24, %rd24, 4; add.u64 %rd24, %rd8, %rd24;\n\
             st.global.v4.f32 [%rd24], {%fi0, %fi1, %fi2, %fi3};\n\
         L_F28CN_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 10. sm86_gdn_step_batched_bf16s_v4 (v3b: 128-bit coalesced v4.b32 GDN decode for sm_86!)
    //     Pure sm_80 PTX, Grid=(nv, 2, B), Block=(128, 1, 1). Cuts GDN decode ~2.3x at B=8!
    //     0-ULP batch-invariant (matches q_blocks_gdn_step_batched_bf16s_v4).
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_gdn_step_batched_bf16s_v4(\n\
             .param .u64 p_qkv, .param .u64 p_a, .param .u64 p_b,\n\
             .param .u64 p_A_log, .param .u64 p_dt_bias,\n\
             .param .u64 p_states, .param .u64 p_out, .param .u64 p_slot_ids,\n\
             .param .u32 p_nk, .param .u32 p_nv, .param .u64 p_slot_stride\n\
         )\n\
         .maxntid 128, 1, 1\n\
         {\n\
             .shared .align 16 .f32 s_q[128];\n\
             .shared .align 16 .f32 s_k[128];\n\
             .shared .align 16 .f32 s_v[64];\n\
             .shared .align 16 .f32 s_wsum[8];\n\
             .shared .align 16 .f32 s_meta[2];\n\
             .shared .align 16 .f32 s_red[256];\n\
             .shared .align 16 .f32 s_red2[256];\n\
             .reg .pred %p0, %p1, %p2, %p3, %p4;\n\
             .reg .u32 %r<32>;\n\
             .reg .u64 %rd<18>;\n\
             .reg .b32 %pk<32>, %t0;\n\
             .reg .f32 %fs<64>, %fp<8>, %fd<8>, %f<20>;\n\
             ld.param.u64 %rd0,[p_qkv]; ld.param.u64 %rd1,[p_a]; ld.param.u64 %rd2,[p_b];\n\
             ld.param.u64 %rd3,[p_A_log]; ld.param.u64 %rd4,[p_dt_bias];\n\
             ld.param.u64 %rd5,[p_states]; ld.param.u64 %rd6,[p_out]; ld.param.u64 %rd7,[p_slot_ids];\n\
             ld.param.u32 %r20,[p_nk]; ld.param.u32 %r21,[p_nv]; ld.param.u64 %rd8,[p_slot_stride];\n\
             mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ctaid.y; mov.u32 %r13, %ctaid.z;\n\
             div.u32 %r26, %r21, %r20; div.u32 %r3, %r1, %r26;\n\
             shl.b32 %r22, %r20, 7; shl.b32 %r23, %r21, 7; shl.b32 %r24, %r22, 1; add.u32 %r24, %r24, %r23;\n\
             mov.u32 %r4, %tid.x; shr.u32 %r5, %r4, 5; and.b32 %r6, %r4, 31;\n\
             shr.u32 %r7, %r6, 3; and.b32 %r8, %r6, 7;\n\
             shl.b32 %r9, %r5, 2; add.u32 %r9, %r9, %r7;\n\
             shl.b32 %r10, %r2, 6; shl.b32 %r11, %r8, 3; add.u32 %r10, %r10, %r11;\n\
             setp.eq.u32 %p1, %r6, 0; setp.eq.u32 %p2, %r5, 0;\n\
             cvt.u64.u32 %rd9, %r13; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd7, %rd9; ld.global.nc.u32 %r12, [%rd9];\n\
             cvt.u64.u32 %rd9, %r12; mul.lo.u64 %rd9, %rd9, %rd8; add.u64 %rd9, %rd5, %rd9;\n\
             shl.b32 %r14, %r1, 15; cvt.u64.u32 %rd10, %r14; add.u64 %rd9, %rd9, %rd10;\n\
             shl.b32 %r14, %r9, 8; shl.b32 %r15, %r10, 1; add.u32 %r14, %r14, %r15;\n\
             cvt.u64.u32 %rd10, %r14; add.u64 %rd9, %rd9, %rd10;\n\
             ld.global.v4.b32 {%pk0,%pk1,%pk2,%pk3}, [%rd9 + 0];\n\
             ld.global.v4.b32 {%pk4,%pk5,%pk6,%pk7}, [%rd9 + 4096];\n\
             ld.global.v4.b32 {%pk8,%pk9,%pk10,%pk11}, [%rd9 + 8192];\n\
             ld.global.v4.b32 {%pk12,%pk13,%pk14,%pk15}, [%rd9 + 12288];\n\
             ld.global.v4.b32 {%pk16,%pk17,%pk18,%pk19}, [%rd9 + 16384];\n\
             ld.global.v4.b32 {%pk20,%pk21,%pk22,%pk23}, [%rd9 + 20480];\n\
             ld.global.v4.b32 {%pk24,%pk25,%pk26,%pk27}, [%rd9 + 24576];\n\
             ld.global.v4.b32 {%pk28,%pk29,%pk30,%pk31}, [%rd9 + 28672];\n\
             cvt.u64.u32 %rd10, %r1; shl.b64 %rd10, %rd10, 1;\n\
             add.u64 %rd11, %rd3, %rd10; ld.global.nc.u16 %r14, [%rd11]; shl.b32 %r14, %r14, 16; mov.b32 %f12, %r14;\n\
             mul.rn.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12; neg.f32 %f12, %f12;\n\
             add.u64 %rd11, %rd4, %rd10; ld.global.nc.u16 %r14, [%rd11]; shl.b32 %r14, %r14, 16; mov.b32 %f13, %r14;\n\
             mul.lo.u32 %r14, %r13, %r24;\n\
             shl.b32 %r15, %r3, 7; add.u32 %r15, %r14, %r15; add.u32 %r15, %r15, %r4;\n\
             cvt.u64.u32 %rd10, %r15; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd0, %rd10;\n\
             ld.global.nc.f32 %f0, [%rd10];\n\
             cvt.u64.u32 %rd11, %r22; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd10, %rd11;\n\
             ld.global.nc.f32 %f1, [%rd11];\n\
             mul.rn.f32 %f2, %f0, %f0;\n\
             shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             mov.u64 %rd11, s_wsum; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;\n\
             @%p1 st.shared.f32 [%rd11], %f2;\n\
             mul.rn.f32 %f16, %f1, %f1;\n\
             shfl.sync.bfly.b32 %f17, %f16, 16, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             shfl.sync.bfly.b32 %f17, %f16,  8, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             shfl.sync.bfly.b32 %f17, %f16,  4, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             shfl.sync.bfly.b32 %f17, %f16,  2, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             shfl.sync.bfly.b32 %f17, %f16,  1, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             @%p1 st.shared.f32 [%rd11 + 16], %f16;\n\
             setp.lt.u32 %p4, %r4, 64; @!%p4 bra L_G86V4_META;\n\
             shl.b32 %r25, %r22, 1; add.u32 %r16, %r14, %r25;\n\
             shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17;\n\
             shl.b32 %r29, %r2, 6; add.u32 %r16, %r16, %r29; add.u32 %r16, %r16, %r4;\n\
             cvt.u64.u32 %rd13, %r16; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;\n\
             ld.global.nc.f32 %f6, [%rd13];\n\
             mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r4; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;\n\
             st.shared.f32 [%rd14], %f6;\n\
         L_G86V4_META:\n\
             setp.ne.u32 %p3, %r4, 0; @%p3 bra L_G86V4_S1;\n\
             mul.lo.u32 %r18, %r13, %r21; add.u32 %r18, %r18, %r1;\n\
             cvt.u64.u32 %rd13, %r18; shl.b64 %rd13, %rd13, 2;\n\
             add.u64 %rd14, %rd1, %rd13; ld.global.nc.f32 %f6, [%rd14];\n\
             add.u64 %rd14, %rd2, %rd13; ld.global.nc.f32 %f7, [%rd14];\n\
             mul.rn.f32 %f8, %f7, 0fBFB8AA3B; ex2.approx.f32 %f8, %f8; add.rn.f32 %f8, %f8, 1.0; rcp.approx.f32 %f8, %f8;\n\
             add.rn.f32 %f9, %f6, %f13; setp.gt.f32 %p4, %f9, 20.0; @%p4 bra L_G86V4_SP;\n\
             mul.rn.f32 %f10, %f9, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10; add.rn.f32 %f10, %f10, 1.0;\n\
             lg2.approx.f32 %f10, %f10; mul.rn.f32 %f9, %f10, 0f3F317218;\n\
         L_G86V4_SP:\n\
             mul.rn.f32 %f9, %f12, %f9; mul.rn.f32 %f9, %f9, 0f3FB8AA3B; ex2.approx.f32 %f9, %f9;\n\
             st.shared.f32 [s_meta], %f9; st.shared.f32 [s_meta + 4], %f8;\n\
         L_G86V4_S1:\n\
             bar.sync 0;\n\
             ld.shared.f32 %f2,[s_wsum]; ld.shared.f32 %f3,[s_wsum+4]; ld.shared.f32 %f4,[s_wsum+8]; ld.shared.f32 %f5,[s_wsum+12];\n\
             add.rn.f32 %f2,%f2,%f3; add.rn.f32 %f4,%f4,%f5; add.rn.f32 %f2,%f2,%f4;\n\
             add.rn.f32 %f2,%f2,0f358637BD; rsqrt.approx.f32 %f2,%f2; mul.rn.f32 %f2,%f2,0f3DB504F3; mul.rn.f32 %f0,%f0,%f2;\n\
             mov.u64 %rd11, s_q; cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12; st.shared.f32 [%rd11], %f0;\n\
             ld.shared.f32 %f2,[s_wsum+16]; ld.shared.f32 %f3,[s_wsum+20]; ld.shared.f32 %f4,[s_wsum+24]; ld.shared.f32 %f5,[s_wsum+28];\n\
             add.rn.f32 %f2,%f2,%f3; add.rn.f32 %f4,%f4,%f5; add.rn.f32 %f2,%f2,%f4;\n\
             add.rn.f32 %f2,%f2,0f358637BD; rsqrt.approx.f32 %f2,%f2; mul.rn.f32 %f1,%f1,%f2;\n\
             mov.u64 %rd11, s_k; add.u64 %rd11, %rd11, %rd12; st.shared.f32 [%rd11], %f1;\n\
             ld.shared.f32 %f14, [s_meta]; ld.shared.f32 %f15, [s_meta + 4];\n\
             bar.sync 0;\n\
             mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r9; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;\n\
             mov.f32 %fp0,0.0; mov.f32 %fp1,0.0; mov.f32 %fp2,0.0; mov.f32 %fp3,0.0;\n\
             mov.f32 %fp4,0.0; mov.f32 %fp5,0.0; mov.f32 %fp6,0.0; mov.f32 %fp7,0.0;\n",
    );
    for blk in 0..8usize {
        let off = blk * 64;
        let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd11 + {off}];");
        for j in 0..4usize {
            let pk = blk * 4 + j;
            let (s0, s1) = (pk * 2, pk * 2 + 1);
            let (p0, p1) = (j * 2, j * 2 + 1);
            let _ = writeln!(
                out,
                "    shl.b32 %t0,%pk{pk},16; mov.b32 %fs{s0},%t0; and.b32 %t0,%pk{pk},0xFFFF0000; mov.b32 %fs{s1},%t0; mul.rn.f32 %fs{s0},%fs{s0},%f14; mul.rn.f32 %fs{s1},%fs{s1},%f14; fma.rn.f32 %fp{p0},%fs{s0},%f1,%fp{p0}; fma.rn.f32 %fp{p1},%fs{s1},%f1,%fp{p1};"
            );
        }
    }
    for j in 0..8usize {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f2,%fp{j},16,0x1f,0xffffffff; add.rn.f32 %fp{j},%fp{j},%f2; shfl.sync.bfly.b32 %f2,%fp{j},8,0x1f,0xffffffff; add.rn.f32 %fp{j},%fp{j},%f2;"
        );
    }
    out.push_str(
        "    setp.eq.u32 %p0, %r7, 0; @!%p0 bra L_G86V4_R1;\n\
             shl.b32 %r14, %r5, 6; shl.b32 %r15, %r8, 3; add.u32 %r14, %r14, %r15;\n\
             mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r14; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;\n\
             st.shared.v4.f32 [%rd13 +  0], {%fp0,%fp1,%fp2,%fp3};\n\
             st.shared.v4.f32 [%rd13 + 16], {%fp4,%fp5,%fp6,%fp7};\n\
         L_G86V4_R1:\n\
             bar.sync 0;\n\
             shl.b32 %r15, %r8, 3; cvt.u64.u32 %rd14, %r15; shl.b64 %rd14, %rd14, 2;\n\
             mov.u64 %rd13, s_red; add.u64 %rd13, %rd13, %rd14;\n\
             ld.shared.v4.f32 {%fp0,%fp1,%fp2,%fp3}, [%rd13 +   0]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 256];\n\
             add.rn.f32 %fp0,%fp0,%f2; add.rn.f32 %fp1,%fp1,%f3; add.rn.f32 %fp2,%fp2,%f4; add.rn.f32 %fp3,%fp3,%f5;\n\
             ld.shared.v4.f32 {%f6,%f7,%f8,%f9}, [%rd13 + 512]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 768];\n\
             add.rn.f32 %f6,%f6,%f2; add.rn.f32 %f7,%f7,%f3; add.rn.f32 %f8,%f8,%f4; add.rn.f32 %f9,%f9,%f5;\n\
             add.rn.f32 %fp0,%fp0,%f6; add.rn.f32 %fp1,%fp1,%f7; add.rn.f32 %fp2,%fp2,%f8; add.rn.f32 %fp3,%fp3,%f9;\n\
             ld.shared.v4.f32 {%fp4,%fp5,%fp6,%fp7}, [%rd13 +  16]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 272];\n\
             add.rn.f32 %fp4,%fp4,%f2; add.rn.f32 %fp5,%fp5,%f3; add.rn.f32 %fp6,%fp6,%f4; add.rn.f32 %fp7,%fp7,%f5;\n\
             ld.shared.v4.f32 {%f6,%f7,%f8,%f9}, [%rd13 + 528]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 784];\n\
             add.rn.f32 %f6,%f6,%f2; add.rn.f32 %f7,%f7,%f3; add.rn.f32 %f8,%f8,%f4; add.rn.f32 %f9,%f9,%f5;\n\
             add.rn.f32 %fp4,%fp4,%f6; add.rn.f32 %fp5,%fp5,%f7; add.rn.f32 %fp6,%fp6,%f8; add.rn.f32 %fp7,%fp7,%f9;\n\
             mov.u64 %rd15, s_v; add.u64 %rd15, %rd15, %rd14;\n\
             ld.shared.v4.f32 {%fd0,%fd1,%fd2,%fd3}, [%rd15 +  0]; ld.shared.v4.f32 {%fd4,%fd5,%fd6,%fd7}, [%rd15 + 16];\n\
             sub.rn.f32 %fd0,%fd0,%fp0; mul.rn.f32 %fd0,%fd0,%f15; sub.rn.f32 %fd1,%fd1,%fp1; mul.rn.f32 %fd1,%fd1,%f15;\n\
             sub.rn.f32 %fd2,%fd2,%fp2; mul.rn.f32 %fd2,%fd2,%f15; sub.rn.f32 %fd3,%fd3,%fp3; mul.rn.f32 %fd3,%fd3,%f15;\n\
             sub.rn.f32 %fd4,%fd4,%fp4; mul.rn.f32 %fd4,%fd4,%f15; sub.rn.f32 %fd5,%fd5,%fp5; mul.rn.f32 %fd5,%fd5,%f15;\n\
             sub.rn.f32 %fd6,%fd6,%fp6; mul.rn.f32 %fd6,%fd6,%f15; sub.rn.f32 %fd7,%fd7,%fp7; mul.rn.f32 %fd7,%fd7,%f15;\n\
             mov.u64 %rd15, s_q; add.u64 %rd15, %rd15, %rd12;\n\
             mov.f32 %fp0,0.0; mov.f32 %fp1,0.0; mov.f32 %fp2,0.0; mov.f32 %fp3,0.0;\n\
             mov.f32 %fp4,0.0; mov.f32 %fp5,0.0; mov.f32 %fp6,0.0; mov.f32 %fp7,0.0;\n",
    );
    for blk in 0..8usize {
        let off = blk * 64;
        let st_off = blk * 4096;
        let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd11 + {off}]; ld.shared.f32 %f2, [%rd15 + {off}];");
        for j in 0..4usize {
            let (s0, s1) = (blk * 8 + j * 2, blk * 8 + j * 2 + 1);
            let (p0, p1) = (j * 2, j * 2 + 1);
            let _ = writeln!(
                out,
                "    fma.rn.f32 %fs{s0},%f1,%fd{p0},%fs{s0}; fma.rn.f32 %fp{p0},%fs{s0},%f2,%fp{p0}; fma.rn.f32 %fs{s1},%f1,%fd{p1},%fs{s1}; fma.rn.f32 %fp{p1},%fs{s1},%f2,%fp{p1}; cvt.rn.bf16x2.f32 %pk{j},%fs{s1},%fs{s0};"
            );
        }
        let _ = writeln!(out, "    st.global.v4.b32 [%rd9 + {st_off}], {{%pk0,%pk1,%pk2,%pk3}};");
    }
    for j in 0..8usize {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f2,%fp{j},16,0x1f,0xffffffff; add.rn.f32 %fp{j},%fp{j},%f2; shfl.sync.bfly.b32 %f2,%fp{j},8,0x1f,0xffffffff; add.rn.f32 %fp{j},%fp{j},%f2;"
        );
    }
    out.push_str(
        "    @!%p0 bra L_G86V4_R2;\n\
             shl.b32 %r14, %r5, 6; shl.b32 %r15, %r8, 3; add.u32 %r14, %r14, %r15;\n\
             mov.u64 %rd13, s_red2; cvt.u64.u32 %rd14, %r14; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;\n\
             st.shared.v4.f32 [%rd13 +  0], {%fp0,%fp1,%fp2,%fp3};\n\
             st.shared.v4.f32 [%rd13 + 16], {%fp4,%fp5,%fp6,%fp7};\n\
         L_G86V4_R2:\n\
             bar.sync 0;\n\
             and.pred %p3, %p2, %p0; @!%p3 bra L_G86V4_DONE;\n\
             shl.b32 %r15, %r8, 3; cvt.u64.u32 %rd14, %r15; shl.b64 %rd14, %rd14, 2;\n\
             mov.u64 %rd13, s_red2; add.u64 %rd13, %rd13, %rd14;\n\
             ld.shared.v4.f32 {%fp0,%fp1,%fp2,%fp3}, [%rd13 +   0]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 256];\n\
             add.rn.f32 %fp0,%fp0,%f2; add.rn.f32 %fp1,%fp1,%f3; add.rn.f32 %fp2,%fp2,%f4; add.rn.f32 %fp3,%fp3,%f5;\n\
             ld.shared.v4.f32 {%f6,%f7,%f8,%f9}, [%rd13 + 512]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 768];\n\
             add.rn.f32 %f6,%f6,%f2; add.rn.f32 %f7,%f7,%f3; add.rn.f32 %f8,%f8,%f4; add.rn.f32 %f9,%f9,%f5;\n\
             add.rn.f32 %fp0,%fp0,%f6; add.rn.f32 %fp1,%fp1,%f7; add.rn.f32 %fp2,%fp2,%f8; add.rn.f32 %fp3,%fp3,%f9;\n\
             ld.shared.v4.f32 {%fp4,%fp5,%fp6,%fp7}, [%rd13 +  16]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 272];\n\
             add.rn.f32 %fp4,%fp4,%f2; add.rn.f32 %fp5,%fp5,%f3; add.rn.f32 %fp6,%fp6,%f4; add.rn.f32 %fp7,%fp7,%f5;\n\
             ld.shared.v4.f32 {%f6,%f7,%f8,%f9}, [%rd13 + 528]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 784];\n\
             add.rn.f32 %f6,%f6,%f2; add.rn.f32 %f7,%f7,%f3; add.rn.f32 %f8,%f8,%f4; add.rn.f32 %f9,%f9,%f5;\n\
             add.rn.f32 %fp4,%fp4,%f6; add.rn.f32 %fp5,%fp5,%f7; add.rn.f32 %fp6,%fp6,%f8; add.rn.f32 %fp7,%fp7,%f9;\n\
             mul.lo.u32 %r16, %r13, %r23; shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r10;\n\
             cvt.u64.u32 %rd15, %r16; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd6, %rd15;\n\
             st.global.v4.f32 [%rd15 +  0], {%fp0,%fp1,%fp2,%fp3};\n\
             st.global.v4.f32 [%rd15 + 16], {%fp4,%fp5,%fp6,%fp7};\n\
         L_G86V4_DONE:\n\
             ret;\n}\n\n",
    );

    out
}

pub fn build_sm86_fast28_ptx(cc_major: u32, cc_minor: u32) -> String {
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
