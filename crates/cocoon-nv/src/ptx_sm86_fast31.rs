//! cycle3-r107 (profile #21): Ampere `sm_86` fast31 decode_b8 0-ULP PTX suite.
//! Immutable append-only PTX module loaded ONLY on Ampere (`major == 8 && minor < 9`, never on
//! Ada `sm_89`, Hopper `sm_90`, or Blackwell `sm_120/121`), leaving all other families 100% untouched.
//!
//! 1. `sm86_bf16_smalln_pair_bm8_f32`:
//!    Fuses `in_proj_a` + `in_proj_b` (`N=32`, `K%1024==0`, `M=1..8`) into 1 launch (30 vs 60)
//!    reading each BF16 weight row ONCE across all `M` tokens (8x less W traffic, exact F32 FMA
//!    + warp-bfly + 4-warp tree order -> 0-ULP == `q4_bf16_gemm_smalln_prefill_f32`).
//! 2. `sm86_nvfp4_hc_up_gate_mix_bn16_bm8_f32`:
//!    Upgrades `hc_up_gate_mix` from `BN=8` (half-empty MMA `%ma1=%ma3=0`, 256 CTAs) to `BN=16`
//!    (full MMA, 128 CTAs, 2x fewer `s_d` loads/barriers/MMAs -> 0-ULP == `fast28` `bn8`).
//! 3. `sm86_nvfp4_hc_down_inj_bn32_sk16_fused_f32`:
//!    Upgrades `hc_down_inj` from `BN=16` (128 thr, 272 CTAs) to `BN=32` (256 thr, 2 warp-quads
//!    sharing `s_x[8192]`, 144 CTAs, 2x less `d_xn` L2 traffic & 2x fewer atomic barriers ->
//!    0-ULP == `fast29` `bn16_sk16_fused`).
//! 4. `sm86_nvfp4_dec_1tile_bn32_gz8_fused_f32`:
//!    Upgrades `out_proj` (`K=4096`) from `BN=16` (128 thr, 1024 CTAs) to `BN=32` (256 thr,
//!    512 CTAs, halving `X` global reads & atomic barriers -> 0-ULP == `fast29` `bn16_gz8_fused`).
//! 5. `sm86_nvfp4_dec_bn32_k512_f32`:
//!    1-wave `BN=32` (`64` CTAs on 82 SMs, 256 thr, zero K-loop, zero atomics) for `K=512`
//!    `shared_expert.down_proj` (`0-ULP == sm120_nvfp4_smem_zstc_dec_bm8_bn16_sk4_f32`).

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm86_fast31.rs")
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

/// 0-bank-conflict `s_x[8192]` setup for 256-thread CTA (8 rows x 32 thr/row, 4 v4 loads/thr!).
/// Uses `%r1 = warp_in_quad (0..3)`, `%r3 = lane>>2`, `%r4 = lane&3`.
fn emit_smem_sx256_setup(out: &mut String) {
    out.push_str(
        "    shr.u32 %r34, %r0, 5; and.b32 %r35, %r0, 31;\n\
         \x20   setp.lt.u32 %p_ld, %r34, %r24;\n\
         \x20   add.u32 %r36, %r6, %r34;\n\
         \x20   mul.wide.u32 %rd_xld, %r36, %r12; shl.b32 %r36, %r35, 2; cvt.u64.u32 %rd26, %r36;\n\
         \x20   add.u64 %rd_xld, %rd_xld, %rd26; shl.b64 %rd_xld, %rd_xld, 2; add.u64 %rd_xld, %rd0, %rd_xld;\n\
         \x20   and.b32 %r36, %r34, 3; shl.b32 %r36, %r36, 1;\n\
         \x20   shr.u32 %r37, %r35, 4; xor.b32 %r36, %r36, %r37;\n\
         \x20   xor.b32 %r36, %r35, %r36;\n\
         \x20   shl.b32 %r34, %r34, 10; shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35;\n\
         \x20   mov.u64 %rd26, s_x; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs0, %rd26, %rd27;\n\
         \x20   shl.b32 %r34, %r3, 10; shl.b32 %r35, %r1, 8; add.u32 %r34, %r34, %r35;\n\
         \x20   shl.b32 %r35, %r4, 6; add.u32 %r34, %r34, %r35;\n\
         \x20   cvt.u64.u32 %rd27, %r34; add.u64 %rd_sx0, %rd26, %rd27;\n\
         \x20   and.b32 %r35, %r3, 3; shl.b32 %r35, %r35, 1; shr.u32 %r36, %r4, 1; xor.b32 %r_swz, %r35, %r36;\n",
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

fn build_body() -> String {
    let mut out = String::with_capacity(64 * 1024);

    // ========================================================================
    // 1. sm86_bf16_smalln_pair_bm8_f32
    //    Fused `a` + `b` BF16 small-N decode (`M=1..8`, `K % 64 == 0`, reads W ONCE across M!).
    //    Grid: (na + nb, 1, 1), Block: (128, 1, 1).
    //    0-ULP bit-identical to 2x `q4_bf16_gemm_smalln_prefill_f32`.
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_bf16_smalln_pair_bm8_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wa, .param .u64 p_oa, .param .u32 p_na,\n\
             .param .u64 p_wb, .param .u64 p_ob, .param .u32 p_nb,\n\
             .param .u32 p_M, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 4 .f32 s_warp[32];\n\
             .reg .pred %p<4>, %pq<8>;\n\
             .reg .u32 %r<26>;\n\
             .reg .u64 %rd<16>;\n\
             .reg .f32 %fa<8>, %fw<8>, %fx<8>, %ft<4>;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r13, [p_na];\n\
             mov.u32 %r3, %ctaid.x;\n\
             setp.lt.u32 %p0, %r3, %r13;\n\
             @%p0 bra L_BPAIR_A;\n\
             sub.u32 %r3, %r3, %r13;\n\
             ld.param.u64 %rd1, [p_wb]; ld.param.u64 %rd2, [p_ob]; ld.param.u32 %r11, [p_nb];\n\
             bra L_BPAIR_SEL;\n\
         L_BPAIR_A:\n\
             ld.param.u64 %rd1, [p_wa]; ld.param.u64 %rd2, [p_oa]; mov.u32 %r11, %r13;\n\
         L_BPAIR_SEL:\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             mul.wide.u32 %rd4, %r3, %r12; shl.b64 %rd4, %rd4, 1; add.u64 %rd4, %rd1, %rd4;\n\
             cvt.u64.u32 %rd14, %r12; shl.b64 %rd14, %rd14, 2;\n",
    );
    for mi in 0..8usize {
        let _ = writeln!(
            out,
            "    setp.lt.u32 %pq{mi}, {mi}, %r10;\n\
             \x20   mov.f32 %fa{mi}, 0.0;"
        );
    }
    out.push_str(
        "    shl.b32 %r5, %r0, 3;\n\
         L_BPAIR_LOOP:\n\
             setp.ge.u32 %p0, %r5, %r12;\n\
             @%p0 bra L_BPAIR_RED;\n\
             cvt.u64.u32 %rd6, %r5;\n\
             shl.b64 %rd7, %rd6, 1; add.u64 %rd7, %rd4, %rd7;\n\
             ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd7];\n\
             shl.b32 %r24, %r20, 16; mov.b32 %fw0, %r24; and.b32 %r24, %r20, 0xFFFF0000; mov.b32 %fw1, %r24;\n\
             shl.b32 %r24, %r21, 16; mov.b32 %fw2, %r24; and.b32 %r24, %r21, 0xFFFF0000; mov.b32 %fw3, %r24;\n\
             shl.b32 %r24, %r22, 16; mov.b32 %fw4, %r24; and.b32 %r24, %r22, 0xFFFF0000; mov.b32 %fw5, %r24;\n\
             shl.b32 %r24, %r23, 16; mov.b32 %fw6, %r24; and.b32 %r24, %r23, 0xFFFF0000; mov.b32 %fw7, %r24;\n\
             shl.b64 %rd8, %rd6, 2; add.u64 %rd8, %rd0, %rd8;\n",
    );
    for mi in 0..8usize {
        let _ = writeln!(
            out,
            "    @%pq{mi} ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd8];\n\
             \x20   @%pq{mi} ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd8 + 16];\n\
             \x20   @%pq{mi} fma.rn.f32 %fa{mi}, %fw0, %fx0, %fa{mi}; @%pq{mi} fma.rn.f32 %fa{mi}, %fw1, %fx1, %fa{mi};\n\
             \x20   @%pq{mi} fma.rn.f32 %fa{mi}, %fw2, %fx2, %fa{mi}; @%pq{mi} fma.rn.f32 %fa{mi}, %fw3, %fx3, %fa{mi};\n\
             \x20   @%pq{mi} fma.rn.f32 %fa{mi}, %fw4, %fx4, %fa{mi}; @%pq{mi} fma.rn.f32 %fa{mi}, %fw5, %fx5, %fa{mi};\n\
             \x20   @%pq{mi} fma.rn.f32 %fa{mi}, %fw6, %fx6, %fa{mi}; @%pq{mi} fma.rn.f32 %fa{mi}, %fw7, %fx7, %fa{mi};"
        );
        if mi < 7 {
            out.push_str("    add.u64 %rd8, %rd8, %rd14;\n");
        }
    }
    out.push_str(
        "    add.u32 %r5, %r5, 1024;\n\
             bra L_BPAIR_LOOP;\n\
         L_BPAIR_RED:\n\
             setp.eq.u32 %p1, %r2, 0;\n\
             mov.u64 %rd9, s_warp; cvt.u64.u32 %rd10, %r1; shl.b64 %rd10, %rd10, 2; add.u64 %rd9, %rd9, %rd10;\n",
    );
    for mi in 0..8usize {
        let off = mi * 16;
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft0, %fa{mi}, 16, 0x1f, 0xffffffff; add.f32 %fa{mi}, %fa{mi}, %ft0;\n\
             \x20   shfl.sync.bfly.b32 %ft0, %fa{mi},  8, 0x1f, 0xffffffff; add.f32 %fa{mi}, %fa{mi}, %ft0;\n\
             \x20   shfl.sync.bfly.b32 %ft0, %fa{mi},  4, 0x1f, 0xffffffff; add.f32 %fa{mi}, %fa{mi}, %ft0;\n\
             \x20   shfl.sync.bfly.b32 %ft0, %fa{mi},  2, 0x1f, 0xffffffff; add.f32 %fa{mi}, %fa{mi}, %ft0;\n\
             \x20   shfl.sync.bfly.b32 %ft0, %fa{mi},  1, 0x1f, 0xffffffff; add.f32 %fa{mi}, %fa{mi}, %ft0;\n\
             \x20   @%p1 st.shared.f32 [%rd9 + {off}], %fa{mi};"
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
             setp.ge.u32 %p2, %r0, %r10;\n\
             @%p2 bra L_BPAIR_EXIT;\n\
             mov.u64 %rd9, s_warp; cvt.u64.u32 %rd10, %r0; shl.b64 %rd10, %rd10, 4; add.u64 %rd9, %rd9, %rd10;\n\
             ld.shared.f32 %ft0, [%rd9 +  0]; ld.shared.f32 %ft1, [%rd9 +  4];\n\
             ld.shared.f32 %ft2, [%rd9 +  8]; ld.shared.f32 %ft3, [%rd9 + 12];\n\
             add.f32 %ft0, %ft0, %ft1; add.f32 %ft2, %ft2, %ft3; add.f32 %ft0, %ft0, %ft2;\n\
             mul.wide.u32 %rd11, %r0, %r11; cvt.u64.u32 %rd12, %r3; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd2, %rd11;\n\
             st.global.f32 [%rd11], %ft0;\n\
         L_BPAIR_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 2. sm86_nvfp4_hc_up_gate_mix_bn16_bm8_f32
    //    BN=16 full-MMA hc_up_gate_mix (`Grid=(ceil(H/16), ceil(M/8), 1)`, `Block=128`).
    //    Fills BOTH `%ma0/%ma2` (row r7) AND `%ma1/%ma3` (row r8=r7+8) of every `m16n8k16`!
    //    0-ULP bit-identical to `sm86_nvfp4_hc_up_gate_mix_from_f16_zstc_bm8_f32`!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_hc_up_gate_mix_bn16_bm8_f32(\n\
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
             .shared .align 16 .b8 s_mix[2048];\n\
             .reg .pred %p<10>, %p_v0, %p_v1;\n\
             .reg .b16  %hsa0, %hsa1, %hsb0, %hsb1;\n\
             .reg .b32  %ma<4>, %mb<4>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<38>, %rw<16>, %rt<3>;\n\
             .reg .u64  %rd<26>, %rd_sd0;\n\
             .reg .f32  %fa<4>, %fx<8>, %ft<4>, %fsc2, %fxv;\n\
             ld.param.u64 %rd0, [p_in_f16];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.f32 %fsc2, [p_scale2_up];\n\
             ld.param.u64 %rd3, [p_xn];\n\
             ld.param.u64 %rd4, [p_out];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_H]; ld.param.u32 %r12, [p_hc_count];\n\
             mov.u32 %r13, %ctaid.y; shl.b32 %r6, %r13, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_HCU31_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p_v0, %r7, %r11; setp.lt.u32 %p_v1, %r8, %r11;\n\
             mul.lo.u32 %r18, %r1, %r11; add.u32 %r18, %r18, %r7;\n\
             shl.b32 %r19, %r4, 4;\n\
             cvt.u64.u32 %rd8, %r18; shl.b64 %rd8, %rd8, 7; cvt.u64.u32 %rd9, %r19; add.u64 %rd8, %rd1, %rd8; add.u64 %rd8, %rd8, %rd9;\n\
             shl.b32 %r20, %r4, 1;\n\
             cvt.u64.u32 %rd10, %r18; shl.b64 %rd10, %rd10, 4; cvt.u64.u32 %rd9, %r20; add.u64 %rd10, %rd2, %rd10; add.u64 %rd10, %rd10, %rd9;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.u32 %rw8, 0; mov.u32 %rw9, 0; mov.u32 %rw10, 0; mov.u32 %rw11, 0;\n\
             mov.u32 %rw12, 0; mov.u32 %rw13, 0; mov.u32 %rw14, 0; mov.u32 %rw15, 0;\n\
             mov.b16 %hsa0, 0; mov.b16 %hsa1, 0; mov.b16 %hsb0, 0; mov.b16 %hsb1, 0;\n\
             @%p_v0 ld.global.nc.v4.u32 {%rw0,  %rw1,  %rw2,  %rw3},  [%rd8 +    0];\n\
             @%p_v0 ld.global.nc.v4.u32 {%rw4,  %rw5,  %rw6,  %rw7},  [%rd8 +   64];\n\
             @%p_v1 ld.global.nc.v4.u32 {%rw8,  %rw9,  %rw10, %rw11}, [%rd8 + 1024];\n\
             @%p_v1 ld.global.nc.v4.u32 {%rw12, %rw13, %rw14, %rw15}, [%rd8 + 1088];\n\
             @%p_v0 ld.global.nc.b16 %hsa0, [%rd10 +   0];\n\
             @%p_v0 ld.global.nc.b16 %hsa1, [%rd10 +   8];\n\
             @%p_v1 ld.global.nc.b16 %hsb0, [%rd10 + 128];\n\
             @%p_v1 ld.global.nc.b16 %hsb1, [%rd10 + 136];\n\
             shr.u32 %r14, %r0, 4; and.b32 %r15, %r0, 15;\n\
             shl.b32 %r16, %r13, 12; shl.b32 %r17, %r14, 9; add.u32 %r16, %r16, %r17;\n\
             shl.b32 %r17, %r15, 4; add.u32 %r16, %r16, %r17;\n\
             cvt.u64.u32 %rd5, %r16; add.u64 %rd5, %rd0, %rd5;\n\
             mov.u64 %rd6, s_d; shl.b32 %r23, %r14, 9;\n\
             ld.global.nc.v4.b32 {%mb0, %mb1, %mb2, %mb3}, [%rd5 +   0];\n\
             shl.b32 %r16, %r15, 1; xor.b32 %r17, %r16, %r14; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r23;\n\
             cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.v2.b32 [%rd7], {%mb0, %mb1};\n\
             add.u32 %r16, %r16, 1; xor.b32 %r17, %r16, %r14; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r23;\n\
             cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.v2.b32 [%rd7], {%mb2, %mb3};\n\
             ld.global.nc.v4.b32 {%mb0, %mb1, %mb2, %mb3}, [%rd5 + 256];\n\
             shl.b32 %r16, %r15, 1; add.u32 %r16, %r16, 32; xor.b32 %r17, %r16, %r14; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r23;\n\
             cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.v2.b32 [%rd7], {%mb0, %mb1};\n\
             add.u32 %r16, %r16, 1; xor.b32 %r17, %r16, %r14; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r23;\n\
             cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.v2.b32 [%rd7], {%mb2, %mb3};\n\
             bar.sync 0;\n\
             shl.b32 %r21, %r3, 9; cvt.u64.u32 %rd_sd0, %r21; add.u64 %rd_sd0, %rd6, %rd_sd0;\n\
             shl.b32 %r22, %r4, 3;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n",
    );
    for ch in 0..2usize {
        let hsa = if ch == 0 { "%hsa0" } else { "%hsa1" };
        let hsb = if ch == 0 { "%hsb0" } else { "%hsb1" };
        let wa_base = ch * 4;
        let wb_base = 8 + ch * 4;
        let sl_base = ch * 32;
        let _ = writeln!(
            out,
            "    // @E4M3X2_F16X2 {hsa} %sca\n\
             \x20   // @E4M3X2_F16X2 {hsb} %scb\n\
             \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             \x20   prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;"
        );
        for sub in 0..8usize {
            let wa = format!("%rw{}", wa_base + (sub >> 1));
            let wb = format!("%rw{}", wb_base + (sub >> 1));
            let is_hi = (sub & 1) != 0;
            let sca = if sub < 4 { "%sca0" } else { "%sca1" };
            let scb = if sub < 4 { "%scb0" } else { "%scb1" };
            let sl_c = sl_base + sub;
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
             setp.lt.u32 %p2, %r28, %r24;\n\
             and.pred %p4, %p2, %p_v0; and.pred %p5, %p2, %p_v1;\n\
             shl.b32 %r25, %r11, 2;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd14, %r29, %r25; cvt.u64.u32 %rd15, %r18; add.u64 %rd14, %rd14, %rd15;\n\
             shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd3, %rd14;\n\
             mul.rn.f32 %fa0, %fa0, %fsc2;\n\
             mul.rn.f32 %ft0, %fa0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             mov.f32 %fxv, 0.0; @%p4 ld.global.nc.f32 %fxv, [%rd14 +  0];\n\
             mul.rn.f32 %fa0, %ft0, %fxv;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2;\n\
             mul.rn.f32 %ft2, %fa2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.rn.f32 %ft2, %ft2;\n\
             mov.f32 %fxv, 0.0; @%p5 ld.global.nc.f32 %fxv, [%rd14 + 32];\n\
             mul.rn.f32 %fa2, %ft2, %fxv;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p3, %r28, %r24;\n\
             and.pred %p6, %p3, %p_v0; and.pred %p7, %p3, %p_v1;\n\
             cvt.u64.u32 %rd16, %r25; shl.b64 %rd16, %rd16, 2; add.u64 %rd14, %rd14, %rd16;\n\
             mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %ft1, %fa1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1;\n\
             mov.f32 %fxv, 0.0; @%p6 ld.global.nc.f32 %fxv, [%rd14 +  0];\n\
             mul.rn.f32 %fa1, %ft1, %fxv;\n\
             mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             mul.rn.f32 %ft3, %fa3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.rn.f32 %ft3, %ft3;\n\
             mov.f32 %fxv, 0.0; @%p7 ld.global.nc.f32 %fxv, [%rd14 + 32];\n\
             mul.rn.f32 %fa3, %ft3, %fxv;\n\
             mov.u64 %rd18, s_mix;\n\
             shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd19, %r26; add.u64 %rd19, %rd18, %rd19;\n\
             st.shared.v4.f32 [%rd19], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p8, %r1, 0; @%p8 bra L_HCU31_EXIT;\n\
             cvt.u64.u32 %rd20, %r27; add.u64 %rd20, %rd18, %rd20;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd20", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, 0.25; mul.rn.f32 %fa1, %fa1, 0.25;\n\
             mul.rn.f32 %fa2, %fa2, 0.25; mul.rn.f32 %fa3, %fa3, 0.25;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p2, %r28, %r24; @!%p2 bra L_HCU31_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd21, %r29, %r11; cvt.u64.u32 %rd22, %r7; add.u64 %rd21, %rd21, %rd22;\n\
             shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;\n\
             @%p_v0 st.global.f32 [%rd21 +  0], %fa0;\n\
             @%p_v1 st.global.f32 [%rd21 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_HCU31_EXIT;\n\
             cvt.u64.u32 %rd22, %r11; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
             @%p_v0 st.global.f32 [%rd21 +  0], %fa1;\n\
             @%p_v1 st.global.f32 [%rd21 + 32], %fa3;\n\
         L_HCU31_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 3. sm86_nvfp4_hc_down_inj_bn32_sk16_fused_f32
    //    BN=32 256-thread fused hc.down + hc.inject (`Grid=(9, ceil(M/8), 16)`, `Block=256`).
    //    2 warp-quads share ONE `s_x[8192]` -> 2x less d_xn traffic & 2x fewer atomic barriers!
    //    0-ULP bit-identical to `sm86_nvfp4_hc_down_inj_bn16_sk16_fused_f32`!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_hc_down_inj_bn32_sk16_fused_f32(\n\
             .param .u64 p_x, .param .u64 p_w_u8, .param .u64 p_s_e4m3, .param .u64 p_w_inj_bf16,\n\
             .param .u64 p_part, .param .u64 p_ctr,\n\
             .param .f32 p_scale2_dn, .param .f32 p_inv_hc, .param .u64 p_out_inj, .param .u64 p_out_f16,\n\
             .param .u32 p_M, .param .u32 p_N, .param .u32 p_N_inj, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .shared .align 4 .u32 s_done[1];\n\
             .reg .pred %p<12>, %p_inj, %p_ld, %p_inv, %p_q1;\n\
             .reg .b16  %hsa, %hsb;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<46>, %rw<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs0, %rd_sx0;\n\
             .reg .f32  %fa<4>, %fb<4>, %fc<4>, %fd<4>, %fx<8>, %ft0, %fv0, %fv1, %fsc2_dn, %finv;\n\
             ld.param.u64 %rd0, [p_x]; ld.param.u64 %rd1, [p_w_u8]; ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.u64 %rd4, [p_w_inj_bf16]; ld.param.u64 %rd3, [p_part];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r30, [p_N_inj]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r44, %r0, 7;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r1, %r1, 3;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_HCD32_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 5;\n\
             setp.ge.u32 %p_inj, %r5, %r11;\n\
             shl.b32 %r45, %r44, 4; add.u32 %r5, %r5, %r45;\n\
             mov.u32 %r25, %ctaid.z;\n\
             add.u32 %r33, %r11, %r30;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n",
    );
    emit_smem_sx256_setup(&mut out);
    out.push_str(
        "    @%p_inj bra L_HCD32_INJ;\n\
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
    emit_smem_sx256_load(&mut out, "%r25", "cvt.rn.f16x2.f32");
    emit_smem_bn16_substeps(&mut out, "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    bra L_HCD32_RED;\n\
         L_HCD32_INJ:\n\
             setp.ne.u32 %p_q1, %r44, 0;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             add.u32 %r7, %r11, %r3; setp.lt.u32 %p9, %r3, %r30; setp.lt.u32 %p10, %r3, 0;\n\
             shl.b32 %r9, %r25, 10; shl.b32 %r18, %r1, 8; add.u32 %r9, %r9, %r18; shl.b32 %r18, %r4, 6; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd6, %r3, %r12; shl.b64 %rd6, %rd6, 1; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd4, %rd6;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd6 +  0];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd6 + 16];\n",
    );
    emit_smem_sx256_load(&mut out, "%r25", "cvt.rn.bf16x2.f32");
    out.push_str("    @%p_q1 bra L_HCD32_RED;\n");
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
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd6 + 32];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd6 + 48];\n",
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
        "L_HCD32_RED:\n\
             bar.sync 0;\n\
             mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r44, 11; shl.b32 %r38, %r1, 9; add.u32 %r26, %r26, %r38;\n\
             shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_HCD32_SYNC;\n\
             setp.ne.u32 %p_q1, %r44, 0; and.pred %p2, %p_inj, %p_q1; @%p2 bra L_HCD32_SYNC;\n\
             shl.b32 %r38, %r44, 11; add.u32 %r38, %r38, %r27;\n\
             cvt.u64.u32 %rd10, %r38; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_HCD32_W0DONE;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 4; cvt.u64.u32 %rd12, %r25; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +   0], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 512], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_HCD32_W0DONE;\n\
             cvt.u64.u32 %rd13, %r33; shl.b64 %rd13, %rd13, 6; add.u64 %rd11, %rd11, %rd13;\n\
             @%p9  st.global.f32 [%rd11 +   0], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 512], %fa3;\n\
         L_HCD32_W0DONE:\n\
             membar.gl;\n\
         L_HCD32_SYNC:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p5, %r0, 0; @%p5 bra L_HCD32_CHK;\n\
             ld.param.u64 %rd21, [p_ctr];\n\
             mov.u32 %r37, %nctaid.x; mov.u32 %r38, %ctaid.y; mov.u32 %r39, %ctaid.x;\n\
             mad.lo.u32 %r37, %r38, %r37, %r39;\n\
             cvt.u64.u32 %rd22, %r37; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
             atom.global.add.u32 %r40, [%rd21], 1;\n\
             st.shared.u32 [s_done], %r40;\n\
             setp.eq.u32 %p6, %r40, 15;\n\
             @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_HCD32_CHK:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r40, [s_done];\n\
             setp.ne.u32 %p6, %r40, 15; @%p6 bra L_HCD32_EXIT;\n\
             ld.param.f32 %fsc2_dn, [p_scale2_dn]; ld.param.f32 %finv, [p_inv_hc];\n\
             mov.u32 %r38, %ctaid.y; mov.u32 %r39, %ctaid.x;\n\
             @%p_inj bra L_HCD32_RINJ;\n\
             // Last CTA (sk=16): 256 threads cover 8 rows x 32 cols in 1 parallel step!\n\
             shr.u32 %r41, %r0, 5; and.b32 %r42, %r0, 31;\n\
             shl.b32 %r43, %r39, 5; add.u32 %r43, %r43, %r42;\n\
             setp.lt.u32 %p2, %r41, %r24;\n\
             setp.gt.f32 %p_inv, %finv, 0.0;\n\
             mov.f32 %fv0, 0.0;\n\
             @!%p2 bra L_HCD32_PACK;\n\
             add.u32 %r12, %r6, %r41;\n\
             mul.lo.u32 %r13, %r12, %r33; add.u32 %r13, %r13, %r43;\n\
             cvt.u64.u32 %rd14, %r13; shl.b64 %rd14, %rd14, 6; add.u64 %rd14, %rd3, %rd14;\n\
             ld.global.cg.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd14 +  0];\n\
             ld.global.cg.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd14 + 16];\n\
             ld.global.cg.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd14 + 32];\n\
             ld.global.cg.v4.f32 {%fd0, %fd1, %fd2, %fd3}, [%rd14 + 48];\n\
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
         L_HCD32_PACK:\n\
             shfl.sync.down.b32 %fv1, %fv0, 1, 0x1f, 0xffffffff;\n\
             and.b32 %r14, %r42, 1; setp.ne.u32 %p3, %r14, 0; @%p3 bra L_HCD32_EXIT;\n\
             cvt.rn.f16x2.f32 %mb0, %fv1, %fv0;\n\
             shl.b32 %r14, %r38, 12; shl.b32 %r15, %r41, 9; add.u32 %r14, %r14, %r15;\n\
             shl.b32 %r15, %r43, 1; add.u32 %r14, %r14, %r15;\n\
             ld.param.u64 %rd15, [p_out_f16]; cvt.u64.u32 %rd16, %r14; add.u64 %rd15, %rd15, %rd16;\n\
             st.global.b32 [%rd15], %mb0;\n\
             ret;\n\
         L_HCD32_RINJ:\n\
             setp.ge.u32 %p2, %r0, 32; @%p2 bra L_HCD32_EXIT;\n\
             shr.u32 %r41, %r0, 2; and.b32 %r42, %r0, 3;\n\
             setp.ge.u32 %p3, %r41, %r24; @%p3 bra L_HCD32_EXIT;\n\
             setp.ge.u32 %p4, %r42, %r30; @%p4 bra L_HCD32_EXIT;\n\
             add.u32 %r12, %r6, %r41;\n\
             mul.lo.u32 %r13, %r12, %r33; add.u32 %r13, %r13, 256; add.u32 %r13, %r13, %r42;\n\
             cvt.u64.u32 %rd14, %r13; shl.b64 %rd14, %rd14, 6; add.u64 %rd14, %rd3, %rd14;\n\
             ld.global.cg.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd14 +  0];\n\
             ld.global.cg.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd14 + 16];\n\
             ld.global.cg.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd14 + 32];\n\
             ld.global.cg.v4.f32 {%fd0, %fd1, %fd2, %fd3}, [%rd14 + 48];\n\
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
             ld.param.u64 %rd15, [p_out_inj];\n\
             mul.lo.u32 %r14, %r12, %r30; add.u32 %r14, %r14, %r42;\n\
             cvt.u64.u32 %rd16, %r14; shl.b64 %rd16, %rd16, 2; add.u64 %rd15, %rd15, %rd16;\n\
             st.global.f32 [%rd15], %fv0;\n\
         L_HCD32_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 4. sm86_nvfp4_dec_1tile_bn32_gz8_fused_f32
    //    BN=32 256-thread 1-tile gz=8 fused decode (`K=4096`, `Grid=(N/32, ceil(M/8), 8)`, `Block=256`).
    //    Halves X reads and atomic barriers vs `bn16_gz8_fused` -> 0-ULP bit-identical!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_dec_1tile_bn32_gz8_fused_f32(\n\
             .param .u64 p_x, .param .u64 p_w, .param .u64 p_s, .param .u64 p_part, .param .u64 p_ctr,\n\
             .param .f32 p_scale2, .param .u64 p_out, .param .u64 p_accum_scale,\n\
             .param .u32 p_M, .param .u32 p_N, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .shared .align 4 .u32 s_done[1];\n\
             .reg .pred %p<12>, %p_ld;\n\
             .reg .b16  %hsa, %hsb;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<44>, %rw<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs0, %rd_sx0;\n\
             .reg .f32  %fa<4>, %fx<8>, %fr<8>, %fsc2, %fas, %fo;\n\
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
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_D32F_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r25, %ctaid.z;\n\
             add.u32 %r7, %r42, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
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
    emit_smem_sx256_setup(&mut out);
    emit_smem_sx256_load(&mut out, "%r25", "cvt.rn.f16x2.f32");
    out.push_str("    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n");
    emit_smem_bn16_substeps(&mut out, "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    bar.sync 0;\n\
             mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r40, 11; shl.b32 %r43, %r1, 9; add.u32 %r26, %r26, %r43;\n\
             shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_D32F_SYNC;\n\
             shl.b32 %r43, %r40, 11; add.u32 %r43, %r43, %r27;\n\
             cvt.u64.u32 %rd10, %r43; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    mul.lo.u32 %r30, %r25, %r10;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_D32F_W0DONE;\n\
             add.u32 %r29, %r6, %r28; add.u32 %r29, %r29, %r30;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_D32F_W0DONE;\n\
             cvt.u64.u32 %rd13, %r11; shl.b64 %rd13, %rd13, 2; add.u64 %rd11, %rd11, %rd13;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa3;\n\
         L_D32F_W0DONE:\n\
             membar.gl;\n\
         L_D32F_SYNC:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p5, %r0, 0; @%p5 bra L_D32F_CHK;\n\
             ld.param.u64 %rd21, [p_ctr];\n\
             mov.u32 %r31, %nctaid.x; mov.u32 %r32, %ctaid.y; mov.u32 %r33, %ctaid.x;\n\
             mad.lo.u32 %r31, %r32, %r31, %r33;\n\
             cvt.u64.u32 %rd22, %r31; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
             atom.global.add.u32 %r34, [%rd21], 1;\n\
             st.shared.u32 [s_done], %r34;\n\
             setp.eq.u32 %p6, %r34, 7;\n\
             @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_D32F_CHK:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r34, [s_done];\n\
             setp.ne.u32 %p6, %r34, 7; @%p6 bra L_D32F_EXIT;\n\
             // Last CTA (gz=8): 256 threads cover 8 rows x 32 cols in 1 parallel step!\n\
             shr.u32 %r35, %r0, 5; and.b32 %r36, %r0, 31;\n\
             setp.ge.u32 %p7, %r35, %r24; @%p7 bra L_D32F_EXIT;\n\
             add.u32 %r37, %r5, %r36;\n\
             setp.ge.u32 %p8, %r37, %r11; @%p8 bra L_D32F_EXIT;\n\
             add.u32 %r38, %r6, %r35;\n\
             mul.wide.u32 %rd14, %r10, %r11; shl.b64 %rd14, %rd14, 2;\n\
             mul.wide.u32 %rd15, %r38, %r11; cvt.u64.u32 %rd16, %r37; add.u64 %rd15, %rd15, %rd16; shl.b64 %rd15, %rd15, 2;\n\
             add.u64 %rd17, %rd3, %rd15;\n\
             ld.global.cg.f32 %fr0, [%rd17]; add.u64 %rd17, %rd17, %rd14;\n\
             ld.global.cg.f32 %fr1, [%rd17]; add.u64 %rd17, %rd17, %rd14;\n\
             ld.global.cg.f32 %fr2, [%rd17]; add.u64 %rd17, %rd17, %rd14;\n\
             ld.global.cg.f32 %fr3, [%rd17]; add.u64 %rd17, %rd17, %rd14;\n\
             ld.global.cg.f32 %fr4, [%rd17]; add.u64 %rd17, %rd17, %rd14;\n\
             ld.global.cg.f32 %fr5, [%rd17]; add.u64 %rd17, %rd17, %rd14;\n\
             ld.global.cg.f32 %fr6, [%rd17]; add.u64 %rd17, %rd17, %rd14;\n\
             ld.global.cg.f32 %fr7, [%rd17];\n\
             add.rn.f32 %fr0, %fr0, %fr1; add.rn.f32 %fr2, %fr2, %fr3;\n\
             add.rn.f32 %fr4, %fr4, %fr5; add.rn.f32 %fr6, %fr6, %fr7;\n\
             add.rn.f32 %fr0, %fr0, %fr2; add.rn.f32 %fr4, %fr4, %fr6;\n\
             add.rn.f32 %fr0, %fr0, %fr4;\n\
             ld.param.f32 %fsc2, [p_scale2]; mul.rn.f32 %fr0, %fr0, %fsc2;\n\
             ld.param.u64 %rd18, [p_out]; add.u64 %rd18, %rd18, %rd15;\n\
             ld.param.u64 %rd19, [p_accum_scale];\n\
             setp.eq.u64 %p9, %rd19, 0; @%p9 bra L_D32F_ST;\n\
             cvt.u64.u32 %rd20, %r38; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd19, %rd20;\n\
             ld.global.nc.f32 %fas, [%rd20];\n\
             ld.global.f32 %fo, [%rd18];\n\
             fma.rn.f32 %fr0, %fr0, %fas, %fo;\n\
         L_D32F_ST:\n\
             st.global.f32 [%rd18], %fr0;\n\
         L_D32F_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 5. sm86_nvfp4_dec_bn32_k512_f32
    //    1-wave BN=32 (`Grid=(N/32, ceil(M/8), 1)`, `Block=256`, ZERO K-loop, ZERO atomics!)
    //    for `shared_expert.down_proj` (`K=512, N=2048` -> 64 CTAs = 1 wave on 82 SMs!).
    //    0-ULP bit-identical to `sm120_nvfp4_smem_zstc_dec_bm8_bn16_sk4_f32`!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_dec_bn32_k512_f32(\n\
             .param .u64 p_x, .param .u64 p_w, .param .u64 p_s,\n\
             .param .f32 p_scale2, .param .u64 p_out, .param .u64 p_accum_scale,\n\
             .param .u32 p_M, .param .u32 p_N, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .reg .pred %p<12>, %p_ld;\n\
             .reg .b16  %hsa, %hsb;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<44>, %rw<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs0, %rd_sx0;\n\
             .reg .f32  %fa<4>, %fx<8>, %fsc2, %fas0, %fas1, %fo;\n\
             ld.param.u64 %rd0, [p_x]; ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_s];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out]; ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r40, %r0, 7;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r1, %r1, 3;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 5;\n\
             shl.b32 %r41, %r40, 4; add.u32 %r42, %r5, %r41;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_DK512_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             add.u32 %r7, %r42, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shr.u32 %r14, %r12, 1;\n\
             shl.b32 %r9, %r1, 6; shl.b32 %r18, %r4, 4; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd5, %rd5, %rd8; add.u64 %rd5, %rd1, %rd5;\n\
             shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13; add.u64 %rd20, %rd5, %rd16;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd5];\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
             shr.u32 %r13, %r12, 4;\n\
             shl.b32 %r16, %r1, 3; shl.b32 %r18, %r4, 1; add.u32 %r16, %r16, %r18;\n\
             mul.wide.u32 %rd6, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             shl.b32 %r17, %r13, 3; cvt.u64.u32 %rd17, %r17; add.u64 %rd19, %rd6, %rd17;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9  ld.global.nc.b16 %hsa, [%rd6];\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd19];\n\
             mov.u32 %r25, 0;\n",
    );
    emit_smem_sx256_setup(&mut out);
    emit_smem_sx256_load(&mut out, "%r25", "cvt.rn.f16x2.f32");
    out.push_str("    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n");
    emit_smem_bn16_substeps(&mut out, "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    bar.sync 0;\n\
             mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r40, 11; shl.b32 %r43, %r1, 9; add.u32 %r26, %r26, %r43;\n\
             shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_DK512_EXIT;\n\
             shl.b32 %r43, %r40, 11; add.u32 %r43, %r43, %r27;\n\
             cvt.u64.u32 %rd10, %r43; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_DK512_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             setp.ne.u64 %p5, %rd4, 0;\n\
             @!%p5 bra L_DK512_ST0;\n\
             cvt.u64.u32 %rd14, %r29; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd4, %rd14;\n\
             ld.global.nc.f32 %fas0, [%rd14];\n\
             @%p9  ld.global.f32 %fo, [%rd11 +  0];\n\
             @%p9  fma.rn.f32 %fa0, %fa0, %fas0, %fo;\n\
             @%p10 ld.global.f32 %fo, [%rd11 + 32];\n\
             @%p10 fma.rn.f32 %fa2, %fa2, %fas0, %fo;\n\
         L_DK512_ST0:\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_DK512_EXIT;\n\
             cvt.u64.u32 %rd13, %r11; shl.b64 %rd13, %rd13, 2; add.u64 %rd11, %rd11, %rd13;\n\
             @!%p5 bra L_DK512_ST1;\n\
             add.u32 %r29, %r29, 1;\n\
             cvt.u64.u32 %rd14, %r29; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd4, %rd14;\n\
             ld.global.nc.f32 %fas1, [%rd14];\n\
             @%p9  ld.global.f32 %fo, [%rd11 +  0];\n\
             @%p9  fma.rn.f32 %fa1, %fa1, %fas1, %fo;\n\
             @%p10 ld.global.f32 %fo, [%rd11 + 32];\n\
             @%p10 fma.rn.f32 %fa3, %fa3, %fas1, %fo;\n\
         L_DK512_ST1:\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa3;\n\
         L_DK512_EXIT:\n\
             ret;\n}\n\n",
    );

    out
}

pub fn build_sm86_fast31_ptx(cc_major: u32, cc_minor: u32) -> String {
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
