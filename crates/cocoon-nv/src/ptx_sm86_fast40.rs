//! Ampere `sm_86` fast40 zero-`bar.sync` Register-`X` decode_b8 0-ULP PTX suite (`cycle3-r117`).
//! Immutable append-only PTX module loaded ONLY on Ampere (`major == 8 && minor < 9`, never on
//! Ada `sm_89`, Hopper `sm_90`, or Blackwell `sm_120/121`), leaving all other families 0-ULP untouched.
//!
//! Eliminates SMEM `s_x` staging and all in-loop `bar.sync` barriers across the 5 critical
//! `sm_86` `decode_b8` NVFP4 kernels by caching `M <= 8` input `X` directly in `%xb<16>` registers
//! (matching `lm_head_bn64`'s 760 GB/s architecture) with 2-bank W+S prefetch and `Block = 128`:
//! 1. `sm86_nvfp4_reg_bn64_multi3_sk4_f32`:
//!    `BN=64` (4 N-tiles sharing `%xb<16>`), `Block=128`, 0 `bar.sync` in K-loop, 2-bank W+S prefetch.
//! 2. `sm86_nvfp4_reg_dec_1tile_bn32_gz4_fused_f32`:
//!    `BN=32` (2 N-tiles), `gz=4`, `Block=128`, 0 `bar.sync` in MMAs, single `bar.sync` for kb0+kb1.
//! 3. `sm86_nvfp4_reg_hc_down_inj_bn32_sk8_fused_f32`:
//!    `BN=32` (2 N-tiles) + BF16 `inj`, `sk=8` (`72` CTAs = 1 wave on 82 SMs), `Block=128`, 0 `bar.sync` in MMAs.
//! 4. `sm86_nvfp4_reg_hc_up_gate_mix_bn16_bm8_f32`:
//!    `BN=16`, `Block=128`, zero `s_d` SMEM, zero pre-MMA `bar.sync`, hoisted `d_xn` loads before MMAs.
//! 5. `sm86_nvfp4_reg_moe_ptrtbl_zstc_gu_bn32_128_v6_f32`:
//!    `BN=32` Gate+Up+SwiGLU, `Block=128`, zero `s_x` SMEM, 0 `bar.sync` in K-loop, active-lane-only `X` loads.

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm86_fast40.rs")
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

/// Load 8 substeps (32 F32 elements = 128B contiguous) for lane's `(r3, r4)` into `%xb0..%xb15`.
fn emit_reg_x_load_f32(out: &mut String, base_ptr: &str, pred: &str, cvt_op: &str) {
    for sub in 0..8usize {
        let off = sub * 16;
        let x0 = sub * 2;
        let x1 = x0 + 1;
        let _ = writeln!(
            out,
            "    mov.b32 %xb{x0}, 0; mov.b32 %xb{x1}, 0;\n\
             \x20   @{pred} ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{base_ptr} + {off}];\n\
             \x20   @{pred} {cvt_op} %xb{x0}, %fx1, %fx0;\n\
             \x20   @{pred} {cvt_op} %xb{x1}, %fx3, %fx2;"
        );
    }
}

/// 8 NVFP4 `m16n8k16` substeps using register-cached `%xb0..%xb15` (ZERO SMEM, ZERO swizzle ALU!).
fn emit_reg_bn16_substeps(out: &mut String, w_pfx: &str, hsa: &str, hsb: &str, acc: &str) {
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
        let x0 = sub * 2;
        let x1 = x0 + 1;
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   shr.u32 %r36, {wb}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{x0}, %xb{x1}}}, {acc};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{x0}, %xb{x1}}}, {acc};"
            );
        }
    }
}

fn build_body() -> String {
    let mut out = String::with_capacity(128 * 1024);

    // ========================================================================
    // 1. sm86_nvfp4_reg_bn64_multi3_sk4_f32
    //    Block=128 (4 warps = sk4), BN=64 (4 N-tiles sharing register %xb<16>).
    //    ZERO s_x SMEM, ZERO bar.sync in K-loop, 2-bank W+S prefetch across all 4 tiles!
    //    Grid=(t0 + t1 + n2/64, ceil(M/8), 1), Block=(128, 1, 1), n0/n1/n2 % 64 == 0, K % 512 == 0.
    //    Strict 0-ULP == sm86_nvfp4_smem_bn32_multi3_sk4_f32!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_reg_bn64_multi3_sk4_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w0, .param .u64 p_s0, .param .f32 p_sc0, .param .u64 p_o0, .param .u32 p_n0, .param .u32 p_t0,\n\
             .param .u64 p_w1, .param .u64 p_s1, .param .f32 p_sc1, .param .u64 p_o1, .param .u32 p_n1, .param .u32 p_t1,\n\
             .param .u64 p_w2, .param .u64 p_s2, .param .f32 p_sc2, .param .u64 p_o2, .param .u32 p_n2,\n\
             .param .u32 p_M,  .param .u32 p_K\n\
         )\n\
         .maxntid 128, 1, 1\n\
         {\n\
             .shared .align 16 .b8 s_red[8192];\n\
             .reg .pred %p<12>, %pr0;\n\
             .reg .b16  %hsa, %hsb, %hsan, %hsbn;\n\
             .reg .b32  %ma<4>, %xb<16>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<42>, %rw<8>, %rwn<8>, %rt<3>;\n\
             .reg .u64  %rd<28>, %rd_w8, %rd_w16, %rd_s8, %rd_s16;\n\
             .reg .f32  %fa<16>, %fx<8>, %fsc2;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r30, [p_t0]; ld.param.u32 %r31, [p_t1];\n\
             mov.u32 %r32, %ctaid.x;\n\
             setp.lt.u32 %p0, %r32, %r30; @%p0 bra L_RM3_M0;\n\
             sub.u32 %r32, %r32, %r30;\n\
             setp.lt.u32 %p0, %r32, %r31; @%p0 bra L_RM3_M1;\n\
             sub.u32 %r32, %r32, %r31;\n\
             ld.param.u64 %rd1, [p_w2]; ld.param.u64 %rd2, [p_s2]; ld.param.f32 %fsc2, [p_sc2]; ld.param.u64 %rd3, [p_o2]; ld.param.u32 %r11, [p_n2];\n\
             bra L_RM3_SEL;\n\
         L_RM3_M0:\n\
             ld.param.u64 %rd1, [p_w0]; ld.param.u64 %rd2, [p_s0]; ld.param.f32 %fsc2, [p_sc0]; ld.param.u64 %rd3, [p_o0]; ld.param.u32 %r11, [p_n0];\n\
             bra L_RM3_SEL;\n\
         L_RM3_M1:\n\
             ld.param.u64 %rd1, [p_w1]; ld.param.u64 %rd2, [p_s1]; ld.param.f32 %fsc2, [p_sc1]; ld.param.u64 %rd3, [p_o1]; ld.param.u32 %r11, [p_n1];\n\
         L_RM3_SEL:\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_RM3_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             setp.lt.u32 %pr0, %r3, %r24;\n\
             shl.b32 %r5, %r32, 6;\n\
             add.u32 %r7, %r5, %r3;\n\
             // W & S base pointers for Tile 0 row r7 (strided by rd_w16 / rd_s16 for tiles 1..3)\n\
             shr.u32 %r14, %r12, 1;\n\
             shl.b32 %r9, %r1, 6; shl.b32 %r18, %r4, 4; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd5, %rd5, %rd8; add.u64 %rd5, %rd1, %rd5;\n\
             shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd_w8, %r13;\n\
             shl.b32 %r13, %r14, 4; cvt.u64.u32 %rd_w16, %r13;\n\
             shr.u32 %r13, %r12, 4;\n\
             shl.b32 %r16, %r1, 3; shl.b32 %r18, %r4, 1; add.u32 %r16, %r16, %r18;\n\
             mul.wide.u32 %rd6, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             shl.b32 %r17, %r13, 3; cvt.u64.u32 %rd_s8, %r17;\n\
             shl.b32 %r17, %r13, 4; cvt.u64.u32 %rd_s16, %r17;\n\
             // Register-X base ptr: X[min(r6+r3, M-1), r1*128 + r4*32] (bytes)\n\
             sub.u32 %r20, %r24, 1; min.u32 %r20, %r3, %r20; add.u32 %r20, %r6, %r20;\n\
             shl.b32 %r21, %r1, 7; shl.b32 %r22, %r4, 5; add.u32 %r21, %r21, %r22;\n\
             mul.wide.u32 %rd7, %r20, %r12; cvt.u64.u32 %rd8, %r21; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             shr.u32 %r15, %r12, 9;\n",
    );
    for i in 0..16usize {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str(
        "    mov.u32 %r25, 0;\n\
         L_RM3_KB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_RM3_RED;\n\
             // Hoist Tile 0 W+S BEFORE X loads!\n\
             shl.b32 %r28, %r25, 8; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             add.u64 %rd21, %rd20, %rd_w8;\n\
             ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd21];\n\
             shl.b32 %r28, %r25, 5; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             ld.global.nc.b16 %hsa, [%rd19];\n\
             add.u64 %rd22, %rd19, %rd_s8;\n\
             ld.global.nc.b16 %hsb, [%rd22];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd7, %rd24;\n",
    );
    emit_reg_x_load_f32(&mut out, "%rd24", "%pr0", "cvt.rn.f16x2.f32");
    for t in 0..4usize {
        let cur_even = (t & 1) == 0;
        let (w_cur, ha_cur, hb_cur) = if cur_even { ("%rw", "%hsa", "%hsb") } else { ("%rwn", "%hsan", "%hsbn") };
        let (w_nxt, ha_nxt, hb_nxt) = if cur_even { ("%rwn", "%hsan", "%hsbn") } else { ("%rw", "%hsa", "%hsb") };
        if t < 3 {
            let _ = writeln!(
                out,
                "    add.u64 %rd20, %rd20, %rd_w16;\n\
                 \x20   ld.global.nc.v4.u32 {{{w_nxt}0, {w_nxt}1, {w_nxt}2, {w_nxt}3}}, [%rd20];\n\
                 \x20   add.u64 %rd21, %rd20, %rd_w8;\n\
                 \x20   ld.global.nc.v4.u32 {{{w_nxt}4, {w_nxt}5, {w_nxt}6, {w_nxt}7}}, [%rd21];\n\
                 \x20   add.u64 %rd19, %rd19, %rd_s16;\n\
                 \x20   ld.global.nc.b16 {ha_nxt}, [%rd19];\n\
                 \x20   add.u64 %rd22, %rd19, %rd_s8;\n\
                 \x20   ld.global.nc.b16 {hb_nxt}, [%rd22];"
            );
        }
        let acc = format!("{{%fa{}, %fa{}, %fa{}, %fa{}}}", t * 4, t * 4 + 1, t * 4 + 2, t * 4 + 3);
        emit_reg_bn16_substeps(&mut out, w_cur, ha_cur, hb_cur, &acc);
    }
    out.push_str(
        "    add.u32 %r25, %r25, 1;\n\
             bra L_RM3_KB;\n\
         L_RM3_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n",
    );
    for t in 0..4usize {
        let _ = writeln!(
            out,
            "    st.shared.v4.f32 [%rd9 + {}], {{%fa{}, %fa{}, %fa{}, %fa{}}};",
            t * 2048, t * 4, t * 4 + 1, t * 4 + 2, t * 4 + 3
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
             // All 4 warps reduce 1 N-tile each in parallel (r1 = tile 0..3)!\n\
             shl.b32 %r26, %r1, 11; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd10, %r26; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             shl.b32 %r38, %r1, 4; add.u32 %r7, %r7, %r38;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_RM3_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fa0;\n\
             st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_RM3_EXIT;\n\
             cvt.u64.u32 %rd13, %r11; shl.b64 %rd13, %rd13, 2; add.u64 %rd11, %rd11, %rd13;\n\
             st.global.f32 [%rd11 +  0], %fa1;\n\
             st.global.f32 [%rd11 + 32], %fa3;\n\
         L_RM3_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 2. sm86_nvfp4_reg_dec_1tile_bn32_gz4_fused_f32
    //    Block=128, BN=32 (2 N-tiles), gz=4 (`K=4096`, `Grid=(N/32, ceil(M/8), 4)`).
    //    ZERO s_x SMEM, ZERO bar.sync during kb0+kb1 MMAs, single bar.sync for kb0+kb1 sk4 reduce!
    //    Strict 0-ULP == sm86_nvfp4_dec_1tile_bn32_gz4_fused_f32 == gz8_fused!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_reg_dec_1tile_bn32_gz4_fused_f32(\n\
             .param .u64 p_x, .param .u64 p_w, .param .u64 p_s, .param .u64 p_part, .param .u64 p_ctr,\n\
             .param .f32 p_scale2, .param .u64 p_out, .param .u64 p_accum_scale,\n\
             .param .u32 p_M, .param .u32 p_N, .param .u32 p_K\n\
         )\n\
         .maxntid 128, 1, 1\n\
         {\n\
             .shared .align 16 .b8 s_red[8192];\n\
             .shared .align 4 .u32 s_done[1];\n\
             .reg .pred %p<14>, %pr0;\n\
             .reg .b16  %hsa, %hsb, %hsan, %hsbn;\n\
             .reg .b32  %ma<4>, %xb<16>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<46>, %rw<8>, %rwn<8>, %rt<3>;\n\
             .reg .u64  %rd<28>, %rd_w8, %rd_w16, %rd_s8, %rd_s16;\n\
             .reg .f32  %fa<8>, %fb<8>, %fx<8>, %fr<4>, %fsc2, %fas, %fo;\n\
             ld.param.u64 %rd0, [p_x]; ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_s];\n\
             ld.param.u64 %rd3, [p_part];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 5;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_RD32_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             setp.lt.u32 %pr0, %r3, %r24;\n\
             // r25 = z (0..3), r44 = 2*z (kb0), r45 = 2*z+1 (kb1)\n\
             mov.u32 %r25, %ctaid.z; shl.b32 %r44, %r25, 1; add.u32 %r45, %r44, 1;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             add.u32 %r39, %r7, 16; add.u32 %r40, %r8, 16;\n\
             setp.lt.u32 %p9,  %r7,  %r11; setp.lt.u32 %p10, %r8,  %r11;\n\
             setp.lt.u32 %p11, %r39, %r11; setp.lt.u32 %p12, %r40, %r11;\n\
             shr.u32 %r14, %r12, 1;\n\
             shl.b32 %r9, %r44, 8; shl.b32 %r18, %r1, 6; add.u32 %r9, %r9, %r18; shl.b32 %r18, %r4, 4; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd5, %rd5, %rd8; add.u64 %rd5, %rd1, %rd5;\n\
             shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd_w8, %r13;\n\
             shl.b32 %r13, %r14, 4; cvt.u64.u32 %rd_w16, %r13;\n\
             shr.u32 %r13, %r12, 4;\n\
             shl.b32 %r16, %r44, 5; shl.b32 %r18, %r1, 3; add.u32 %r16, %r16, %r18; shl.b32 %r18, %r4, 1; add.u32 %r16, %r16, %r18;\n\
             mul.wide.u32 %rd6, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             shl.b32 %r17, %r13, 3; cvt.u64.u32 %rd_s8, %r17;\n\
             shl.b32 %r17, %r13, 4; cvt.u64.u32 %rd_s16, %r17;\n\
             // Hoist kb0 Tile 0 W+S BEFORE kb0 X loads!\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             add.u64 %rd20, %rd5, %rd_w8; add.u64 %rd19, %rd6, %rd_s8;\n\
             @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd5];\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
             @%p9  ld.global.nc.b16 %hsa, [%rd6];\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd19];\n\
             // Register-X ptr for kb0 (r44)\n\
             sub.u32 %r20, %r24, 1; min.u32 %r20, %r3, %r20; add.u32 %r20, %r6, %r20;\n\
             shl.b32 %r21, %r1, 7; shl.b32 %r22, %r4, 5; add.u32 %r21, %r21, %r22;\n\
             mul.wide.u32 %rd7, %r20, %r12; cvt.u64.u32 %rd8, %r21; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             cvt.u64.u32 %rd24, %r44; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd7, %rd24;\n",
    );
    emit_reg_x_load_f32(&mut out, "%rd24", "%pr0", "cvt.rn.f16x2.f32");
    out.push_str(
        "    // Prefetch kb0 Tile 1 (+rd_w16) BEFORE kb0 Tile 0 MMAs!\n\
             add.u64 %rd21, %rd5, %rd_w16; add.u64 %rd22, %rd20, %rd_w16;\n\
             add.u64 %rd25, %rd6, %rd_s16; add.u64 %rd26, %rd19, %rd_s16;\n\
             mov.u32 %rwn0, 0; mov.u32 %rwn1, 0; mov.u32 %rwn2, 0; mov.u32 %rwn3, 0;\n\
             mov.u32 %rwn4, 0; mov.u32 %rwn5, 0; mov.u32 %rwn6, 0; mov.u32 %rwn7, 0;\n\
             mov.b16 %hsan, 0; mov.b16 %hsbn, 0;\n\
             @%p11 ld.global.nc.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd21];\n\
             @%p12 ld.global.nc.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd22];\n\
             @%p11 ld.global.nc.b16 %hsan, [%rd25];\n\
             @%p12 ld.global.nc.b16 %hsbn, [%rd26];\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;\n",
    );
    emit_reg_bn16_substeps(&mut out, "%rw", "%hsa", "%hsb", "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    // Prefetch kb1 Tile 0 (+256B W, +32B S) BEFORE kb0 Tile 1 MMAs!\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd5  + 256];\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20 + 256];\n\
             @%p9  ld.global.nc.b16 %hsa, [%rd6  + 32];\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd19 + 32];\n",
    );
    emit_reg_bn16_substeps(&mut out, "%rwn", "%hsan", "%hsbn", "{%fa4, %fa5, %fa6, %fa7}");
    out.push_str("    add.u64 %rd24, %rd24, 2048;\n");
    emit_reg_x_load_f32(&mut out, "%rd24", "%pr0", "cvt.rn.f16x2.f32");
    out.push_str(
        "    // Prefetch kb1 Tile 1 (+256B W, +32B S) BEFORE kb1 Tile 0 MMAs!\n\
             mov.u32 %rwn0, 0; mov.u32 %rwn1, 0; mov.u32 %rwn2, 0; mov.u32 %rwn3, 0;\n\
             mov.u32 %rwn4, 0; mov.u32 %rwn5, 0; mov.u32 %rwn6, 0; mov.u32 %rwn7, 0;\n\
             mov.b16 %hsan, 0; mov.b16 %hsbn, 0;\n\
             @%p11 ld.global.nc.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd21 + 256];\n\
             @%p12 ld.global.nc.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd22 + 256];\n\
             @%p11 ld.global.nc.b16 %hsan, [%rd25 + 32];\n\
             @%p12 ld.global.nc.b16 %hsbn, [%rd26 + 32];\n\
             mov.f32 %fb0, 0.0; mov.f32 %fb1, 0.0; mov.f32 %fb2, 0.0; mov.f32 %fb3, 0.0;\n\
             mov.f32 %fb4, 0.0; mov.f32 %fb5, 0.0; mov.f32 %fb6, 0.0; mov.f32 %fb7, 0.0;\n",
    );
    emit_reg_bn16_substeps(&mut out, "%rw", "%hsa", "%hsb", "{%fb0, %fb1, %fb2, %fb3}");
    emit_reg_bn16_substeps(&mut out, "%rwn", "%hsan", "%hsbn", "{%fb4, %fb5, %fb6, %fb7}");
    out.push_str(
        "    // SINGLE bar.sync 0 for BOTH kb0 & kb1 across BOTH N-tiles (s_red[8192])!\n\
             // [0..2048)=kb0 T0, [2048..4096)=kb1 T0, [4096..6144)=kb0 T1, [6144..8192)=kb1 T1\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9 +    0], {%fa0, %fa1, %fa2, %fa3};\n\
             st.shared.v4.f32 [%rd9 + 2048], {%fb0, %fb1, %fb2, %fb3};\n\
             st.shared.v4.f32 [%rd9 + 4096], {%fa4, %fa5, %fa6, %fa7};\n\
             st.shared.v4.f32 [%rd9 + 6144], {%fb4, %fb5, %fb6, %fb7};\n\
             bar.sync 0;\n\
             // Warp 0 reduces Tile 0 (kb0+kb1), Warp 1 reduces Tile 1 (kb0+kb1) IN PARALLEL!\n\
             setp.ge.u32 %p2, %r1, 2; @%p2 bra L_RD32_SYNC;\n\
             shl.b32 %r43, %r1, 12; add.u32 %r43, %r43, %r27;\n\
             cvt.u64.u32 %rd10, %r43; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str("    add.u64 %rd10, %rd10, 2048;\n");
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fb0", "%fb1", "%fb2", "%fb3");
    out.push_str(
        "    add.rn.f32 %fa0, %fa0, %fb0; add.rn.f32 %fa1, %fa1, %fb1;\n\
             add.rn.f32 %fa2, %fa2, %fb2; add.rn.f32 %fa3, %fa3, %fb3;\n\
             shl.b32 %r43, %r1, 4; add.u32 %r7, %r7, %r43; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             mul.lo.u32 %r30, %r25, %r10;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_RD32_W0DONE;\n\
             add.u32 %r29, %r6, %r28; add.u32 %r29, %r29, %r30;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_RD32_W0DONE;\n\
             cvt.u64.u32 %rd13, %r11; shl.b64 %rd13, %rd13, 2; add.u64 %rd11, %rd11, %rd13;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa3;\n\
         L_RD32_W0DONE:\n\
             membar.gl;\n\
         L_RD32_SYNC:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p5, %r0, 0; @%p5 bra L_RD32_CHK;\n\
             ld.param.u64 %rd21, [p_ctr];\n\
             mov.u32 %r31, %nctaid.x; mov.u32 %r32, %ctaid.y; mov.u32 %r33, %ctaid.x;\n\
             mad.lo.u32 %r31, %r32, %r31, %r33;\n\
             cvt.u64.u32 %rd22, %r31; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
             atom.global.add.u32 %r34, [%rd21], 1;\n\
             st.shared.u32 [s_done], %r34;\n\
             setp.eq.u32 %p6, %r34, 3;\n\
             @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_RD32_CHK:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r34, [s_done];\n\
             setp.ne.u32 %p6, %r34, 3; @%p6 bra L_RD32_EXIT;\n\
             // 128 threads cover 8 rows x 32 cols in 2 passes (r35 = tid>>5 in 0..3, +4)\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd18, [p_out];\n\
             ld.param.u64 %rd19, [p_accum_scale];\n\
             mul.wide.u32 %rd14, %r10, %r11; shl.b64 %rd14, %rd14, 2;\n\
             shr.u32 %r35, %r0, 5; and.b32 %r36, %r0, 31;\n\
             add.u32 %r37, %r5, %r36;\n\
             setp.ge.u32 %p8, %r37, %r11; @%p8 bra L_RD32_EXIT;\n",
    );
    for pass in 0..2usize {
        let lbl_st = format!("L_RD32_ST{pass}");
        let lbl_nx = format!("L_RD32_NX{pass}");
        let row_add = if pass == 0 { "" } else { "    add.u32 %r35, %r35, 4;\n" };
        let _ = writeln!(
            out,
            "{row_add}\
             \x20   setp.ge.u32 %p7, %r35, %r24; @%p7 bra {lbl_nx};\n\
             \x20   add.u32 %r38, %r6, %r35;\n\
             \x20   mul.wide.u32 %rd15, %r38, %r11; cvt.u64.u32 %rd16, %r37; add.u64 %rd15, %rd15, %rd16; shl.b64 %rd15, %rd15, 2;\n\
             \x20   add.u64 %rd17, %rd3, %rd15;\n\
             \x20   ld.global.cg.f32 %fr0, [%rd17]; add.u64 %rd17, %rd17, %rd14;\n\
             \x20   ld.global.cg.f32 %fr1, [%rd17]; add.u64 %rd17, %rd17, %rd14;\n\
             \x20   ld.global.cg.f32 %fr2, [%rd17]; add.u64 %rd17, %rd17, %rd14;\n\
             \x20   ld.global.cg.f32 %fr3, [%rd17];\n\
             \x20   add.rn.f32 %fr0, %fr0, %fr1; add.rn.f32 %fr2, %fr2, %fr3;\n\
             \x20   add.rn.f32 %fr0, %fr0, %fr2;\n\
             \x20   mul.rn.f32 %fr0, %fr0, %fsc2;\n\
             \x20   add.u64 %rd20, %rd18, %rd15;\n\
             \x20   setp.eq.u64 %p9, %rd19, 0; @%p9 bra {lbl_st};\n\
             \x20   cvt.u64.u32 %rd21, %r38; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd19, %rd21;\n\
             \x20   ld.global.nc.f32 %fas, [%rd21];\n\
             \x20   ld.global.f32 %fo, [%rd20];\n\
             \x20   fma.rn.f32 %fr0, %fr0, %fas, %fo;\n\
             {lbl_st}:\n\
             \x20   st.global.f32 [%rd20], %fr0;\n\
             {lbl_nx}:"
        );
    }
    out.push_str("L_RD32_EXIT:\n    ret;\n}\n\n");

    // ========================================================================
    // 3. sm86_nvfp4_reg_hc_down_inj_bn32_sk8_fused_f32
    //    Block=128, BN=32 (2 N-tiles) + BF16 inj, sk=8 (`Grid=(9, ceil(M/8), 8) = 72` CTAs = 1 wave!).
    //    ZERO s_x SMEM, ZERO bar.sync during kb0+kb1 MMAs, single bar.sync for kb0+kb1 sk4 reduce!
    //    Strict 0-ULP == sm86_nvfp4_hc_down_inj_bn32_sk16_fused_f32!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_reg_hc_down_inj_bn32_sk8_fused_f32(\n\
             .param .u64 p_x, .param .u64 p_w_u8, .param .u64 p_s_e4m3, .param .u64 p_w_inj_bf16,\n\
             .param .u64 p_part, .param .u64 p_ctr,\n\
             .param .f32 p_scale2_dn, .param .f32 p_inv_hc, .param .u64 p_out_inj, .param .u64 p_out_f16,\n\
             .param .u32 p_M, .param .u32 p_N, .param .u32 p_N_inj, .param .u32 p_K\n\
         )\n\
         .maxntid 128, 1, 1\n\
         {\n\
             .shared .align 16 .b8 s_red[8192];\n\
             .shared .align 4 .u32 s_done[1];\n\
             .reg .pred %p<14>, %pr0, %p_inj, %p_inv;\n\
             .reg .b16  %hsa, %hsb, %hsan, %hsbn;\n\
             .reg .b32  %ma<4>, %xb<16>, %sca, %scb, %sca0, %sca1, %scb0, %scb1, %pk;\n\
             .reg .u32  %r<48>, %rw<8>, %rwn<8>, %rt<3>;\n\
             .reg .u64  %rd<28>, %rd_w8, %rd_w16, %rd_s8, %rd_s16;\n\
             .reg .f32  %fa<8>, %fb<8>, %fx<8>, %ft0, %fv0, %fv1, %fsc2_dn, %finv;\n\
             ld.param.u64 %rd0, [p_x]; ld.param.u64 %rd1, [p_w_u8]; ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.u64 %rd4, [p_w_inj_bf16]; ld.param.u64 %rd3, [p_part];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r30, [p_N_inj]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_RHCD_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             setp.lt.u32 %pr0, %r3, %r24;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 5;\n\
             setp.ge.u32 %p_inj, %r5, %r11;\n\
             mov.u32 %r25, %ctaid.z; shl.b32 %r46, %r25, 1;\n\
             add.u32 %r33, %r11, %r30;\n\
             // Register-X base ptr for kb0 (r46)\n\
             sub.u32 %r20, %r24, 1; min.u32 %r20, %r3, %r20; add.u32 %r20, %r6, %r20;\n\
             shl.b32 %r21, %r1, 7; shl.b32 %r22, %r4, 5; add.u32 %r21, %r21, %r22;\n\
             mul.wide.u32 %rd7, %r20, %r12; cvt.u64.u32 %rd8, %r21; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             cvt.u64.u32 %rd24, %r46; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd7, %rd24;\n\
             @%p_inj bra L_RHCD_INJ;\n\
             // NVFP4 hc_down: 2 N-tiles (32 cols)\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             add.u32 %r39, %r7, 16; add.u32 %r40, %r8, 16;\n\
             setp.lt.u32 %p9,  %r7,  %r11; setp.lt.u32 %p10, %r8,  %r11;\n\
             setp.lt.u32 %p11, %r39, %r11; setp.lt.u32 %p12, %r40, %r11;\n\
             shr.u32 %r14, %r12, 1;\n\
             shl.b32 %r9, %r46, 8; shl.b32 %r18, %r1, 6; add.u32 %r9, %r9, %r18; shl.b32 %r18, %r4, 4; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd5, %rd5, %rd8; add.u64 %rd5, %rd1, %rd5;\n\
             shl.b32 %r19, %r14, 3; cvt.u64.u32 %rd_w8, %r19;\n\
             shl.b32 %r19, %r14, 4; cvt.u64.u32 %rd_w16, %r19;\n\
             shr.u32 %r13, %r12, 4;\n\
             shl.b32 %r16, %r46, 5; shl.b32 %r18, %r1, 3; add.u32 %r16, %r16, %r18; shl.b32 %r18, %r4, 1; add.u32 %r16, %r16, %r18;\n\
             mul.wide.u32 %rd6, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             shl.b32 %r19, %r13, 3; cvt.u64.u32 %rd_s8, %r19;\n\
             shl.b32 %r19, %r13, 4; cvt.u64.u32 %rd_s16, %r19;\n\
             add.u64 %rd20, %rd5, %rd_w8; add.u64 %rd19, %rd6, %rd_s8;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd5];\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
             @%p9  ld.global.nc.b16 %hsa, [%rd6];\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd19];\n",
    );
    emit_reg_x_load_f32(&mut out, "%rd24", "%pr0", "cvt.rn.f16x2.f32");
    out.push_str(
        "    add.u64 %rd21, %rd5, %rd_w16; add.u64 %rd22, %rd20, %rd_w16;\n\
             add.u64 %rd25, %rd6, %rd_s16; add.u64 %rd26, %rd19, %rd_s16;\n\
             mov.u32 %rwn0, 0; mov.u32 %rwn1, 0; mov.u32 %rwn2, 0; mov.u32 %rwn3, 0;\n\
             mov.u32 %rwn4, 0; mov.u32 %rwn5, 0; mov.u32 %rwn6, 0; mov.u32 %rwn7, 0;\n\
             mov.b16 %hsan, 0; mov.b16 %hsbn, 0;\n\
             @%p11 ld.global.nc.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd21];\n\
             @%p12 ld.global.nc.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd22];\n\
             @%p11 ld.global.nc.b16 %hsan, [%rd25];\n\
             @%p12 ld.global.nc.b16 %hsbn, [%rd26];\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;\n",
    );
    emit_reg_bn16_substeps(&mut out, "%rw", "%hsa", "%hsb", "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd5  + 256];\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20 + 256];\n\
             @%p9  ld.global.nc.b16 %hsa, [%rd6  + 32];\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd19 + 32];\n",
    );
    emit_reg_bn16_substeps(&mut out, "%rwn", "%hsan", "%hsbn", "{%fa4, %fa5, %fa6, %fa7}");
    out.push_str("    add.u64 %rd24, %rd24, 2048;\n");
    emit_reg_x_load_f32(&mut out, "%rd24", "%pr0", "cvt.rn.f16x2.f32");
    out.push_str(
        "    mov.u32 %rwn0, 0; mov.u32 %rwn1, 0; mov.u32 %rwn2, 0; mov.u32 %rwn3, 0;\n\
             mov.u32 %rwn4, 0; mov.u32 %rwn5, 0; mov.u32 %rwn6, 0; mov.u32 %rwn7, 0;\n\
             mov.b16 %hsan, 0; mov.b16 %hsbn, 0;\n\
             @%p11 ld.global.nc.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd21 + 256];\n\
             @%p12 ld.global.nc.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd22 + 256];\n\
             @%p11 ld.global.nc.b16 %hsan, [%rd25 + 32];\n\
             @%p12 ld.global.nc.b16 %hsbn, [%rd26 + 32];\n\
             mov.f32 %fb0, 0.0; mov.f32 %fb1, 0.0; mov.f32 %fb2, 0.0; mov.f32 %fb3, 0.0;\n\
             mov.f32 %fb4, 0.0; mov.f32 %fb5, 0.0; mov.f32 %fb6, 0.0; mov.f32 %fb7, 0.0;\n",
    );
    emit_reg_bn16_substeps(&mut out, "%rw", "%hsa", "%hsb", "{%fb0, %fb1, %fb2, %fb3}");
    emit_reg_bn16_substeps(&mut out, "%rwn", "%hsan", "%hsbn", "{%fb4, %fb5, %fb6, %fb7}");
    out.push_str(
        "    mov.u64 %rd8, s_red;\n\
             shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9 +    0], {%fa0, %fa1, %fa2, %fa3};\n\
             st.shared.v4.f32 [%rd9 + 2048], {%fb0, %fb1, %fb2, %fb3};\n\
             st.shared.v4.f32 [%rd9 + 4096], {%fa4, %fa5, %fa6, %fa7};\n\
             st.shared.v4.f32 [%rd9 + 6144], {%fb4, %fb5, %fb6, %fb7};\n\
             bar.sync 0;\n\
             setp.ge.u32 %p2, %r1, 2; @%p2 bra L_RHCD_SYNC;\n\
             shl.b32 %r43, %r1, 12; add.u32 %r43, %r43, %r27;\n\
             cvt.u64.u32 %rd10, %r43; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str("    add.u64 %rd10, %rd10, 2048;\n");
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fb0", "%fb1", "%fb2", "%fb3");
    out.push_str(
        "    add.rn.f32 %fa0, %fa0, %fb0; add.rn.f32 %fa1, %fa1, %fb1;\n\
             add.rn.f32 %fa2, %fa2, %fb2; add.rn.f32 %fa3, %fa3, %fb3;\n\
             shl.b32 %r43, %r1, 4; add.u32 %r7, %r7, %r43; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             bra L_RHCD_WPART;\n\
         L_RHCD_INJ:\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             add.u32 %r7, %r11, %r3; setp.lt.u32 %p9, %r3, %r30; setp.lt.u32 %p10, %r3, 0;\n\
             shl.b32 %r9, %r46, 10; shl.b32 %r18, %r1, 8; add.u32 %r9, %r9, %r18; shl.b32 %r18, %r4, 6; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd6, %r3, %r12; shl.b64 %rd6, %rd6, 1; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd4, %rd6;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd6 +  0];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd6 + 16];\n",
    );
    emit_reg_x_load_f32(&mut out, "%rd24", "%pr0", "cvt.rn.bf16x2.f32");
    out.push_str(
        "    mov.u32 %rwn0, 0; mov.u32 %rwn1, 0; mov.u32 %rwn2, 0; mov.u32 %rwn3, 0;\n\
             mov.u32 %rwn4, 0; mov.u32 %rwn5, 0; mov.u32 %rwn6, 0; mov.u32 %rwn7, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd6 + 32];\n\
             @%p9 ld.global.nc.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd6 + 48];\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n",
    );
    for loc in 0..4usize {
        let (r_lo, r_hi, x0, x1) = (loc * 2, loc * 2 + 1, loc * 2, loc * 2 + 1);
        let _ = writeln!(
            out,
            "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%xb{x0}, %xb{x1}}}, {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    out.push_str(
        "    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd6 + 1024];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd6 + 1040];\n",
    );
    for loc in 0..4usize {
        let (r_lo, r_hi, x0, x1) = (loc * 2, loc * 2 + 1, (4 + loc) * 2, (4 + loc) * 2 + 1);
        let _ = writeln!(
            out,
            "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%rwn{r_lo}, %ma1, %rwn{r_hi}, %ma3}}, {{%xb{x0}, %xb{x1}}}, {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    out.push_str("    add.u64 %rd24, %rd24, 2048;\n");
    emit_reg_x_load_f32(&mut out, "%rd24", "%pr0", "cvt.rn.bf16x2.f32");
    out.push_str(
        "    mov.u32 %rwn0, 0; mov.u32 %rwn1, 0; mov.u32 %rwn2, 0; mov.u32 %rwn3, 0;\n\
             mov.u32 %rwn4, 0; mov.u32 %rwn5, 0; mov.u32 %rwn6, 0; mov.u32 %rwn7, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd6 + 1056];\n\
             @%p9 ld.global.nc.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd6 + 1072];\n\
             mov.f32 %fb0, 0.0; mov.f32 %fb1, 0.0; mov.f32 %fb2, 0.0; mov.f32 %fb3, 0.0;\n",
    );
    for loc in 0..4usize {
        let (r_lo, r_hi, x0, x1) = (loc * 2, loc * 2 + 1, loc * 2, loc * 2 + 1);
        let _ = writeln!(
            out,
            "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fb0, %fb1, %fb2, %fb3}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%xb{x0}, %xb{x1}}}, {{%fb0, %fb1, %fb2, %fb3}};"
        );
    }
    for loc in 0..4usize {
        let (r_lo, r_hi, x0, x1) = (loc * 2, loc * 2 + 1, (4 + loc) * 2, (4 + loc) * 2 + 1);
        let _ = writeln!(
            out,
            "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fb0, %fb1, %fb2, %fb3}}, {{%rwn{r_lo}, %ma1, %rwn{r_hi}, %ma3}}, {{%xb{x0}, %xb{x1}}}, {{%fb0, %fb1, %fb2, %fb3}};"
        );
    }
    out.push_str(
        "    mov.u64 %rd8, s_red;\n\
             shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9 +    0], {%fa0, %fa1, %fa2, %fa3};\n\
             st.shared.v4.f32 [%rd9 + 2048], {%fb0, %fb1, %fb2, %fb3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_RHCD_SYNC;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str("    add.u64 %rd10, %rd10, 2048;\n");
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fb0", "%fb1", "%fb2", "%fb3");
    out.push_str(
        "    add.rn.f32 %fa0, %fa0, %fb0; add.rn.f32 %fa1, %fa1, %fb1;\n\
             add.rn.f32 %fa2, %fa2, %fb2; add.rn.f32 %fa3, %fa3, %fb3;\n\
         L_RHCD_WPART:\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_RHCD_W0DONE;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 3; cvt.u64.u32 %rd12, %r25; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +   0], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 256], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_RHCD_W0DONE;\n\
             cvt.u64.u32 %rd13, %r33; shl.b64 %rd13, %rd13, 5; add.u64 %rd11, %rd11, %rd13;\n\
             @%p9  st.global.f32 [%rd11 +   0], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 256], %fa3;\n\
         L_RHCD_W0DONE:\n\
             membar.gl;\n\
         L_RHCD_SYNC:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p5, %r0, 0; @%p5 bra L_RHCD_CHK;\n\
             ld.param.u64 %rd21, [p_ctr];\n\
             mov.u32 %r37, %nctaid.x; mov.u32 %r38, %ctaid.y; mov.u32 %r39, %ctaid.x;\n\
             mad.lo.u32 %r37, %r38, %r37, %r39;\n\
             cvt.u64.u32 %rd22, %r37; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
             atom.global.add.u32 %r40, [%rd21], 1;\n\
             st.shared.u32 [s_done], %r40;\n\
             setp.eq.u32 %p6, %r40, 7;\n\
             @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_RHCD_CHK:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r40, [s_done];\n\
             setp.ne.u32 %p6, %r40, 7; @%p6 bra L_RHCD_EXIT;\n\
             ld.param.f32 %fsc2_dn, [p_scale2_dn]; ld.param.f32 %finv, [p_inv_hc];\n\
             mov.u32 %r38, %ctaid.y; mov.u32 %r39, %ctaid.x;\n\
             @%p_inj bra L_RHCD_RINJ;\n\
             // 128 threads cover 8 rows x 32 cols in 2 passes (r41 = tid>>5 in 0..3, +4)\n\
             shr.u32 %r41, %r0, 5; and.b32 %r42, %r0, 31;\n\
             shl.b32 %r43, %r39, 5; add.u32 %r43, %r43, %r42;\n\
             setp.gt.f32 %p_inv, %finv, 0.0;\n\
             ld.param.u64 %rd15, [p_out_f16];\n",
    );
    for pass in 0..2usize {
        let lbl_pk = format!("L_RHCD_PK{pass}");
        let lbl_nx = format!("L_RHCD_NX{pass}");
        let row_add = if pass == 0 { "" } else { "    add.u32 %r41, %r41, 4;\n" };
        let _ = writeln!(
            out,
            "{row_add}\
             \x20   setp.lt.u32 %p2, %r41, %r24;\n\
             \x20   mov.f32 %fv0, 0.0;\n\
             \x20   @!%p2 bra {lbl_pk};\n\
             \x20   add.u32 %r12, %r6, %r41;\n\
             \x20   mul.lo.u32 %r13, %r12, %r33; add.u32 %r13, %r13, %r43;\n\
             \x20   cvt.u64.u32 %rd14, %r13; shl.b64 %rd14, %rd14, 5; add.u64 %rd14, %rd3, %rd14;\n\
             \x20   ld.global.cg.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd14 +  0];\n\
             \x20   ld.global.cg.v4.f32 {{%fb0, %fb1, %fb2, %fb3}}, [%rd14 + 16];\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
             \x20   add.rn.f32 %fb0, %fb0, %fb1; add.rn.f32 %fb2, %fb2, %fb3;\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fb0, %fb0, %fb2;\n\
             \x20   add.rn.f32 %fv0, %fa0, %fb0;\n\
             \x20   mul.rn.f32 %fv0, %fv0, %fsc2_dn;\n\
             \x20   @%p_inv mul.rn.f32 %fv0, %fv0, %finv;\n\
             \x20   @%p_inv mul.rn.f32 %ft0, %fv0, 0fBFB8AA3B;\n\
             \x20   @%p_inv ex2.approx.f32 %ft0, %ft0;\n\
             \x20   @%p_inv add.rn.f32 %ft0, %ft0, 1.0;\n\
             \x20   @%p_inv rcp.rn.f32 %ft0, %ft0;\n\
             \x20   @%p_inv mul.rn.f32 %fv0, %fv0, %ft0;\n\
             {lbl_pk}:\n\
             \x20   shfl.sync.down.b32 %fv1, %fv0, 1, 0x1f, 0xffffffff;\n\
             \x20   and.b32 %r14, %r42, 1; setp.ne.u32 %p3, %r14, 0; @%p3 bra {lbl_nx};\n\
             \x20   cvt.rn.f16x2.f32 %pk, %fv1, %fv0;\n\
             \x20   shl.b32 %r14, %r38, 12; shl.b32 %r15, %r41, 9; add.u32 %r14, %r14, %r15;\n\
             \x20   shl.b32 %r15, %r43, 1; add.u32 %r14, %r14, %r15;\n\
             \x20   cvt.u64.u32 %rd16, %r14; add.u64 %rd16, %rd15, %rd16;\n\
             \x20   st.global.b32 [%rd16], %pk;\n\
             {lbl_nx}:"
        );
    }
    out.push_str(
        "    ret;\n\
         L_RHCD_RINJ:\n\
             setp.ge.u32 %p2, %r0, 32; @%p2 bra L_RHCD_EXIT;\n\
             shr.u32 %r41, %r0, 2; and.b32 %r42, %r0, 3;\n\
             setp.ge.u32 %p3, %r41, %r24; @%p3 bra L_RHCD_EXIT;\n\
             setp.ge.u32 %p4, %r42, %r30; @%p4 bra L_RHCD_EXIT;\n\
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
         L_RHCD_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 4. sm86_nvfp4_reg_hc_up_gate_mix_bn16_bm8_f32
    //    Block=128, BN=16 (`Grid=(H/16, ceil(M/8), 1) = 128` CTAs).
    //    ZERO s_d SMEM, ZERO pre-MMA bar.sync, d_hc_f16 loaded via 4x v4.b32 directly into %xb<16>,
    //    AND all 4 d_xn epilogue loads hoisted BEFORE the 16 MMAs!
    //    Strict 0-ULP == sm86_nvfp4_hc_up_gate_mix_bn32_bm8_f32!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_reg_hc_up_gate_mix_bn16_bm8_f32(\n\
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
         .maxntid 128, 1, 1\n\
         {\n\
             .shared .align 16 .b8 s_mix[2048];\n\
             .reg .pred %p<10>, %p_v0, %p_v1, %pr0;\n\
             .reg .b16  %hsa0, %hsa1, %hsb0, %hsb1;\n\
             .reg .b32  %ma<4>, %xb<16>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<42>, %rw<16>, %rt<3>;\n\
             .reg .u64  %rd<26>;\n\
             .reg .f32  %fa<4>, %fx<8>, %ft<4>, %fxn<4>, %fsc2;\n\
             ld.param.u64 %rd0, [p_in_f16];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.f32 %fsc2, [p_scale2_up];\n\
             ld.param.u64 %rd3, [p_xn];\n\
             ld.param.u64 %rd4, [p_out];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_H]; ld.param.u32 %r12, [p_hc_count];\n\
             mov.u32 %r13, %ctaid.y; shl.b32 %r6, %r13, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_RHCU_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             setp.lt.u32 %pr0, %r3, %r24;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p_v0, %r7, %r11; setp.lt.u32 %p_v1, %r8, %r11;\n\
             mul.lo.u32 %r18, %r1, %r11; add.u32 %r18, %r18, %r7;\n\
             shl.b32 %r19, %r4, 4;\n\
             cvt.u64.u32 %rd8, %r18; shl.b64 %rd8, %rd8, 7; cvt.u64.u32 %rd9, %r19; add.u64 %rd8, %rd1, %rd8; add.u64 %rd8, %rd8, %rd9;\n\
             shl.b32 %r20, %r4, 1;\n\
             cvt.u64.u32 %rd10, %r18; shl.b64 %rd10, %rd10, 4; cvt.u64.u32 %rd9, %r20; add.u64 %rd10, %rd2, %rd10; add.u64 %rd10, %rd10, %rd9;\n\
             // 1. Issue ALL W + S loads first!\n\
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
             // 2. Hoist ALL 4 d_xn epilogue loads BEFORE MMAs (100% latency hidden behind 16 MMAs)!\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p2, %r28, %r24;\n\
             and.pred %p4, %p2, %p_v0; and.pred %p5, %p2, %p_v1;\n\
             shl.b32 %r25, %r11, 2;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd14, %r29, %r25; cvt.u64.u32 %rd15, %r18; add.u64 %rd14, %rd14, %rd15;\n\
             shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd3, %rd14;\n\
             mov.f32 %fxn0, 0.0; mov.f32 %fxn2, 0.0; mov.f32 %fxn1, 0.0; mov.f32 %fxn3, 0.0;\n\
             @%p4 ld.global.nc.f32 %fxn0, [%rd14 +  0];\n\
             @%p5 ld.global.nc.f32 %fxn2, [%rd14 + 32];\n\
             add.u32 %r30, %r28, 1;\n\
             setp.lt.u32 %p3, %r30, %r24;\n\
             and.pred %p6, %p3, %p_v0; and.pred %p7, %p3, %p_v1;\n\
             cvt.u64.u32 %rd16, %r25; shl.b64 %rd16, %rd16, 2; add.u64 %rd14, %rd14, %rd16;\n\
             @%p6 ld.global.nc.f32 %fxn1, [%rd14 +  0];\n\
             @%p7 ld.global.nc.f32 %fxn3, [%rd14 + 32];\n\
             // 3. Load d_hc_f16 chunk 0 directly into %xb0..%xb15 (4x v4.b32, ZERO SMEM, ZERO bar.sync!)\n\
             // Row = r6 + r3, col_byte = r4 * 64 (each row = 512B)\n\
             sub.u32 %r31, %r24, 1; min.u32 %r31, %r3, %r31; add.u32 %r31, %r6, %r31;\n\
             shl.b32 %r32, %r31, 9; shl.b32 %r33, %r4, 6; add.u32 %r32, %r32, %r33;\n\
             cvt.u64.u32 %rd5, %r32; add.u64 %rd5, %rd0, %rd5;\n\
             mov.b32 %xb0, 0; mov.b32 %xb1, 0; mov.b32 %xb2, 0; mov.b32 %xb3, 0;\n\
             mov.b32 %xb4, 0; mov.b32 %xb5, 0; mov.b32 %xb6, 0; mov.b32 %xb7, 0;\n\
             mov.b32 %xb8, 0; mov.b32 %xb9, 0; mov.b32 %xb10, 0; mov.b32 %xb11, 0;\n\
             mov.b32 %xb12, 0; mov.b32 %xb13, 0; mov.b32 %xb14, 0; mov.b32 %xb15, 0;\n\
             @%pr0 ld.global.nc.v4.b32 {%xb0,  %xb1,  %xb2,  %xb3},  [%rd5 +  0];\n\
             @%pr0 ld.global.nc.v4.b32 {%xb4,  %xb5,  %xb6,  %xb7},  [%rd5 + 16];\n\
             @%pr0 ld.global.nc.v4.b32 {%xb8,  %xb9,  %xb10, %xb11}, [%rd5 + 32];\n\
             @%pr0 ld.global.nc.v4.b32 {%xb12, %xb13, %xb14, %xb15}, [%rd5 + 48];\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n",
    );
    // Chunk 0 (wa=%rw0..3, wb=%rw8..11)
    out.push_str(
        "    // @E4M3X2_F16X2 %hsa0 %sca\n\
             // @E4M3X2_F16X2 %hsb0 %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    for sub in 0..8usize {
        let wa = format!("%rw{}", sub >> 1);
        let wb = format!("%rw{}", 8 + (sub >> 1));
        let is_hi = (sub & 1) != 0;
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        let scb = if sub < 4 { "%scb0" } else { "%scb1" };
        let (x0, x1) = (sub * 2, sub * 2 + 1);
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   shr.u32 %r36, {wb}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{x0}, %xb{x1}}}, {{%fa0, %fa1, %fa2, %fa3}};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{x0}, %xb{x1}}}, {{%fa0, %fa1, %fa2, %fa3}};"
            );
        }
    }
    // Load d_hc_f16 chunk 1 (+256B) into %xb0..%xb15 and run Chunk 1 (wa=%rw4..7, wb=%rw12..15)
    out.push_str(
        "    @%pr0 ld.global.nc.v4.b32 {%xb0,  %xb1,  %xb2,  %xb3},  [%rd5 + 256];\n\
             @%pr0 ld.global.nc.v4.b32 {%xb4,  %xb5,  %xb6,  %xb7},  [%rd5 + 272];\n\
             @%pr0 ld.global.nc.v4.b32 {%xb8,  %xb9,  %xb10, %xb11}, [%rd5 + 288];\n\
             @%pr0 ld.global.nc.v4.b32 {%xb12, %xb13, %xb14, %xb15}, [%rd5 + 304];\n\
             // @E4M3X2_F16X2 %hsa1 %sca\n\
             // @E4M3X2_F16X2 %hsb1 %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    for sub in 0..8usize {
        let wa = format!("%rw{}", 4 + (sub >> 1));
        let wb = format!("%rw{}", 12 + (sub >> 1));
        let is_hi = (sub & 1) != 0;
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        let scb = if sub < 4 { "%scb0" } else { "%scb1" };
        let (x0, x1) = (sub * 2, sub * 2 + 1);
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   shr.u32 %r36, {wb}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{x0}, %xb{x1}}}, {{%fa0, %fa1, %fa2, %fa3}};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{x0}, %xb{x1}}}, {{%fa0, %fa1, %fa2, %fa3}};"
            );
        }
    }
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2;\n\
             mul.rn.f32 %ft0, %fa0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             mul.rn.f32 %fa0, %ft0, %fxn0;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2;\n\
             mul.rn.f32 %ft2, %fa2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.rn.f32 %ft2, %ft2;\n\
             mul.rn.f32 %fa2, %ft2, %fxn2;\n\
             mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %ft1, %fa1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1;\n\
             mul.rn.f32 %fa1, %ft1, %fxn1;\n\
             mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             mul.rn.f32 %ft3, %fa3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.rn.f32 %ft3, %ft3;\n\
             mul.rn.f32 %fa3, %ft3, %fxn3;\n\
             mov.u64 %rd18, s_mix;\n\
             shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd19, %r26; add.u64 %rd19, %rd18, %rd19;\n\
             st.shared.v4.f32 [%rd19], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p8, %r1, 0; @%p8 bra L_RHCU_EXIT;\n\
             cvt.u64.u32 %rd20, %r27; add.u64 %rd20, %rd18, %rd20;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd20", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, 0.25; mul.rn.f32 %fa1, %fa1, 0.25;\n\
             mul.rn.f32 %fa2, %fa2, 0.25; mul.rn.f32 %fa3, %fa3, 0.25;\n\
             setp.lt.u32 %p2, %r28, %r24; @!%p2 bra L_RHCU_EXIT;\n\
             mul.wide.u32 %rd21, %r29, %r11; cvt.u64.u32 %rd22, %r7; add.u64 %rd21, %rd21, %rd22;\n\
             shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;\n\
             @%p_v0 st.global.f32 [%rd21 +  0], %fa0;\n\
             @%p_v1 st.global.f32 [%rd21 + 32], %fa2;\n\
             setp.lt.u32 %p3, %r30, %r24; @!%p3 bra L_RHCU_EXIT;\n\
             cvt.u64.u32 %rd22, %r11; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
             @%p_v0 st.global.f32 [%rd21 +  0], %fa1;\n\
             @%p_v1 st.global.f32 [%rd21 + 32], %fa3;\n\
         L_RHCU_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 5. sm86_nvfp4_reg_moe_ptrtbl_zstc_gu_bn32_128_v6_f32
    //    Block=128, BN=32 (2 N-tiles Gate+Up+SwiGLU), Grid=(I/32, grid_y, 1).
    //    ZERO s_x SMEM, ZERO bar.sync in K-loop! On count==1 (~80% of diverse B=8 experts),
    //    ONLY lanes 0..3 read 1 cache line of X while lanes 4..31 skip all X loads/converts!
    //    2-bank W+S ping-pong across Gate0 -> Up0 -> Gate1 -> Up1; s_red[8192] used only once at end.
    //    Strict 0-ULP == sm86_nvfp4_moe_ptrtbl_zstc_gu_bn64_256_v5_f32!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_reg_moe_ptrtbl_zstc_gu_bn32_128_v6_f32(\n\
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
         .maxntid 128, 1, 1\n\
         {\n\
             .shared .align 16 .b8 s_red[8192];\n\
             .reg .pred %p<10>, %pr0;\n\
             .reg .b16  %hs0, %hs1, %hsn0, %hsn1;\n\
             .reg .b32  %ma<4>, %xb<16>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<42>, %rw<8>, %rwn<8>, %rt<3>;\n\
             .reg .u64  %rd<28>, %rd_w8, %rd_s8;\n\
             .reg .f32  %fg<8>, %fu<8>, %fx<8>, %ft<4>, %fgsc2, %fusc2;\n\
             ld.param.u64 %rd1,  [p_slab];\n\
             ld.param.u64 %rd20, [p_ptrs];\n\
             ld.param.u64 %rd13, [p_bucket_cnt];\n\
             ld.param.u64 %rd18, [p_stride];\n\
             ld.param.u32 %r26,  [p_off_gw]; ld.param.u32 %r27, [p_off_gs];\n\
             ld.param.u32 %r32,  [p_off_uw]; ld.param.u32 %r33, [p_off_us];\n\
             ld.param.u32 %r12,  [p_H];\n\
             mov.u32 %r35, %ctaid.y; add.u32 %r35, %r35, 256;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r35, [%rd8];\n\
             setp.eq.u32 %p0, %r35, 0xffffffff; @%p0 bra L_RMG_EXIT;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_RMG_EXIT;\n\
             setp.ne.u64 %p0, %rd20, 0; @%p0 bra L_RMG_PTRS;\n\
             cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd18; add.u64 %rd8, %rd1, %rd8;\n\
             bra L_RMG_BASE_OK;\n\
         L_RMG_PTRS:\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd20, %rd8;\n\
             ld.global.nc.u64 %rd8, [%rd8];\n\
             setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_RMG_EXIT;\n\
         L_RMG_BASE_OK:\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 5;\n\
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
             shr.u32 %r15, %r12, 7;\n\
             mov.u32 %r6, 0;\n\
         L_RMG_T0:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_RMG_EXIT;\n\
             add.u32 %r17, %r6, %r3; setp.lt.u32 %pr0, %r17, %r10;\n\
             ld.param.u64 %rd7, [p_x];\n\
             @!%pr0 bra L_RMG_XP_OK;\n\
             ld.param.u64 %rd3, [p_bucket_pairs]; ld.param.u32 %r34, [p_max_m]; ld.param.u32 %r12, [p_H];\n\
             mul.wide.u32 %rd9, %r35, %r34; cvt.u64.u32 %rd10, %r17; add.u64 %rd9, %rd9, %rd10;\n\
             shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd3, %rd9;\n\
             ld.global.nc.u32 %r17, [%rd9]; shr.u32 %r17, %r17, 3;\n\
             mul.wide.u32 %rd9, %r17, %r12; shl.b32 %r18, %r4, 5;\n\
             cvt.u64.u32 %rd10, %r18; add.u64 %rd9, %rd9, %rd10;\n\
             shl.b64 %rd9, %rd9, 2; add.u64 %rd7, %rd7, %rd9;\n\
         L_RMG_XP_OK:\n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
             mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;\n\
             mov.f32 %fg4, 0.0; mov.f32 %fg5, 0.0; mov.f32 %fg6, 0.0; mov.f32 %fg7, 0.0;\n\
             mov.f32 %fu4, 0.0; mov.f32 %fu5, 0.0; mov.f32 %fu6, 0.0; mov.f32 %fu7, 0.0;\n\
             mov.u32 %r25, %r1;\n\
         L_RMG_KB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_RMG_RED;\n\
             // Hoist Gate Tile 0 W+S BEFORE X loads!\n\
             shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd21, %r28; add.u64 %rd19, %rd5, %rd21;\n\
             ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd_w8;\n\
             ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd22, %r28; add.u64 %rd19, %rd6, %rd22;\n\
             ld.global.nc.b16 %hs0, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd_s8;\n\
             ld.global.nc.b16 %hs1, [%rd19];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n",
    );
    emit_reg_x_load_f32(&mut out, "%rd24", "%pr0", "cvt.rn.f16x2.f32");
    out.push_str(
        "    // Prefetch Up Tile 0 BEFORE Gate Tile 0 MMAs!\n\
             add.u64 %rd19, %rd26, %rd21;\n\
             ld.global.nc.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd_w8;\n\
             ld.global.nc.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd19];\n\
             add.u64 %rd19, %rd27, %rd22;\n\
             ld.global.nc.b16 %hsn0, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd_s8;\n\
             ld.global.nc.b16 %hsn1, [%rd19];\n",
    );
    emit_reg_bn16_substeps(&mut out, "%rw", "%hs0", "%hs1", "{%fg0, %fg1, %fg2, %fg3}");
    out.push_str(
        "    // Prefetch Gate Tile 1 (+2*rd_w8) BEFORE Up Tile 0 MMAs!\n\
             add.u64 %rd19, %rd5, %rd21; add.u64 %rd19, %rd19, %rd_w8; add.u64 %rd19, %rd19, %rd_w8;\n\
             ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd_w8;\n\
             ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];\n\
             add.u64 %rd19, %rd6, %rd22; add.u64 %rd19, %rd19, %rd_s8; add.u64 %rd19, %rd19, %rd_s8;\n\
             ld.global.nc.b16 %hs0, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd_s8;\n\
             ld.global.nc.b16 %hs1, [%rd19];\n",
    );
    emit_reg_bn16_substeps(&mut out, "%rwn", "%hsn0", "%hsn1", "{%fu0, %fu1, %fu2, %fu3}");
    out.push_str(
        "    // Prefetch Up Tile 1 (+2*rd_w8) BEFORE Gate Tile 1 MMAs!\n\
             add.u64 %rd19, %rd26, %rd21; add.u64 %rd19, %rd19, %rd_w8; add.u64 %rd19, %rd19, %rd_w8;\n\
             ld.global.nc.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd_w8;\n\
             ld.global.nc.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd19];\n\
             add.u64 %rd19, %rd27, %rd22; add.u64 %rd19, %rd19, %rd_s8; add.u64 %rd19, %rd19, %rd_s8;\n\
             ld.global.nc.b16 %hsn0, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd_s8;\n\
             ld.global.nc.b16 %hsn1, [%rd19];\n",
    );
    emit_reg_bn16_substeps(&mut out, "%rw", "%hs0", "%hs1", "{%fg4, %fg5, %fg6, %fg7}");
    emit_reg_bn16_substeps(&mut out, "%rwn", "%hsn0", "%hsn1", "{%fu4, %fu5, %fu6, %fu7}");
    out.push_str(
        "    add.u32 %r25, %r25, 4;\n\
             bra L_RMG_KB;\n\
         L_RMG_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r28, %r1, 9; shl.b32 %r29, %r2, 4; add.u32 %r28, %r28, %r29;\n\
             cvt.u64.u32 %rd9, %r28; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9 +    0], {%fg0, %fg1, %fg2, %fg3};\n\
             st.shared.v4.f32 [%rd9 + 2048], {%fu0, %fu1, %fu2, %fu3};\n\
             st.shared.v4.f32 [%rd9 + 4096], {%fg4, %fg5, %fg6, %fg7};\n\
             st.shared.v4.f32 [%rd9 + 6144], {%fu4, %fu5, %fu6, %fu7};\n\
             bar.sync 0;\n\
             setp.ge.u32 %p2, %r1, 2; @%p2 bra L_RMG_NEXT;\n\
             ld.param.u64 %rd2,  [p_scale2];\n\
             ld.param.u64 %rd3,  [p_bucket_pairs];\n\
             ld.param.u64 %rd17, [p_act_out];\n\
             ld.param.u32 %r11,  [p_I];\n\
             ld.param.u32 %r34,  [p_max_m];\n\
             mul.lo.u32 %r37, %r35, 3;\n\
             cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;\n\
             ld.global.nc.f32 %fgsc2, [%rd9 + 0];\n\
             ld.global.nc.f32 %fusc2, [%rd9 + 4];\n\
             mul.wide.u32 %rd9, %r35, %r34; shl.b64 %rd9, %rd9, 2; add.u64 %rd14, %rd3, %rd9;\n\
             shl.b32 %r38, %r1, 12; add.u32 %r38, %r38, %r29;\n\
             cvt.u64.u32 %rd10, %r38; add.u64 %rd10, %rd8, %rd10;\n\
             mov.u32 %r8, %ctaid.x; shl.b32 %r8, %r8, 5; add.u32 %r8, %r8, %r3;\n\
             shl.b32 %r38, %r1, 4; add.u32 %r8, %r8, %r38;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fg0", "%fg1", "%fg2", "%fg3");
    out.push_str(
        "    mul.rn.f32 %fg0, %fg0, %fgsc2; mul.rn.f32 %fg1, %fg1, %fgsc2;\n\
             mul.rn.f32 %fg2, %fg2, %fgsc2; mul.rn.f32 %fg3, %fg3, %fgsc2;\n\
             add.u64 %rd10, %rd10, 2048;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fu0", "%fu1", "%fu2", "%fu3");
    out.push_str(
        "    mul.rn.f32 %fu0, %fu0, %fusc2; mul.rn.f32 %fu1, %fu1, %fusc2;\n\
             mul.rn.f32 %fu2, %fu2, %fusc2; mul.rn.f32 %fu3, %fu3, %fusc2;\n\
             mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;\n\
             mul.rn.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fg1, %fg1, %ft1; mul.rn.f32 %fg1, %fg1, %fu1;\n\
             mul.rn.f32 %ft2, %fg2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 %fg2, %fg2, %ft2; mul.rn.f32 %fg2, %fg2, %fu2;\n\
             mul.rn.f32 %ft3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 %fg3, %fg3, %ft3; mul.rn.f32 %fg3, %fg3, %fu3;\n\
             shl.b32 %r28, %r4, 1; add.u32 %r28, %r6, %r28;\n\
             setp.lt.u32 %p3, %r28, %r10; @!%p3 bra L_RMG_NEXT;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;\n\
             ld.global.nc.u32 %r29, [%rd11];\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fg0;\n\
             st.global.f32 [%rd11 + 32], %fg2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r10; @!%p4 bra L_RMG_NEXT;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;\n\
             ld.global.nc.u32 %r29, [%rd11];\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fg1;\n\
             st.global.f32 [%rd11 + 32], %fg3;\n\
         L_RMG_NEXT:\n\
             add.u32 %r6, %r6, 8;\n\
             setp.ge.u32 %p7, %r6, %r10; @%p7 bra L_RMG_EXIT;\n\
             bar.sync 0;\n\
             bra L_RMG_T0;\n\
         L_RMG_EXIT:\n\
             ret;\n}\n\n",
    );

    out
}

/// Build Ampere `sm_86` fast40 PTX with software FP8/E4M3 & E2M1 macros expanded.
pub fn build_sm86_fast40_ptx(cc_major: u32, cc_minor: u32) -> String {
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
