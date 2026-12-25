//! Arena B V8 Zero-Spill Bank-Conflict-Free Prefill (`v2.u32` + `prmt`) and Unified
//! `M=1..64` `SK=4` Coalesced-`s_x` `m16n8k16` Tensor Core NVFP4 Decode (`ptx_sm120_fast8.rs`).
//!
//! Brand-new PTX module (never loaded on Hopper `use_hopper_wgmma`, leaving all frozen
//! Hopper and prior PTX module hashes 0-ULP untouched):
//!
//! Portable (`sm_80`/`sm_86`/`sm_89`) + Native Blackwell (`sm_120a`/`sm_121a`):
//!  1. `sm120_nvfp4_tc_prefill_128m64n_k64_v2_f32`       - Zero-spill 32-acc BM=128xBN=64xBK=64 prefill (`ld.shared.v2.u32` + `prmt`, 0-ULP == ptx_qwen4)
//!  2. `sm120_nvfp4_swiglu_gu_tc_prefill_64m64i_k64_v2_f32` - Zero-spill 32-acc BM=64xBI=64xBK=64 fused SwiGLU prefill (1 barrier/K, 0-ULP == ptx_qwen4)
//!  3. `sm120_nvfp4_tc_dec_bm8_bn16_sk4_f32`             - 4-warp Split-K coalesced-`s_x` `m16n8k16` TC NVFP4 decode (0-ULP M=1..64)
//!  4. `sm120_nvfp4_tc_swiglu_bm8_bn16_sk4_f32`          - 4-warp Split-K coalesced-`s_x` `m16n8k16` TC NVFP4 fused Gate+Up+SwiGLU (0-ULP M=1..64)
//!  5. `sm120_nvfp4_tc_multi3_bm8_bn16_sk4_f32`          - 4-warp Split-K coalesced-`s_x` `m16n8k16` TC NVFP4 fused 2/3-mat decode (0-ULP == #3)

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_fast8.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

/// Emit 8 `m16n8k16` substeps reading preloaded `s_x` (`%rd_sx_rd`) and register weights `%rw0..%rw7`,
/// scales `%sg0/%sg1/%sh0/%sh1`, accumulating into `acc` (`{%fa0..%fa3}`, `{%fg0..%fg3}`, or `{%fu0..%fu3}`).
fn emit_tc_sk4_sx_substeps(out: &mut String, acc: &str) {
    let sc_prmt = ["0x0040", "0x0051", "0x0062", "0x0073"];
    for sub in 0..8usize {
        let s_grp = sub / 4;
        let sg = if s_grp == 0 { "%sg0" } else { "%sg1" };
        let sh = if s_grp == 0 { "%sh0" } else { "%sh1" };
        let sp = sc_prmt[sub % 4];
        let src_off = sub / 2;
        let (wa, wb, wc, wd) = if (sub & 1) == 0 {
            ("%rw0", "%rw1", "%rw4", "%rw5")
        } else {
            ("%rw2", "%rw3", "%rw6", "%rw7")
        };
        let src_reg = match src_off {
            0 => "%r19",
            1 => "%r21",
            2 => "%r22",
            _ => "%r23",
        };
        let x_off0 = sub * 32;
        let x_off1 = x_off0 + 16;
        let _ = writeln!(
            out,
            "    prmt.b32 %r36, {sg}, {sh}, {sp}; cvt.u16.u32 %he0, %r36;\n\
             \x20   // @E4M3X2_F16X2 %he0 %sc0\n\
             \x20   prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;\n\
             \x20   shfl.sync.idx.b32 %r30, {wa}, {src_reg}, 31, 0xffffffff;\n\
             \x20   shfl.sync.idx.b32 %r31, {wb}, {src_reg}, 31, 0xffffffff;\n\
             \x20   prmt.b32 %r36, %r30, %r31, %r20;\n\
             \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
             \x20   mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;\n\
             \x20   shfl.sync.idx.b32 %r30, {wc}, {src_reg}, 31, 0xffffffff;\n\
             \x20   shfl.sync.idx.b32 %r31, {wd}, {src_reg}, 31, 0xffffffff;\n\
             \x20   prmt.b32 %r36, %r30, %r31, %r20;\n\
             \x20   // @SM120_E2M1X4_F16X2 %r36 %ma1 %ma3\n\
             \x20   mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;\n\
             \x20   ld.shared.b32 %mb0, [%rd_sx_rd + {x_off0}];\n\
             \x20   ld.shared.b32 %mb1, [%rd_sx_rd + {x_off1}];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc};"
        );
    }
}

/// Emit deterministic 4-warp binary tree reduction from `[ptr + 0, 512, 1024, 1536]` into `d0..d3`.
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

/// Emit once-per-CTA zeroing of padding rows `r = r_lim..7` in per-warp `s_x` (`%rd_sx_st`),
/// so inner K-loop only loads the `r_lim` active tokens (`1` single `v4.f32` at `M=1`!).
fn emit_sx_zero_pad_rows(out: &mut String, pfx: &str) {
    let _ = writeln!(
        out,
        "    mov.u32 %r26, %r24;\n\
         \x20   mul.lo.u32 %r27, %r24, 272; cvt.u64.u32 %rd12, %r27; add.u64 %rd12, %rd_sx_st, %rd12;\n\
         L_{pfx}_ZPAD:\n\
         \x20   setp.ge.u32 %p1, %r26, 8; @%p1 bra L_{pfx}_ZDONE;\n\
         \x20   st.shared.v2.b32 [%rd12], {{%r0_zero, %r0_zero}};\n\
         \x20   add.u64 %rd12, %rd12, 272; add.u32 %r26, %r26, 1; bra L_{pfx}_ZPAD;\n\
         L_{pfx}_ZDONE:"
    );
}

/// Emit coalesced per-warp `X[0..r_lim, kb*128..+128]` -> `s_x` (`1` `v4.f32` at `M=1`, `r_lim` at `M=2..8`)
/// followed by zero-cost `bar.warp.sync`.
fn emit_sx_load_active_rows(out: &mut String, pfx: &str) {
    let _ = writeln!(
        out,
        "    cvt.u64.u32 %rd12, %r25; shl.b64 %rd12, %rd12, 9; add.u64 %rd12, %rd7, %rd12;\n\
         \x20   mov.u64 %rd13, %rd_sx_st;\n\
         \x20   mov.u32 %r26, 0;\n\
         L_{pfx}_LDX:\n\
         \x20   setp.ge.u32 %p1, %r26, %r24; @%p1 bra L_{pfx}_LDX_DONE;\n\
         \x20   ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd12];\n\
         \x20   cvt.rn.f16x2.f32 %hx0, %fx1, %fx0; cvt.rn.f16x2.f32 %hx1, %fx3, %fx2;\n\
         \x20   st.shared.v2.b32 [%rd13], {{%hx0, %hx1}};\n\
         \x20   add.u64 %rd12, %rd12, %rd_k_bytes;\n\
         \x20   add.u64 %rd13, %rd13, 272;\n\
         \x20   add.u32 %r26, %r26, 1; bra L_{pfx}_LDX;\n\
         L_{pfx}_LDX_DONE:\n\
         \x20   bar.warp.sync 0xffffffff;"
    );
}

fn build_raw_ptx() -> String {
    let mut out = String::with_capacity(64_000);
    out.push_str(
        ".version 8.0\n\
         .target sm_80\n\
         .address_size 64\n\n",
    );

    // ========================================================================
    // 1. sm120_nvfp4_tc_prefill_128m64n_k64_v2_f32
    //    Zero-spill 32-acc BM=128 x BN=64 x BK=64 m16n8k16 prefill with
    //    bank-conflict-free `ld.shared.v2.u32` + `prmt.b32` weight unpack.
    //    Grid: (ceil(N/64), ceil(M/128), 1), Block: 256, SMEM: 21,248 B, K % 64 == 0.
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_tc_prefill_128m64n_k64_v2_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w_u8, .param .u64 p_s_e4m3, .param .f32 p_scale2,\n\
             .param .u64 p_out, .param .u64 p_accum_scale,\n\
             .param .u32 p_M, .param .u32 p_N, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[18432];\n\
             .shared .align 16 .b8 s_w[2560];\n\
             .shared .align 16 .b8 s_s[256];\n\
             .reg .pred %p<13>;\n\
             .reg .u32 %r<46>, %rt<3>;\n\
             .reg .u64 %rd<28>;\n\
             .reg .f32 %fa<32>, %fx<8>;\n\
             .reg .b16 %he0;\n\
             .reg .b32 %ma<4>, %mb<2>, %hx<2>, %sc<3>;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.f32 %fx7, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shl.b32 %r14, %r4, 1;\n\
             mul.lo.u32 %r45, %r4, 0x0011; add.u32 %r45, %r45, 0x0040; // prmt sel for (byte t, byte t+4)\n\
             and.b32 %r34, %r1, 3; shr.u32 %r35, %r1, 2;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 7;\n\
             shl.b32 %r36, %r35, 6; add.u32 %r36, %r6, %r36;\n\
             shl.b32 %r7, %r34, 4; add.u32 %r7, %r5, %r7;\n\
             add.u32 %r8, %r7, %r3; add.u32 %r9, %r8, 8;\n\
             setp.lt.u32 %p0, %r8, %r11; setp.lt.u32 %p1, %r9, %r11;\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r15, %r12, 4; shr.u32 %r27, %r12, 6;\n\
             and.b32 %r37, %r0, 3; shl.b32 %r37, %r37, 3;\n\
             shr.u32 %r38, %r0, 2; add.u32 %r39, %r5, %r38;\n\
             setp.lt.u32 %p8, %r39, %r11;\n\
             cvt.u64.u32 %rd14, %r37;\n\
             mul.wide.u32 %rd5, %r39, %r13; add.u64 %rd5, %rd5, %rd14; add.u64 %rd5, %rd1, %rd5;\n\
             setp.lt.u32 %p11, %r0, 64;\n\
             add.u32 %r40, %r5, %r0;\n\
             setp.lt.u32 %p9, %r40, %r11; and.pred %p9, %p9, %p11;\n\
             mul.wide.u32 %rd7, %r40, %r15; add.u64 %rd7, %rd2, %rd7;\n\
             mov.u64 %rd9, s_x;\n\
             shl.b32 %r16, %r35, 6; add.u32 %r16, %r16, %r3;\n\
             mul.lo.u32 %r16, %r16, 144; shl.b32 %r17, %r4, 2; add.u32 %r16, %r16, %r17;\n\
             cvt.u64.u32 %rd10, %r16; add.u64 %rd10, %rd9, %rd10;\n\
             shr.u32 %r41, %r0, 4; and.b32 %r42, %r0, 15;\n\
             mul.lo.u32 %r18, %r41, 144; shl.b32 %r19, %r42, 3; add.u32 %r18, %r18, %r19;\n\
             cvt.u64.u32 %rd11, %r18; add.u64 %rd11, %rd9, %rd11;\n\
             mov.u64 %rd24, s_w;\n\
             shl.b32 %r16, %r34, 4; add.u32 %r16, %r16, %r3;\n\
             mul.lo.u32 %r17, %r16, 40; cvt.u64.u32 %rd6, %r17; add.u64 %rd6, %rd24, %rd6; // 8B-aligned row base\n\
             mul.lo.u32 %r18, %r38, 40; add.u32 %r18, %r18, %r37;\n\
             cvt.u64.u32 %rd25, %r18; add.u64 %rd25, %rd24, %rd25;\n\
             mov.u64 %rd26, s_s;\n\
             shl.b32 %r17, %r16, 2; cvt.u64.u32 %rd8, %r17; add.u64 %rd8, %rd26, %rd8;\n\
             shl.b32 %r18, %r0, 2;  cvt.u64.u32 %rd27, %r18; add.u64 %rd27, %rd26, %rd27;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str(
        "    mov.u32 %r20, 0;\n\
         L_P8_KB:\n\
             setp.ge.u32 %p2, %r20, %r27; @%p2 bra L_P8_STORE;\n\
             shl.b32 %r21, %r20, 6; shl.b32 %r22, %r42, 2; add.u32 %r22, %r21, %r22;\n\
             mov.u64 %rd12, %rd11;\n\
             mov.u32 %r23, %r41;\n\
         L_P8_LDX:\n\
             setp.ge.u32 %p3, %r23, 128; @%p3 bra L_P8_LDW;\n\
             add.u32 %r24, %r6, %r23;\n\
             setp.lt.u32 %p4, %r24, %r10;\n\
             mov.f32 %fx0, 0.0; mov.f32 %fx1, 0.0; mov.f32 %fx2, 0.0; mov.f32 %fx3, 0.0;\n\
             @!%p4 bra L_P8_LDX_ST;\n\
             mul.wide.u32 %rd13, %r24, %r12; cvt.u64.u32 %rd14, %r22; add.u64 %rd13, %rd13, %rd14;\n\
             shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;\n\
             ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd13];\n\
         L_P8_LDX_ST:\n\
             cvt.rn.f16x2.f32 %hx0, %fx1, %fx0; cvt.rn.f16x2.f32 %hx1, %fx3, %fx2;\n\
             st.shared.v2.b32 [%rd12], {%hx0, %hx1};\n\
             add.u64 %rd12, %rd12, 2304;\n\
             add.u32 %r23, %r23, 16;\n\
             bra L_P8_LDX;\n\
         L_P8_LDW:\n\
             shl.b32 %r25, %r20, 5; cvt.u64.u32 %rd14, %r25; add.u64 %rd15, %rd5, %rd14;\n\
             mov.u32 %r30, 0; mov.u32 %r31, 0;\n\
             @%p8 ld.global.nc.v2.u32 {%r30, %r31}, [%rd15];\n\
             st.shared.v2.u32 [%rd25], {%r30, %r31};\n\
             @!%p11 bra L_P8_SYNC;\n\
             shl.b32 %r25, %r20, 2; cvt.u64.u32 %rd14, %r25; add.u64 %rd16, %rd7, %rd14;\n\
             mov.u32 %r32, 0;\n\
             @%p9 ld.global.nc.u32 %r32, [%rd16];\n\
             st.shared.u32 [%rd27], %r32;\n\
         L_P8_SYNC:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r32, [%rd8 +  0];\n\
             ld.shared.u32 %r33, [%rd8 + 32];\n",
    );
    let prmt_sels = ["0x0040", "0x0051", "0x0062", "0x0073"];
    for ks in 0..4usize {
        let wo = ks * 8;
        let xo = ks * 32;
        let _ = writeln!(
            out,
            "    prmt.b32 %r28, %r32, %r33, {};\n\
             \x20   cvt.u16.u32 %he0, %r28;\n\
             \x20   // @E4M3X2_F16X2 %he0 %sc0\n\
             \x20   prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;\n\
             \x20   ld.shared.v2.u32 {{%r28, %r29}}, [%rd6 + {}];\n\
             \x20   prmt.b32 %r28, %r28, %r29, %r45;\n\
             \x20   // @SM120_E2M1X4_F16X2 %r28 %ma0 %ma2\n\
             \x20   mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;\n\
             \x20   ld.shared.v2.u32 {{%r28, %r29}}, [%rd6 + {}];\n\
             \x20   prmt.b32 %r28, %r28, %r29, %r45;\n\
             \x20   // @SM120_E2M1X4_F16X2 %r28 %ma1 %ma3\n\
             \x20   mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;",
            prmt_sels[ks],
            wo,
            wo + 320
        );
        for mt in 0..8usize {
            let xoff = mt * 1152 + xo;
            let a = mt * 4;
            let _ = writeln!(
                out,
                "    ld.shared.b32 %mb0, [%rd10 + {}]; ld.shared.b32 %mb1, [%rd10 + {}];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa{}, %fa{}, %fa{}, %fa{}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa{}, %fa{}, %fa{}, %fa{}}};",
                xoff,
                xoff + 16,
                a, a + 1, a + 2, a + 3,
                a, a + 1, a + 2, a + 3
            );
        }
    }
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r20, %r20, 1; bra L_P8_KB;\n\
         L_P8_STORE:\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mul.f32 %fa{i}, %fa{i}, %fx7;");
    }
    out.push_str(
        "    setp.ne.u64 %p10, %rd4, 0;\n\
             cvt.u64.u32 %rd20, %r11; shl.b64 %rd20, %rd20, 2;\n\
             cvt.u64.u32 %rd21, %r8;\n",
    );
    for mt in 0..8usize {
        let a = mt * 4;
        if mt == 0 {
            out.push_str("    add.u32 %r21, %r36, %r14;\n");
        } else {
            out.push_str("    add.u32 %r21, %r21, 8;\n");
        }
        let _ = writeln!(
            out,
            "    add.u32 %r22, %r21, 1;\n\
             \x20   setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;\n\
             \x20   and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;\n\
             \x20   and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;\n\
             \x20   mul.wide.u32 %rd22, %r21, %r11; add.u64 %rd22, %rd22, %rd21; shl.b64 %rd22, %rd22, 2; add.u64 %rd22, %rd3, %rd22;\n\
             \x20   @!%p10 bra L_P8_ST{mt};\n\
             \x20   cvt.u64.u32 %rd23, %r21; shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd4, %rd23;\n\
             \x20   @%p2 ld.global.nc.f32 %fx0, [%rd23]; @%p3 ld.global.nc.f32 %fx1, [%rd23 + 4];\n\
             \x20   @%p4 ld.global.f32 %fx2, [%rd22 +  0]; @%p4 fma.rn.f32 %fa{a0}, %fa{a0}, %fx0, %fx2;\n\
             \x20   @%p5 ld.global.f32 %fx3, [%rd22 + 32]; @%p5 fma.rn.f32 %fa{a2}, %fa{a2}, %fx0, %fx3;\n\
             \x20   add.u64 %rd23, %rd22, %rd20;\n\
             \x20   @%p6 ld.global.f32 %fx2, [%rd23 +  0]; @%p6 fma.rn.f32 %fa{a1}, %fa{a1}, %fx1, %fx2;\n\
             \x20   @%p7 ld.global.f32 %fx3, [%rd23 + 32]; @%p7 fma.rn.f32 %fa{a3}, %fa{a3}, %fx1, %fx3;\n\
             L_P8_ST{mt}:\n\
             \x20   @%p4 st.global.f32 [%rd22 +  0], %fa{a0}; @%p5 st.global.f32 [%rd22 + 32], %fa{a2};\n\
             \x20   add.u64 %rd22, %rd22, %rd20;\n\
             \x20   @%p6 st.global.f32 [%rd22 +  0], %fa{a1}; @%p7 st.global.f32 [%rd22 + 32], %fa{a3};",
            a0 = a,
            a1 = a + 1,
            a2 = a + 2,
            a3 = a + 3
        );
    }
    out.push_str("    ret;\n}\n\n");

    // ========================================================================
    // 2. sm120_nvfp4_swiglu_gu_tc_prefill_64m64i_k64_v2_f32
    //    Zero-spill 32-acc (16 Gate + 16 Up) BM=64 x BI=64 x BK=64 fused SwiGLU
    //    prefill with 1 barrier/K and bank-conflict-free `ld.shared.v2.u32` + `prmt`.
    //    Grid: (ceil(I/64), ceil(M/64), 1), Block: 256, SMEM: 14,848 B, K % 64 == 0.
    //    0-ULP bit-identical to `q38_dense_gu_swiglu_nvfp4_tc_prefill`.
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_swiglu_gu_tc_prefill_64m64i_k64_v2_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_gw_u8, .param .u64 p_gs_e4m3, .param .f32 p_g_scale2,\n\
             .param .u64 p_uw_u8, .param .u64 p_us_e4m3, .param .f32 p_u_scale2,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M, .param .u32 p_I, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[9216];\n\
             .shared .align 16 .b8 s_wg[2560];\n\
             .shared .align 16 .b8 s_wu[2560];\n\
             .shared .align 16 .b8 s_sg[256];\n\
             .shared .align 16 .b8 s_su[256];\n\
             .reg .pred %p<13>;\n\
             .reg .u32 %r<46>, %rt<3>;\n\
             .reg .u64 %rd<36>;\n\
             .reg .f32 %fg<16>, %fu<16>, %fx<8>;\n\
             .reg .b16 %he0;\n\
             .reg .b32 %ma<4>, %mb<2>, %hx<2>, %sc<3>;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_gw_u8]; ld.param.u64 %rd2, [p_gs_e4m3]; ld.param.f32 %fx6, [p_g_scale2];\n\
             ld.param.u64 %rd3, [p_uw_u8]; ld.param.u64 %rd4, [p_us_e4m3]; ld.param.f32 %fx7, [p_u_scale2];\n\
             ld.param.u64 %rd5, [p_out];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shl.b32 %r14, %r4, 1;\n\
             mul.lo.u32 %r45, %r4, 0x0011; add.u32 %r45, %r45, 0x0040;\n\
             and.b32 %r34, %r1, 3; shr.u32 %r35, %r1, 2;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;\n\
             shl.b32 %r36, %r35, 5; add.u32 %r36, %r6, %r36; // warp_m = cta_m + wm*32\n\
             shl.b32 %r7, %r34, 4; add.u32 %r7, %r5, %r7;\n\
             add.u32 %r8, %r7, %r3; add.u32 %r9, %r8, 8;\n\
             setp.lt.u32 %p0, %r8, %r11; setp.lt.u32 %p1, %r9, %r11;\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r15, %r12, 4; shr.u32 %r27, %r12, 6;\n\
             and.b32 %r37, %r0, 3; shl.b32 %r37, %r37, 3;\n\
             shr.u32 %r38, %r0, 2; add.u32 %r39, %r5, %r38;\n\
             setp.lt.u32 %p8, %r39, %r11;\n\
             cvt.u64.u32 %rd14, %r37; mul.wide.u32 %rd15, %r39, %r13; add.u64 %rd15, %rd15, %rd14;\n\
             add.u64 %rd6, %rd1, %rd15; add.u64 %rd7, %rd3, %rd15;\n\
             setp.lt.u32 %p11, %r0, 64;\n\
             add.u32 %r40, %r5, %r0;\n\
             setp.lt.u32 %p9, %r40, %r11; and.pred %p9, %p9, %p11;\n\
             mul.wide.u32 %rd15, %r40, %r15;\n\
             add.u64 %rd8, %rd2, %rd15; add.u64 %rd9, %rd4, %rd15;\n\
             mov.u64 %rd16, s_x;\n\
             shl.b32 %r16, %r35, 5; add.u32 %r16, %r16, %r3;\n\
             mul.lo.u32 %r16, %r16, 144; shl.b32 %r17, %r4, 2; add.u32 %r16, %r16, %r17;\n\
             cvt.u64.u32 %rd10, %r16; add.u64 %rd10, %rd16, %rd10;\n\
             shr.u32 %r41, %r0, 4; and.b32 %r42, %r0, 15;\n\
             mul.lo.u32 %r18, %r41, 144; shl.b32 %r19, %r42, 3; add.u32 %r18, %r18, %r19;\n\
             cvt.u64.u32 %rd11, %r18; add.u64 %rd11, %rd16, %rd11;\n\
             shl.b32 %r16, %r34, 4; add.u32 %r16, %r16, %r3;\n\
             mul.lo.u32 %r17, %r16, 40; cvt.u64.u32 %rd17, %r17;\n\
             mov.u64 %rd24, s_wg; add.u64 %rd20, %rd24, %rd17;\n\
             mov.u64 %rd25, s_wu; add.u64 %rd21, %rd25, %rd17;\n\
             mul.lo.u32 %r18, %r38, 40; add.u32 %r18, %r18, %r37; cvt.u64.u32 %rd17, %r18;\n\
             add.u64 %rd24, %rd24, %rd17; add.u64 %rd25, %rd25, %rd17;\n\
             shl.b32 %r17, %r16, 2; cvt.u64.u32 %rd17, %r17;\n\
             mov.u64 %rd26, s_sg; add.u64 %rd22, %rd26, %rd17;\n\
             mov.u64 %rd27, s_su; add.u64 %rd23, %rd27, %rd17;\n\
             shl.b32 %r18, %r0, 2; cvt.u64.u32 %rd17, %r18;\n\
             add.u64 %rd26, %rd26, %rd17; add.u64 %rd27, %rd27, %rd17;\n",
    );
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fg{i}, 0.0; mov.f32 %fu{i}, 0.0;");
    }
    out.push_str(
        "    mov.u32 %r20, 0;\n\
         L_SWP8_KB:\n\
             setp.ge.u32 %p2, %r20, %r27; @%p2 bra L_SWP8_STORE;\n\
             shl.b32 %r21, %r20, 6; shl.b32 %r22, %r42, 2; add.u32 %r22, %r21, %r22;\n\
             mov.u64 %rd12, %rd11;\n\
             mov.u32 %r23, %r41;\n\
         L_SWP8_LDX:\n\
             setp.ge.u32 %p3, %r23, 64; @%p3 bra L_SWP8_LDW;\n\
             add.u32 %r24, %r6, %r23;\n\
             setp.lt.u32 %p4, %r24, %r10;\n\
             mov.f32 %fx0, 0.0; mov.f32 %fx1, 0.0; mov.f32 %fx2, 0.0; mov.f32 %fx3, 0.0;\n\
             @!%p4 bra L_SWP8_LDX_ST;\n\
             mul.wide.u32 %rd13, %r24, %r12; cvt.u64.u32 %rd14, %r22; add.u64 %rd13, %rd13, %rd14;\n\
             shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;\n\
             ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd13];\n\
         L_SWP8_LDX_ST:\n\
             cvt.rn.f16x2.f32 %hx0, %fx1, %fx0; cvt.rn.f16x2.f32 %hx1, %fx3, %fx2;\n\
             st.shared.v2.b32 [%rd12], {%hx0, %hx1};\n\
             add.u64 %rd12, %rd12, 2304;\n\
             add.u32 %r23, %r23, 16;\n\
             bra L_SWP8_LDX;\n\
         L_SWP8_LDW:\n\
             shl.b32 %r25, %r20, 5; cvt.u64.u32 %rd14, %r25;\n\
             add.u64 %rd15, %rd6, %rd14;\n\
             mov.u32 %r30, 0; mov.u32 %r31, 0;\n\
             @%p8 ld.global.nc.v2.u32 {%r30, %r31}, [%rd15];\n\
             st.shared.v2.u32 [%rd24], {%r30, %r31};\n\
             add.u64 %rd15, %rd7, %rd14;\n\
             mov.u32 %r30, 0; mov.u32 %r31, 0;\n\
             @%p8 ld.global.nc.v2.u32 {%r30, %r31}, [%rd15];\n\
             st.shared.v2.u32 [%rd25], {%r30, %r31};\n\
             @!%p11 bra L_SWP8_SYNC;\n\
             shl.b32 %r25, %r20, 2; cvt.u64.u32 %rd14, %r25;\n\
             add.u64 %rd16, %rd8, %rd14; mov.u32 %r32, 0; @%p9 ld.global.nc.u32 %r32, [%rd16]; st.shared.u32 [%rd26], %r32;\n\
             add.u64 %rd16, %rd9, %rd14; mov.u32 %r32, 0; @%p9 ld.global.nc.u32 %r32, [%rd16]; st.shared.u32 [%rd27], %r32;\n\
         L_SWP8_SYNC:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r32, [%rd22 +  0]; ld.shared.u32 %r33, [%rd22 + 32];\n\
             ld.shared.u32 %r43, [%rd23 +  0]; ld.shared.u32 %r44, [%rd23 + 32];\n",
    );
    for ks in 0..4usize {
        let wo = ks * 8;
        let xo = ks * 32;
        // Gate
        let _ = writeln!(
            out,
            "    prmt.b32 %r28, %r32, %r33, {};\n\
             \x20   cvt.u16.u32 %he0, %r28;\n\
             \x20   // @E4M3X2_F16X2 %he0 %sc0\n\
             \x20   prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;\n\
             \x20   ld.shared.v2.u32 {{%r28, %r29}}, [%rd20 + {}];\n\
             \x20   prmt.b32 %r28, %r28, %r29, %r45;\n\
             \x20   // @SM120_E2M1X4_F16X2 %r28 %ma0 %ma2\n\
             \x20   mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;\n\
             \x20   ld.shared.v2.u32 {{%r28, %r29}}, [%rd20 + {}];\n\
             \x20   prmt.b32 %r28, %r28, %r29, %r45;\n\
             \x20   // @SM120_E2M1X4_F16X2 %r28 %ma1 %ma3\n\
             \x20   mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;",
            prmt_sels[ks],
            wo,
            wo + 320
        );
        for mt in 0..4usize {
            let xoff = mt * 1152 + xo;
            let a = mt * 4;
            let _ = writeln!(
                out,
                "    ld.shared.b32 %mb0, [%rd10 + {}]; ld.shared.b32 %mb1, [%rd10 + {}];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fg{}, %fg{}, %fg{}, %fg{}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fg{}, %fg{}, %fg{}, %fg{}}};",
                xoff, xoff + 16, a, a + 1, a + 2, a + 3, a, a + 1, a + 2, a + 3
            );
        }
        // Up
        let _ = writeln!(
            out,
            "    prmt.b32 %r28, %r43, %r44, {};\n\
             \x20   cvt.u16.u32 %he0, %r28;\n\
             \x20   // @E4M3X2_F16X2 %he0 %sc0\n\
             \x20   prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;\n\
             \x20   ld.shared.v2.u32 {{%r28, %r29}}, [%rd21 + {}];\n\
             \x20   prmt.b32 %r28, %r28, %r29, %r45;\n\
             \x20   // @SM120_E2M1X4_F16X2 %r28 %ma0 %ma2\n\
             \x20   mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;\n\
             \x20   ld.shared.v2.u32 {{%r28, %r29}}, [%rd21 + {}];\n\
             \x20   prmt.b32 %r28, %r28, %r29, %r45;\n\
             \x20   // @SM120_E2M1X4_F16X2 %r28 %ma1 %ma3\n\
             \x20   mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;",
            prmt_sels[ks],
            wo,
            wo + 320
        );
        for mt in 0..4usize {
            let xoff = mt * 1152 + xo;
            let a = mt * 4;
            let _ = writeln!(
                out,
                "    ld.shared.b32 %mb0, [%rd10 + {}]; ld.shared.b32 %mb1, [%rd10 + {}];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fu{}, %fu{}, %fu{}, %fu{}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fu{}, %fu{}, %fu{}, %fu{}}};",
                xoff, xoff + 16, a, a + 1, a + 2, a + 3, a, a + 1, a + 2, a + 3
            );
        }
    }
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r20, %r20, 1; bra L_SWP8_KB;\n\
         L_SWP8_STORE:\n",
    );
    for i in 0..16 {
        let _ = writeln!(
            out,
            "    mul.f32 %fg{i}, %fg{i}, %fx6; mul.f32 %fu{i}, %fu{i}, %fx7;\n\
             \x20   mul.f32 %fx0, %fg{i}, 0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg{i}, %fg{i}, %fx1; mul.f32 %fg{i}, %fg{i}, %fu{i};"
        );
    }
    out.push_str(
        "    cvt.u64.u32 %rd19, %r11; shl.b64 %rd19, %rd19, 2;\n\
             cvt.u64.u32 %rd20, %r8;\n",
    );
    for mt in 0..4usize {
        let a = mt * 4;
        if mt == 0 {
            out.push_str("    add.u32 %r21, %r36, %r14;\n");
        } else {
            out.push_str("    add.u32 %r21, %r21, 8;\n");
        }
        let _ = writeln!(
            out,
            "    add.u32 %r22, %r21, 1;\n\
             \x20   setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;\n\
             \x20   and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;\n\
             \x20   and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;\n\
             \x20   mul.wide.u32 %rd21, %r21, %r11; add.u64 %rd21, %rd21, %rd20; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd5, %rd21;\n\
             \x20   @%p4 st.global.f32 [%rd21 +  0], %fg{a0}; @%p5 st.global.f32 [%rd21 + 32], %fg{a2};\n\
             \x20   add.u64 %rd21, %rd21, %rd19;\n\
             \x20   @%p6 st.global.f32 [%rd21 +  0], %fg{a1}; @%p7 st.global.f32 [%rd21 + 32], %fg{a3};",
            a0 = a,
            a1 = a + 1,
            a2 = a + 2,
            a3 = a + 3
        );
    }
    out.push_str("    ret;\n}\n\n");

    // ========================================================================
    // 3. sm120_nvfp4_tc_dec_bm8_bn16_sk4_f32
    //    4-warp Split-K (128 th) coalesced per-warp s_x m16n8k16 TC NVFP4 decode.
    //    Grid: (ceil(N/16), ceil(M/8), 1), Block: (128, 1, 1), SMEM: 8,704 B, K % 128 == 0.
    //    0-ULP batch-invariant across M=1..64; 1 single v4.f32 X-load/warp at M=1!
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_tc_dec_bm8_bn16_sk4_f32(\n\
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
         {\n\
             .shared .align 16 .b8 s_buf[8704];\n\
             .reg .pred %p<14>;\n\
             .reg .b16  %he0;\n\
             .reg .b32  %ma<4>, %mb<2>, %hx<2>, %sc<3>;\n\
             .reg .u32  %r<44>, %rw<8>, %rs<2>, %sg<2>, %sh<2>, %rt<3>, %r0_zero;\n\
             .reg .u64  %rd<26>, %rd_sx_st, %rd_sx_rd, %rd_k_bytes;\n\
             .reg .f32  %fa<4>, %fx<8>, %fsc2;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w];\n\
             ld.param.u64 %rd2, [p_s];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0_zero, 0;\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shl.b32 %r19, %r3, 2;\n\
             add.u32 %r21, %r19, 1; add.u32 %r22, %r19, 2; add.u32 %r23, %r19, 3;\n\
             mul.lo.u32 %r20, %r4, 0x0011; add.u32 %r20, %r20, 0x0040;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_TD8_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;\n\
             shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;\n\
             shr.u32 %r13, %r12, 4;\n\
             setp.eq.u32 %p6, %r4, 0; setp.eq.u32 %p7, %r4, 1;\n\
             and.pred %p12, %p6, %p9; and.pred %p13, %p7, %p10; or.pred %p11, %p12, %p13;\n\
             selp.u32 %r16, %r7, %r8, %p6;\n\
             mul.wide.u32 %rd6, %r16, %r13; add.u64 %rd6, %rd2, %rd6;\n\
             // Coalesced X base for lane (0..31): X[cta_m * K + lane*4]\n\
             cvt.u64.u32 %rd_k_bytes, %r12; shl.b64 %rd_k_bytes, %rd_k_bytes, 2;\n\
             mul.wide.u32 %rd7, %r6, %r12; shl.b32 %r18, %r2, 2; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             // Per-warp s_x pointers (2176 B per warp, stride 272 B)\n\
             mov.u64 %rd8, s_buf;\n\
             mul.lo.u32 %r17, %r1, 2176;\n\
             shl.b32 %r18, %r2, 3; add.u32 %r18, %r17, %r18; cvt.u64.u32 %rd9, %r18; add.u64 %rd_sx_st, %rd8, %rd9;\n\
             mul.lo.u32 %r18, %r3, 272; add.u32 %r18, %r17, %r18; shl.b32 %r28, %r4, 2; add.u32 %r18, %r18, %r28;\n\
             cvt.u64.u32 %rd9, %r18; add.u64 %rd_sx_rd, %rd8, %rd9;\n",
    );
    emit_sx_zero_pad_rows(&mut out, "TD8");
    out.push_str(
        "    shr.u32 %r15, %r12, 7;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.u32 %r25, %r1;\n\
         L_TD8_KB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_TD8_RED;\n",
    );
    emit_sx_load_active_rows(&mut out, "TD8");
    out.push_str(
        "    shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             add.u64 %rd20, %rd20, %rd16;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
             mov.u32 %rs0, 0; mov.u32 %rs1, 0;\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             @%p11 ld.global.nc.v2.u32 {%rs0, %rs1}, [%rd19];\n\
             shfl.sync.idx.b32 %sg0, %rs0, %r19, 31, 0xffffffff;\n\
             shfl.sync.idx.b32 %sg1, %rs1, %r19, 31, 0xffffffff;\n\
             shfl.sync.idx.b32 %sh0, %rs0, %r21, 31, 0xffffffff;\n\
             shfl.sync.idx.b32 %sh1, %rs1, %r21, 31, 0xffffffff;\n",
    );
    emit_tc_sk4_sx_substeps(&mut out, "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    add.u32 %r25, %r25, 4;\n\
             bra L_TD8_KB;\n\
         L_TD8_RED:\n\
             bar.sync 0;\n\
             shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_TD8_EXIT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             setp.ne.u64 %p5, %rd4, 0;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_TD8_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @!%p5 bra L_TD8_S0;\n\
             cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];\n\
             @%p9  ld.global.f32 %fx1, [%rd11];      @%p9  fma.rn.f32 %fa0, %fa0, %fx0, %fx1;\n\
             @%p10 ld.global.f32 %fx2, [%rd11 + 32]; @%p10 fma.rn.f32 %fa2, %fa2, %fx0, %fx2;\n\
         L_TD8_S0:\n\
             @%p9  st.global.f32 [%rd11], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_TD8_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @!%p5 bra L_TD8_S1;\n\
             cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];\n\
             @%p9  ld.global.f32 %fx1, [%rd11];      @%p9  fma.rn.f32 %fa1, %fa1, %fx0, %fx1;\n\
             @%p10 ld.global.f32 %fx2, [%rd11 + 32]; @%p10 fma.rn.f32 %fa3, %fa3, %fx0, %fx2;\n\
         L_TD8_S1:\n\
             @%p9  st.global.f32 [%rd11], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa3;\n\
         L_TD8_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 4. sm120_nvfp4_tc_swiglu_bm8_bn16_sk4_f32
    //    4-warp Split-K (128 th) coalesced per-warp s_x m16n8k16 TC Gate+Up+SwiGLU.
    //    Zero %xb register bloat -> ~56 regs/thread, ZERO spill!
    //    Grid: (ceil(I/16), ceil(M/8), 1), Block: (128, 1, 1), SMEM: 8,704 B, K % 128 == 0.
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_tc_swiglu_bm8_bn16_sk4_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wg, .param .u64 p_sg, .param .f32 p_s2g,\n\
             .param .u64 p_wu, .param .u64 p_su, .param .f32 p_s2u,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M, .param .u32 p_I, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_buf[8704];\n\
             .reg .pred %p<14>;\n\
             .reg .b16  %he0;\n\
             .reg .b32  %ma<4>, %mb<2>, %hx<2>, %sc<3>;\n\
             .reg .u32  %r<44>, %rw<8>, %rs<2>, %sg<2>, %sh<2>, %rt<3>, %r0_zero;\n\
             .reg .u64  %rd<30>, %rd_sx_st, %rd_sx_rd, %rd_k_bytes;\n\
             .reg .f32  %fg<4>, %fu<4>, %fx<8>, %ft<4>, %fgsc2, %fusc2;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_wg]; ld.param.u64 %rd2, [p_sg]; ld.param.f32 %fgsc2, [p_s2g];\n\
             ld.param.u64 %rd26, [p_wu]; ld.param.u64 %rd27, [p_su]; ld.param.f32 %fusc2, [p_s2u];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0_zero, 0;\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shl.b32 %r19, %r3, 2;\n\
             add.u32 %r21, %r19, 1; add.u32 %r22, %r19, 2; add.u32 %r23, %r19, 3;\n\
             mul.lo.u32 %r20, %r4, 0x0011; add.u32 %r20, %r20, 0x0040;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_TS8_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             mul.wide.u32 %rd9, %r7, %r14; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;\n\
             add.u64 %rd5, %rd1, %rd9; add.u64 %rd28, %rd26, %rd9;\n\
             shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;\n\
             shr.u32 %r13, %r12, 4;\n\
             setp.eq.u32 %p6, %r4, 0; setp.eq.u32 %p7, %r4, 1;\n\
             and.pred %p12, %p6, %p9; and.pred %p13, %p7, %p10; or.pred %p11, %p12, %p13;\n\
             selp.u32 %r16, %r7, %r8, %p6;\n\
             mul.wide.u32 %rd9, %r16, %r13;\n\
             add.u64 %rd6, %rd2, %rd9; add.u64 %rd29, %rd27, %rd9;\n\
             cvt.u64.u32 %rd_k_bytes, %r12; shl.b64 %rd_k_bytes, %rd_k_bytes, 2;\n\
             mul.wide.u32 %rd7, %r6, %r12; shl.b32 %r18, %r2, 2; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             mov.u64 %rd8, s_buf;\n\
             mul.lo.u32 %r17, %r1, 2176;\n\
             shl.b32 %r18, %r2, 3; add.u32 %r18, %r17, %r18; cvt.u64.u32 %rd9, %r18; add.u64 %rd_sx_st, %rd8, %rd9;\n\
             mul.lo.u32 %r18, %r3, 272; add.u32 %r18, %r17, %r18; shl.b32 %r28, %r4, 2; add.u32 %r18, %r18, %r28;\n\
             cvt.u64.u32 %rd9, %r18; add.u64 %rd_sx_rd, %rd8, %rd9;\n",
    );
    emit_sx_zero_pad_rows(&mut out, "TS8");
    out.push_str(
        "    shr.u32 %r15, %r12, 7;\n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
             mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;\n\
             mov.u32 %r25, %r1;\n\
         L_TS8_KB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_TS8_RED;\n",
    );
    emit_sx_load_active_rows(&mut out, "TS8");
    out.push_str(
        "    shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             add.u64 %rd20, %rd20, %rd16;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
             mov.u32 %rs0, 0; mov.u32 %rs1, 0;\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             @%p11 ld.global.nc.v2.u32 {%rs0, %rs1}, [%rd19];\n\
             shfl.sync.idx.b32 %sg0, %rs0, %r19, 31, 0xffffffff;\n\
             shfl.sync.idx.b32 %sg1, %rs1, %r19, 31, 0xffffffff;\n\
             shfl.sync.idx.b32 %sh0, %rs0, %r21, 31, 0xffffffff;\n\
             shfl.sync.idx.b32 %sh1, %rs1, %r21, 31, 0xffffffff;\n",
    );
    emit_tc_sk4_sx_substeps(&mut out, "{%fg0, %fg1, %fg2, %fg3}");
    out.push_str(
        "    shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd28, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             add.u64 %rd20, %rd20, %rd16;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
             mov.u32 %rs0, 0; mov.u32 %rs1, 0;\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd29, %rd19;\n\
             @%p11 ld.global.nc.v2.u32 {%rs0, %rs1}, [%rd19];\n\
             shfl.sync.idx.b32 %sg0, %rs0, %r19, 31, 0xffffffff;\n\
             shfl.sync.idx.b32 %sg1, %rs1, %r19, 31, 0xffffffff;\n\
             shfl.sync.idx.b32 %sh0, %rs0, %r21, 31, 0xffffffff;\n\
             shfl.sync.idx.b32 %sh1, %rs1, %r21, 31, 0xffffffff;\n",
    );
    emit_tc_sk4_sx_substeps(&mut out, "{%fu0, %fu1, %fu2, %fu3}");
    out.push_str(
        "    add.u32 %r25, %r25, 4;\n\
             bra L_TS8_KB;\n\
         L_TS8_RED:\n\
             bar.sync 0;\n\
             shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9 +    0], {%fg0, %fg1, %fg2, %fg3};\n\
             st.shared.v4.f32 [%rd9 + 2048], {%fu0, %fu1, %fu2, %fu3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_TS8_EXIT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce(&mut out, "%rd10", "%fg0", "%fg1", "%fg2", "%fg3");
    out.push_str(
        "    mul.rn.f32 %fg0, %fg0, %fgsc2; mul.rn.f32 %fg1, %fg1, %fgsc2;\n\
             mul.rn.f32 %fg2, %fg2, %fgsc2; mul.rn.f32 %fg3, %fg3, %fgsc2;\n\
             add.u64 %rd10, %rd10, 2048;\n",
    );
    emit_sk4_tree_reduce(&mut out, "%rd10", "%fu0", "%fu1", "%fu2", "%fu3");
    out.push_str(
        "    mul.rn.f32 %fu0, %fu0, %fusc2; mul.rn.f32 %fu1, %fu1, %fusc2;\n\
             mul.rn.f32 %fu2, %fu2, %fusc2; mul.rn.f32 %fu3, %fu3, %fusc2;\n\
             mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;\n\
             mul.rn.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fg1, %fg1, %ft1; mul.rn.f32 %fg1, %fg1, %fu1;\n\
             mul.rn.f32 %ft2, %fg2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 %fg2, %fg2, %ft2; mul.rn.f32 %fg2, %fg2, %fu2;\n\
             mul.rn.f32 %ft3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 %fg3, %fg3, %ft3; mul.rn.f32 %fg3, %fg3, %fu3;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_TS8_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fg0;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fg2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_TS8_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fg1;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fg3;\n\
         L_TS8_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 5. sm120_nvfp4_tc_multi3_bm8_bn16_sk4_f32
    //    Fused 2/3-matrix 4-warp Split-K coalesced-s_x m16n8k16 TC NVFP4 decode.
    //    0-ULP bit-identical to `sm120_nvfp4_tc_dec_bm8_bn16_sk4_f32` across M=1..64.
    //    Grid: ((N0+N1+N2)/16, ceil(M/8), 1), Block: (128, 1, 1), N0,N1,N2 % 16 == 0, K % 128 == 0.
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_tc_multi3_bm8_bn16_sk4_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w0, .param .u64 p_s0, .param .f32 p_sc0, .param .u64 p_o0, .param .u32 p_N0,\n\
             .param .u64 p_w1, .param .u64 p_s1, .param .f32 p_sc1, .param .u64 p_o1, .param .u32 p_N1,\n\
             .param .u64 p_w2, .param .u64 p_s2, .param .f32 p_sc2, .param .u64 p_o2, .param .u32 p_N2,\n\
             .param .u32 p_M, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_buf[8704];\n\
             .reg .pred %p<14>;\n\
             .reg .b16  %he0;\n\
             .reg .b32  %ma<4>, %mb<2>, %hx<2>, %sc<3>;\n\
             .reg .u32  %r<44>, %rw<8>, %rs<2>, %sg<2>, %sh<2>, %rt<3>, %r0_zero;\n\
             .reg .u64  %rd<26>, %rd_sx_st, %rd_sx_rd, %rd_k_bytes;\n\
             .reg .f32  %fa<4>, %fx<8>, %fsc2;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r37, [p_N0]; ld.param.u32 %r38, [p_N1]; ld.param.u32 %r39, [p_N2];\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_TM8_EXIT;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             setp.lt.u32 %p0, %r5, %r37;\n\
             @%p0 bra L_TM8_M0;\n\
             sub.u32 %r5, %r5, %r37;\n\
             setp.lt.u32 %p0, %r5, %r38;\n\
             @%p0 bra L_TM8_M1;\n\
             sub.u32 %r5, %r5, %r38;\n\
             setp.ge.u32 %p0, %r5, %r39; @%p0 bra L_TM8_EXIT;\n\
             ld.param.u64 %rd1, [p_w2]; ld.param.u64 %rd2, [p_s2]; ld.param.f32 %fsc2, [p_sc2]; ld.param.u64 %rd3, [p_o2]; mov.u32 %r11, %r39;\n\
             bra L_TM8_SEL;\n\
         L_TM8_M1:\n\
             ld.param.u64 %rd1, [p_w1]; ld.param.u64 %rd2, [p_s1]; ld.param.f32 %fsc2, [p_sc1]; ld.param.u64 %rd3, [p_o1]; mov.u32 %r11, %r38;\n\
             bra L_TM8_SEL;\n\
         L_TM8_M0:\n\
             ld.param.u64 %rd1, [p_w0]; ld.param.u64 %rd2, [p_s0]; ld.param.f32 %fsc2, [p_sc0]; ld.param.u64 %rd3, [p_o0]; mov.u32 %r11, %r37;\n\
         L_TM8_SEL:\n\
             mov.u32 %r0_zero, 0;\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shl.b32 %r19, %r3, 2;\n\
             add.u32 %r21, %r19, 1; add.u32 %r22, %r19, 2; add.u32 %r23, %r19, 3;\n\
             mul.lo.u32 %r20, %r4, 0x0011; add.u32 %r20, %r20, 0x0040;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;\n\
             shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;\n\
             shr.u32 %r13, %r12, 4;\n\
             setp.eq.u32 %p6, %r4, 0; setp.eq.u32 %p7, %r4, 1;\n\
             and.pred %p12, %p6, %p9; and.pred %p13, %p7, %p10; or.pred %p11, %p12, %p13;\n\
             selp.u32 %r16, %r7, %r8, %p6;\n\
             mul.wide.u32 %rd6, %r16, %r13; add.u64 %rd6, %rd2, %rd6;\n\
             cvt.u64.u32 %rd_k_bytes, %r12; shl.b64 %rd_k_bytes, %rd_k_bytes, 2;\n\
             mul.wide.u32 %rd7, %r6, %r12; shl.b32 %r18, %r2, 2; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             mov.u64 %rd8, s_buf;\n\
             mul.lo.u32 %r17, %r1, 2176;\n\
             shl.b32 %r18, %r2, 3; add.u32 %r18, %r17, %r18; cvt.u64.u32 %rd9, %r18; add.u64 %rd_sx_st, %rd8, %rd9;\n\
             mul.lo.u32 %r18, %r3, 272; add.u32 %r18, %r17, %r18; shl.b32 %r28, %r4, 2; add.u32 %r18, %r18, %r28;\n\
             cvt.u64.u32 %rd9, %r18; add.u64 %rd_sx_rd, %rd8, %rd9;\n",
    );
    emit_sx_zero_pad_rows(&mut out, "TM8");
    out.push_str(
        "    shr.u32 %r15, %r12, 7;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.u32 %r25, %r1;\n\
         L_TM8_KB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_TM8_RED;\n",
    );
    emit_sx_load_active_rows(&mut out, "TM8");
    out.push_str(
        "    shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             add.u64 %rd20, %rd20, %rd16;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
             mov.u32 %rs0, 0; mov.u32 %rs1, 0;\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             @%p11 ld.global.nc.v2.u32 {%rs0, %rs1}, [%rd19];\n\
             shfl.sync.idx.b32 %sg0, %rs0, %r19, 31, 0xffffffff;\n\
             shfl.sync.idx.b32 %sg1, %rs1, %r19, 31, 0xffffffff;\n\
             shfl.sync.idx.b32 %sh0, %rs0, %r21, 31, 0xffffffff;\n\
             shfl.sync.idx.b32 %sh1, %rs1, %r21, 31, 0xffffffff;\n",
    );
    emit_tc_sk4_sx_substeps(&mut out, "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    add.u32 %r25, %r25, 4;\n\
             bra L_TM8_KB;\n\
         L_TM8_RED:\n\
             bar.sync 0;\n\
             shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_TM8_EXIT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_TM8_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_TM8_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa3;\n\
         L_TM8_EXIT:\n\
             ret;\n}\n",
    );
    out
}

/// Build native Blackwell PTX 8.7 (`sm_120a` or `sm_121a`) with hardware FP4/FP8 converts.
pub fn build_native_blackwell_ptx(target_arch: &str) -> String {
    let raw = build_raw_ptx();
    let mut out = String::with_capacity(raw.len() + 4096);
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
    let mut pre = String::with_capacity(raw.len() + 4096);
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
