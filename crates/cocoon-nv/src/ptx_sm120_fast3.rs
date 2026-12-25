//! Blackwell & Multi-Arch High-Throughput Tensor Core Kernels (`ptx_sm120_fast3.rs`).
//!
//! Brand-new PTX module (never loaded on Hopper `use_hopper_wgmma`; leaves every frozen
//! PTX module hash and H200 `Qwen4` 0-ULP numerics untouched).
//!
//! Portable (`sm_80`/`sm_86`/`sm_89`/`sm_120`/`sm_121`) zero-spill Decode kernel:
//! 1. `sm120_fp8_hmma_multi3_bm64_bn16_sk4_f32` - Fused 2- or 3-matrix W8A16 `m16n8k16` HMMA
//!    decode (`BM=64, BN=16, SK=4`, 1x W read for `M=1..64`, 0-ULP identical to
//!    `q4_fp8_hmma_gemm_bm64_bn16_sk4_f32` and 0-ULP batch-invariant across `M=1..=64`).
//!
//! Native FP8 TC (`sm_89`/`sm_120`/`sm_121`) pre-quantized Prefill kernels:
//! 2. `sm120_quant_f32_to_fp8_b128`             - Coalesced F32 -> FP8 E4M3FN + block-128 scale
//! 3. `sm120_fp8_prefill_preq_64x128_f32`       - `64M x 128N x 128K` native `m16n8k32.e4m3.e4m3`
//!    prefill reading pre-quantized FP8 X (zero `div.rn.f32`, 4x less X bandwidth, 1 W-scale/CTA)
//!
//! Native Blackwell FP4 TC (`sm_120a`/`sm_121a`, PTX 8.7 `mxf4nvf4`) MoE Prefill kernels:
//! 4. `sm120_quant_f32_to_nvfp4_g16_boost`      - Coalesced F32 -> NVFP4-g16 with dynamic boost
//! 5. `sm120_nvfp4_moe_prefill_mxf4_gu_f32`     - Compacted `32N x 64M` fused Gate+Up+SwiGLU MoE
//! 6. `sm120_nvfp4_moe_prefill_mxf4_down_f32`   - Compacted `64N x 64M` Down+Weight+Scatter MoE

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_fast3.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

/// Emit `sm120_fp8_hmma_multi3_bm64_bn16_sk4_f32` (uses `// @E4M3X2_F16X2` for SM80 portability).
fn build_raw_multi3_hmma_ptx() -> String {
    let mut out = String::with_capacity(48 * 1024);
    out.push_str(
        ".version 8.0\n\
         .target sm_80\n\
         .address_size 64\n\n\
         // ============================================================================\n\
         // 1. sm120_fp8_hmma_multi3_bm64_bn16_sk4_f32\n\
         //    Grid: (nb0 + nb1 + nb2, ceil(M/64), 1), Block: (128, 1, 1)\n\
         //    Fused 2- or 3-matrix W8A16 m16n8k16 HMMA decode, 0-ULP M=1..=64 invariant.\n\
         // ============================================================================\n\
         .visible .entry sm120_fp8_hmma_multi3_bm64_bn16_sk4_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w0, .param .u64 p_s0, .param .u64 p_o0, .param .u32 p_n0, .param .u32 p_nb0,\n\
             .param .u64 p_w1, .param .u64 p_s1, .param .u64 p_o1, .param .u32 p_n1, .param .u32 p_nb1,\n\
             .param .u64 p_w2, .param .u64 p_s2, .param .u64 p_o2, .param .u32 p_n2,\n\
             .param .u32 p_M, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_buf[16384];\n\
             .reg .pred %p<14>, %pr<8>;\n\
             .reg .b16  %he<4>;\n\
             .reg .b32  %ma<4>, %mb<2>;\n\
             .reg .u32  %r<42>, %rw<8>;\n\
             .reg .u64  %rd<28>, %rd_swl, %rd_swr, %rd_x8, %rd_sred;\n\
             .reg .f32  %fa<32>, %ft<32>, %fx<8>, %fws;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r36, [p_nb0];\n\
             ld.param.u32 %r37, [p_nb1];\n\
             mov.u32 %r38, %ctaid.x;\n\
             add.u32 %r39, %r36, %r37;\n\
             setp.lt.u32 %p10, %r38, %r36;\n\
             @!%p10 bra L_HM3_CHK1;\n\
             ld.param.u64 %rd1, [p_w0]; ld.param.u64 %rd2, [p_s0]; ld.param.u64 %rd3, [p_o0]; ld.param.u32 %r11, [p_n0];\n\
             shl.b32 %r5, %r38, 4;\n\
             bra L_HM3_SEL_OK;\n\
         L_HM3_CHK1:\n\
             setp.lt.u32 %p11, %r38, %r39;\n\
             @!%p11 bra L_HM3_SEL2;\n\
             ld.param.u64 %rd1, [p_w1]; ld.param.u64 %rd2, [p_s1]; ld.param.u64 %rd3, [p_o1]; ld.param.u32 %r11, [p_n1];\n\
             sub.u32 %r5, %r38, %r36; shl.b32 %r5, %r5, 4;\n\
             bra L_HM3_SEL_OK;\n\
         L_HM3_SEL2:\n\
             ld.param.u64 %rd1, [p_w2]; ld.param.u64 %rd2, [p_s2]; ld.param.u64 %rd3, [p_o2]; ld.param.u32 %r11, [p_n2];\n\
             sub.u32 %r5, %r38, %r39; shl.b32 %r5, %r5, 4;\n\
         L_HM3_SEL_OK:\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2;\n\
             and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;\n\
             sub.u32 %r34, %r10, %r6; min.u32 %r34, %r34, 64;\n\
             add.u32 %r35, %r34, 7; shr.u32 %r35, %r35, 3;\n",
    );
    for t in 0..8 {
        let off = t * 8;
        let _ = writeln!(out, "    add.u32 %r7, %r3, {off}; setp.lt.u32 %pr{t}, %r7, %r34;");
    }
    out.push_str(
        "    shr.u32 %r7, %r2, 1;\n\
             and.b32 %r8, %r2, 1; shl.b32 %r8, %r8, 6;\n\
             add.u32 %r9, %r5, %r7;\n\
             setp.lt.u32 %p9, %r9, %r11;\n\
             mul.wide.u32 %rd5, %r9, %r12; cvt.u64.u32 %rd6, %r8; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;\n\
             mov.u64 %rd8, s_buf;\n\
             mul.lo.u32 %r16, %r1, 2304;\n\
             mul.lo.u32 %r17, %r7, 144; add.u32 %r17, %r16, %r17; add.u32 %r17, %r17, %r8;\n\
             cvt.u64.u32 %rd9, %r17; add.u64 %rd_swl, %rd8, %rd9;\n\
             mul.lo.u32 %r18, %r3, 144; add.u32 %r18, %r16, %r18; shl.b32 %r19, %r4, 1; add.u32 %r18, %r18, %r19;\n\
             cvt.u64.u32 %rd9, %r18; add.u64 %rd_swr, %rd8, %rd9;\n\
             sub.u32 %r20, %r34, 1; min.u32 %r20, %r3, %r20; add.u32 %r20, %r6, %r20;\n\
             shl.b32 %r21, %r4, 1;\n\
             mul.wide.u32 %rd7, %r20, %r12; cvt.u64.u32 %rd9, %r21; add.u64 %rd7, %rd7, %rd9;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             cvt.u64.u32 %rd_x8, %r12; shl.b64 %rd_x8, %rd_x8, 5;\n\
             shr.u32 %r13, %r5, 7;\n\
             shr.u32 %r15, %r12, 7;\n\
             mul.wide.u32 %rd6, %r13, %r15; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str(
        "    mov.u32 %r25, %r1;\n\
         L_HM3_KB:\n\
             setp.ge.u32 %p1, %r25, %r15;\n\
             @%p1 bra L_HM3_RED;\n\
             cvt.u64.u32 %rd10, %r25; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd6, %rd10;\n\
             ld.global.nc.f32 %fws, [%rd10];\n\
             shl.b32 %r28, %r25, 7; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20 +  0];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20 + 16];\n\
             st.shared.v4.u32 [%rd_swl +  0], {%rw0, %rw1, %rw2, %rw3};\n\
             st.shared.v4.u32 [%rd_swl + 16], {%rw4, %rw5, %rw6, %rw7};\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20 + 32];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20 + 48];\n\
             st.shared.v4.u32 [%rd_swl + 32], {%rw0, %rw1, %rw2, %rw3};\n\
             st.shared.v4.u32 [%rd_swl + 48], {%rw4, %rw5, %rw6, %rw7};\n\
             bar.warp.sync 0xffffffff;\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             setp.le.u32 %p7, %r34, 8;  @%p7 bra L_HM3_D_M1;\n\
             setp.le.u32 %p7, %r34, 16; @%p7 bra L_HM3_D_M2;\n\
             setp.le.u32 %p7, %r34, 32; @%p7 bra L_HM3_D_M4;\n",
    );
    for (tag, n_mt) in [("M8", 8usize), ("M4", 4), ("M2", 2), ("M1", 1)] {
        if tag != "M8" {
            let _ = writeln!(out, "L_HM3_D_{tag}:");
        }
        for i in 0..(n_mt * 4) {
            let _ = writeln!(out, "    mov.f32 %ft{i}, 0.0;");
        }
        let _ = writeln!(
            out,
            "    mov.u64 %rd21, %rd_swr;\n\
             \x20   mov.u64 %rd22, %rd24;\n\
             \x20   mov.u32 %r29, 0;\n\
             L_HM3_{tag}_SUB:\n\
             \x20   ld.shared.u16 %he0, [%rd21 +    0]; ld.shared.u16 %he1, [%rd21 + 1152];\n\
             \x20   ld.shared.u16 %he2, [%rd21 +    8]; ld.shared.u16 %he3, [%rd21 + 1160];\n\
             \x20   // @E4M3X2_F16X2 %he0 %ma0\n\
             \x20   // @E4M3X2_F16X2 %he1 %ma1\n\
             \x20   // @E4M3X2_F16X2 %he2 %ma2\n\
             \x20   // @E4M3X2_F16X2 %he3 %ma3\n\
             \x20   mov.u64 %rd23, %rd22;"
        );
        for mt in 0..n_mt {
            let c = mt * 4;
            if mt == 0 {
                let _ = writeln!(
                    out,
                    "    ld.global.nc.v2.f32 {{%fx0, %fx1}}, [%rd23 +  0];\n\
                     \x20   ld.global.nc.v2.f32 {{%fx2, %fx3}}, [%rd23 + 32];\n\
                     \x20   cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;\n\
                     \x20   cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
                     \x20   selp.b32 %mb0, %mb0, 0, %pr0;\n\
                     \x20   selp.b32 %mb1, %mb1, 0, %pr0;\n\
                     \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%ft{c0}, %ft{c1}, %ft{c2}, %ft{c3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%ft{c0}, %ft{c1}, %ft{c2}, %ft{c3}}};",
                    c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
                );
            } else {
                let _ = writeln!(
                    out,
                    "    add.u64 %rd23, %rd23, %rd_x8;\n\
                     \x20   selp.u64 %rd25, %rd23, %rd22, %pr{mt};\n\
                     \x20   ld.global.nc.v2.f32 {{%fx0, %fx1}}, [%rd25 +  0];\n\
                     \x20   ld.global.nc.v2.f32 {{%fx2, %fx3}}, [%rd25 + 32];\n\
                     \x20   cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;\n\
                     \x20   cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
                     \x20   selp.b32 %mb0, %mb0, 0, %pr{mt};\n\
                     \x20   selp.b32 %mb1, %mb1, 0, %pr{mt};\n\
                     \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%ft{c0}, %ft{c1}, %ft{c2}, %ft{c3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%ft{c0}, %ft{c1}, %ft{c2}, %ft{c3}}};",
                    c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
                );
            }
        }
        let _ = writeln!(
            out,
            "    add.u64 %rd21, %rd21, 16;\n\
             \x20   add.u64 %rd22, %rd22, 64;\n\
             \x20   add.u32 %r29, %r29, 1; setp.lt.u32 %p8, %r29, 8; @%p8 bra L_HM3_{tag}_SUB;"
        );
        for i in 0..(n_mt * 4) {
            let _ = writeln!(out, "    fma.rn.f32 %fa{i}, %ft{i}, %fws, %fa{i};");
        }
        if tag != "M1" {
            out.push_str("    bra L_HM3_D_DONE;\n");
        }
    }
    out.push_str(
        "L_HM3_D_DONE:\n\
             add.u32 %r25, %r25, 4;\n\
             bra L_HM3_KB;\n\
         L_HM3_RED:\n\
             bar.sync 0;\n\
             mov.u64 %rd8, s_buf;\n\
             mul.lo.u32 %r16, %r1, 4096;\n\
             shl.b32 %r17, %r2, 4;\n\
             add.u32 %r16, %r16, %r17;\n\
             cvt.u64.u32 %rd9, %r16; add.u64 %rd_sred, %rd8, %rd9;\n",
    );
    for mt in 0..8usize {
        let c = mt * 4;
        let off = mt * 512;
        let _ = writeln!(
            out,
            "    setp.lt.u32 %p2, {mt}, %r35;\n\
             \x20   @%p2 st.shared.v4.f32 [%rd_sred + {off}], {{%fa{c0}, %fa{c1}, %fa{c2}, %fa{c3}}};",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
             // 4 warps each reduce mt = warp, warp + 4 (fixed (w0+w1)+(w2+w3) order!)\n\
             add.u32 %r26, %r5, %r3;\n\
             add.u32 %r27, %r26, 8;\n\
             setp.lt.u32 %p3, %r26, %r11;\n\
             setp.lt.u32 %p4, %r27, %r11;\n\
             shl.b32 %r28, %r4, 1;\n\
             mov.u32 %r29, %r1;\n\
         L_HM3_OUT:\n\
             setp.ge.u32 %p5, %r29, %r35;\n\
             @%p5 bra L_HM3_EXIT;\n\
             shl.b32 %r30, %r29, 9; shl.b32 %r31, %r2, 4; add.u32 %r30, %r30, %r31;\n\
             cvt.u64.u32 %rd10, %r30; add.u64 %rd10, %rd8, %rd10;\n\
             ld.shared.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd10 +     0];\n\
             ld.shared.v4.f32 {%ft0, %ft1, %ft2, %ft3}, [%rd10 +  4096];\n\
             add.rn.f32 %fa0, %fa0, %ft0; add.rn.f32 %fa1, %fa1, %ft1;\n\
             add.rn.f32 %fa2, %fa2, %ft2; add.rn.f32 %fa3, %fa3, %ft3;\n\
             ld.shared.v4.f32 {%ft4, %ft5, %ft6, %ft7}, [%rd10 +  8192];\n\
             ld.shared.v4.f32 {%ft8, %ft9, %ft10, %ft11}, [%rd10 + 12288];\n\
             add.rn.f32 %ft4, %ft4, %ft8;  add.rn.f32 %ft5, %ft5, %ft9;\n\
             add.rn.f32 %ft6, %ft6, %ft10; add.rn.f32 %ft7, %ft7, %ft11;\n\
             add.rn.f32 %fa0, %fa0, %ft4; add.rn.f32 %fa1, %fa1, %ft5;\n\
             add.rn.f32 %fa2, %fa2, %ft6; add.rn.f32 %fa3, %fa3, %ft7;\n\
             shl.b32 %r32, %r29, 3; add.u32 %r32, %r32, %r28; add.u32 %r32, %r32, %r6;\n\
             setp.lt.u32 %p6, %r32, %r10;\n\
             @!%p6 bra L_HM3_R1;\n\
             mul.wide.u32 %rd11, %r32, %r11; cvt.u64.u32 %rd12, %r26; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p3 st.global.f32 [%rd11 +  0], %fa0;\n\
             @%p4 st.global.f32 [%rd11 + 32], %fa2;\n\
         L_HM3_R1:\n\
             add.u32 %r32, %r32, 1;\n\
             setp.lt.u32 %p7, %r32, %r10;\n\
             @!%p7 bra L_HM3_NEXT;\n\
             mul.wide.u32 %rd11, %r32, %r11; cvt.u64.u32 %rd12, %r26; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p3 st.global.f32 [%rd11 +  0], %fa1;\n\
             @%p4 st.global.f32 [%rd11 + 32], %fa3;\n\
         L_HM3_NEXT:\n\
             add.u32 %r29, %r29, 4;\n\
             bra L_HM3_OUT;\n\
         L_HM3_EXIT:\n\
             ret;\n\
         }\n",
    );
    out
}

/// Build native FP8 TC (`sm_89`+) pre-quantized prefill kernels:
/// 2. `sm120_quant_f32_to_fp8_b128`
/// 3. `sm120_fp8_prefill_preq_64x128_f32`
fn build_fp8_preq_prefill_ptx() -> String {
    let mut out = String::with_capacity(32 * 1024);

    // 2. sm120_quant_f32_to_fp8_b128
    // Grid: (K/128, ceil(M/4), 1), Block: (128, 1, 1) -> 4 warps = 4 rows x 128 elems
    out.push_str(
        "\n// ============================================================================\n\
         // 2. sm120_quant_f32_to_fp8_b128 (Grid: K/128, ceil(M/4), 1; Block: 128)\n\
         // ============================================================================\n\
         .visible .entry sm120_quant_f32_to_fp8_b128(\n\
             .param .u64 p_x,\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u32 p_M,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .reg .pred %p0, %p1, %p2;\n\
             .reg .b16  %he0, %he1;\n\
             .reg .b32  %pk0;\n\
             .reg .u32  %r<14>;\n\
             .reg .u64  %rd<8>;\n\
             .reg .f32  %f<10>;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_xq];\n\
             ld.param.u64 %rd2, [p_xs];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             mov.u32 %r3, %ctaid.x;\n\
             mov.u32 %r4, %ctaid.y; shl.b32 %r4, %r4, 2; add.u32 %r4, %r4, %r1;\n\
             setp.ge.u32 %p0, %r4, %r10;\n\
             @%p0 bra L_QF8_EXIT;\n\
             shl.b32 %r5, %r3, 7; shl.b32 %r6, %r2, 2; add.u32 %r5, %r5, %r6;\n\
             mul.wide.u32 %rd3, %r4, %r11; cvt.u64.u32 %rd4, %r5; add.u64 %rd3, %rd3, %rd4;\n\
             shl.b64 %rd5, %rd3, 2; add.u64 %rd5, %rd0, %rd5;\n\
             ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd5];\n\
             abs.f32 %f4, %f0; abs.f32 %f5, %f1; max.f32 %f4, %f4, %f5;\n\
             abs.f32 %f5, %f2; abs.f32 %f6, %f3; max.f32 %f5, %f5, %f6;\n\
             max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             mul.rn.f32 %f5, %f4, 0f3B124925;\n\
             setp.gt.f32 %p1, %f4, 0f00000000;\n\
             div.rn.f32 %f6, 0f43E00000, %f4;\n\
             selp.f32 %f6, %f6, 0.0, %p1;\n\
             mul.rn.f32 %f0, %f0, %f6; mul.rn.f32 %f1, %f1, %f6;\n\
             mul.rn.f32 %f2, %f2, %f6; mul.rn.f32 %f3, %f3, %f6;\n\
             cvt.rn.satfinite.e4m3x2.f32 %he0, %f1, %f0;\n\
             cvt.rn.satfinite.e4m3x2.f32 %he1, %f3, %f2;\n\
             mov.b32 %pk0, {%he0, %he1};\n\
             add.u64 %rd6, %rd1, %rd3;\n\
             st.global.b32 [%rd6], %pk0;\n\
             setp.eq.u32 %p2, %r2, 0;\n\
             @!%p2 bra L_QF8_EXIT;\n\
             shr.u32 %r7, %r11, 7;\n\
             mul.wide.u32 %rd7, %r4, %r7; cvt.u64.u32 %rd4, %r3; add.u64 %rd7, %rd7, %rd4;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd2, %rd7;\n\
             st.global.f32 [%rd7], %f5;\n\
         L_QF8_EXIT:\n\
             ret;\n\
         }\n",
    );

    // 3. sm120_fp8_prefill_preq_64x128_f32
    // Grid: (ceil(N/128), ceil(M/64), 1), Block: (256, 1, 1) -> 8 warps = 4 N-warps (32N each) x 2 M-warps (32M each)
    // Reads pre-quantized FP8 X (1B/elem) + f32 X-scales + FP8 W (1B/elem), 1 W-scale per CTA per K128!
    out.push_str(
        "\n// ============================================================================\n\
         // 3. sm120_fp8_prefill_preq_64x128_f32 (Grid: ceil(N/128), ceil(M/64), 1; Block: 256)\n\
         //    64M x 128N x 128K native m16n8k32.e4m3.e4m3 reading pre-quantized FP8 X!\n\
         // ============================================================================\n\
         .visible .entry sm120_fp8_prefill_preq_64x128_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_w,\n\
             .param .u64 p_ws,\n\
             .param .u64 p_out,\n\
             .param .u64 p_accum_scale,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_x[9216];\n\
             .shared .align 16 .b8  s_w[18432];\n\
             .shared .align 16 .f32 s_xs[64];\n\
             .reg .pred %p<16>, %px0, %px1, %pw0, %pw1, %pw2, %pw3, %p_acc;\n\
             .reg .b32  %ma<4>, %mb<2>;\n\
             .reg .u32  %r<44>, %rx<8>, %rw<16>;\n\
             .reg .u64  %rd<32>;\n\
             .reg .f32  %fa<32>, %fb<16>, %fx<8>;\n\
             ld.param.u64 %rd0, [p_xq];\n\
             ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd2, [p_w];\n\
             ld.param.u64 %rd3, [p_ws];\n\
             ld.param.u64 %rd4, [p_out];\n\
             ld.param.u64 %rd5, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_N];\n\
             ld.param.u32 %r12, [p_K];\n\
             setp.ne.u64 %p_acc, %rd5, 0;\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2;\n\
             and.b32 %r4, %r2, 3;\n\
             shl.b32 %r14, %r4, 1;\n\
             and.b32 %r27, %r1, 3;\n\
             shr.u32 %r28, %r1, 2;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 7;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;\n\
             shr.u32 %r15, %r12, 7;\n\
             // W-scale row pointer: rb = cta_n / 128\n\
             shr.u32 %r13, %r5, 7;\n\
             mul.wide.u32 %rd7, %r13, %r15; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd3, %rd7;\n\
             // Coalesced 16B load layout for 256 threads: 32 rows x 8 threads x 16B\n\
             and.b32 %r30, %r0, 7; shl.b32 %r30, %r30, 4;\n\
             shr.u32 %r31, %r0, 3;\n\
             cvt.u64.u32 %rd14, %r30;\n\
             // X load ptrs (2 passes: +0, +32 rows)\n\
             add.u32 %r32, %r6, %r31; setp.lt.u32 %px0, %r32, %r10;\n\
             add.u32 %r33, %r32, 32;  setp.lt.u32 %px1, %r33, %r10;\n\
             mul.wide.u32 %rd8, %r32, %r12; add.u64 %rd8, %rd8, %rd14; add.u64 %rd8, %rd0, %rd8;\n\
             mul.wide.u32 %rd9, %r33, %r12; add.u64 %rd9, %rd9, %rd14; add.u64 %rd9, %rd0, %rd9;\n\
             // W load ptrs (4 passes: +0, +32, +64, +96 rows)\n\
             add.u32 %r34, %r5, %r31; setp.lt.u32 %pw0, %r34, %r11;\n\
             add.u32 %r35, %r34, 32;  setp.lt.u32 %pw1, %r35, %r11;\n\
             add.u32 %r36, %r34, 64;  setp.lt.u32 %pw2, %r36, %r11;\n\
             add.u32 %r37, %r34, 96;  setp.lt.u32 %pw3, %r37, %r11;\n\
             mul.wide.u32 %rd10, %r34, %r12; add.u64 %rd10, %rd10, %rd14; add.u64 %rd10, %rd2, %rd10;\n\
             mul.wide.u32 %rd11, %r35, %r12; add.u64 %rd11, %rd11, %rd14; add.u64 %rd11, %rd2, %rd11;\n\
             mul.wide.u32 %rd12, %r36, %r12; add.u64 %rd12, %rd12, %rd14; add.u64 %rd12, %rd2, %rd12;\n\
             mul.wide.u32 %rd13, %r37, %r12; add.u64 %rd13, %rd13, %rd14; add.u64 %rd13, %rd2, %rd13;\n\
             // X-scale load ptr for tid < 64\n\
             setp.lt.u32 %p12, %r0, 64;\n\
             add.u32 %r38, %r6, %r0; setp.lt.u32 %p13, %r38, %r10; and.pred %p13, %p12, %p13;\n\
             mul.wide.u32 %rd15, %r38, %r15; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd1, %rd15;\n\
             // SMEM store & read ptrs (stride 144B -> 0% bank conflicts)\n\
             mov.u64 %rd16, s_x;\n\
             mul.lo.u32 %r16, %r31, 144; add.u32 %r16, %r16, %r30;\n\
             cvt.u64.u32 %rd17, %r16; add.u64 %rd17, %rd16, %rd17;\n\
             mov.u64 %rd18, s_w; cvt.u64.u32 %rd19, %r16; add.u64 %rd19, %rd18, %rd19;\n\
             shl.b32 %r17, %r28, 5; add.u32 %r17, %r17, %r3;\n\
             mul.lo.u32 %r17, %r17, 144; shl.b32 %r18, %r4, 2; add.u32 %r17, %r17, %r18;\n\
             cvt.u64.u32 %rd20, %r17; add.u64 %rd20, %rd16, %rd20;\n\
             shl.b32 %r19, %r27, 5; add.u32 %r19, %r19, %r3;\n\
             mul.lo.u32 %r19, %r19, 144; add.u32 %r19, %r19, %r18;\n\
             cvt.u64.u32 %rd21, %r19; add.u64 %rd21, %rd18, %rd21;\n\
             mov.u64 %rd22, s_xs; cvt.u64.u32 %rd23, %r0; shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd22, %rd23;\n\
             shl.b32 %r21, %r28, 5; add.u32 %r21, %r21, %r14;\n\
             cvt.u64.u32 %rd24, %r21; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd22, %rd24;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str(
        "    mov.u32 %r20, 0;\n\
         L_FP8Q_KB:\n\
             setp.ge.u32 %p0, %r20, %r15; @%p0 bra L_FP8Q_EPI;\n\
             shl.b32 %r22, %r20, 7; cvt.u64.u32 %rd25, %r22;\n\
             mov.u32 %rx0, 0; mov.u32 %rx1, 0; mov.u32 %rx2, 0; mov.u32 %rx3, 0;\n\
             add.u64 %rd26, %rd8, %rd25; @%px0 ld.global.nc.v4.u32 {%rx0, %rx1, %rx2, %rx3}, [%rd26];\n\
             st.shared.v4.u32 [%rd17 +    0], {%rx0, %rx1, %rx2, %rx3};\n\
             mov.u32 %rx4, 0; mov.u32 %rx5, 0; mov.u32 %rx6, 0; mov.u32 %rx7, 0;\n\
             add.u64 %rd26, %rd9, %rd25; @%px1 ld.global.nc.v4.u32 {%rx4, %rx5, %rx6, %rx7}, [%rd26];\n\
             st.shared.v4.u32 [%rd17 + 4608], {%rx4, %rx5, %rx6, %rx7};\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             add.u64 %rd26, %rd10, %rd25; @%pw0 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd26];\n\
             st.shared.v4.u32 [%rd19 +     0], {%rw0, %rw1, %rw2, %rw3};\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             add.u64 %rd26, %rd11, %rd25; @%pw1 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd26];\n\
             st.shared.v4.u32 [%rd19 +  4608], {%rw4, %rw5, %rw6, %rw7};\n\
             mov.u32 %rw8, 0; mov.u32 %rw9, 0; mov.u32 %rw10, 0; mov.u32 %rw11, 0;\n\
             add.u64 %rd26, %rd12, %rd25; @%pw2 ld.global.nc.v4.u32 {%rw8, %rw9, %rw10, %rw11}, [%rd26];\n\
             st.shared.v4.u32 [%rd19 +  9216], {%rw8, %rw9, %rw10, %rw11};\n\
             mov.u32 %rw12, 0; mov.u32 %rw13, 0; mov.u32 %rw14, 0; mov.u32 %rw15, 0;\n\
             add.u64 %rd26, %rd13, %rd25; @%pw3 ld.global.nc.v4.u32 {%rw12, %rw13, %rw14, %rw15}, [%rd26];\n\
             st.shared.v4.u32 [%rd19 + 13824], {%rw12, %rw13, %rw14, %rw15};\n\
             @!%p12 bra L_FP8Q_SYNC;\n\
             mov.f32 %fx0, 0.0;\n\
             cvt.u64.u32 %rd26, %r20; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd15, %rd26;\n\
             @%p13 ld.global.nc.f32 %fx0, [%rd26];\n\
             st.shared.f32 [%rd23], %fx0;\n\
         L_FP8Q_SYNC:\n\
             bar.sync 0;\n\
             cvt.u64.u32 %rd26, %r20; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd7, %rd26;\n\
             ld.global.nc.f32 %fx4, [%rd26];\n",
    );
    // 2 N-halves (16N each -> 32N per warp) sharing 4 M-tiles (32M per warp)
    for nh in 0..2usize {
        let w_base_off = nh * 2304;
        let fa_off = nh * 16;
        for i in 0..16 {
            let _ = writeln!(out, "    mov.f32 %fb{i}, 0.0;");
        }
        let _ = writeln!(
            out,
            "    add.u64 %rd27, %rd21, {w_base_off};\n\
             \x20   mov.u64 %rd28, %rd20;\n\
             \x20   mov.u32 %r23, 0;\n\
             L_FP8Q_SUB_{nh}:\n\
             \x20   ld.shared.b32 %ma0, [%rd27 +    0]; ld.shared.b32 %ma1, [%rd27 + 1152];\n\
             \x20   ld.shared.b32 %ma2, [%rd27 +   16]; ld.shared.b32 %ma3, [%rd27 + 1168];"
        );
        for bm in 0..4usize {
            let x_off = bm * 1152;
            let c = bm * 4;
            let _ = writeln!(
                out,
                "    ld.shared.b32 %mb0, [%rd28 + {}]; ld.shared.b32 %mb1, [%rd28 + {}];\n\
                 \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%fb{c0}, %fb{c1}, %fb{c2}, %fb{c3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fb{c0}, %fb{c1}, %fb{c2}, %fb{c3}}};",
                x_off, x_off + 16, c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
            );
        }
        let _ = writeln!(
            out,
            "    add.u64 %rd27, %rd27, 32; add.u64 %rd28, %rd28, 32;\n\
             \x20   add.u32 %r23, %r23, 1; setp.lt.u32 %p1, %r23, 4; @%p1 bra L_FP8Q_SUB_{nh};"
        );
        for bm in 0..4usize {
            let xs_off = bm * 32;
            let b = bm * 4;
            let a = fa_off + b;
            let _ = writeln!(
                out,
                "    ld.shared.f32 %fx5, [%rd24 + {}]; ld.shared.f32 %fx6, [%rd24 + {}];\n\
                 \x20   mul.rn.f32 %fx5, %fx5, %fx4; mul.rn.f32 %fx6, %fx6, %fx4;\n\
                 \x20   fma.rn.f32 %fa{a0}, %fb{b0}, %fx5, %fa{a0}; fma.rn.f32 %fa{a1}, %fb{b1}, %fx6, %fa{a1};\n\
                 \x20   fma.rn.f32 %fa{a2}, %fb{b2}, %fx5, %fa{a2}; fma.rn.f32 %fa{a3}, %fb{b3}, %fx6, %fa{a3};",
                xs_off, xs_off + 4, a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3, b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
            );
        }
    }
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r20, %r20, 1;\n\
             bra L_FP8Q_KB;\n\
         L_FP8Q_EPI:\n\
             shl.b32 %r29, %r28, 5; add.u32 %r29, %r6, %r29; add.u32 %r29, %r29, %r14;\n",
    );
    for nh in 0..2usize {
        let n_off = nh * 16;
        let _ = writeln!(
            out,
            "    shl.b32 %r7, %r27, 5; add.u32 %r7, %r5, %r7; add.u32 %r7, %r7, %r3; add.u32 %r7, %r7, {n_off};\n\
             \x20   add.u32 %r8, %r7, 8;\n\
             \x20   setp.lt.u32 %p2, %r7, %r11;\n\
             \x20   setp.lt.u32 %p3, %r8, %r11;"
        );
        for bm in 0..4usize {
            let m_off = bm * 8;
            let a = nh * 16 + bm * 4;
            let lbl = format!("F8E_{nh}_{bm}");
            let _ = writeln!(
                out,
                "    add.u32 %r30, %r29, {m_off};\n\
                 \x20   setp.lt.u32 %p4, %r30, %r10; @!%p4 bra L_{lbl}_R1;\n\
                 \x20   mul.wide.u32 %rd29, %r30, %r11; cvt.u64.u32 %rd30, %r7; add.u64 %rd29, %rd29, %rd30;\n\
                 \x20   shl.b64 %rd29, %rd29, 2; add.u64 %rd29, %rd4, %rd29;\n\
                 \x20   @!%p_acc bra L_{lbl}_S0;\n\
                 \x20   cvt.u64.u32 %rd31, %r30; shl.b64 %rd31, %rd31, 2; add.u64 %rd31, %rd5, %rd31; ld.global.nc.f32 %fx7, [%rd31];\n\
                 \x20   @%p2 ld.global.f32 %fx0, [%rd29 +  0]; @%p2 fma.rn.f32 %fa{a0}, %fa{a0}, %fx7, %fx0;\n\
                 \x20   @%p3 ld.global.f32 %fx0, [%rd29 + 32]; @%p3 fma.rn.f32 %fa{a2}, %fa{a2}, %fx7, %fx0;\n\
                 L_{lbl}_S0:\n\
                 \x20   @%p2 st.global.f32 [%rd29 +  0], %fa{a0};\n\
                 \x20   @%p3 st.global.f32 [%rd29 + 32], %fa{a2};\n\
                 L_{lbl}_R1:\n\
                 \x20   add.u32 %r30, %r30, 1;\n\
                 \x20   setp.lt.u32 %p5, %r30, %r10; @!%p5 bra L_{lbl}_DN;\n\
                 \x20   mul.wide.u32 %rd29, %r30, %r11; cvt.u64.u32 %rd30, %r7; add.u64 %rd29, %rd29, %rd30;\n\
                 \x20   shl.b64 %rd29, %rd29, 2; add.u64 %rd29, %rd4, %rd29;\n\
                 \x20   @!%p_acc bra L_{lbl}_S1;\n\
                 \x20   cvt.u64.u32 %rd31, %r30; shl.b64 %rd31, %rd31, 2; add.u64 %rd31, %rd5, %rd31; ld.global.nc.f32 %fx7, [%rd31];\n\
                 \x20   @%p2 ld.global.f32 %fx0, [%rd29 +  0]; @%p2 fma.rn.f32 %fa{a1}, %fa{a1}, %fx7, %fx0;\n\
                 \x20   @%p3 ld.global.f32 %fx0, [%rd29 + 32]; @%p3 fma.rn.f32 %fa{a3}, %fa{a3}, %fx7, %fx0;\n\
                 L_{lbl}_S1:\n\
                 \x20   @%p2 st.global.f32 [%rd29 +  0], %fa{a1};\n\
                 \x20   @%p3 st.global.f32 [%rd29 + 32], %fa{a3};\n\
                 L_{lbl}_DN:",
                a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3
            );
        }
    }
    out.push_str("    ret;\n}\n");
    out
}

/// Emit branchless FP32 -> 4-bit signed E2M1 nibble quantization (`val_reg` -> `out_reg`).
fn emit_quant_e2m1_nibble(out: &mut String, val_reg: &str, out_reg: &str) {
    let _ = writeln!(
        out,
        "    abs.f32 %fa, {val_reg};\n\
         \x20   setp.ge.f32 %pq, %fa, 0.25; selp.u32 {out_reg}, 1, 0, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa, 0.75; selp.u32 {out_reg}, 2, {out_reg}, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa, 1.25; selp.u32 {out_reg}, 3, {out_reg}, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa, 1.75; selp.u32 {out_reg}, 4, {out_reg}, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa, 2.50; selp.u32 {out_reg}, 5, {out_reg}, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa, 3.50; selp.u32 {out_reg}, 6, {out_reg}, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa, 5.00; selp.u32 {out_reg}, 7, {out_reg}, %pq;\n\
         \x20   mov.b32 %rsb, {val_reg}; shr.u32 %rsb, %rsb, 28; and.b32 %rsb, %rsb, 8;\n\
         \x20   or.b32 {out_reg}, {out_reg}, %rsb;"
    );
}

/// Build native Blackwell PTX 8.7 (`sm_120a`/`sm_121a`) MoE Prefill kernels:
/// 4. `sm120_quant_f32_to_nvfp4_g16_boost`
/// 5. `sm120_nvfp4_moe_prefill_mxf4_gu_f32`
/// 6. `sm120_nvfp4_moe_prefill_mxf4_down_f32`
fn build_sm120_mxf4_moe_prefill_ptx() -> String {
    let mut out = String::with_capacity(40 * 1024);

    // 4. sm120_quant_f32_to_nvfp4_g16_boost
    out.push_str(
        "\n// ============================================================================\n\
         // 4. sm120_quant_f32_to_nvfp4_g16_boost (Grid: ceil(total_groups/32), 1, 1; Block: 128)\n\
         //    Multiplies x by p_boost before quantizing so small activations keep full ue4m3 precision.\n\
         // ============================================================================\n\
         .visible .entry sm120_quant_f32_to_nvfp4_g16_boost(\n\
             .param .u64 p_x,\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u32 p_total_groups,\n\
             .param .f32 p_boost\n\
         )\n\
         {\n\
             .reg .pred %p_ok, %p_s0, %p_nz, %pq;\n\
             .reg .b16  %he0, %hs0, %hs1, %hu_out;\n\
             .reg .b32  %hf0;\n\
             .reg .u32  %r<16>, %q<4>, %rsb;\n\
             .reg .u64  %rd<8>;\n\
             .reg .f32  %f<4>, %fmax, %ft, %fa, %fsc, %fsq, %finv, %fzero, %fboost;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_xq];\n\
             ld.param.u64 %rd2, [p_xs];\n\
             ld.param.u32 %r10, [p_total_groups];\n\
             ld.param.f32 %fboost, [p_boost];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 2;\n\
             and.b32 %r2, %r0, 3;\n\
             mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 5; add.u32 %r4, %r3, %r1;\n\
             setp.lt.u32 %p_ok, %r4, %r10;\n\
             setp.eq.u32 %p_s0, %r2, 0;\n\
             mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;\n\
             shl.b32 %r5, %r4, 4; shl.b32 %r6, %r2, 2; add.u32 %r5, %r5, %r6;\n\
             cvt.u64.u32 %rd3, %r5; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd0, %rd3;\n\
             @%p_ok ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd3];\n\
             mul.rn.f32 %f0, %f0, %fboost; mul.rn.f32 %f1, %f1, %fboost;\n\
             mul.rn.f32 %f2, %f2, %fboost; mul.rn.f32 %f3, %f3, %fboost;\n\
             abs.f32 %fmax, %f0;\n\
             abs.f32 %ft, %f1; max.f32 %fmax, %fmax, %ft;\n\
             abs.f32 %ft, %f2; max.f32 %fmax, %fmax, %ft;\n\
             abs.f32 %ft, %f3; max.f32 %fmax, %fmax, %ft;\n\
             shfl.sync.bfly.b32 %ft, %fmax, 2, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
             shfl.sync.bfly.b32 %ft, %fmax, 1, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
             mul.rn.f32 %fsc, %fmax, 0f3E2AAAAB;\n\
             mov.f32 %fzero, 0.0;\n\
             cvt.rn.satfinite.e4m3x2.f32 %he0, %fzero, %fsc;\n\
             cvt.rn.f16x2.e4m3x2 %hf0, %he0;\n\
             mov.b32 {%hs0, %hs1}, %hf0;\n\
             cvt.f32.f16 %fsq, %hs0;\n\
             setp.gt.f32 %p_nz, %fsq, 0.0;\n\
             rcp.rn.f32 %finv, %fsq;\n\
             selp.f32 %finv, %finv, 0.0, %p_nz;\n\
             mul.rn.f32 %f0, %f0, %finv; mul.rn.f32 %f1, %f1, %finv;\n\
             mul.rn.f32 %f2, %f2, %finv; mul.rn.f32 %f3, %f3, %finv;\n",
    );
    for i in 0..4 {
        emit_quant_e2m1_nibble(&mut out, &format!("%f{i}"), &format!("%q{i}"));
    }
    out.push_str(
        "    shl.b32 %q1, %q1, 4; or.b32 %q0, %q0, %q1;\n\
             shl.b32 %q2, %q2, 8; or.b32 %q0, %q0, %q2;\n\
             shl.b32 %q3, %q3, 12; or.b32 %q0, %q0, %q3;\n\
             cvt.u16.u32 %hu_out, %q0;\n\
             shl.b32 %r7, %r4, 3; shl.b32 %r8, %r2, 1; add.u32 %r7, %r7, %r8;\n\
             cvt.u64.u32 %rd4, %r7; add.u64 %rd4, %rd1, %rd4;\n\
             @%p_ok st.global.u16 [%rd4], %hu_out;\n\
             and.pred %p_s0, %p_ok, %p_s0;\n\
             @!%p_s0 bra L_Q4B_EXIT;\n\
             cvt.u32.u16 %r9, %he0;\n\
             cvt.u64.u32 %rd5, %r4; add.u64 %rd5, %rd2, %rd5;\n\
             st.global.u8 [%rd5], %r9;\n\
         L_Q4B_EXIT:\n\
             ret;\n\
         }\n",
    );

    // 5. sm120_nvfp4_moe_prefill_mxf4_gu_f32
    // Grid: (ceil(I/32), active_cap, 1), Block: (128, 1, 1)
    // Compacted active experts via d_cnt[256 + ctaid.y], loops tok_off = 0, 64, ... < cnt!
    out.push_str(
        "\n// ============================================================================\n\
         // 5. sm120_nvfp4_moe_prefill_mxf4_gu_f32 (Grid: ceil(I/32), active_cap, 1; Block: 128)\n\
         //    Native Blackwell mxf4nvf4.m16n8k64 fused Gate+Up+SwiGLU MoE Prefill!\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_moe_prefill_mxf4_gu_f32(\n\
             .param .u64 p_xb,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_scale2,\n\
             .param .u64 p_pairs,\n\
             .param .u64 p_cnt,\n\
             .param .u64 p_act,\n\
             .param .u64 p_stride,\n\
             .param .u32 p_off_gw,\n\
             .param .u32 p_off_gs,\n\
             .param .u32 p_off_uw,\n\
             .param .u32 p_off_us,\n\
             .param .u32 p_H,\n\
             .param .u32 p_I,\n\
             .param .u32 p_max_m,\n\
             .param .f32 p_inv_boost\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_x[2048];\n\
             .shared .align 16 .b8  s_wg[1024];\n\
             .shared .align 16 .b8  s_wu[1024];\n\
             .shared .align 16 .u32 s_xs[64];\n\
             .shared .align 16 .u32 s_wgs[32];\n\
             .shared .align 16 .u32 s_wus[32];\n\
             .shared .align 16 .u32 s_m[64];\n\
             .shared .align 16 .u32 s_orow[64];\n\
             .reg .pred %p<12>, %p_lx, %p_lxs, %p_lw, %p_lws, %p_is_u, %p_t0;\n\
             .reg .b32  %a<4>, %b<8>, %sfa, %sfb<4>;\n\
             .reg .u32  %r<44>, %v<4>;\n\
             .reg .u64  %rd<34>;\n\
             .reg .f32  %cg<16>, %cu<16>, %fs2g, %fs2u, %finvb, %ft;\n\
             ld.param.u64 %rd5, [p_cnt];\n\
             mov.u32 %r35, %ctaid.y;\n\
             add.u32 %r36, %r35, 256; cvt.u64.u32 %rd30, %r36; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd5, %rd30;\n\
             ld.global.nc.u32 %r37, [%rd30];\n\
             setp.ge.u32 %p0, %r37, 256; @%p0 bra L_MGU_EXIT;\n\
             cvt.u64.u32 %rd30, %r37; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd5, %rd30;\n\
             ld.global.nc.u32 %r38, [%rd30];\n\
             setp.eq.u32 %p0, %r38, 0; @%p0 bra L_MGU_EXIT;\n\
             ld.param.u64 %rd0, [p_xb];\n\
             ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd31, [p_slab];\n\
             ld.param.u64 %rd32, [p_scale2];\n\
             ld.param.u64 %rd33, [p_pairs];\n\
             ld.param.u64 %rd6, [p_act];\n\
             ld.param.u64 %rd29, [p_stride];\n\
             ld.param.u32 %r12, [p_H];\n\
             ld.param.u32 %r11, [p_I];\n\
             ld.param.u32 %r39, [p_max_m];\n\
             ld.param.f32 %finvb, [p_inv_boost];\n\
             // Expert slab base & scale2\n\
             cvt.u64.u32 %rd30, %r37; mul.lo.u64 %rd30, %rd30, %rd29; add.u64 %rd31, %rd31, %rd30;\n\
             mul.lo.u32 %r40, %r37, 3; cvt.u64.u32 %rd30, %r40; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd32, %rd30;\n\
             ld.global.nc.f32 %fs2g, [%rd30 + 0]; mul.rn.f32 %fs2g, %fs2g, %finvb;\n\
             ld.global.nc.f32 %fs2u, [%rd30 + 4]; mul.rn.f32 %fs2u, %fs2u, %finvb;\n\
             ld.param.u32 %r40, [p_off_gw]; cvt.u64.u32 %rd2, %r40; add.u64 %rd2, %rd31, %rd2;\n\
             ld.param.u32 %r40, [p_off_gs]; cvt.u64.u32 %rd3, %r40; add.u64 %rd3, %rd31, %rd3;\n\
             ld.param.u32 %r40, [p_off_uw]; cvt.u64.u32 %rd4, %r40; add.u64 %rd4, %rd31, %rd4;\n\
             ld.param.u32 %r40, [p_off_us]; cvt.u64.u32 %rd5, %r40; add.u64 %rd5, %rd31, %rd5;\n\
             // Pairs base for expert e: rd33 + e * max_m * 4\n\
             mul.wide.u32 %rd30, %r37, %r39; shl.b64 %rd30, %rd30, 2; add.u64 %rd33, %rd33, %rd30;\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2;\n\
             and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_t0, %r4, 0;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 5;\n\
             shr.u32 %r7, %r1, 1; shl.b32 %r7, %r7, 4;\n\
             and.b32 %r8, %r1, 1; shl.b32 %r8, %r8, 5;\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r14, %r12, 4; shr.u32 %r15, %r12, 6;\n\
             // WG/WU thread load coords\n\
             setp.ge.u32 %p_is_u, %r0, 64;\n\
             and.b32 %r20, %r0, 63;\n\
             shr.u32 %r22, %r20, 1; and.b32 %r23, %r20, 1; shl.b32 %r23, %r23, 4;\n\
             add.u32 %r18, %r5, %r22; setp.lt.u32 %p_lw, %r18, %r11;\n\
             selp.u64 %rd10, %rd4, %rd2, %p_is_u;\n\
             mul.wide.u32 %rd11, %r18, %r13; cvt.u64.u32 %rd12, %r23; add.u64 %rd11, %rd11, %rd12; add.u64 %rd10, %rd10, %rd11;\n\
             setp.lt.u32 %p2, %r20, 32;\n\
             add.u32 %r24, %r5, %r20; setp.lt.u32 %p3, %r24, %r11; and.pred %p_lws, %p2, %p3;\n\
             selp.u64 %rd11, %rd5, %rd3, %p_is_u;\n\
             mul.wide.u32 %rd12, %r24, %r14; add.u64 %rd11, %rd11, %rd12;\n\
             // SMEM store & read ptrs\n\
             mov.u64 %rd13, s_x;  shl.b32 %r25, %r0, 4; cvt.u64.u32 %rd14, %r25; add.u64 %rd14, %rd13, %rd14;\n\
             mov.u64 %rd15, s_xs; shl.b32 %r25, %r0, 2; cvt.u64.u32 %rd16, %r25; add.u64 %rd16, %rd15, %rd16;\n\
             mov.u64 %rd17, s_wg; mov.u64 %rd18, s_wu; selp.u64 %rd19, %rd18, %rd17, %p_is_u;\n\
             shl.b32 %r25, %r20, 4; cvt.u64.u32 %rd12, %r25; add.u64 %rd19, %rd19, %rd12;\n\
             mov.u64 %rd20, s_wgs; mov.u64 %rd21, s_wus; selp.u64 %rd22, %rd21, %rd20, %p_is_u;\n\
             shl.b32 %r25, %r20, 2; cvt.u64.u32 %rd12, %r25; add.u64 %rd22, %rd22, %rd12;\n\
             add.u32 %r24, %r8, %r3; shl.b32 %r25, %r24, 5; shl.b32 %r26, %r4, 2; add.u32 %r25, %r25, %r26;\n\
             cvt.u64.u32 %rd23, %r25; add.u64 %rd23, %rd13, %rd23;\n\
             shl.b32 %r27, %r24, 2; cvt.u64.u32 %rd24, %r27; add.u64 %rd24, %rd15, %rd24;\n\
             add.u32 %r28, %r7, %r3; shl.b32 %r29, %r28, 5; add.u32 %r29, %r29, %r26;\n\
             cvt.u64.u32 %rd25, %r29; add.u64 %rd26, %rd18, %rd25; add.u64 %rd25, %rd17, %rd25;\n\
             add.u32 %r30, %r28, 8; selp.u32 %r31, %r28, %r30, %p_t0; shl.b32 %r31, %r31, 2;\n\
             cvt.u64.u32 %rd27, %r31; add.u64 %rd28, %rd21, %rd27; add.u64 %rd27, %rd20, %rd27;\n\
             // Loop over 64-token tiles of this expert's bucket\n\
             mov.u32 %r6, 0;\n\
         L_MGU_TILE:\n\
             setp.ge.u32 %p0, %r6, %r38; @%p0 bra L_MGU_EXIT;\n\
             sub.u32 %r10, %r38, %r6; min.u32 %r10, %r10, 64;\n\
             // Populate s_m[0..r10) and s_orow[0..r10)\n\
             setp.lt.u32 %p0, %r0, %r10;\n\
             @!%p0 bra L_MGU_META_SYNC;\n\
             add.u32 %r41, %r6, %r0; cvt.u64.u32 %rd30, %r41; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd33, %rd30;\n\
             ld.global.nc.u32 %r42, [%rd30];\n\
             shr.u32 %r43, %r42, 3;\n\
             mov.u64 %rd30, s_m;    cvt.u64.u32 %rd31, %r0; shl.b64 %rd31, %rd31, 2; add.u64 %rd30, %rd30, %rd31; st.shared.u32 [%rd30], %r43;\n\
             mov.u64 %rd30, s_orow; add.u64 %rd30, %rd30, %rd31; st.shared.u32 [%rd30], %r42;\n\
         L_MGU_META_SYNC:\n\
             bar.sync 0;\n\
             // Gather X ptrs for this tile's 64 rows\n\
             shr.u32 %r16, %r0, 1; and.b32 %r17, %r0, 1; shl.b32 %r17, %r17, 4;\n\
             setp.lt.u32 %p_lx, %r16, %r10;\n\
             mov.u32 %r19, 0;\n\
             mov.u64 %rd30, s_m; cvt.u64.u32 %rd31, %r16; shl.b64 %rd31, %rd31, 2; add.u64 %rd30, %rd30, %rd31;\n\
             @%p_lx ld.shared.u32 %r19, [%rd30];\n\
             mul.wide.u32 %rd7, %r19, %r13; cvt.u64.u32 %rd8, %r17; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd0, %rd7;\n\
             setp.lt.u32 %p_lxs, %r0, %r10;\n\
             mov.u32 %r21, 0;\n\
             mov.u64 %rd30, s_m; cvt.u64.u32 %rd31, %r0; shl.b64 %rd31, %rd31, 2; add.u64 %rd30, %rd30, %rd31;\n\
             @%p_lxs ld.shared.u32 %r21, [%rd30];\n\
             mul.wide.u32 %rd9, %r21, %r14; add.u64 %rd9, %rd1, %rd9;\n",
    );
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %cg{i}, 0.0; mov.f32 %cu{i}, 0.0;");
    }
    out.push_str(
        "    mov.u32 %r32, 0;\n\
         L_MGU_KB:\n\
             setp.ge.u32 %p0, %r32, %r15; @%p0 bra L_MGU_EPI;\n\
             shl.b32 %r33, %r32, 5; cvt.u64.u32 %rd12, %r33;\n\
             shl.b32 %r34, %r32, 2; cvt.u64.u32 %rd29, %r34;\n\
             mov.u32 %v0, 0; mov.u32 %v1, 0; mov.u32 %v2, 0; mov.u32 %v3, 0;\n\
             add.u64 %rd8, %rd7, %rd12; @%p_lx ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd8];\n\
             st.shared.v4.u32 [%rd14], {%v0, %v1, %v2, %v3};\n\
             mov.u32 %v0, 0; mov.u32 %v1, 0; mov.u32 %v2, 0; mov.u32 %v3, 0;\n\
             add.u64 %rd8, %rd10, %rd12; @%p_lw ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd8];\n\
             st.shared.v4.u32 [%rd19], {%v0, %v1, %v2, %v3};\n\
             setp.lt.u32 %p0, %r0, 64; @!%p0 bra L_MGU_WS;\n\
             mov.u32 %v0, 0; add.u64 %rd8, %rd9, %rd29; @%p_lxs ld.global.nc.u32 %v0, [%rd8]; st.shared.u32 [%rd16], %v0;\n\
         L_MGU_WS:\n\
             setp.lt.u32 %p1, %r20, 32; @!%p1 bra L_MGU_SYNC;\n\
             mov.u32 %v1, 0; add.u64 %rd8, %rd11, %rd29; @%p_lws ld.global.nc.u32 %v1, [%rd8]; st.shared.u32 [%rd22], %v1;\n\
         L_MGU_SYNC:\n\
             bar.sync 0;\n",
    );
    for bm in 0..4usize {
        let off_b = bm * 256;
        let off_s = bm * 32;
        let b0 = bm * 2;
        let b1 = b0 + 1;
        let _ = writeln!(
            out,
            "    ld.shared.b32 %b{b0}, [%rd23 + {}]; ld.shared.b32 %b{b1}, [%rd23 + {}];\n\
             \x20   ld.shared.b32 %sfb{bm}, [%rd24 + {off_s}];",
            off_b, off_b + 16
        );
    }
    out.push_str(
        "    ld.shared.b32 %a0, [%rd25 +   0]; ld.shared.b32 %a2, [%rd25 +  16];\n\
             ld.shared.b32 %a1, [%rd25 + 256]; ld.shared.b32 %a3, [%rd25 + 272];\n\
             ld.shared.b32 %sfa, [%rd27];\n",
    );
    for bm in 0..4usize {
        let c = bm * 4;
        let b0 = bm * 2;
        let b1 = b0 + 1;
        let _ = writeln!(
            out,
            "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cg{}, %cg{}, %cg{}, %cg{}}}, {{%a0, %a1, %a2, %a3}}, {{%b{b0}, %b{b1}}}, {{%cg{}, %cg{}, %cg{}, %cg{}}}, %sfa, {{0, 0}}, %sfb{bm}, {{0, 0}};",
            c, c + 1, c + 2, c + 3, c, c + 1, c + 2, c + 3
        );
    }
    out.push_str(
        "    ld.shared.b32 %a0, [%rd26 +   0]; ld.shared.b32 %a2, [%rd26 +  16];\n\
             ld.shared.b32 %a1, [%rd26 + 256]; ld.shared.b32 %a3, [%rd26 + 272];\n\
             ld.shared.b32 %sfa, [%rd28];\n",
    );
    for bm in 0..4usize {
        let c = bm * 4;
        let b0 = bm * 2;
        let b1 = b0 + 1;
        let _ = writeln!(
            out,
            "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cu{}, %cu{}, %cu{}, %cu{}}}, {{%a0, %a1, %a2, %a3}}, {{%b{b0}, %b{b1}}}, {{%cu{}, %cu{}, %cu{}, %cu{}}}, %sfa, {{0, 0}}, %sfb{bm}, {{0, 0}};",
            c, c + 1, c + 2, c + 3, c, c + 1, c + 2, c + 3
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r32, %r32, 1;\n\
             bra L_MGU_KB;\n\
         L_MGU_EPI:\n\
             add.u32 %r28, %r5, %r7; add.u32 %r28, %r28, %r3;\n\
             add.u32 %r29, %r28, 8;\n\
             setp.lt.u32 %p4, %r28, %r11;\n\
             setp.lt.u32 %p5, %r29, %r11;\n",
    );
    for bm in 0..4usize {
        let c = bm * 4;
        let m_off = bm * 8;
        for k in 0..4usize {
            let i = c + k;
            let _ = writeln!(
                out,
                "    mul.rn.f32 %cg{i}, %cg{i}, %fs2g; mul.rn.f32 %cu{i}, %cu{i}, %fs2u;\n\
                 \x20   mul.rn.f32 %ft, %cg{i}, 0fBFB8AA3B; ex2.approx.f32 %ft, %ft; add.rn.f32 %ft, %ft, 1.0; rcp.rn.f32 %ft, %ft;\n\
                 \x20   mul.rn.f32 %cg{i}, %cg{i}, %ft; mul.rn.f32 %cg{i}, %cg{i}, %cu{i};"
            );
        }
        let _ = writeln!(
            out,
            "    shl.b32 %r30, %r4, 1; add.u32 %r30, %r30, %r8; add.u32 %r30, %r30, {m_off};\n\
             \x20   setp.lt.u32 %p6, %r30, %r10; @!%p6 bra L_MGU_E{bm}_R1;\n\
             \x20   mov.u64 %rd30, s_orow; cvt.u64.u32 %rd31, %r30; shl.b64 %rd31, %rd31, 2; add.u64 %rd30, %rd30, %rd31;\n\
             \x20   ld.shared.u32 %r41, [%rd30];\n\
             \x20   mul.wide.u32 %rd30, %r41, %r11; cvt.u64.u32 %rd31, %r28; add.u64 %rd30, %rd30, %rd31;\n\
             \x20   shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd6, %rd30;\n\
             \x20   @%p4 st.global.f32 [%rd30 +  0], %cg{c0};\n\
             \x20   @%p5 st.global.f32 [%rd30 + 32], %cg{c2};\n\
             L_MGU_E{bm}_R1:\n\
             \x20   add.u32 %r30, %r30, 1;\n\
             \x20   setp.lt.u32 %p7, %r30, %r10; @!%p7 bra L_MGU_E{bm}_DN;\n\
             \x20   mov.u64 %rd30, s_orow; cvt.u64.u32 %rd31, %r30; shl.b64 %rd31, %rd31, 2; add.u64 %rd30, %rd30, %rd31;\n\
             \x20   ld.shared.u32 %r41, [%rd30];\n\
             \x20   mul.wide.u32 %rd30, %r41, %r11; cvt.u64.u32 %rd31, %r28; add.u64 %rd30, %rd30, %rd31;\n\
             \x20   shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd6, %rd30;\n\
             \x20   @%p4 st.global.f32 [%rd30 +  0], %cg{c1};\n\
             \x20   @%p5 st.global.f32 [%rd30 + 32], %cg{c3};\n\
             L_MGU_E{bm}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r6, %r6, 64;\n\
             bra L_MGU_TILE;\n\
         L_MGU_EXIT:\n\
             ret;\n\
         }\n",
    );

    // 6. sm120_nvfp4_moe_prefill_mxf4_down_f32
    // Grid: (ceil(H/64), active_cap, 1), Block: (128, 1, 1)
    out.push_str(
        "\n// ============================================================================\n\
         // 6. sm120_nvfp4_moe_prefill_mxf4_down_f32 (Grid: ceil(H/64), active_cap, 1; Block: 128)\n\
         //    Native Blackwell mxf4nvf4.m16n8k64 Down+Weight+Scatter MoE Prefill!\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_moe_prefill_mxf4_down_f32(\n\
             .param .u64 p_ab,\n\
             .param .u64 p_as,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_scale2,\n\
             .param .u64 p_pairs,\n\
             .param .u64 p_wts,\n\
             .param .u64 p_cnt,\n\
             .param .u64 p_tmp,\n\
             .param .u64 p_stride,\n\
             .param .u32 p_off_dw,\n\
             .param .u32 p_off_ds,\n\
             .param .u32 p_H,\n\
             .param .u32 p_I,\n\
             .param .u32 p_max_m,\n\
             .param .f32 p_inv_boost\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_x[2048];\n\
             .shared .align 16 .b8  s_w[2048];\n\
             .shared .align 16 .u32 s_xs[64];\n\
             .shared .align 16 .u32 s_ws[64];\n\
             .shared .align 16 .u32 s_orow[64];\n\
             .shared .align 16 .f32 s_wt[64];\n\
             .reg .pred %p<12>, %p_lx, %p_lxs, %p_lw, %p_lws, %p_t0;\n\
             .reg .b32  %a<4>, %b<8>, %sfa, %sfb<4>;\n\
             .reg .u32  %r<44>, %v<4>;\n\
             .reg .u64  %rd<34>;\n\
             .reg .f32  %c<32>, %fsc2, %finvb, %fwt;\n\
             ld.param.u64 %rd5, [p_cnt];\n\
             mov.u32 %r35, %ctaid.y;\n\
             add.u32 %r36, %r35, 256; cvt.u64.u32 %rd30, %r36; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd5, %rd30;\n\
             ld.global.nc.u32 %r37, [%rd30];\n\
             setp.ge.u32 %p0, %r37, 256; @%p0 bra L_MDN_EXIT;\n\
             cvt.u64.u32 %rd30, %r37; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd5, %rd30;\n\
             ld.global.nc.u32 %r38, [%rd30];\n\
             setp.eq.u32 %p0, %r38, 0; @%p0 bra L_MDN_EXIT;\n\
             ld.param.u64 %rd0, [p_ab];\n\
             ld.param.u64 %rd1, [p_as];\n\
             ld.param.u64 %rd31, [p_slab];\n\
             ld.param.u64 %rd32, [p_scale2];\n\
             ld.param.u64 %rd33, [p_pairs];\n\
             ld.param.u64 %rd28, [p_wts];\n\
             ld.param.u64 %rd4, [p_tmp];\n\
             ld.param.u64 %rd29, [p_stride];\n\
             ld.param.u32 %r11, [p_H];\n\
             ld.param.u32 %r12, [p_I];\n\
             ld.param.u32 %r39, [p_max_m];\n\
             ld.param.f32 %finvb, [p_inv_boost];\n\
             cvt.u64.u32 %rd30, %r37; mul.lo.u64 %rd30, %rd30, %rd29; add.u64 %rd31, %rd31, %rd30;\n\
             mul.lo.u32 %r40, %r37, 3; cvt.u64.u32 %rd30, %r40; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd32, %rd30;\n\
             ld.global.nc.f32 %fsc2, [%rd30 + 8]; mul.rn.f32 %fsc2, %fsc2, %finvb;\n\
             ld.param.u32 %r40, [p_off_dw]; cvt.u64.u32 %rd2, %r40; add.u64 %rd2, %rd31, %rd2;\n\
             ld.param.u32 %r40, [p_off_ds]; cvt.u64.u32 %rd3, %r40; add.u64 %rd3, %rd31, %rd3;\n\
             mul.wide.u32 %rd30, %r37, %r39; shl.b64 %rd30, %rd30, 2;\n\
             add.u64 %rd33, %rd33, %rd30;\n\
             add.u64 %rd28, %rd28, %rd30;\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2;\n\
             and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_t0, %r4, 0;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;\n\
             shr.u32 %r7, %r1, 1; shl.b32 %r7, %r7, 5;\n\
             and.b32 %r8, %r1, 1; shl.b32 %r8, %r8, 5;\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r14, %r12, 4; shr.u32 %r15, %r12, 6;\n\
             shr.u32 %r16, %r0, 1; and.b32 %r17, %r0, 1; shl.b32 %r17, %r17, 4;\n\
             add.u32 %r18, %r5, %r16; setp.lt.u32 %p_lw, %r18, %r11;\n\
             mul.wide.u32 %rd10, %r18, %r13; cvt.u64.u32 %rd12, %r17; add.u64 %rd10, %rd10, %rd12; add.u64 %rd10, %rd2, %rd10;\n\
             setp.lt.u32 %p0, %r0, 64;\n\
             add.u32 %r20, %r5, %r0; setp.lt.u32 %p1, %r20, %r11; and.pred %p_lws, %p0, %p1;\n\
             mul.wide.u32 %rd11, %r20, %r14; add.u64 %rd11, %rd3, %rd11;\n\
             // SMEM store & read ptrs\n\
             mov.u64 %rd13, s_x;  shl.b32 %r25, %r0, 4; cvt.u64.u32 %rd14, %r25; add.u64 %rd14, %rd13, %rd14;\n\
             mov.u64 %rd15, s_xs; shl.b32 %r25, %r0, 2; cvt.u64.u32 %rd16, %r25; add.u64 %rd16, %rd15, %rd16;\n\
             mov.u64 %rd17, s_w;  add.u64 %rd18, %rd17, %rd14; sub.u64 %rd18, %rd18, %rd13;\n\
             mov.u64 %rd19, s_ws; add.u64 %rd20, %rd19, %rd16; sub.u64 %rd20, %rd20, %rd15;\n\
             add.u32 %r24, %r8, %r3; shl.b32 %r25, %r24, 5; shl.b32 %r26, %r4, 2; add.u32 %r25, %r25, %r26;\n\
             cvt.u64.u32 %rd21, %r25; add.u64 %rd21, %rd13, %rd21;\n\
             shl.b32 %r27, %r24, 2; cvt.u64.u32 %rd22, %r27; add.u64 %rd22, %rd15, %rd22;\n\
             add.u32 %r28, %r7, %r3; shl.b32 %r29, %r28, 5; add.u32 %r29, %r29, %r26;\n\
             cvt.u64.u32 %rd23, %r29; add.u64 %rd23, %rd17, %rd23;\n\
             add.u32 %r30, %r28, 8; selp.u32 %r31, %r28, %r30, %p_t0; shl.b32 %r31, %r31, 2;\n\
             cvt.u64.u32 %rd24, %r31; add.u64 %rd24, %rd19, %rd24;\n\
             mov.u32 %r6, 0;\n\
         L_MDN_TILE:\n\
             setp.ge.u32 %p0, %r6, %r38; @%p0 bra L_MDN_EXIT;\n\
             sub.u32 %r10, %r38, %r6; min.u32 %r10, %r10, 64;\n\
             setp.lt.u32 %p0, %r0, %r10; @!%p0 bra L_MDN_META_SYNC;\n\
             add.u32 %r41, %r6, %r0; cvt.u64.u32 %rd30, %r41; shl.b64 %rd30, %rd30, 2;\n\
             add.u64 %rd31, %rd33, %rd30; ld.global.nc.u32 %r42, [%rd31];\n\
             add.u64 %rd31, %rd28, %rd30; ld.global.nc.f32 %fwt, [%rd31];\n\
             cvt.u64.u32 %rd31, %r0; shl.b64 %rd31, %rd31, 2;\n\
             mov.u64 %rd30, s_orow; add.u64 %rd30, %rd30, %rd31; st.shared.u32 [%rd30], %r42;\n\
             mov.u64 %rd30, s_wt;   add.u64 %rd30, %rd30, %rd31; st.shared.f32 [%rd30], %fwt;\n\
         L_MDN_META_SYNC:\n\
             bar.sync 0;\n\
             setp.lt.u32 %p_lx, %r16, %r10;\n\
             mov.u32 %r19, 0;\n\
             mov.u64 %rd30, s_orow; cvt.u64.u32 %rd31, %r16; shl.b64 %rd31, %rd31, 2; add.u64 %rd30, %rd30, %rd31;\n\
             @%p_lx ld.shared.u32 %r19, [%rd30];\n\
             mul.wide.u32 %rd7, %r19, %r13; cvt.u64.u32 %rd8, %r17; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd0, %rd7;\n\
             setp.lt.u32 %p_lxs, %r0, %r10;\n\
             mov.u32 %r21, 0;\n\
             mov.u64 %rd30, s_orow; cvt.u64.u32 %rd31, %r0; shl.b64 %rd31, %rd31, 2; add.u64 %rd30, %rd30, %rd31;\n\
             @%p_lxs ld.shared.u32 %r21, [%rd30];\n\
             mul.wide.u32 %rd9, %r21, %r14; add.u64 %rd9, %rd1, %rd9;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %c{i}, 0.0;");
    }
    out.push_str(
        "    mov.u32 %r32, 0;\n\
         L_MDN_KB:\n\
             setp.ge.u32 %p0, %r32, %r15; @%p0 bra L_MDN_EPI;\n\
             shl.b32 %r33, %r32, 5; cvt.u64.u32 %rd12, %r33;\n\
             shl.b32 %r34, %r32, 2; cvt.u64.u32 %rd29, %r34;\n\
             mov.u32 %v0, 0; mov.u32 %v1, 0; mov.u32 %v2, 0; mov.u32 %v3, 0;\n\
             add.u64 %rd8, %rd7, %rd12; @%p_lx ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd8];\n\
             st.shared.v4.u32 [%rd14], {%v0, %v1, %v2, %v3};\n\
             mov.u32 %v0, 0; mov.u32 %v1, 0; mov.u32 %v2, 0; mov.u32 %v3, 0;\n\
             add.u64 %rd8, %rd10, %rd12; @%p_lw ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd8];\n\
             st.shared.v4.u32 [%rd18], {%v0, %v1, %v2, %v3};\n\
             setp.lt.u32 %p0, %r0, 64; @!%p0 bra L_MDN_SYNC;\n\
             mov.u32 %v0, 0; add.u64 %rd8, %rd9, %rd29; @%p_lxs ld.global.nc.u32 %v0, [%rd8]; st.shared.u32 [%rd16], %v0;\n\
             mov.u32 %v1, 0; add.u64 %rd8, %rd11, %rd29; @%p_lws ld.global.nc.u32 %v1, [%rd8]; st.shared.u32 [%rd20], %v1;\n\
         L_MDN_SYNC:\n\
             bar.sync 0;\n",
    );
    for bm in 0..4usize {
        let off_b = bm * 256;
        let off_s = bm * 32;
        let b0 = bm * 2;
        let b1 = b0 + 1;
        let _ = writeln!(
            out,
            "    ld.shared.b32 %b{b0}, [%rd21 + {}]; ld.shared.b32 %b{b1}, [%rd21 + {}];\n\
             \x20   ld.shared.b32 %sfb{bm}, [%rd22 + {off_s}];",
            off_b, off_b + 16
        );
    }
    for an in 0..2usize {
        let off_a = an * 512;
        let off_s = an * 64;
        let _ = writeln!(
            out,
            "    ld.shared.b32 %a0, [%rd23 + {}]; ld.shared.b32 %a2, [%rd23 + {}];\n\
             \x20   ld.shared.b32 %a1, [%rd23 + {}]; ld.shared.b32 %a3, [%rd23 + {}];\n\
             \x20   ld.shared.b32 %sfa, [%rd24 + {off_s}];",
            off_a, off_a + 16, off_a + 256, off_a + 272
        );
        for bm in 0..4usize {
            let c = (an * 4 + bm) * 4;
            let b0 = bm * 2;
            let b1 = b0 + 1;
            let _ = writeln!(
                out,
                "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{}, %c{}, %c{}, %c{}}}, {{%a0, %a1, %a2, %a3}}, {{%b{b0}, %b{b1}}}, {{%c{}, %c{}, %c{}, %c{}}}, %sfa, {{0, 0}}, %sfb{bm}, {{0, 0}};",
                c, c + 1, c + 2, c + 3, c, c + 1, c + 2, c + 3
            );
        }
    }
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r32, %r32, 1;\n\
             bra L_MDN_KB;\n\
         L_MDN_EPI:\n",
    );
    for an in 0..2usize {
        let n_off = an * 16;
        let _ = writeln!(
            out,
            "    add.u32 %r28, %r5, %r7; add.u32 %r28, %r28, %r3; add.u32 %r28, %r28, {n_off};\n\
             \x20   add.u32 %r29, %r28, 8;\n\
             \x20   setp.lt.u32 %p4, %r28, %r11;\n\
             \x20   setp.lt.u32 %p5, %r29, %r11;"
        );
        for bm in 0..4usize {
            let c = (an * 4 + bm) * 4;
            let m_off = bm * 8;
            let lbl = format!("MDN_E_{an}_{bm}");
            let _ = writeln!(
                out,
                "    shl.b32 %r30, %r4, 1; add.u32 %r30, %r30, %r8; add.u32 %r30, %r30, {m_off};\n\
                 \x20   setp.lt.u32 %p6, %r30, %r10; @!%p6 bra L_{lbl}_R1;\n\
                 \x20   cvt.u64.u32 %rd31, %r30; shl.b64 %rd31, %rd31, 2;\n\
                 \x20   mov.u64 %rd30, s_orow; add.u64 %rd30, %rd30, %rd31; ld.shared.u32 %r41, [%rd30];\n\
                 \x20   mov.u64 %rd30, s_wt;   add.u64 %rd30, %rd30, %rd31; ld.shared.f32 %fwt, [%rd30];\n\
                 \x20   mul.rn.f32 %fwt, %fwt, %fsc2;\n\
                 \x20   mul.rn.f32 %c{c0}, %c{c0}, %fwt; mul.rn.f32 %c{c2}, %c{c2}, %fwt;\n\
                 \x20   mul.wide.u32 %rd30, %r41, %r11; cvt.u64.u32 %rd31, %r28; add.u64 %rd30, %rd30, %rd31;\n\
                 \x20   shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd4, %rd30;\n\
                 \x20   @%p4 st.global.f32 [%rd30 +  0], %c{c0};\n\
                 \x20   @%p5 st.global.f32 [%rd30 + 32], %c{c2};\n\
                 L_{lbl}_R1:\n\
                 \x20   add.u32 %r30, %r30, 1;\n\
                 \x20   setp.lt.u32 %p7, %r30, %r10; @!%p7 bra L_{lbl}_DN;\n\
                 \x20   cvt.u64.u32 %rd31, %r30; shl.b64 %rd31, %rd31, 2;\n\
                 \x20   mov.u64 %rd30, s_orow; add.u64 %rd30, %rd30, %rd31; ld.shared.u32 %r41, [%rd30];\n\
                 \x20   mov.u64 %rd30, s_wt;   add.u64 %rd30, %rd30, %rd31; ld.shared.f32 %fwt, [%rd30];\n\
                 \x20   mul.rn.f32 %fwt, %fwt, %fsc2;\n\
                 \x20   mul.rn.f32 %c{c1}, %c{c1}, %fwt; mul.rn.f32 %c{c3}, %c{c3}, %fwt;\n\
                 \x20   mul.wide.u32 %rd30, %r41, %r11; cvt.u64.u32 %rd31, %r28; add.u64 %rd30, %rd30, %rd31;\n\
                 \x20   shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd4, %rd30;\n\
                 \x20   @%p4 st.global.f32 [%rd30 +  0], %c{c1};\n\
                 \x20   @%p5 st.global.f32 [%rd30 + 32], %c{c3};\n\
                 L_{lbl}_DN:",
                c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
            );
        }
    }
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r6, %r6, 64;\n\
             bra L_MDN_TILE;\n\
         L_MDN_EXIT:\n\
             ret;\n\
         }\n",
    );
    out
}

/// Build native Blackwell PTX 8.7 (`sm_120a` / `sm_121a`): all 6 kernels.
pub fn build_native_blackwell_ptx(target_arch: &str) -> String {
    let raw = build_raw_multi3_hmma_ptx();
    let fp8 = build_fp8_preq_prefill_ptx();
    let moe = build_sm120_mxf4_moe_prefill_ptx();
    let mut out = String::with_capacity(raw.len() + fp8.len() + moe.len() + 2048);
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
        out.push_str(line);
        out.push('\n');
    }
    out.push_str(&fp8);
    out.push_str(&moe);
    out
}

/// Build Ada (`sm_89`) PTX 8.4: multi3 HMMA + pre-quantized FP8 TC prefill (3 kernels).
pub fn build_sm89_ptx() -> String {
    let raw = build_raw_multi3_hmma_ptx();
    let fp8 = build_fp8_preq_prefill_ptx();
    let mut out = String::with_capacity(raw.len() + fp8.len() + 1024);
    for line in raw.lines() {
        let trim = line.trim();
        if trim == ".version 8.0" {
            out.push_str(".version 8.4\n");
            continue;
        }
        if trim == ".target sm_80" {
            out.push_str(".target sm_89\n");
            continue;
        }
        if let Some(rest) = trim.strip_prefix("// @E4M3X2_F16X2 ") {
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 2);
            let _ = writeln!(out, "    cvt.rn.f16x2.e4m3x2 {}, {};", t[1], t[0]);
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out.push_str(&fp8);
    out
}

/// Build Ampere (`sm_80`/`sm_86`) portable PTX: multi3 HMMA with bit-exact SIMD PRMT unpack.
pub fn build_portable_ptx(cc_major: u32, cc_minor: u32) -> String {
    let raw = build_raw_multi3_hmma_ptx();
    crate::build_sm80_safe_fp8_fp4_ptx(&raw, cc_major, cc_minor)
}
