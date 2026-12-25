//! Work Order #3 (`cycle3-r41`) — Portable `sm_80`+ High-Occupancy BF16 `m16n8k16` HMMA
//! Decode + Prefill Kernel (`ptx_sm120_bf16_fast.rs`).
//!
//! Brand-new PTX module (never loaded on Hopper `use_hopper_wgmma`; leaves every frozen
//! PTX module hash and H200 numerics untouched).
//!
//! Replaces the scalar `BM=8` (`m.div_ceil(8)`) BF16 fallback (`fn_q4_bf16_gemm_m8`) and
//! `N * M` scalar `fn_q4_bf16_gemm_smalln_prefill` on Ampere / Ada / Blackwell GPUs
//! (`RTX 3090 / 4090 / 5090 / 6000 Ada / PRO 6000 / DGX Spark`):
//! - `sm120_bf16_hmma_bm64_bn16_sk4_f32`: `BM=64, BN=16, BK=64` (128B/row), 4-warp split-K
//!   with 1-stage `W(kb+1)` software prefetch into registers, dynamic SMEM (`9,216 B` for
//!   `M <= 32` -> 10 CTAs/SM = 83% occupancy), fixed `(w0+w1)+(w2+w3)` canonical tree sum,
//!   1x weight read across `M=1..=64` (eliminating 4x/8x `lm_head` weight re-reads at
//!   `B=32/64` and 1000x scalar CTA launches on `in_proj_a`/`in_proj_b` during 2K prefill),
//!   and 0-ULP `M=1 == M=8 == M=17 == M=32 == M=64 == Prefill` invariance.

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_bf16_fast.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

/// Build portable `sm_80`+ BF16 `m16n8k16` `BM=64, BN=16, SK=4` HMMA kernel PTX.
pub fn build_sm120_bf16_hmma_ptx() -> String {
    let mut out = String::with_capacity(28 * 1024);
    out.push_str(
        ".version 8.0\n\
         .target sm_80\n\
         .address_size 64\n\n\
         .extern .shared .align 16 .b8 s_buf[];\n\n\
         // ============================================================================\n\
         // sm120_bf16_hmma_bm64_bn16_sk4_f32\n\
         //   Grid:  (ceil(N/16), ceil(M/64), 1), Block: (128, 1, 1)\n\
         //   SMEM:  max(9216, ceil(min(M, 64)/8) * 2048)\n\
         //   0-ULP batch-invariant M=1..64 & Decode == Prefill; K % 64 == 0.\n\
         // ============================================================================\n\
         .visible .entry sm120_bf16_hmma_bm64_bn16_sk4_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w,\n\
             .param .u64 p_out,\n\
             .param .u64 p_accum_scale,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .reg .pred %p<14>, %pr<8>;\n\
             .reg .b32  %ma<4>, %mb<2>;\n\
             .reg .u32  %r<36>, %rw<16>;\n\
             .reg .u64  %rd<28>, %rd_swl, %rd_swr, %rd_x8, %rd_sred;\n\
             .reg .f32  %fa<32>, %fx<8>, %fsc, %fold;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w];\n\
             ld.param.u64 %rd2, [p_out];\n\
             ld.param.u64 %rd3, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_N];\n\
             ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2;\n\
             and.b32 %r4, %r2, 3;\n\
             shl.b32 %r26, %r4, 1;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;\n\
             sub.u32 %r34, %r10, %r6; min.u32 %r34, %r34, 64;\n\
             add.u32 %r35, %r34, 7; shr.u32 %r35, %r35, 3;\n",
    );
    for t in 0..8usize {
        let off = t * 8;
        let _ = writeln!(out, "    add.u32 %r7, %r3, {off}; setp.lt.u32 %pr{t}, %r7, %r34;");
    }
    out.push_str(
        "    // W load coords: 16 rows x 64 BF16 (= 128 B) per warp via 32 lanes x 64 B\n\
             shr.u32 %r7, %r2, 1;\n\
             and.b32 %r8, %r2, 1; shl.b32 %r8, %r8, 6;\n\
             add.u32 %r9, %r5, %r7;\n\
             setp.lt.u32 %p9, %r9, %r11;\n\
             // W byte offset: (row * K * 2) + r8\n\
             mul.wide.u32 %rd5, %r9, %r12; shl.b64 %rd5, %rd5, 1;\n\
             cvt.u64.u32 %rd6, %r8; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;\n\
             mov.u64 %rd8, s_buf;\n\
             mul.lo.u32 %r16, %r1, 2304;\n\
             mul.lo.u32 %r17, %r7, 144; add.u32 %r17, %r16, %r17; add.u32 %r17, %r17, %r8;\n\
             cvt.u64.u32 %rd9, %r17; add.u64 %rd_swl, %rd8, %rd9;\n\
             mul.lo.u32 %r18, %r3, 144; add.u32 %r18, %r16, %r18; shl.b32 %r19, %r4, 2; add.u32 %r18, %r18, %r19;\n\
             cvt.u64.u32 %rd9, %r18; add.u64 %rd_swr, %rd8, %rd9;\n\
             // X F32 base for lane (g=%r3, t=%r4): row = cta_m + min(g, m_rem-1), col = 2*t (8*t bytes)\n\
             sub.u32 %r20, %r34, 1; min.u32 %r20, %r3, %r20; add.u32 %r20, %r6, %r20;\n\
             shl.b32 %r21, %r4, 3;\n\
             mul.wide.u32 %rd7, %r20, %r12; shl.b64 %rd7, %rd7, 2;\n\
             cvt.u64.u32 %rd9, %r21; add.u64 %rd7, %rd7, %rd9; add.u64 %rd7, %rd0, %rd7;\n\
             // Row stride for 8 rows of F32 X = K * 32 bytes\n\
             cvt.u64.u32 %rd_x8, %r12; shl.b64 %rd_x8, %rd_x8, 5;\n\
             // 4-way split-K across K64 blocks: warp r1 handles kb = r1, r1+4, ...\n\
             shr.u32 %r15, %r12, 6;\n\
             mov.u32 %r25, %r1;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str(
        "    setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_BFH_RED;\n\
             shl.b32 %r28, %r25, 7; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.u32 %rw8, 0; mov.u32 %rw9, 0; mov.u32 %rw10, 0; mov.u32 %rw11, 0;\n\
             mov.u32 %rw12, 0; mov.u32 %rw13, 0; mov.u32 %rw14, 0; mov.u32 %rw15, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0,  %rw1,  %rw2,  %rw3},  [%rd20 +  0];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4,  %rw5,  %rw6,  %rw7},  [%rd20 + 16];\n\
             @%p9 ld.global.nc.v4.u32 {%rw8,  %rw9,  %rw10, %rw11}, [%rd20 + 32];\n\
             @%p9 ld.global.nc.v4.u32 {%rw12, %rw13, %rw14, %rw15}, [%rd20 + 48];\n\
             st.shared.v4.u32 [%rd_swl +  0], {%rw0,  %rw1,  %rw2,  %rw3};\n\
             st.shared.v4.u32 [%rd_swl + 16], {%rw4,  %rw5,  %rw6,  %rw7};\n\
             st.shared.v4.u32 [%rd_swl + 32], {%rw8,  %rw9,  %rw10, %rw11};\n\
             st.shared.v4.u32 [%rd_swl + 48], {%rw12, %rw13, %rw14, %rw15};\n\
             bar.warp.sync 0xffffffff;\n\
         L_BFH_KB:\n\
             add.u32 %r32, %r25, 4;\n\
             setp.lt.u32 %p10, %r32, %r15;\n\
             and.pred %p11, %p10, %p9;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.u32 %rw8, 0; mov.u32 %rw9, 0; mov.u32 %rw10, 0; mov.u32 %rw11, 0;\n\
             mov.u32 %rw12, 0; mov.u32 %rw13, 0; mov.u32 %rw14, 0; mov.u32 %rw15, 0;\n\
             shl.b32 %r33, %r32, 7; cvt.u64.u32 %rd20, %r33; add.u64 %rd20, %rd5, %rd20;\n\
             @%p11 ld.global.nc.v4.u32 {%rw0,  %rw1,  %rw2,  %rw3},  [%rd20 +  0];\n\
             @%p11 ld.global.nc.v4.u32 {%rw4,  %rw5,  %rw6,  %rw7},  [%rd20 + 16];\n\
             @%p11 ld.global.nc.v4.u32 {%rw8,  %rw9,  %rw10, %rw11}, [%rd20 + 32];\n\
             @%p11 ld.global.nc.v4.u32 {%rw12, %rw13, %rw14, %rw15}, [%rd20 + 48];\n\
             // X F32 byte offset for kb: kb * 64 * 4 = kb << 8\n\
             shl.b32 %r28, %r25, 8; cvt.u64.u32 %rd24, %r28; add.u64 %rd24, %rd7, %rd24;\n\
             setp.le.u32 %p7, %r34, 8;  @%p7 bra L_BFH_M1;\n\
             setp.le.u32 %p7, %r34, 16; @%p7 bra L_BFH_M2;\n\
             setp.le.u32 %p7, %r34, 32; @%p7 bra L_BFH_M4;\n",
    );
    for (tag, n_mt) in [("M8", 8usize), ("M4", 4), ("M2", 2), ("M1", 1)] {
        if tag != "M8" {
            let _ = writeln!(out, "L_BFH_{tag}:");
        }
        let _ = writeln!(
            out,
            "    mov.u64 %rd21, %rd_swr;\n\
             \x20   mov.u64 %rd22, %rd24;\n\
             \x20   mov.u32 %r29, 0;\n\
             L_BFH_{tag}_SUB:\n\
             \x20   ld.shared.b32 %ma0, [%rd21 +    0]; ld.shared.b32 %ma1, [%rd21 + 1152];\n\
             \x20   ld.shared.b32 %ma2, [%rd21 +   16]; ld.shared.b32 %ma3, [%rd21 + 1168];"
        );
        for mt in 0..n_mt {
            let c = mt * 4;
            if mt == 0 {
                let _ = writeln!(out, "    mov.u64 %rd23, %rd22;");
            } else {
                let _ = writeln!(out, "    add.u64 %rd23, %rd23, %rd_x8;");
            }
            let _ = writeln!(
                out,
                "    mov.f32 %fx0, 0.0; mov.f32 %fx1, 0.0; mov.f32 %fx2, 0.0; mov.f32 %fx3, 0.0;\n\
                 \x20   @%pr{mt} ld.global.nc.v2.f32 {{%fx0, %fx1}}, [%rd23 +  0];\n\
                 \x20   @%pr{mt} ld.global.nc.v2.f32 {{%fx2, %fx3}}, [%rd23 + 32];\n\
                 \x20   cvt.rn.bf16x2.f32 %mb0, %fx1, %fx0;\n\
                 \x20   cvt.rn.bf16x2.f32 %mb1, %fx3, %fx2;\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa{c0}, %fa{c1}, %fa{c2}, %fa{c3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa{c0}, %fa{c1}, %fa{c2}, %fa{c3}}};",
                c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
            );
        }
        let _ = writeln!(
            out,
            "    add.u64 %rd21, %rd21, 32; add.u64 %rd22, %rd22, 64;\n\
             \x20   add.u32 %r29, %r29, 1; setp.lt.u32 %p2, %r29, 4; @%p2 bra L_BFH_{tag}_SUB;\n\
             \x20   bra L_BFH_NEXT;"
        );
    }
    out.push_str(
        "L_BFH_NEXT:\n\
             @!%p10 bra L_BFH_RED;\n\
             bar.warp.sync 0xffffffff;\n\
             st.shared.v4.u32 [%rd_swl +  0], {%rw0,  %rw1,  %rw2,  %rw3};\n\
             st.shared.v4.u32 [%rd_swl + 16], {%rw4,  %rw5,  %rw6,  %rw7};\n\
             st.shared.v4.u32 [%rd_swl + 32], {%rw8,  %rw9,  %rw10, %rw11};\n\
             st.shared.v4.u32 [%rd_swl + 48], {%rw12, %rw13, %rw14, %rw15};\n\
             mov.u32 %r25, %r32;\n\
             bar.warp.sync 0xffffffff;\n\
             bra L_BFH_KB;\n\
         L_BFH_RED:\n\
             bar.sync 0;\n\
             // Compact 4-warp layout: s_buf + mt * 2048 + w * 512 + lane * 16\n\
             shl.b32 %r28, %r1, 9; shl.b32 %r29, %r2, 4; add.u32 %r28, %r28, %r29;\n\
             cvt.u64.u32 %rd_sred, %r28; add.u64 %rd_sred, %rd8, %rd_sred;\n",
    );
    for mt in 0..8usize {
        let c = mt * 4;
        let off = mt * 2048;
        let _ = writeln!(
            out,
            "    setp.lt.u32 %p2, {mt}, %r35;\n\
             \x20   @%p2 st.shared.v4.f32 [%rd_sred + {off}], {{%fa{c0}, %fa{c1}, %fa{c2}, %fa{c3}}};",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
             setp.ne.u32 %p1, %r1, 0; @%p1 bra L_BFH_EXIT;\n\
             setp.ne.u64 %p8, %rd3, 0;\n\
             add.u32 %r7, %r5, %r3;\n\
             add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p2, %r7, %r11;\n\
             setp.lt.u32 %p3, %r8, %r11;\n\
             add.u32 %r29, %r6, %r26;\n",
    );
    for mt in 0..8usize {
        let c = mt * 4;
        let off = mt * 2048;
        let m_off = mt * 8;
        let lbl = format!("BFH_ST{mt}");
        let _ = writeln!(
            out,
            "    setp.ge.u32 %p4, {mt}, %r35; @%p4 bra L_BFH_EXIT;\n\
             \x20   add.u64 %rd20, %rd_sred, {off};\n\
             \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd20 +  512];\n\
             \x20   add.rn.f32 %fa{c0}, %fa{c0}, %fx0; add.rn.f32 %fa{c1}, %fa{c1}, %fx1;\n\
             \x20   add.rn.f32 %fa{c2}, %fa{c2}, %fx2; add.rn.f32 %fa{c3}, %fa{c3}, %fx3;\n\
             \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd20 + 1024];\n\
             \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd20 + 1536];\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;\n\
             \x20   add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
             \x20   add.rn.f32 %fa{c0}, %fa{c0}, %fx0; add.rn.f32 %fa{c1}, %fa{c1}, %fx1;\n\
             \x20   add.rn.f32 %fa{c2}, %fa{c2}, %fx2; add.rn.f32 %fa{c3}, %fa{c3}, %fx3;\n\
             \x20   add.u32 %r30, %r29, {m_off};\n\
             \x20   setp.lt.u32 %p5, %r30, %r10; @!%p5 bra L_{lbl}_R1;\n\
             \x20   mul.wide.u32 %rd25, %r30, %r11; cvt.u64.u32 %rd26, %r7; add.u64 %rd25, %rd25, %rd26;\n\
             \x20   shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd2, %rd25;\n\
             \x20   @%p8 bra L_{lbl}_A0;\n\
             \x20   @%p2 st.global.f32 [%rd25 +  0], %fa{c0};\n\
             \x20   @%p3 st.global.f32 [%rd25 + 32], %fa{c2};\n\
             \x20   bra L_{lbl}_R1;\n\
             L_{lbl}_A0:\n\
             \x20   cvt.u64.u32 %rd26, %r30; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd3, %rd26;\n\
             \x20   ld.global.nc.f32 %fsc, [%rd26];\n\
             \x20   mov.f32 %fold, 0.0; @%p2 ld.global.f32 %fold, [%rd25 +  0]; fma.rn.f32 %fa{c0}, %fa{c0}, %fsc, %fold; @%p2 st.global.f32 [%rd25 +  0], %fa{c0};\n\
             \x20   mov.f32 %fold, 0.0; @%p3 ld.global.f32 %fold, [%rd25 + 32]; fma.rn.f32 %fa{c2}, %fa{c2}, %fsc, %fold; @%p3 st.global.f32 [%rd25 + 32], %fa{c2};\n\
             L_{lbl}_R1:\n\
             \x20   add.u32 %r30, %r30, 1;\n\
             \x20   setp.lt.u32 %p6, %r30, %r10; @!%p6 bra L_{lbl}_DN;\n\
             \x20   mul.wide.u32 %rd25, %r30, %r11; cvt.u64.u32 %rd26, %r7; add.u64 %rd25, %rd25, %rd26;\n\
             \x20   shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd2, %rd25;\n\
             \x20   @%p8 bra L_{lbl}_A1;\n\
             \x20   @%p2 st.global.f32 [%rd25 +  0], %fa{c1};\n\
             \x20   @%p3 st.global.f32 [%rd25 + 32], %fa{c3};\n\
             \x20   bra L_{lbl}_DN;\n\
             L_{lbl}_A1:\n\
             \x20   cvt.u64.u32 %rd26, %r30; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd3, %rd26;\n\
             \x20   ld.global.nc.f32 %fsc, [%rd26];\n\
             \x20   mov.f32 %fold, 0.0; @%p2 ld.global.f32 %fold, [%rd25 +  0]; fma.rn.f32 %fa{c1}, %fa{c1}, %fsc, %fold; @%p2 st.global.f32 [%rd25 +  0], %fa{c1};\n\
             \x20   mov.f32 %fold, 0.0; @%p3 ld.global.f32 %fold, [%rd25 + 32]; fma.rn.f32 %fa{c3}, %fa{c3}, %fsc, %fold; @%p3 st.global.f32 [%rd25 + 32], %fa{c3};\n\
             L_{lbl}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str("L_BFH_EXIT:\n    ret;\n}\n");
    out
}

/// Build portable `sm_89`+ fused FP8-b128 norm / GDN-gated / SwiGLU pre-quantization kernels
/// (`RTX 4090 / 6000 Ada / 5070 / 5090 / PRO 6000 / DGX Spark`; never loaded on Hopper).
///
/// 1. `sm120_res_add_gemma_rmsnorm_quant_fp8_b128` - 1-pass reg-cached (H <= 5120) + 2-pass fallback:
///    `h += blk`, GemmaRMSNorm, optional F32 `p_xn`, optional BF16 `p_xbf16`, FP8-b128 `(p_xq, p_xs)`.
/// 2. `sm120_gdn_rmsnorm_gated_silu_quant_fp8`     - 4-warp/CTA zero-SMEM GDN `norm(x)*w*silu(z)` -> FP8-b128.
/// 3. `sm120_swiglu_mul_quant_fp8_b128`            - 4-warp/CTA zero-SMEM `silu(gate)*up` -> FP8-b128.
pub fn build_sm120_fused_fp8_norm_ptx() -> String {
    let mut out = String::with_capacity(28 * 1024);
    out.push_str(
        ".version 8.4\n\
         .target sm_89\n\
         .address_size 64\n\n\
         // ============================================================================\n\
         // 1. sm120_res_add_gemma_rmsnorm_quant_fp8_b128\n\
         //    Grid = (M, 1, 1), Block = (256, 1, 1). H % 128 == 0. 0-ULP BI.\n\
         // ============================================================================\n\
         .visible .entry sm120_res_add_gemma_rmsnorm_quant_fp8_b128(\n\
             .param .u64 p_h, .param .u64 p_blk, .param .u64 p_w_bf16,\n\
             .param .u64 p_xn, .param .u64 p_xbf16, .param .u64 p_xq, .param .u64 p_xs,\n\
             .param .u32 p_H, .param .f32 p_eps\n\
         )\n\
         .maxntid 256, 1, 1\n\
         {\n\
             .shared .align 16 .f32 s_warp[8];\n\
             .reg .pred %p<6>, %pblk, %pxn, %pxb, %p1p, %ps<5>;\n\
             .reg .u32 %tx, %m, %H, %Hv, %bk, %warp, %lane, %iv, %kb, %el, %u0, %u1, %bf, %pk;\n\
             .reg .b32 %bu0, %bu1;\n\
             .reg .b16 %he0, %he1;\n\
             .reg .u64 %ph, %pblk_p, %pw, %pxn_p, %pxb_p, %pxq, %pxs, %row4, %row2, %row1, %row_s, %off, %addr;\n\
             .reg .f32 %eps, %ss, %o, %inv, %hf, %v0, %v1, %v2, %v3, %b0, %b1, %b2, %b3;\n\
             .reg .f32 %w0, %w1, %w2, %w3, %am, %sc, %isc, %t0, %t1, %c<20>;\n\
             ld.param.u64 %ph, [p_h]; ld.param.u64 %pblk_p, [p_blk]; ld.param.u64 %pw, [p_w_bf16];\n\
             ld.param.u64 %pxn_p, [p_xn]; ld.param.u64 %pxb_p, [p_xbf16]; ld.param.u64 %pxq, [p_xq]; ld.param.u64 %pxs, [p_xs];\n\
             ld.param.u32 %H, [p_H]; ld.param.f32 %eps, [p_eps];\n\
             setp.ne.u64 %pblk, %pblk_p, 0; setp.ne.u64 %pxn, %pxn_p, 0; setp.ne.u64 %pxb, %pxb_p, 0;\n\
             mov.u32 %tx, %tid.x; mov.u32 %m, %ctaid.x; shr.u32 %warp, %tx, 5; and.b32 %lane, %tx, 31;\n\
             shr.u32 %Hv, %H, 2; shr.u32 %bk, %H, 7;\n\
             mul.wide.u32 %row1, %m, %H; shl.b64 %row2, %row1, 1; shl.b64 %row4, %row1, 2; mul.wide.u32 %row_s, %m, %bk; shl.b64 %row_s, %row_s, 2;\n\
             add.u64 %ph, %ph, %row4; add.u64 %pblk_p, %pblk_p, %row4; add.u64 %pxn_p, %pxn_p, %row4;\n\
             add.u64 %pxb_p, %pxb_p, %row2; add.u64 %pxq, %pxq, %row1; add.u64 %pxs, %pxs, %row_s;\n\
             mov.f32 %ss, 0.0; setp.eq.u32 %p1, %lane, 0;\n\
             setp.le.u32 %p1p, %bk, 40; @!%p1p bra L_SRNQ_2P;\n\
             setp.lt.u32 %ps0, 1, 0; setp.lt.u32 %ps1, 1, 0; setp.lt.u32 %ps2, 1, 0; setp.lt.u32 %ps3, 1, 0; setp.lt.u32 %ps4, 1, 0;\n",
    );
    for s in 0..5usize {
        let base = s * 8;
        let c = s * 4;
        let _ = writeln!(
            out,
            "    add.u32 %kb, %warp, {base}; setp.lt.u32 %ps{s}, %kb, %bk; @!%ps{s} bra L_SRNQ_1PRED;\n\
             \x20   shl.b32 %el, %kb, 7; shl.b32 %u0, %lane, 2; add.u32 %el, %el, %u0;\n\
             \x20   mul.wide.u32 %off, %el, 4; add.u64 %addr, %ph, %off;\n\
             \x20   ld.global.v4.f32 {{%c{c0}, %c{c1}, %c{c2}, %c{c3}}}, [%addr];\n\
             \x20   @!%pblk bra L_SRNQ_1SQ{s};\n\
             \x20   add.u64 %addr, %pblk_p, %off; ld.global.nc.v4.f32 {{%b0, %b1, %b2, %b3}}, [%addr];\n\
             \x20   add.rn.f32 %c{c0}, %c{c0}, %b0; add.rn.f32 %c{c1}, %c{c1}, %b1;\n\
             \x20   add.rn.f32 %c{c2}, %c{c2}, %b2; add.rn.f32 %c{c3}, %c{c3}, %b3;\n\
             \x20   add.u64 %addr, %ph, %off; st.global.v4.f32 [%addr], {{%c{c0}, %c{c1}, %c{c2}, %c{c3}}};\n\
             L_SRNQ_1SQ{s}:\n\
             \x20   fma.rn.f32 %ss, %c{c0}, %c{c0}, %ss; fma.rn.f32 %ss, %c{c1}, %c{c1}, %ss;\n\
             \x20   fma.rn.f32 %ss, %c{c2}, %c{c2}, %ss; fma.rn.f32 %ss, %c{c3}, %c{c3}, %ss;",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str(
        "L_SRNQ_1PRED:\n\
             shfl.sync.bfly.b32 %o, %ss, 16, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
             shfl.sync.bfly.b32 %o, %ss,  8, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
             shfl.sync.bfly.b32 %o, %ss,  4, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
             shfl.sync.bfly.b32 %o, %ss,  2, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
             shfl.sync.bfly.b32 %o, %ss,  1, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
             mov.u64 %addr, s_warp; cvt.u64.u32 %off, %warp; shl.b64 %off, %off, 2; add.u64 %addr, %addr, %off;\n\
             @%p1 st.shared.f32 [%addr], %ss; bar.sync 0;\n\
             ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [s_warp +  0]; ld.shared.v4.f32 {%b0, %b1, %b2, %b3}, [s_warp + 16];\n\
             add.rn.f32 %ss, %v0, %v1; add.rn.f32 %t0, %v2, %v3; add.rn.f32 %ss, %ss, %t0;\n\
             add.rn.f32 %t0, %b0, %b1; add.rn.f32 %t1, %b2, %b3; add.rn.f32 %t0, %t0, %t1; add.rn.f32 %ss, %ss, %t0;\n\
             cvt.rn.f32.u32 %hf, %H; div.rn.f32 %ss, %ss, %hf; add.rn.f32 %ss, %ss, %eps; rsqrt.approx.f32 %inv, %ss;\n",
    );
    for s in 0..5usize {
        let base = s * 8;
        let c = s * 4;
        let _ = writeln!(
            out,
            "    @!%ps{s} bra L_SRNQ_EXIT;\n\
             \x20   add.u32 %kb, %warp, {base}; shl.b32 %el, %kb, 7; shl.b32 %u0, %lane, 2; add.u32 %el, %el, %u0;\n\
             \x20   mul.wide.u32 %off, %el, 2; add.u64 %addr, %pw, %off; ld.global.nc.v2.u32 {{%u0, %u1}}, [%addr];\n\
             \x20   shl.b32 %bf, %u0, 16; mov.b32 %w0, %bf; add.rn.f32 %w0, %w0, 1.0;\n\
             \x20   and.b32 %bf, %u0, 0xFFFF0000; mov.b32 %w1, %bf; add.rn.f32 %w1, %w1, 1.0;\n\
             \x20   shl.b32 %bf, %u1, 16; mov.b32 %w2, %bf; add.rn.f32 %w2, %w2, 1.0;\n\
             \x20   and.b32 %bf, %u1, 0xFFFF0000; mov.b32 %w3, %bf; add.rn.f32 %w3, %w3, 1.0;\n\
             \x20   mul.rn.f32 %v0, %c{c0}, %inv; mul.rn.f32 %v0, %v0, %w0;\n\
             \x20   mul.rn.f32 %v1, %c{c1}, %inv; mul.rn.f32 %v1, %v1, %w1;\n\
             \x20   mul.rn.f32 %v2, %c{c2}, %inv; mul.rn.f32 %v2, %v2, %w2;\n\
             \x20   mul.rn.f32 %v3, %c{c3}, %inv; mul.rn.f32 %v3, %v3, %w3;\n\
             \x20   @!%pxn bra L_SRNQ_1B{s};\n\
             \x20   mul.wide.u32 %off, %el, 4; add.u64 %addr, %pxn_p, %off; st.global.v4.f32 [%addr], {{%v0, %v1, %v2, %v3}};\n\
             L_SRNQ_1B{s}:\n\
             \x20   @!%pxb bra L_SRNQ_1Q{s};\n\
             \x20   cvt.rn.bf16x2.f32 %bu0, %v1, %v0; cvt.rn.bf16x2.f32 %bu1, %v3, %v2;\n\
             \x20   mul.wide.u32 %off, %el, 2; add.u64 %addr, %pxb_p, %off; st.global.v2.b32 [%addr], {{%bu0, %bu1}};\n\
             L_SRNQ_1Q{s}:\n\
             \x20   abs.f32 %t0, %v0; abs.f32 %t1, %v1; max.f32 %am, %t0, %t1;\n\
             \x20   abs.f32 %t0, %v2; abs.f32 %t1, %v3; max.f32 %t0, %t0, %t1; max.f32 %am, %am, %t0;\n\
             \x20   shfl.sync.bfly.b32 %o, %am, 16, 31, 0xffffffff; max.f32 %am, %am, %o;\n\
             \x20   shfl.sync.bfly.b32 %o, %am,  8, 31, 0xffffffff; max.f32 %am, %am, %o;\n\
             \x20   shfl.sync.bfly.b32 %o, %am,  4, 31, 0xffffffff; max.f32 %am, %am, %o;\n\
             \x20   shfl.sync.bfly.b32 %o, %am,  2, 31, 0xffffffff; max.f32 %am, %am, %o;\n\
             \x20   shfl.sync.bfly.b32 %o, %am,  1, 31, 0xffffffff; max.f32 %am, %am, %o;\n\
             \x20   mul.rn.f32 %sc, %am, 0f3B124925; setp.gt.f32 %p2, %am, 0f00000000; div.rn.f32 %isc, 0f43E00000, %am; selp.f32 %isc, %isc, 0.0, %p2;\n\
             \x20   mul.rn.f32 %v0, %v0, %isc; mul.rn.f32 %v1, %v1, %isc; mul.rn.f32 %v2, %v2, %isc; mul.rn.f32 %v3, %v3, %isc;\n\
             \x20   cvt.rn.satfinite.e4m3x2.f32 %he0, %v1, %v0; cvt.rn.satfinite.e4m3x2.f32 %he1, %v3, %v2; mov.b32 %pk, {{%he0, %he1}};\n\
             \x20   cvt.u64.u32 %off, %el; add.u64 %addr, %pxq, %off; st.global.b32 [%addr], %pk;\n\
             \x20   cvt.u64.u32 %off, %kb; shl.b64 %off, %off, 2; add.u64 %addr, %pxs, %off; @%p1 st.global.f32 [%addr], %sc;",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str(
        "    bra L_SRNQ_EXIT;\n\
         L_SRNQ_2P:\n\
             mov.u32 %iv, %tx;\n\
         L_SRNQ_P1:\n\
             setp.ge.u32 %p0, %iv, %Hv; @%p0 bra L_SRNQ_RED;\n\
             mul.wide.u32 %off, %iv, 16; add.u64 %addr, %ph, %off;\n\
             ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];\n\
             @!%pblk bra L_SRNQ_SQ;\n\
             add.u64 %addr, %pblk_p, %off; ld.global.nc.v4.f32 {%b0, %b1, %b2, %b3}, [%addr];\n\
             add.rn.f32 %v0, %v0, %b0; add.rn.f32 %v1, %v1, %b1; add.rn.f32 %v2, %v2, %b2; add.rn.f32 %v3, %v3, %b3;\n\
             add.u64 %addr, %ph, %off; st.global.v4.f32 [%addr], {%v0, %v1, %v2, %v3};\n\
         L_SRNQ_SQ:\n\
             fma.rn.f32 %ss, %v0, %v0, %ss; fma.rn.f32 %ss, %v1, %v1, %ss;\n\
             fma.rn.f32 %ss, %v2, %v2, %ss; fma.rn.f32 %ss, %v3, %v3, %ss;\n\
             add.u32 %iv, %iv, 256; bra L_SRNQ_P1;\n\
         L_SRNQ_RED:\n\
             shfl.sync.bfly.b32 %o, %ss, 16, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
             shfl.sync.bfly.b32 %o, %ss,  8, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
             shfl.sync.bfly.b32 %o, %ss,  4, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
             shfl.sync.bfly.b32 %o, %ss,  2, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
             shfl.sync.bfly.b32 %o, %ss,  1, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
             mov.u64 %addr, s_warp; cvt.u64.u32 %off, %warp; shl.b64 %off, %off, 2; add.u64 %addr, %addr, %off;\n\
             @%p1 st.shared.f32 [%addr], %ss; bar.sync 0;\n\
             ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [s_warp +  0]; ld.shared.v4.f32 {%b0, %b1, %b2, %b3}, [s_warp + 16];\n\
             add.rn.f32 %ss, %v0, %v1; add.rn.f32 %t0, %v2, %v3; add.rn.f32 %ss, %ss, %t0;\n\
             add.rn.f32 %t0, %b0, %b1; add.rn.f32 %t1, %b2, %b3; add.rn.f32 %t0, %t0, %t1; add.rn.f32 %ss, %ss, %t0;\n\
             cvt.rn.f32.u32 %hf, %H; div.rn.f32 %ss, %ss, %hf; add.rn.f32 %ss, %ss, %eps; rsqrt.approx.f32 %inv, %ss;\n\
             mov.u32 %kb, %warp;\n\
         L_SRNQ_P2:\n\
             setp.ge.u32 %p0, %kb, %bk; @%p0 bra L_SRNQ_EXIT;\n\
             shl.b32 %el, %kb, 7; shl.b32 %u0, %lane, 2; add.u32 %el, %el, %u0;\n\
             mul.wide.u32 %off, %el, 4; add.u64 %addr, %ph, %off; ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];\n\
             mul.wide.u32 %off, %el, 2; add.u64 %addr, %pw, %off; ld.global.nc.v2.u32 {%u0, %u1}, [%addr];\n\
             shl.b32 %bf, %u0, 16; mov.b32 %w0, %bf; add.rn.f32 %w0, %w0, 1.0;\n\
             and.b32 %bf, %u0, 0xFFFF0000; mov.b32 %w1, %bf; add.rn.f32 %w1, %w1, 1.0;\n\
             shl.b32 %bf, %u1, 16; mov.b32 %w2, %bf; add.rn.f32 %w2, %w2, 1.0;\n\
             and.b32 %bf, %u1, 0xFFFF0000; mov.b32 %w3, %bf; add.rn.f32 %w3, %w3, 1.0;\n\
             mul.rn.f32 %v0, %v0, %inv; mul.rn.f32 %v0, %v0, %w0;\n\
             mul.rn.f32 %v1, %v1, %inv; mul.rn.f32 %v1, %v1, %w1;\n\
             mul.rn.f32 %v2, %v2, %inv; mul.rn.f32 %v2, %v2, %w2;\n\
             mul.rn.f32 %v3, %v3, %inv; mul.rn.f32 %v3, %v3, %w3;\n\
             @!%pxn bra L_SRNQ_2B;\n\
             mul.wide.u32 %off, %el, 4; add.u64 %addr, %pxn_p, %off; st.global.v4.f32 [%addr], {%v0, %v1, %v2, %v3};\n\
         L_SRNQ_2B:\n\
             @!%pxb bra L_SRNQ_Q;\n\
             cvt.rn.bf16x2.f32 %bu0, %v1, %v0; cvt.rn.bf16x2.f32 %bu1, %v3, %v2;\n\
             mul.wide.u32 %off, %el, 2; add.u64 %addr, %pxb_p, %off; st.global.v2.b32 [%addr], {%bu0, %bu1};\n\
         L_SRNQ_Q:\n\
             abs.f32 %t0, %v0; abs.f32 %t1, %v1; max.f32 %am, %t0, %t1;\n\
             abs.f32 %t0, %v2; abs.f32 %t1, %v3; max.f32 %t0, %t0, %t1; max.f32 %am, %am, %t0;\n\
             shfl.sync.bfly.b32 %o, %am, 16, 31, 0xffffffff; max.f32 %am, %am, %o;\n\
             shfl.sync.bfly.b32 %o, %am,  8, 31, 0xffffffff; max.f32 %am, %am, %o;\n\
             shfl.sync.bfly.b32 %o, %am,  4, 31, 0xffffffff; max.f32 %am, %am, %o;\n\
             shfl.sync.bfly.b32 %o, %am,  2, 31, 0xffffffff; max.f32 %am, %am, %o;\n\
             shfl.sync.bfly.b32 %o, %am,  1, 31, 0xffffffff; max.f32 %am, %am, %o;\n\
             mul.rn.f32 %sc, %am, 0f3B124925; setp.gt.f32 %p2, %am, 0f00000000; div.rn.f32 %isc, 0f43E00000, %am; selp.f32 %isc, %isc, 0.0, %p2;\n\
             mul.rn.f32 %v0, %v0, %isc; mul.rn.f32 %v1, %v1, %isc; mul.rn.f32 %v2, %v2, %isc; mul.rn.f32 %v3, %v3, %isc;\n\
             cvt.rn.satfinite.e4m3x2.f32 %he0, %v1, %v0; cvt.rn.satfinite.e4m3x2.f32 %he1, %v3, %v2; mov.b32 %pk, {%he0, %he1};\n\
             cvt.u64.u32 %off, %el; add.u64 %addr, %pxq, %off; st.global.b32 [%addr], %pk;\n\
             cvt.u64.u32 %off, %kb; shl.b64 %off, %off, 2; add.u64 %addr, %pxs, %off; @%p1 st.global.f32 [%addr], %sc;\n\
             add.u32 %kb, %kb, 8; bra L_SRNQ_P2;\n\
         L_SRNQ_EXIT:\n\
             ret;\n\
         }\n\n\
         // ============================================================================\n\
         // 2. sm120_gdn_rmsnorm_gated_silu_quant_fp8\n\
         //    Grid = (ceil(nv/4), M, 1), Block = (128, 1, 1). Zero SMEM, zero bar.sync.\n\
         // ============================================================================\n\
         .visible .entry sm120_gdn_rmsnorm_gated_silu_quant_fp8(\n\
             .param .u64 p_x, .param .u64 p_z, .param .u64 p_w_bf16,\n\
             .param .u64 p_out, .param .u64 p_xq, .param .u64 p_xs,\n\
             .param .u32 p_nv, .param .f32 p_eps\n\
         )\n\
         .maxntid 128, 1, 1\n\
         {\n\
             .reg .pred %pout_en, %p0, %p1, %p2;\n\
             .reg .u32 %tx, %warp, %lane, %h, %m, %nv, %row, %el, %u0, %u1, %bf, %pk;\n\
             .reg .b16 %he0, %he1;\n\
             .reg .u64 %px, %pz, %pw, %pout, %pxq, %pxs, %off, %addr;\n\
             .reg .f32 %eps, %ss, %o, %inv, %am, %sc, %isc, %t0, %t1;\n\
             .reg .f32 %x0, %x1, %x2, %x3, %z0, %z1, %z2, %z3, %w0, %w1, %w2, %w3;\n\
             ld.param.u64 %px, [p_x]; ld.param.u64 %pz, [p_z]; ld.param.u64 %pw, [p_w_bf16];\n\
             ld.param.u64 %pout, [p_out]; ld.param.u64 %pxq, [p_xq]; ld.param.u64 %pxs, [p_xs];\n\
             ld.param.u32 %nv, [p_nv]; ld.param.f32 %eps, [p_eps];\n\
             mov.u32 %tx, %tid.x; shr.u32 %warp, %tx, 5; and.b32 %lane, %tx, 31;\n\
             mov.u32 %h, %ctaid.x; shl.b32 %h, %h, 2; add.u32 %h, %h, %warp;\n\
             setp.ge.u32 %p0, %h, %nv; @%p0 bra L_SGSQ_RET;\n\
             setp.ne.u64 %pout_en, %pout, 0;\n\
             mov.u32 %m, %ctaid.y;\n\
             mad.lo.u32 %row, %m, %nv, %h; shl.b32 %el, %row, 7; shl.b32 %u0, %lane, 2; add.u32 %el, %el, %u0;\n\
             mul.wide.u32 %off, %el, 4;\n\
             add.u64 %addr, %px, %off; ld.global.nc.v4.f32 {%x0, %x1, %x2, %x3}, [%addr];\n\
             add.u64 %addr, %pz, %off; ld.global.nc.v4.f32 {%z0, %z1, %z2, %z3}, [%addr];\n\
             mul.wide.u32 %off, %lane, 8; add.u64 %addr, %pw, %off; ld.global.nc.v2.u32 {%u0, %u1}, [%addr];\n\
             shl.b32 %bf, %u0, 16; mov.b32 %w0, %bf; and.b32 %bf, %u0, 0xFFFF0000; mov.b32 %w1, %bf;\n\
             shl.b32 %bf, %u1, 16; mov.b32 %w2, %bf; and.b32 %bf, %u1, 0xFFFF0000; mov.b32 %w3, %bf;\n\
             mul.rn.f32 %ss, %x0, %x0; fma.rn.f32 %ss, %x1, %x1, %ss; fma.rn.f32 %ss, %x2, %x2, %ss; fma.rn.f32 %ss, %x3, %x3, %ss;\n\
             shfl.sync.bfly.b32 %o, %ss, 16, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
             shfl.sync.bfly.b32 %o, %ss,  8, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
             shfl.sync.bfly.b32 %o, %ss,  4, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
             shfl.sync.bfly.b32 %o, %ss,  2, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
             shfl.sync.bfly.b32 %o, %ss,  1, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
             mul.rn.f32 %ss, %ss, 0f3C000000; add.rn.f32 %ss, %ss, %eps; rsqrt.approx.f32 %inv, %ss;\n\
             mul.rn.f32 %t0, %z0, 0fBFB8AA3B; ex2.approx.f32 %t0, %t0; add.rn.f32 %t0, %t0, 1.0; rcp.approx.f32 %t0, %t0; mul.rn.f32 %t0, %z0, %t0; mul.rn.f32 %x0, %x0, %inv; mul.rn.f32 %x0, %x0, %w0; mul.rn.f32 %x0, %x0, %t0;\n\
             mul.rn.f32 %t0, %z1, 0fBFB8AA3B; ex2.approx.f32 %t0, %t0; add.rn.f32 %t0, %t0, 1.0; rcp.approx.f32 %t0, %t0; mul.rn.f32 %t0, %z1, %t0; mul.rn.f32 %x1, %x1, %inv; mul.rn.f32 %x1, %x1, %w1; mul.rn.f32 %x1, %x1, %t0;\n\
             mul.rn.f32 %t0, %z2, 0fBFB8AA3B; ex2.approx.f32 %t0, %t0; add.rn.f32 %t0, %t0, 1.0; rcp.approx.f32 %t0, %t0; mul.rn.f32 %t0, %z2, %t0; mul.rn.f32 %x2, %x2, %inv; mul.rn.f32 %x2, %x2, %w2; mul.rn.f32 %x2, %x2, %t0;\n\
             mul.rn.f32 %t0, %z3, 0fBFB8AA3B; ex2.approx.f32 %t0, %t0; add.rn.f32 %t0, %t0, 1.0; rcp.approx.f32 %t0, %t0; mul.rn.f32 %t0, %z3, %t0; mul.rn.f32 %x3, %x3, %inv; mul.rn.f32 %x3, %x3, %w3; mul.rn.f32 %x3, %x3, %t0;\n\
             @!%pout_en bra L_SGSQ_Q;\n\
             mul.wide.u32 %off, %el, 4; add.u64 %addr, %pout, %off; st.global.v4.f32 [%addr], {%x0, %x1, %x2, %x3};\n\
         L_SGSQ_Q:\n\
             abs.f32 %t0, %x0; abs.f32 %t1, %x1; max.f32 %am, %t0, %t1;\n\
             abs.f32 %t0, %x2; abs.f32 %t1, %x3; max.f32 %t0, %t0, %t1; max.f32 %am, %am, %t0;\n\
             shfl.sync.bfly.b32 %o, %am, 16, 31, 0xffffffff; max.f32 %am, %am, %o;\n\
             shfl.sync.bfly.b32 %o, %am,  8, 31, 0xffffffff; max.f32 %am, %am, %o;\n\
             shfl.sync.bfly.b32 %o, %am,  4, 31, 0xffffffff; max.f32 %am, %am, %o;\n\
             shfl.sync.bfly.b32 %o, %am,  2, 31, 0xffffffff; max.f32 %am, %am, %o;\n\
             shfl.sync.bfly.b32 %o, %am,  1, 31, 0xffffffff; max.f32 %am, %am, %o;\n\
             mul.rn.f32 %sc, %am, 0f3B124925; setp.gt.f32 %p2, %am, 0f00000000; div.rn.f32 %isc, 0f43E00000, %am; selp.f32 %isc, %isc, 0.0, %p2;\n\
             mul.rn.f32 %x0, %x0, %isc; mul.rn.f32 %x1, %x1, %isc; mul.rn.f32 %x2, %x2, %isc; mul.rn.f32 %x3, %x3, %isc;\n\
             cvt.rn.satfinite.e4m3x2.f32 %he0, %x1, %x0; cvt.rn.satfinite.e4m3x2.f32 %he1, %x3, %x2; mov.b32 %pk, {%he0, %he1};\n\
             cvt.u64.u32 %off, %el; add.u64 %addr, %pxq, %off; st.global.b32 [%addr], %pk;\n\
             setp.eq.u32 %p1, %lane, 0; mul.wide.u32 %off, %row, 4; add.u64 %addr, %pxs, %off; @%p1 st.global.f32 [%addr], %sc;\n\
         L_SGSQ_RET:\n\
             ret;\n\
         }\n\n\
         // ============================================================================\n\
         // 3. sm120_swiglu_mul_quant_fp8_b128\n\
         //    Grid = (K/128, ceil(M/4), 1), Block = (128, 1, 1). K % 128 == 0.\n\
         //    4 warps = 4 rows x 128 elems -> exact silu(gate)*up -> FP8-b128 (0-ULP).\n\
         // ============================================================================\n\
         .visible .entry sm120_swiglu_mul_quant_fp8_b128(\n\
             .param .u64 p_gate, .param .u64 p_up, .param .u64 p_xq, .param .u64 p_xs,\n\
             .param .u32 p_M, .param .u32 p_K\n\
         )\n\
         .maxntid 128, 1, 1\n\
         {\n\
             .reg .pred %p0, %p1, %p2;\n\
             .reg .b16 %he0, %he1;\n\
             .reg .b32 %pk0;\n\
             .reg .u32 %r<14>;\n\
             .reg .u64 %rd<9>;\n\
             .reg .f32 %g0, %g1, %g2, %g3, %u0, %u1, %u2, %u3, %t0, %t1, %am, %sc, %isc, %o;\n\
             ld.param.u64 %rd0, [p_gate];\n\
             ld.param.u64 %rd1, [p_up];\n\
             ld.param.u64 %rd2, [p_xq];\n\
             ld.param.u64 %rd3, [p_xs];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             mov.u32 %r3, %ctaid.x;\n\
             mov.u32 %r4, %ctaid.y; shl.b32 %r4, %r4, 2; add.u32 %r4, %r4, %r1;\n\
             setp.ge.u32 %p0, %r4, %r10; @%p0 bra L_SWQ_EXIT;\n\
             shl.b32 %r5, %r3, 7; shl.b32 %r6, %r2, 2; add.u32 %r5, %r5, %r6;\n\
             mul.wide.u32 %rd4, %r4, %r11; cvt.u64.u32 %rd5, %r5; add.u64 %rd4, %rd4, %rd5;\n\
             shl.b64 %rd6, %rd4, 2;\n\
             add.u64 %rd7, %rd0, %rd6; ld.global.nc.v4.f32 {%g0, %g1, %g2, %g3}, [%rd7];\n\
             add.u64 %rd7, %rd1, %rd6; ld.global.nc.v4.f32 {%u0, %u1, %u2, %u3}, [%rd7];\n\
             mul.rn.f32 %t0, %g0, 0fBFB8AA3B; ex2.approx.f32 %t0, %t0; add.rn.f32 %t0, %t0, 1.0; rcp.approx.f32 %t0, %t0; mul.rn.f32 %t0, %g0, %t0; mul.rn.f32 %g0, %t0, %u0;\n\
             mul.rn.f32 %t0, %g1, 0fBFB8AA3B; ex2.approx.f32 %t0, %t0; add.rn.f32 %t0, %t0, 1.0; rcp.approx.f32 %t0, %t0; mul.rn.f32 %t0, %g1, %t0; mul.rn.f32 %g1, %t0, %u1;\n\
             mul.rn.f32 %t0, %g2, 0fBFB8AA3B; ex2.approx.f32 %t0, %t0; add.rn.f32 %t0, %t0, 1.0; rcp.approx.f32 %t0, %t0; mul.rn.f32 %t0, %g2, %t0; mul.rn.f32 %g2, %t0, %u2;\n\
             mul.rn.f32 %t0, %g3, 0fBFB8AA3B; ex2.approx.f32 %t0, %t0; add.rn.f32 %t0, %t0, 1.0; rcp.approx.f32 %t0, %t0; mul.rn.f32 %t0, %g3, %t0; mul.rn.f32 %g3, %t0, %u3;\n\
             abs.f32 %t0, %g0; abs.f32 %t1, %g1; max.f32 %am, %t0, %t1;\n\
             abs.f32 %t0, %g2; abs.f32 %t1, %g3; max.f32 %t0, %t0, %t1; max.f32 %am, %am, %t0;\n\
             shfl.sync.bfly.b32 %o, %am, 16, 31, 0xffffffff; max.f32 %am, %am, %o;\n\
             shfl.sync.bfly.b32 %o, %am,  8, 31, 0xffffffff; max.f32 %am, %am, %o;\n\
             shfl.sync.bfly.b32 %o, %am,  4, 31, 0xffffffff; max.f32 %am, %am, %o;\n\
             shfl.sync.bfly.b32 %o, %am,  2, 31, 0xffffffff; max.f32 %am, %am, %o;\n\
             shfl.sync.bfly.b32 %o, %am,  1, 31, 0xffffffff; max.f32 %am, %am, %o;\n\
             mul.rn.f32 %sc, %am, 0f3B124925; setp.gt.f32 %p1, %am, 0f00000000; div.rn.f32 %isc, 0f43E00000, %am; selp.f32 %isc, %isc, 0.0, %p1;\n\
             mul.rn.f32 %g0, %g0, %isc; mul.rn.f32 %g1, %g1, %isc; mul.rn.f32 %g2, %g2, %isc; mul.rn.f32 %g3, %g3, %isc;\n\
             cvt.rn.satfinite.e4m3x2.f32 %he0, %g1, %g0; cvt.rn.satfinite.e4m3x2.f32 %he1, %g3, %g2; mov.b32 %pk0, {%he0, %he1};\n\
             add.u64 %rd7, %rd2, %rd4; st.global.b32 [%rd7], %pk0;\n\
             setp.eq.u32 %p2, %r2, 0; @!%p2 bra L_SWQ_EXIT;\n\
             shr.u32 %r7, %r11, 7;\n\
             mul.wide.u32 %rd8, %r4, %r7; cvt.u64.u32 %rd5, %r3; add.u64 %rd8, %rd8, %rd5;\n\
             shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd3, %rd8;\n\
             st.global.f32 [%rd8], %sc;\n\
         L_SWQ_EXIT:\n\
             ret;\n\
         }\n",
    );
    out
}
