//! cycle3-r105 (Controller Note 4 #18): Ampere `sm_86` fast30 PTX suite (100% 0-ULP == fast28/r103).
//! Immutable append-only PTX module loaded ONLY on Ampere (`major == 8 && minor < 9`, never on
//! Ada `sm_89`, Hopper `sm_90`, or Blackwell `sm_120/121`), leaving all other families 100% untouched.
//!
//! 1. `sm86_s8_g64_gemm_64m128n_k64_2s_f32`:
//!    24 KiB SMEM (`s_x[8192] + s_w[16384]`, 2 CTAs/SM = 2x occupancy vs 48 KiB `128m64n_k128`),
//!    BN=128 (2x fewer A-matrix loads), 12 scale regs (vs 24), `Swizzle<2,4,3>` zero-bank-conflict
//!    `ldmatrix.x4` + `mma.m16n8k32.s32.s8.s8.s32`. Exact same per-K=64 `cvt + mul(ws,xs) + fma`
//!    order and epilogue as `sm86_s8_g64_gemm_128m64n_k128_2s_f32` -> 0-ULP bit-identical!
//! 2. `sm86_moe_reduce8_v4_f32`:
//!    Unrolled vectorized `ld.global.nc.v4.f32` 8-way MoE reduction in exact `0..7` left-to-right
//!    order (`Grid=(H/512, M, 1)`, `Block=(128, 1, 1)`) -> 0-ULP bit-identical to `q4_moe_reduce8_f32`.

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm86_fast30.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

fn emit_cp64_128_k64(out: &mut String, kb_reg: &str, stgx_reg: &str, stgw_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r40, {kb_reg}, 6; cvt.u64.u32 %rd12, %r40;\n\
         \x20   add.u64 %rd13, %rd6, %rd12; add.u32 %r42, %r_sx_st, {stgx_reg};\n\
         \x20   cp.async.cg.shared.global [%r42 +    0], [%rd13], 16, %r_szx0;\n\
         \x20   add.u64 %rd13, %rd7, %rd12; add.u32 %r42, %r_sw_st, {stgw_reg};\n\
         \x20   cp.async.cg.shared.global [%r42 +    0], [%rd13], 16, %r_szw0;\n\
         \x20   add.u64 %rd13, %rd13, %rd_w64;\n\
         \x20   cp.async.cg.shared.global [%r42 + 4096], [%rd13], 16, %r_szw1;\n\
         \x20   cp.async.commit_group;"
    );
}

fn build_body() -> String {
    let mut out = String::with_capacity(48 * 1024);

    // ========================================================================
    // 1. sm86_s8_g64_gemm_64m128n_k64_2s_f32
    //    64M x 128N x 64K, 2-stage cp.async, 24 KiB SMEM (Swizzle<2,4,3>), 256 threads.
    //    Grid: (ceil(M/64), ceil(N/128), 1), Block: (256, 1, 1), K % 64 == 0.
    //    0-ULP bit-identical to `sm86_s8_g64_gemm_128m64n_k128_2s_f32`!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_s8_g64_gemm_64m128n_k64_2s_f32(\n\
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
             .shared .align 128 .b8 s_x[8192];\n\
             .shared .align 128 .b8 s_w[16384];\n\
             .reg .pred %p<14>, %prw<4>, %prx<8>;\n\
             .reg .u32 %r<48>, %r_szx0, %r_szw<2>;\n\
             .reg .u32 %r_sx_st, %r_sw_st, %r_sx_rd<2>, %r_sw_rd<2>;\n\
             .reg .u32 %r_cx, %r_cw, %r_stgx, %r_stgx_n, %r_stgw, %r_stgw_n, %r_ngk64;\n\
             .reg .s32 %id<32>;\n\
             .reg .u64 %rd<16>, %rd_w64, %rd_ws<4>, %rd_xs<8>;\n\
             .reg .f32 %fa<32>, %fsc2, %fws<4>, %fxs<8>, %fd<4>, %fx<4>;\n\
             .reg .b32 %ma<4>, %mb<8>;\n\
             ld.param.u64 %rd0, [p_xq];\n\
             ld.param.u64 %rd5, [p_xs];\n\
             ld.param.u64 %rd1, [p_wq];\n\
             ld.param.u64 %rd2, [p_ws];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K]; ld.param.u32 %r13, [p_out_stride];\n\
             shr.u32 %r_ngk64, %r12, 6;\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shr.u32 %r34, %r1, 1; // wn in 0..3 (owns 32 N-rows -> 4*32 = 128 N)\n\
             and.b32 %r35, %r1, 1; // wm in 0..1 (owns 32 M-rows -> 2*32 = 64 M)\n\
             // L2 Tile Swizzle (GROUP_M=8)\n\
             mov.u32 %r36, %nctaid.x; mov.u32 %r37, %nctaid.y;\n\
             mov.u32 %r38, %ctaid.y; mul.lo.u32 %r38, %r38, %r36; mov.u32 %r39, %ctaid.x; add.u32 %r38, %r38, %r39;\n\
             shl.b32 %r39, %r37, 3; div.u32 %r40, %r38, %r39;\n\
             mul.lo.u32 %r41, %r40, %r39; sub.u32 %r42, %r38, %r41;\n\
             shl.b32 %r43, %r40, 3; sub.u32 %r44, %r36, %r43; min.u32 %r44, %r44, 8;\n\
             rem.u32 %r46, %r42, %r44; add.u32 %r6, %r43, %r46; shl.b32 %r6, %r6, 6; // cta_m = tile_m * 64\n\
             div.u32 %r5, %r42, %r44; shl.b32 %r5, %r5, 7;                          // cta_n = tile_n * 128\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_S8G64B_EXIT;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_S8G64B_EXIT;\n\
             // cp.async store layout: Swizzle<2,4,3>: off(r, c) = (r << 6) | ((c ^ ((r >> 1) & 3)) << 4)\n\
             shr.u32 %r14, %r0, 2; and.b32 %r15, %r0, 3;\n\
             shl.b32 %r17, %r12, 6; cvt.u64.u32 %rd_w64, %r17;\n\
             shr.u32 %r20, %r14, 1; and.b32 %r20, %r20, 3; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 6; add.u32 %r20, %r20, %r21;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             mov.u32 %r22, s_w; add.u32 %r_sw_st, %r22, %r20;\n\
             // Global pointer for X (1 row per thread: cta_m + r_row)\n\
             add.u32 %r18, %r6, %r14;\n\
             setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx0, 16, 0, %p1;\n\
             sub.u32 %r25, %r10, 1; min.u32 %r18, %r18, %r25;\n\
             mul.wide.u32 %rd6, %r18, %r12; shl.b32 %r19, %r15, 4; cvt.u64.u32 %rd10, %r19;\n\
             add.u64 %rd6, %rd6, %rd10; add.u64 %rd6, %rd0, %rd6;\n\
             // Global pointer for W (2 rows per thread: cta_n + r_row and +64)\n\
             add.u32 %r18, %r5, %r14;\n\
             setp.lt.u32 %p1, %r18, %r11; selp.u32 %r_szw0, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 64; setp.lt.u32 %p1, %r21, %r11; selp.u32 %r_szw1, 16, 0, %p1;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r18, %r18, %r25;\n\
             mul.wide.u32 %rd7, %r18, %r12; add.u64 %rd7, %rd7, %rd10; add.u64 %rd7, %rd1, %rd7;\n\
             // ldmatrix.x4 base addresses for A (W: 16 rows x 32 cols per ldmatrix, wn*32)\n\
             shr.u32 %r26, %r2, 3; and.b32 %r27, %r2, 7;\n\
             and.b32 %r28, %r26, 1; shl.b32 %r28, %r28, 3; add.u32 %r28, %r28, %r27;\n\
             shr.u32 %r29, %r26, 1;\n\
             shr.u32 %r30, %r28, 1; and.b32 %r30, %r30, 3;\n\
             shl.b32 %r31, %r34, 5; add.u32 %r31, %r31, %r28; shl.b32 %r31, %r31, 6;\n\
             xor.b32 %r32, %r29, %r30; shl.b32 %r32, %r32, 4;\n\
             mov.u32 %r22, s_w; add.u32 %r_sw_rd0, %r22, %r31; add.u32 %r_sw_rd0, %r_sw_rd0, %r32;\n\
             xor.b32 %r33, %r29, 2; xor.b32 %r33, %r33, %r30; shl.b32 %r33, %r33, 4;\n\
             add.u32 %r_sw_rd1, %r22, %r31; add.u32 %r_sw_rd1, %r_sw_rd1, %r33;\n\
             // ldmatrix.x4 base addresses for B (X: 2 tiles = 16 rows x 32 cols per ldmatrix, wm*32)\n\
             and.b32 %r28, %r26, 2; shl.b32 %r28, %r28, 2; add.u32 %r28, %r28, %r27;\n\
             and.b32 %r29, %r26, 1;\n\
             shr.u32 %r30, %r28, 1; and.b32 %r30, %r30, 3;\n\
             shl.b32 %r31, %r35, 5; add.u32 %r31, %r31, %r28; shl.b32 %r31, %r31, 6;\n\
             xor.b32 %r32, %r29, %r30; shl.b32 %r32, %r32, 4;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_rd0, %r22, %r31; add.u32 %r_sx_rd0, %r_sx_rd0, %r32;\n\
             xor.b32 %r33, %r29, 2; xor.b32 %r33, %r33, %r30; shl.b32 %r33, %r33, 4;\n\
             add.u32 %r_sx_rd1, %r22, %r31; add.u32 %r_sx_rd1, %r_sx_rd1, %r33;\n",
    );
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
    emit_cp64_128_k64(&mut out, "%r30", "%r_stgx", "%r_stgw");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_S8G64B_KL:\n\
             add.u32 %r32, %r30, 1;\n\
             setp.lt.u32 %p12, %r32, %r_ngk64;\n\
             xor.b32 %r_stgx_n, %r_stgx, 4096;\n\
             xor.b32 %r_stgw_n, %r_stgw, 8192;\n\
             @!%p12 bra L_S8G64B_NOCP;\n",
    );
    emit_cp64_128_k64(&mut out, "%r32", "%r_stgx_n", "%r_stgw_n");
    out.push_str("L_S8G64B_NOCP:\n");
    // Prefetch current K=64 group scales BEFORE MMAs (latency hides behind 16 s8 MMAs!)
    for w in 0..4usize {
        let _ = writeln!(
            out,
            "    mov.f32 %fws{w}, 0.0; @%prw{w} ld.global.nc.f32 %fws{w}, [%rd_ws{w}]; add.u64 %rd_ws{w}, %rd_ws{w}, 4;"
        );
    }
    for x in 0..8usize {
        let _ = writeln!(
            out,
            "    mov.f32 %fxs{x}, 0.0; @%prx{x} ld.global.nc.f32 %fxs{x}, [%rd_xs{x}]; add.u64 %rd_xs{x}, %rd_xs{x}, 4;"
        );
    }
    for i in 0..32usize {
        let _ = writeln!(out, "    mov.s32 %id{i}, 0;");
    }
    for ks in 0..2usize {
        let _ = writeln!(
            out,
            "    add.u32 %r_cx, %r_sx_rd{ks}, %r_stgx;\n\
             \x20   add.u32 %r_cw, %r_sw_rd{ks}, %r_stgw;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0, %mb1, %mb2, %mb3}}, [%r_cx +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb4, %mb5, %mb6, %mb7}}, [%r_cx + 1024];"
        );
        for ni in 0..2usize {
            let w_off = ni * 1024;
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
                 \x20   mul.rn.f32 %fx0, %fws{w0}, %fxs{x0}; fma.rn.f32 %fa{d0}, %fd0, %fx0, %fa{d0};\n\
                 \x20   mul.rn.f32 %fx1, %fws{w0}, %fxs{x1}; fma.rn.f32 %fa{d1}, %fd1, %fx1, %fa{d1};\n\
                 \x20   mul.rn.f32 %fx2, %fws{w1}, %fxs{x0}; fma.rn.f32 %fa{d2}, %fd2, %fx2, %fa{d2};\n\
                 \x20   mul.rn.f32 %fx3, %fws{w1}, %fxs{x1}; fma.rn.f32 %fa{d3}, %fd3, %fx3, %fa{d3};"
            );
        }
    }
    out.push_str(
        "    @!%p12 bra L_S8G64B_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             mov.u32 %r_stgx, %r_stgx_n; mov.u32 %r_stgw, %r_stgw_n;\n\
             bra L_S8G64B_KL;\n\
         L_S8G64B_EPI:\n\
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
                 \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_S8G64B_W_{ni}_{mi}_DN;\n\
                 \x20   mul.wide.u32 %rd12, %r40, %r13; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
                 \x20   @!%p5 bra L_S8G64B_S0_{ni}_{mi};\n\
                 \x20   cvt.u64.u32 %rd14, %r40; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd4, %rd14; ld.global.nc.f32 %fx0, [%rd14];\n\
                 \x20   @%p6 ld.global.f32 %fx1, [%rd12 +  0]; @%p6 fma.rn.f32 %fa{d0}, %fa{d0}, %fx0, %fx1;\n\
                 \x20   @%p7 ld.global.f32 %fx2, [%rd12 + 32]; @%p7 fma.rn.f32 %fa{d2}, %fa{d2}, %fx0, %fx2;\n\
                 L_S8G64B_S0_{ni}_{mi}:\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fa{d0}; @%p7 st.global.f32 [%rd12 + 32], %fa{d2};\n\
                 \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_S8G64B_W_{ni}_{mi}_DN;\n\
                 \x20   mul.wide.u32 %rd12, %r40, %r13; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
                 \x20   @!%p5 bra L_S8G64B_S1_{ni}_{mi};\n\
                 \x20   cvt.u64.u32 %rd14, %r40; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd4, %rd14; ld.global.nc.f32 %fx0, [%rd14];\n\
                 \x20   @%p6 ld.global.f32 %fx1, [%rd12 +  0]; @%p6 fma.rn.f32 %fa{d1}, %fa{d1}, %fx0, %fx1;\n\
                 \x20   @%p7 ld.global.f32 %fx2, [%rd12 + 32]; @%p7 fma.rn.f32 %fa{d3}, %fa{d3}, %fx0, %fx2;\n\
                 L_S8G64B_S1_{ni}_{mi}:\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fa{d1}; @%p7 st.global.f32 [%rd12 + 32], %fa{d3};\n\
                 L_S8G64B_W_{ni}_{mi}_DN:"
            );
        }
    }
    out.push_str("L_S8G64B_EXIT:\n    ret;\n}\n\n");

    // ========================================================================
    // 2. sm86_moe_reduce8_v4_f32
    //    Unrolled 128-bit vectorized v4.f32 8-way MoE reduction in exact 0..7 order.
    //    Grid: (H/512, M, 1), Block: (128, 1, 1). 0-ULP == q4_moe_reduce8_f32!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_moe_reduce8_v4_f32(\n\
             .param .u64 p_tmp,\n\
             .param .u64 p_y,\n\
             .param .u32 p_H\n\
         )\n\
         {\n\
             .reg .pred %p0;\n\
             .reg .u32  %r<6>;\n\
             .reg .u64  %rd<14>;\n\
             .reg .f32  %fa<4>, %fb<4>, %fc<4>, %fd<4>, %fe<4>, %ff<4>, %fg<4>, %fh<4>;\n\
             ld.param.u64 %rd0, [p_tmp];\n\
             ld.param.u64 %rd1, [p_y];\n\
             ld.param.u32 %r0,  [p_H];\n\
             mov.u32 %r1, %ctaid.x; shl.b32 %r1, %r1, 9; mov.u32 %r2, %tid.x; shl.b32 %r2, %r2, 2; add.u32 %r1, %r1, %r2;\n\
             setp.ge.u32 %p0, %r1, %r0;\n\
             @%p0 bra L_SM86R8V_EXIT;\n\
             mov.u32 %r3, %ctaid.y;\n\
             cvt.u64.u32 %rd2, %r0; shl.b64 %rd2, %rd2, 2;\n\
             shl.b32 %r4, %r3, 3;\n\
             mul.wide.u32 %rd3, %r4, %r0; cvt.u64.u32 %rd4, %r1; add.u64 %rd3, %rd3, %rd4; shl.b64 %rd3, %rd3, 2;\n\
             add.u64 %rd5,  %rd0, %rd3;\n\
             add.u64 %rd6,  %rd5, %rd2;\n\
             add.u64 %rd7,  %rd6, %rd2;\n\
             add.u64 %rd8,  %rd7, %rd2;\n\
             add.u64 %rd9,  %rd8, %rd2;\n\
             add.u64 %rd10, %rd9, %rd2;\n\
             add.u64 %rd11, %rd10, %rd2;\n\
             add.u64 %rd12, %rd11, %rd2;\n\
             ld.global.nc.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd5];\n\
             ld.global.nc.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd6];\n\
             ld.global.nc.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd7];\n\
             ld.global.nc.v4.f32 {%fd0, %fd1, %fd2, %fd3}, [%rd8];\n\
             ld.global.nc.v4.f32 {%fe0, %fe1, %fe2, %fe3}, [%rd9];\n\
             ld.global.nc.v4.f32 {%ff0, %ff1, %ff2, %ff3}, [%rd10];\n\
             ld.global.nc.v4.f32 {%fg0, %fg1, %fg2, %fg3}, [%rd11];\n\
             ld.global.nc.v4.f32 {%fh0, %fh1, %fh2, %fh3}, [%rd12];\n\
             add.rn.f32 %fa0, %fa0, %fb0; add.rn.f32 %fa1, %fa1, %fb1; add.rn.f32 %fa2, %fa2, %fb2; add.rn.f32 %fa3, %fa3, %fb3;\n\
             add.rn.f32 %fa0, %fa0, %fc0; add.rn.f32 %fa1, %fa1, %fc1; add.rn.f32 %fa2, %fa2, %fc2; add.rn.f32 %fa3, %fa3, %fc3;\n\
             add.rn.f32 %fa0, %fa0, %fd0; add.rn.f32 %fa1, %fa1, %fd1; add.rn.f32 %fa2, %fa2, %fd2; add.rn.f32 %fa3, %fa3, %fd3;\n\
             add.rn.f32 %fa0, %fa0, %fe0; add.rn.f32 %fa1, %fa1, %fe1; add.rn.f32 %fa2, %fa2, %fe2; add.rn.f32 %fa3, %fa3, %fe3;\n\
             add.rn.f32 %fa0, %fa0, %ff0; add.rn.f32 %fa1, %fa1, %ff1; add.rn.f32 %fa2, %fa2, %ff2; add.rn.f32 %fa3, %fa3, %ff3;\n\
             add.rn.f32 %fa0, %fa0, %fg0; add.rn.f32 %fa1, %fa1, %fg1; add.rn.f32 %fa2, %fa2, %fg2; add.rn.f32 %fa3, %fa3, %fg3;\n\
             add.rn.f32 %fa0, %fa0, %fh0; add.rn.f32 %fa1, %fa1, %fh1; add.rn.f32 %fa2, %fa2, %fh2; add.rn.f32 %fa3, %fa3, %fh3;\n\
             mul.wide.u32 %rd13, %r3, %r0; add.u64 %rd13, %rd13, %rd4; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd1, %rd13;\n\
             st.global.v4.f32 [%rd13], {%fa0, %fa1, %fa2, %fa3};\n\
         L_SM86R8V_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    out
}

pub fn build_sm86_fast30_ptx(_cc_major: u32, _cc_minor: u32) -> String {
    let body = build_body();
    let mut out = String::with_capacity(body.len() + 256);
    let _ = writeln!(out, ".version 8.0\n.target sm_80\n.address_size 64\n");
    out.push_str(&body);
    out
}
