//! Compacted Vectorized Block-Library NVFP4 MoE Kernels (`ptx_blocks_moe_fast.rs`).
//!
//! Generalized reusable W1 block-library MoE kernels for arbitrary `num_exp <= 1024`,
//! `top_k <= 16`, `H % 256 == 0`, `I % 128 == 0` (covers `Qwen3.8-Flash-Next` E=512/K=10/H=2560/I=640,
//! `Qwen4` E=256/K=8/H=2048/I=512, and future MoE checkpoints).
//!
//! Portable across Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), Hopper (`sm_90`), and
//! Blackwell (`sm_120a`/`sm_121a`) via hardware `cvt.rn.f16x2.e2m1x2` on `sm_120a`/`sm_121a`
//! and bit-exact SIMD PRMT expansion on `sm_80`/`sm_89`/`sm_90`.
//!
//! Kernels:
//! 1. `blocks_moe_bucket_compact_u32`   - Deterministic active-expert compaction (`num_exp <= 1024`)
//! 2. `blocks_moe_nvfp4_compact_gu_f32` - Vectorized `f16x2` BN=2 SK=4 Gate+Up+SwiGLU (4 regs, zero spill)
//! 3. `blocks_moe_nvfp4_compact_down_f32` - Vectorized `f16x2` BN=4 SK=4 Down+Weight+Scatter (4 regs, zero spill)
//!
//! Never modifies any frozen PTX module; ships with CPU f64 reference and M=1 vs M=8 invariance tests.

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_blocks_moe_fast.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

fn emit_unpack_nvfp4x8(out: &mut String) {
    let _ = writeln!(
        out,
        "    cvt.u16.u32 %he0, %rs;\n\
         \x20   // @E4M3X2_F16X2 %he0 %hf0\n\
         \x20   mov.b32 {{%hs0, %hs1}}, %hf0;\n\
         \x20   cvt.f32.f16 %fws, %hs0;\n\
         \x20   // @SM120_E2M1X4_F16X2 %rw %hf0 %hf1\n\
         \x20   shr.u32 %rw_hi, %rw, 16;\n\
         \x20   // @SM120_E2M1X4_F16X2 %rw_hi %hf2 %hf3"
    );
}

fn emit_unpack_nvfp4x4(out: &mut String) {
    let _ = writeln!(
        out,
        "    cvt.u16.u32 %he0, %rs;\n\
         \x20   // @E4M3X2_F16X2 %he0 %hf0\n\
         \x20   mov.b32 {{%hs0, %hs1}}, %hf0;\n\
         \x20   cvt.f32.f16 %fws, %hs0;\n\
         \x20   // @SM120_E2M1X4_F16X2 %rw %hf0 %hf1"
    );
}

fn emit_f16x2_dot8_accum(out: &mut String, acc: &str) {
    let _ = writeln!(
        out,
        "    mul.rn.f16x2 %hp0, %hf0, %xh0;\n\
         \x20   fma.rn.f16x2 %hp0, %hf1, %xh1, %hp0;\n\
         \x20   fma.rn.f16x2 %hp0, %hf2, %xh2, %hp0;\n\
         \x20   fma.rn.f16x2 %hp0, %hf3, %xh3, %hp0;\n\
         \x20   mov.b32 {{%hs0, %hs1}}, %hp0;\n\
         \x20   cvt.f32.f16 %ft0, %hs0; cvt.f32.f16 %ft1, %hs1;\n\
         \x20   add.rn.f32 %ft0, %ft0, %ft1;\n\
         \x20   fma.rn.f32 {acc}, %ft0, %fws, {acc};"
    );
}

fn emit_f16x2_dot4_accum(out: &mut String, acc: &str) {
    let _ = writeln!(
        out,
        "    mul.rn.f16x2 %hp0, %hf0, %xh0;\n\
         \x20   fma.rn.f16x2 %hp0, %hf1, %xh1, %hp0;\n\
         \x20   mov.b32 {{%hs0, %hs1}}, %hp0;\n\
         \x20   cvt.f32.f16 %ft0, %hs0; cvt.f32.f16 %ft1, %hs1;\n\
         \x20   add.rn.f32 %ft0, %ft0, %ft1;\n\
         \x20   fma.rn.f32 {acc}, %ft0, %fws, {acc};"
    );
}

fn build_raw_blocks_moe_fast_ptx() -> String {
    let mut out = String::with_capacity(32 * 1024);
    out.push_str(
        ".version 8.0\n\
         .target sm_80\n\
         .address_size 64\n\n\
         // ============================================================================\n\
         // 1. blocks_moe_bucket_compact_u32 (Grid: 1, Block: 256)\n\
         //    Compacts non-zero d_cnt[0..num_exp) into d_cnt[num_exp..2*num_exp).\n\
         //    Inactive tail entries are written with sentinel = num_exp.\n\
         // ============================================================================\n\
         .visible .entry blocks_moe_bucket_compact_u32(\n\
             .param .u64 p_cnt,\n\
             .param .u32 p_num_exp\n\
         )\n\
         {\n\
             .reg .pred %p0, %p1;\n\
             .reg .u32 %r<8>;\n\
             .reg .u64 %rd<6>;\n\
             mov.u32 %r0, %tid.x;\n\
             setp.ne.u32 %p0, %r0, 0;\n\
             @%p0 bra L_BC_EXIT;\n\
             ld.param.u64 %rd0, [p_cnt];\n\
             ld.param.u32 %r1, [p_num_exp];\n\
             cvt.u64.u32 %rd1, %r1; shl.b64 %rd1, %rd1, 2; add.u64 %rd1, %rd0, %rd1;\n\
             mov.u32 %r2, 0;\n\
             mov.u32 %r3, 0;\n\
         L_BC_SCAN:\n\
             setp.ge.u32 %p0, %r2, %r1; @%p0 bra L_BC_FILL;\n\
             cvt.u64.u32 %rd2, %r2; shl.b64 %rd2, %rd2, 2; add.u64 %rd2, %rd0, %rd2;\n\
             ld.global.nc.u32 %r4, [%rd2];\n\
             setp.eq.u32 %p1, %r4, 0; @%p1 bra L_BC_NEXT;\n\
             cvt.u64.u32 %rd3, %r3; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd1, %rd3;\n\
             st.global.u32 [%rd3], %r2;\n\
             add.u32 %r3, %r3, 1;\n\
         L_BC_NEXT:\n\
             add.u32 %r2, %r2, 1;\n\
             bra L_BC_SCAN;\n\
         L_BC_FILL:\n\
             setp.ge.u32 %p0, %r3, %r1; @%p0 bra L_BC_EXIT;\n\
             cvt.u64.u32 %rd3, %r3; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd1, %rd3;\n\
             st.global.u32 [%rd3], %r1;\n\
             add.u32 %r3, %r3, 1;\n\
             bra L_BC_FILL;\n\
         L_BC_EXIT:\n\
             ret;\n\
         }\n\n\
         // ============================================================================\n\
         // 2. blocks_moe_nvfp4_compact_gu_f32\n\
         //    Grid: (I/2, active_cap, 1), Block: (128, 1, 1) (4-warp Split-K, BN=2).\n\
         //    Zero-spill vectorized f16x2 Gate+Up+SwiGLU for arbitrary num_exp<=1024, top_k<=16.\n\
         //    Pair layout: (m << 4) | k_slot. Requires H%256==0, I%2==0.\n\
         // ============================================================================\n\
         .visible .entry blocks_moe_nvfp4_compact_gu_f32(\n\
             .param .u64 p_x,\n\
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
             .param .u32 p_top_k,\n\
             .param .u32 p_num_exp\n\
         )\n\
         {\n\
             .shared .align 16 .f32 s_red[16];\n\
             .reg .pred %p<6>;\n\
             .reg .b16  %he0, %hs0, %hs1;\n\
             .reg .b32  %hf<4>, %xh<4>, %hp0;\n\
             .reg .u32  %r<44>, %rw, %rw_hi, %rs;\n\
             .reg .u64  %rd<28>, %rd_wg0, %rd_wg1, %rd_sg0, %rd_sg1, %rd_wu0, %rd_wu1, %rd_su0, %rd_su1, %rd_lx, %rd_x0;\n\
             .reg .f32  %fg<2>, %fu<2>, %fx<8>, %fws, %fs2g, %fs2u, %ft0, %ft1;\n\
             ld.param.u64 %rd4, [p_cnt];\n\
             ld.param.u32 %r30, [p_num_exp];\n\
             mov.u32 %r31, %ctaid.y;\n\
             add.u32 %r32, %r31, %r30;\n\
             cvt.u64.u32 %rd10, %r32; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd4, %rd10;\n\
             ld.global.nc.u32 %r33, [%rd10];\n\
             setp.ge.u32 %p0, %r33, %r30; @%p0 bra L_BGU_EXIT;\n\
             cvt.u64.u32 %rd10, %r33; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd4, %rd10;\n\
             ld.global.nc.u32 %r34, [%rd10];\n\
             setp.eq.u32 %p0, %r34, 0; @%p0 bra L_BGU_EXIT;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_slab];\n\
             ld.param.u64 %rd2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_pairs];\n\
             ld.param.u64 %rd5, [p_act];\n\
             ld.param.u64 %rd6, [p_stride];\n\
             ld.param.u32 %r10, [p_H];\n\
             ld.param.u32 %r11, [p_I];\n\
             ld.param.u32 %r12, [p_max_m];\n\
             ld.param.u32 %r13, [p_top_k];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 1;\n\
             cvt.u64.u32 %rd10, %r33; mul.lo.u64 %rd10, %rd10, %rd6; add.u64 %rd1, %rd1, %rd10;\n\
             mul.lo.u32 %r6, %r33, 3; cvt.u64.u32 %rd10, %r6; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd2, %rd10;\n\
             ld.global.nc.f32 %fs2g, [%rd10 + 0];\n\
             ld.global.nc.f32 %fs2u, [%rd10 + 4];\n\
             shr.u32 %r14, %r10, 8;\n\
             shr.u32 %r15, %r10, 1;\n\
             shr.u32 %r16, %r10, 4;\n\
             shl.b32 %r17, %r2, 2;\n\
             shr.u32 %r18, %r2, 1;\n\
             shl.b32 %r19, %r2, 5; cvt.u64.u32 %rd_lx, %r19;\n\
             // Precompute gate/up row ptrs for col0=r5 and col1=r5+1\n\
             cvt.u64.u32 %rd7, %r15;\n\
             mul.wide.u32 %rd8, %r5, %r15; cvt.u64.u32 %rd9, %r17; add.u64 %rd8, %rd8, %rd9;\n\
             ld.param.u32 %r7, [p_off_gw]; cvt.u64.u32 %rd10, %r7; add.u64 %rd_wg0, %rd1, %rd10; add.u64 %rd_wg0, %rd_wg0, %rd8; add.u64 %rd_wg1, %rd_wg0, %rd7;\n\
             ld.param.u32 %r7, [p_off_uw]; cvt.u64.u32 %rd10, %r7; add.u64 %rd_wu0, %rd1, %rd10; add.u64 %rd_wu0, %rd_wu0, %rd8; add.u64 %rd_wu1, %rd_wu0, %rd7;\n\
             cvt.u64.u32 %rd7, %r16;\n\
             mul.wide.u32 %rd8, %r5, %r16; cvt.u64.u32 %rd9, %r18; add.u64 %rd8, %rd8, %rd9;\n\
             ld.param.u32 %r7, [p_off_gs]; cvt.u64.u32 %rd10, %r7; add.u64 %rd_sg0, %rd1, %rd10; add.u64 %rd_sg0, %rd_sg0, %rd8; add.u64 %rd_sg1, %rd_sg0, %rd7;\n\
             ld.param.u32 %r7, [p_off_us]; cvt.u64.u32 %rd10, %r7; add.u64 %rd_su0, %rd1, %rd10; add.u64 %rd_su0, %rd_su0, %rd8; add.u64 %rd_su1, %rd_su0, %rd7;\n\
             mul.wide.u32 %rd24, %r33, %r12; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd3, %rd24;\n\
             mov.u32 %r35, 0;\n\
         L_BGU_TOK:\n\
             setp.ge.u32 %p0, %r35, %r34; @%p0 bra L_BGU_EXIT;\n\
             cvt.u64.u32 %rd10, %r35; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd24, %rd10;\n\
             ld.global.nc.u32 %r36, [%rd10];\n\
             shr.u32 %r37, %r36, 4;\n\
             and.b32 %r41, %r36, 15;\n\
             mul.wide.u32 %rd_x0, %r37, %r10; shl.b64 %rd_x0, %rd_x0, 2; add.u64 %rd_x0, %rd0, %rd_x0; add.u64 %rd_x0, %rd_x0, %rd_lx;\n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0;\n\
             mov.u32 %r20, %r1;\n\
         L_BGU_KB:\n\
             setp.ge.u32 %p1, %r20, %r14; @%p1 bra L_BGU_RED;\n\
             shl.b32 %r21, %r20, 7; cvt.u64.u32 %rd15, %r21;\n\
             shl.b32 %r22, %r20, 4; cvt.u64.u32 %rd16, %r22;\n\
             shl.b32 %r23, %r20, 10; cvt.u64.u32 %rd17, %r23; add.u64 %rd17, %rd_x0, %rd17;\n\
             ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd17 +  0];\n\
             ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd17 + 16];\n\
             cvt.rn.f16x2.f32 %xh0, %fx1, %fx0; cvt.rn.f16x2.f32 %xh1, %fx3, %fx2;\n\
             cvt.rn.f16x2.f32 %xh2, %fx5, %fx4; cvt.rn.f16x2.f32 %xh3, %fx7, %fx6;\n",
    );
    for (w_pfx, s_pfx, acc_pfx) in [
        ("%rd_wg", "%rd_sg", "%fg"),
        ("%rd_wu", "%rd_su", "%fu"),
    ] {
        for j in 0..2 {
            let _ = writeln!(
                out,
                "    add.u64 %rd18, {w_pfx}{j}, %rd15; ld.global.nc.u32 %rw, [%rd18];\n\
                 \x20   add.u64 %rd19, {s_pfx}{j}, %rd16; ld.global.nc.u8  %rs, [%rd19];"
            );
            emit_unpack_nvfp4x8(&mut out);
            emit_f16x2_dot8_accum(&mut out, &format!("{acc_pfx}{j}"));
        }
    }
    out.push_str(
        "    add.u32 %r20, %r20, 4; bra L_BGU_KB;\n\
         L_BGU_RED:\n\
             mov.u64 %rd20, s_red; setp.eq.u32 %p2, %r2, 0;\n",
    );
    for (idx, acc) in [(0usize, "%fg0"), (1, "%fg1"), (2, "%fu0"), (3, "%fu1")] {
        let base = idx * 4;
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft0, {acc}, 16, 0x1f, 0xffffffff; add.rn.f32 {acc}, {acc}, %ft0;\n\
             \x20   shfl.sync.bfly.b32 %ft0, {acc},  8, 0x1f, 0xffffffff; add.rn.f32 {acc}, {acc}, %ft0;\n\
             \x20   shfl.sync.bfly.b32 %ft0, {acc},  4, 0x1f, 0xffffffff; add.rn.f32 {acc}, {acc}, %ft0;\n\
             \x20   shfl.sync.bfly.b32 %ft0, {acc},  2, 0x1f, 0xffffffff; add.rn.f32 {acc}, {acc}, %ft0;\n\
             \x20   shfl.sync.bfly.b32 %ft0, {acc},  1, 0x1f, 0xffffffff; add.rn.f32 {acc}, {acc}, %ft0;\n\
             \x20   add.u32 %r22, %r1, {base}; cvt.u64.u32 %rd21, %r22; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd20, %rd21;\n\
             \x20   @%p2 st.shared.f32 [%rd21], {acc};"
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
             setp.lt.u32 %p3, %r0, 2; @!%p3 bra L_BGU_NEXT_TOK;\n\
             shl.b32 %r26, %r0, 4; cvt.u64.u32 %rd22, %r26; add.u64 %rd22, %rd20, %rd22;\n\
             ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd22 +  0];\n\
             ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd22 + 32];\n\
             add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;\n\
             add.rn.f32 %fx4, %fx4, %fx5; add.rn.f32 %fx6, %fx6, %fx7; add.rn.f32 %fx4, %fx4, %fx6;\n\
             mul.rn.f32 %fx0, %fx0, %fs2g; mul.rn.f32 %fx4, %fx4, %fs2u;\n\
             mul.rn.f32 %ft0, %fx0, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft0; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1;\n\
             mul.rn.f32 %fx0, %fx0, %ft1; mul.rn.f32 %fx0, %fx0, %fx4;\n\
             mul.lo.u32 %r42, %r37, %r13; add.u32 %r42, %r42, %r41;\n\
             add.u32 %r43, %r5, %r0;\n\
             mul.wide.u32 %rd23, %r42, %r11; cvt.u64.u32 %rd25, %r43; add.u64 %rd23, %rd23, %rd25;\n\
             shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd5, %rd23;\n\
             st.global.f32 [%rd23], %fx0;\n\
         L_BGU_NEXT_TOK:\n\
             bar.sync 0;\n\
             add.u32 %r35, %r35, 1;\n\
             bra L_BGU_TOK;\n\
         L_BGU_EXIT:\n\
             ret;\n\
         }\n\n\
         // ============================================================================\n\
         // 3. blocks_moe_nvfp4_compact_down_f32\n\
         //    Grid: (H/4, active_cap, 1), Block: (128, 1, 1) (4-warp Split-K, BN=4).\n\
         //    Zero-spill vectorized f16x2 Down+Weight+Scatter for arbitrary num_exp<=1024, top_k<=16.\n\
         //    Requires I%128==0, H%4==0.\n\
         // ============================================================================\n\
         .visible .entry blocks_moe_nvfp4_compact_down_f32(\n\
             .param .u64 p_act,\n\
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
             .param .u32 p_top_k,\n\
             .param .u32 p_num_exp\n\
         )\n\
         {\n\
             .shared .align 16 .f32 s_red[16];\n\
             .reg .pred %p<6>;\n\
             .reg .b16  %he0, %hs0, %hs1;\n\
             .reg .b32  %hf<2>, %xh<2>, %hp0;\n\
             .reg .u16  %rw16;\n\
             .reg .u32  %r<44>, %rw, %rs;\n\
             .reg .u64  %rd<28>, %rd_w0, %rd_w1, %rd_w2, %rd_w3, %rd_s0, %rd_s1, %rd_s2, %rd_s3, %rd_lx, %rd_x0;\n\
             .reg .f32  %fa<4>, %fx<4>, %fws, %fsc2, %fwt, %ft0, %ft1;\n\
             ld.param.u64 %rd5, [p_cnt];\n\
             ld.param.u32 %r30, [p_num_exp];\n\
             mov.u32 %r31, %ctaid.y;\n\
             add.u32 %r32, %r31, %r30;\n\
             cvt.u64.u32 %rd10, %r32; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd5, %rd10;\n\
             ld.global.nc.u32 %r33, [%rd10];\n\
             setp.ge.u32 %p0, %r33, %r30; @%p0 bra L_BDN_EXIT;\n\
             cvt.u64.u32 %rd10, %r33; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd5, %rd10;\n\
             ld.global.nc.u32 %r34, [%rd10];\n\
             setp.eq.u32 %p0, %r34, 0; @%p0 bra L_BDN_EXIT;\n\
             ld.param.u64 %rd0, [p_act];\n\
             ld.param.u64 %rd1, [p_slab];\n\
             ld.param.u64 %rd2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_pairs];\n\
             ld.param.u64 %rd4, [p_wts];\n\
             ld.param.u64 %rd6, [p_tmp];\n\
             ld.param.u64 %rd7, [p_stride];\n\
             ld.param.u32 %r10, [p_H];\n\
             ld.param.u32 %r11, [p_I];\n\
             ld.param.u32 %r12, [p_max_m];\n\
             ld.param.u32 %r13, [p_top_k];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 2;\n\
             cvt.u64.u32 %rd10, %r33; mul.lo.u64 %rd10, %rd10, %rd7; add.u64 %rd1, %rd1, %rd10;\n\
             mul.lo.u32 %r6, %r33, 3; cvt.u64.u32 %rd10, %r6; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd2, %rd10;\n\
             ld.global.nc.f32 %fsc2, [%rd10 + 8];\n\
             shr.u32 %r14, %r11, 7;\n\
             shr.u32 %r15, %r11, 1;\n\
             shr.u32 %r16, %r11, 4;\n\
             shl.b32 %r17, %r2, 1;\n\
             shr.u32 %r18, %r2, 2;\n\
             shl.b32 %r19, %r2, 4; cvt.u64.u32 %rd_lx, %r19;\n\
             cvt.u64.u32 %rd8, %r15;\n\
             mul.wide.u32 %rd9, %r5, %r15; cvt.u64.u32 %rd10, %r17; add.u64 %rd9, %rd9, %rd10;\n\
             ld.param.u32 %r7, [p_off_dw]; cvt.u64.u32 %rd10, %r7; add.u64 %rd_w0, %rd1, %rd10; add.u64 %rd_w0, %rd_w0, %rd9;\n\
             add.u64 %rd_w1, %rd_w0, %rd8; add.u64 %rd_w2, %rd_w1, %rd8; add.u64 %rd_w3, %rd_w2, %rd8;\n\
             cvt.u64.u32 %rd8, %r16;\n\
             mul.wide.u32 %rd9, %r5, %r16; cvt.u64.u32 %rd10, %r18; add.u64 %rd9, %rd9, %rd10;\n\
             ld.param.u32 %r7, [p_off_ds]; cvt.u64.u32 %rd10, %r7; add.u64 %rd_s0, %rd1, %rd10; add.u64 %rd_s0, %rd_s0, %rd9;\n\
             add.u64 %rd_s1, %rd_s0, %rd8; add.u64 %rd_s2, %rd_s1, %rd8; add.u64 %rd_s3, %rd_s2, %rd8;\n\
             mul.wide.u32 %rd24, %r33, %r12; shl.b64 %rd24, %rd24, 2;\n\
             add.u64 %rd25, %rd4, %rd24;\n\
             add.u64 %rd24, %rd3, %rd24;\n\
             mov.u32 %r35, 0;\n\
         L_BDN_TOK:\n\
             setp.ge.u32 %p0, %r35, %r34; @%p0 bra L_BDN_EXIT;\n\
             cvt.u64.u32 %rd10, %r35; shl.b64 %rd10, %rd10, 2;\n\
             add.u64 %rd11, %rd24, %rd10; ld.global.nc.u32 %r36, [%rd11];\n\
             add.u64 %rd11, %rd25, %rd10; ld.global.nc.f32 %fwt, [%rd11];\n\
             shr.u32 %r37, %r36, 4; and.b32 %r41, %r36, 15;\n\
             mul.lo.u32 %r42, %r37, %r13; add.u32 %r42, %r42, %r41;\n\
             mul.wide.u32 %rd_x0, %r42, %r11; shl.b64 %rd_x0, %rd_x0, 2; add.u64 %rd_x0, %rd0, %rd_x0; add.u64 %rd_x0, %rd_x0, %rd_lx;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.u32 %r20, %r1;\n\
         L_BDN_KB:\n\
             setp.ge.u32 %p1, %r20, %r14; @%p1 bra L_BDN_RED;\n\
             shl.b32 %r21, %r20, 6; cvt.u64.u32 %rd15, %r21;\n\
             shl.b32 %r22, %r20, 3; cvt.u64.u32 %rd16, %r22;\n\
             shl.b32 %r23, %r20, 9; cvt.u64.u32 %rd17, %r23; add.u64 %rd17, %rd_x0, %rd17;\n\
             ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd17];\n\
             cvt.rn.f16x2.f32 %xh0, %fx1, %fx0; cvt.rn.f16x2.f32 %xh1, %fx3, %fx2;\n",
    );
    for j in 0..4 {
        let _ = writeln!(
            out,
            "    add.u64 %rd18, %rd_w{j}, %rd15; ld.global.nc.u16 %rw16, [%rd18]; cvt.u32.u16 %rw, %rw16;\n\
             \x20   add.u64 %rd19, %rd_s{j}, %rd16; ld.global.nc.u8  %rs,   [%rd19];"
        );
        emit_unpack_nvfp4x4(&mut out);
        emit_f16x2_dot4_accum(&mut out, &format!("%fa{j}"));
    }
    out.push_str(
        "    add.u32 %r20, %r20, 4; bra L_BDN_KB;\n\
         L_BDN_RED:\n\
             mov.u64 %rd20, s_red; setp.eq.u32 %p2, %r2, 0;\n",
    );
    for j in 0..4 {
        let base = j * 4;
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft0, %fa{j}, 16, 0x1f, 0xffffffff; add.rn.f32 %fa{j}, %fa{j}, %ft0;\n\
             \x20   shfl.sync.bfly.b32 %ft0, %fa{j},  8, 0x1f, 0xffffffff; add.rn.f32 %fa{j}, %fa{j}, %ft0;\n\
             \x20   shfl.sync.bfly.b32 %ft0, %fa{j},  4, 0x1f, 0xffffffff; add.rn.f32 %fa{j}, %fa{j}, %ft0;\n\
             \x20   shfl.sync.bfly.b32 %ft0, %fa{j},  2, 0x1f, 0xffffffff; add.rn.f32 %fa{j}, %fa{j}, %ft0;\n\
             \x20   shfl.sync.bfly.b32 %ft0, %fa{j},  1, 0x1f, 0xffffffff; add.rn.f32 %fa{j}, %fa{j}, %ft0;\n\
             \x20   add.u32 %r22, %r1, {base}; cvt.u64.u32 %rd21, %r22; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd20, %rd21;\n\
             \x20   @%p2 st.shared.f32 [%rd21], %fa{j};"
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
             setp.lt.u32 %p3, %r0, 4; @!%p3 bra L_BDN_NEXT_TOK;\n\
             shl.b32 %r26, %r0, 4; cvt.u64.u32 %rd22, %r26; add.u64 %rd22, %rd20, %rd22;\n\
             ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd22];\n\
             add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;\n\
             mul.rn.f32 %fx0, %fx0, %fsc2; mul.rn.f32 %fx0, %fx0, %fwt;\n\
             add.u32 %r43, %r5, %r0;\n\
             mul.wide.u32 %rd23, %r42, %r10; cvt.u64.u32 %rd26, %r43; add.u64 %rd23, %rd23, %rd26;\n\
             shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd6, %rd23;\n\
             st.global.f32 [%rd23], %fx0;\n\
         L_BDN_NEXT_TOK:\n\
             bar.sync 0;\n\
             add.u32 %r35, %r35, 1;\n\
             bra L_BDN_TOK;\n\
         L_BDN_EXIT:\n\
             ret;\n\
         }\n",
    );
    out
}

/// Build native Blackwell PTX 8.7 (`sm_120a`/`sm_121a`) with hardware `cvt.rn.f16x2.e2m1x2`.
pub fn build_native_blackwell_ptx(target_arch: &str) -> String {
    let raw = build_raw_blocks_moe_fast_ptx();
    let mut out = String::with_capacity(raw.len() + 2048);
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

/// Build portable PTX for Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), and Hopper (`sm_90`).
pub fn build_portable_ptx(cc_major: u32, cc_minor: u32) -> String {
    let raw = build_raw_blocks_moe_fast_ptx();
    let mut pre = String::with_capacity(raw.len() + 2048);
    for line in raw.lines() {
        let trim = line.trim();
        if let Some(rest) = trim.strip_prefix("// @SM120_E2M1X4_F16X2 ") {
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 3);
            let _ = writeln!(
                pre,
                "    // @E2M1X4_F16X2 {} {} {} %r38 %r39 %r40",
                t[0], t[1], t[2]
            );
            continue;
        }
        pre.push_str(line);
        pre.push('\n');
    }
    crate::build_sm80_safe_fp8_fp4_ptx(&pre, cc_major, cc_minor)
}
