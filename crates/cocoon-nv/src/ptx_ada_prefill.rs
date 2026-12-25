//! High-Throughput `BM=32` Placement-Invariant NVFP4 MoE Prefill Kernels (`ptx_ada_prefill.rs`).
//!
//! Brand-new PTX module (never loaded on Hopper `use_hopper_wgmma`; leaves every frozen
//! PTX module hash and H200 `Qwen4` 0-ULP numerics untouched).
//!
//! Targets Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), and Blackwell (`sm_120`/`sm_121`):
//! 1. `q4_nvfp4_moe_prefill_bm32_gu`   - Compact active-expert `BM=32 x BN=16` fused Gate+Up+SwiGLU
//! 2. `q4_nvfp4_moe_prefill_bm32_down` - Compact active-expert `BM=32 x BN=16` Down+Weight+Scatter
//!
//! Both kernels amortize every NVFP4 weight tile load + E2M1/E4M3 dequantization across up to 4
//! `m16n8k16` token sub-tiles (`BM=32` vs `BM=8` in `q4_nvfp4_moe_compact_tc_*` -> up to 4x fewer
//! DRAM expert weight reads and 4x higher Tensor Core arithmetic intensity during prefill), skip
//! empty sub-tiles via `@%pt1/@%pt2/@%pt3` predicates for zero wasted compute on small buckets,
//! support dual-mode addressing (`p_stride != 0` contiguous VRAM slab OR `p_stride == 0` indirect
//! `d_exp_ptrs[e]` for 3-tier mapped placement), and preserve exact `0-ULP` bit-identity with
//! `q4_nvfp4_moe_compact_tc_{gu,down}` and `q4_nvfp4_moe_tasks_tc_{gu,down}` across `M=1..=512`
//! and across placement budgets.

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_ada_prefill.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

fn emit_bm32_gu_ptx(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 1. q4_nvfp4_moe_prefill_bm32_gu (BM=32 x BN=16 BK=128 NVFP4 TC Gate+Up+SwiGLU)\n\
         //    Grid: (I/16, min(m*8, 256), 1), Block: (128, 1, 1).\n\
         //    0-ULP bit-identical to q4_nvfp4_moe_compact_tc_gu; dual-mode slab / d_exp_ptrs.\n\
         // ============================================================================\n\
         .visible .entry q4_nvfp4_moe_prefill_bm32_gu(\n\
             .param .u64 p_x,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_exp_ptrs,\n\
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
         {\n\
             .shared .align 8  .u64 s_xptr[32];\n\
             .shared .align 16 .b8  s_x[34816];\n\
             .shared .align 16 .b8  s_w[5120];\n\
             .shared .align 16 .b8  s_s[512];\n\
             .reg .pred %p<12>, %pt<4>;\n\
             .reg .u32 %r<46>;\n\
             .reg .u64 %rd<38>;\n\
             .reg .f32 %fg<16>, %fu<16>, %ft<20>, %f24, %f25, %f26, %f27;\n\
             .reg .b16 %he0;\n\
             .reg .b32 %ma<4>, %mb<2>, %sc<3>, %hx<2>;\n\
         \n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_slab];\n\
             ld.param.u64 %rd2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_bucket_pairs];\n\
             ld.param.u64 %rd4, [p_bucket_cnt];\n\
             ld.param.u64 %rd5, [p_act_out];\n\
             ld.param.u64 %rd6, [p_stride];\n\
             ld.param.u32 %r10, [p_off_gw];\n\
             ld.param.u32 %r11, [p_off_gs];\n\
             ld.param.u32 %r12, [p_off_uw];\n\
             ld.param.u32 %r13, [p_off_us];\n\
             ld.param.u32 %r14, [p_H];\n\
             ld.param.u32 %r15, [p_I];\n\
             ld.param.u32 %r16, [p_max_m];\n\
         \n\
             // Active expert id from bucket_cnt[256 + ctaid.y]\n\
             mov.u32 %r41, %ctaid.y;\n\
             add.u32 %r42, %r41, 256;\n\
             cvt.u64.u32 %rd7, %r42; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;\n\
             ld.global.nc.u32 %r5, [%rd7];\n\
             setp.eq.u32 %p0, %r5, 0xffffffff;\n\
             @%p0 bra L_B32GU_EXIT;\n\
         \n\
             cvt.u64.u32 %rd7, %r5; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;\n\
             ld.global.nc.u32 %r17, [%rd7];\n\
             setp.eq.u32 %p0, %r17, 0;\n\
             @%p0 bra L_B32GU_EXIT;\n\
         \n\
             mul.lo.u32 %r19, %r5, 3; cvt.u64.u32 %rd7, %r19; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd2, %rd7;\n\
             ld.global.nc.f32 %f24, [%rd7 + 0];\n\
             ld.global.nc.f32 %f25, [%rd7 + 4];\n\
         \n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2;\n\
             and.b32 %r4, %r2, 3;\n\
             shl.b32 %r18, %r4, 1;\n\
         \n\
             mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 4;\n\
             add.u32 %r7, %r6, %r3;\n\
         \n\
             // Dual-mode expert base pointer: p_stride != 0 -> slab + e*stride; p_stride == 0 -> d_exp_ptrs[e]\n\
             setp.eq.u64 %p0, %rd6, 0;\n\
             @%p0 bra L_B32GU_PTRTBL;\n\
             cvt.u64.u32 %rd7, %r5; mul.lo.u64 %rd7, %rd7, %rd6; add.u64 %rd7, %rd1, %rd7;\n\
             bra L_B32GU_BASE_OK;\n\
         L_B32GU_PTRTBL:\n\
             ld.param.u64 %rd8, [p_exp_ptrs];\n\
             cvt.u64.u32 %rd7, %r5; shl.b64 %rd7, %rd7, 3; add.u64 %rd8, %rd8, %rd7;\n\
             ld.global.nc.u64 %rd7, [%rd8];\n\
         L_B32GU_BASE_OK:\n\
             shr.u32 %r9,  %r14, 1;\n\
             shr.u32 %r8,  %r14, 4;\n\
             shr.u32 %r19, %r14, 7;\n\
         \n\
             shl.b32 %r35, %r4, 4;\n\
             cvt.u64.u32 %rd8, %r35;\n\
             mul.wide.u32 %rd9, %r7, %r9; add.u64 %rd9, %rd9, %rd8;\n\
             cvt.u64.u32 %rd10, %r10; add.u64 %rd10, %rd7, %rd10; add.u64 %rd10, %rd10, %rd9;\n\
             cvt.u64.u32 %rd12, %r12; add.u64 %rd12, %rd7, %rd12; add.u64 %rd12, %rd12, %rd9;\n\
             cvt.u64.u32 %rd11, %r14; shl.b64 %rd11, %rd11, 2;\n\
         \n\
             setp.lt.u32 %p9, %r2, 16;\n\
             add.u32 %r36, %r6, %r2;\n\
             mul.wide.u32 %rd8, %r36, %r8;\n\
             cvt.u64.u32 %rd14, %r11; add.u64 %rd14, %rd7, %rd14; add.u64 %rd14, %rd14, %rd8;\n\
             cvt.u64.u32 %rd16, %r13; add.u64 %rd16, %rd7, %rd16; add.u64 %rd16, %rd16, %rd8;\n\
         \n\
             mul.wide.u32 %rd18, %r5, %r16; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd3, %rd18;\n\
         \n\
             // Per-warp s_x slice: 8704 B (4 tiles x 8 tokens x 272 B)\n\
             mov.u64 %rd28, s_x;\n\
             mul.lo.u32 %r21, %r1, 8704;\n\
             shl.b32 %r22, %r2, 3; add.u32 %r22, %r21, %r22;\n\
             cvt.u64.u32 %rd29, %r22; add.u64 %rd29, %rd28, %rd29;\n\
             mul.lo.u32 %r22, %r3, 272; add.u32 %r22, %r21, %r22; shl.b32 %r24, %r4, 2; add.u32 %r22, %r22, %r24;\n\
             cvt.u64.u32 %rd30, %r22; add.u64 %rd30, %rd28, %rd30;\n\
         \n\
             mov.u64 %rd31, s_w;\n\
             mul.lo.u32 %r21, %r1, 1280;\n\
             mul.lo.u32 %r22, %r3, 80; add.u32 %r22, %r21, %r22;\n\
             add.u32 %r24, %r22, %r35; cvt.u64.u32 %rd32, %r24; add.u64 %rd32, %rd31, %rd32;\n\
             add.u32 %r24, %r22, %r4;  cvt.u64.u32 %rd33, %r24; add.u64 %rd33, %rd31, %rd33;\n\
         \n\
             mov.u64 %rd34, s_s;\n\
             shl.b32 %r21, %r1, 7;\n\
             shl.b32 %r22, %r2, 3; add.u32 %r22, %r21, %r22;\n\
             cvt.u64.u32 %rd35, %r22; add.u64 %rd35, %rd34, %rd35;\n\
             shl.b32 %r22, %r3, 3; add.u32 %r22, %r21, %r22;\n\
             cvt.u64.u32 %rd36, %r22; add.u64 %rd36, %rd34, %rd36;\n\
         \n\
             setp.lt.u32 %p8, %r0, 32;\n\
             mov.u32 %r20, 0;\n\
         L_B32GU_T0:\n\
             setp.ge.u32 %p1, %r20, %r17;\n\
             @%p1 bra L_B32GU_EXIT;\n\
         \n\
             // Compute active sub-tile predicates and row load count (8/16/24/32)\n\
             sub.u32 %r43, %r17, %r20;\n\
             setp.gt.u32 %pt1, %r43, 8;\n\
             setp.gt.u32 %pt2, %r43, 16;\n\
             setp.gt.u32 %pt3, %r43, 24;\n\
             mov.u32 %r44, 8;\n\
             @%pt1 mov.u32 %r44, 16;\n\
             @%pt2 mov.u32 %r44, 24;\n\
             @%pt3 mov.u32 %r44, 32;\n\
         \n\
             @!%p8 bra L_B32GU_XP_SYNC;\n\
             add.u32 %r21, %r20, %r0;\n\
             setp.lt.u32 %p2, %r21, %r17;\n\
             mov.u64 %rd19, 0;\n\
             @!%p2 bra L_B32GU_XP_ST;\n\
             cvt.u64.u32 %rd20, %r21; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd18, %rd20;\n\
             ld.global.nc.u32 %r22, [%rd20];\n\
             shr.u32 %r22, %r22, 3;\n\
             mul.wide.u32 %rd19, %r22, %r14; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd0, %rd19;\n\
         L_B32GU_XP_ST:\n\
             mov.u64 %rd20, s_xptr; cvt.u64.u32 %rd21, %r0; shl.b64 %rd21, %rd21, 3; add.u64 %rd20, %rd20, %rd21;\n\
             st.shared.u64 [%rd20], %rd19;\n\
         L_B32GU_XP_SYNC:\n\
             bar.sync 0;\n\n",
    );
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fg{i}, 0.0; mov.f32 %fu{i}, 0.0;");
    }
    out.push_str(
        "    mov.u32 %r23, %r1;\n\
         L_B32GU_BLK:\n\
             setp.ge.u32 %p3, %r23, %r19;\n\
             @%p3 bra L_B32GU_RED;\n\
         \n\
             shl.b32 %r24, %r23, 7;\n\
             shl.b32 %r25, %r2, 2; add.u32 %r25, %r24, %r25;\n\
             cvt.u64.u32 %rd20, %r25; shl.b64 %rd20, %rd20, 2;\n\
             mov.u64 %rd21, s_xptr;\n\
             mov.u64 %rd22, %rd29;\n\
             mov.u32 %r25, 0;\n\
         L_B32GU_LDX:\n\
             ld.shared.u64 %rd19, [%rd21];\n\
             setp.ne.u64 %p2, %rd19, 0;\n\
             mov.f32 %ft16, 0.0; mov.f32 %ft17, 0.0; mov.f32 %ft18, 0.0; mov.f32 %ft19, 0.0;\n\
             @!%p2 bra L_B32GU_LDX_ST;\n\
             add.u64 %rd23, %rd19, %rd20;\n\
             ld.global.nc.v4.f32 {%ft16, %ft17, %ft18, %ft19}, [%rd23];\n\
         L_B32GU_LDX_ST:\n\
             cvt.rn.f16x2.f32 %hx0, %ft17, %ft16;\n\
             cvt.rn.f16x2.f32 %hx1, %ft19, %ft18;\n\
             st.shared.v2.b32 [%rd22], {%hx0, %hx1};\n\
             add.u64 %rd21, %rd21, 8;\n\
             add.u64 %rd22, %rd22, 272;\n\
             add.u32 %r25, %r25, 1;\n\
             setp.lt.u32 %p4, %r25, %r44;\n\
             @%p4 bra L_B32GU_LDX;\n\
         \n\
             // Gate weights + scales (loaded ONCE for up to 32 tokens!)\n\
             shl.b32 %r25, %r23, 6; cvt.u64.u32 %rd13, %r25;\n\
             shl.b32 %r25, %r23, 3; cvt.u64.u32 %rd15, %r25;\n\
             add.u64 %rd20, %rd10, %rd13;\n\
             ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20]; st.shared.v4.u32 [%rd32 +   0], {%r37, %r38, %r39, %r40};\n\
             add.u64 %rd20, %rd20, %rd11;\n\
             ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20]; st.shared.v4.u32 [%rd32 + 640], {%r37, %r38, %r39, %r40};\n\
             @!%p9 bra L_B32GU_WS_G;\n\
             add.u64 %rd21, %rd14, %rd15; ld.global.nc.u64 %rd37, [%rd21]; st.shared.u64 [%rd35], %rd37;\n\
         L_B32GU_WS_G:\n\
             bar.warp.sync 0xffffffff;\n\
         \n\
             mov.u64 %rd20, %rd33;\n\
             mov.u64 %rd21, %rd36;\n\
             mov.u64 %rd22, %rd30;\n\
             mov.u32 %r25, 0;\n\
         L_B32GU_SUB_G:\n\
             ld.shared.u8 %r26, [%rd21 +  0]; ld.shared.u8 %r27, [%rd21 + 64];\n\
             shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27; cvt.u16.u32 %he0, %r26;\n\
             // @E4M3X2_F16X2 %he0 %sc0\n\
             prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;\n\
             ld.shared.u8 %r26, [%rd20 +   0]; ld.shared.u8 %r27, [%rd20 +   4];\n\
             shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27;\n\
             // @E2M1X4_F16X2 %r26 %ma0 %ma2 %r28 %r29 %r30\n\
             mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;\n\
             ld.shared.u8 %r26, [%rd20 + 640]; ld.shared.u8 %r27, [%rd20 + 644];\n\
             shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27;\n\
             // @E2M1X4_F16X2 %r26 %ma1 %ma3 %r28 %r29 %r30\n\
             mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;\n\
             ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];\n\
             mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fg0, %fg1, %fg2, %fg3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fg0, %fg1, %fg2, %fg3};\n\
             @!%pt1 bra L_B32GU_G_DONE;\n\
             ld.shared.b32 %mb0, [%rd22 + 2176]; ld.shared.b32 %mb1, [%rd22 + 2192];\n\
             mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fg4, %fg5, %fg6, %fg7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fg4, %fg5, %fg6, %fg7};\n\
             @!%pt2 bra L_B32GU_G_DONE;\n\
             ld.shared.b32 %mb0, [%rd22 + 4352]; ld.shared.b32 %mb1, [%rd22 + 4368];\n\
             mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fg8, %fg9, %fg10, %fg11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fg8, %fg9, %fg10, %fg11};\n\
             @!%pt3 bra L_B32GU_G_DONE;\n\
             ld.shared.b32 %mb0, [%rd22 + 6528]; ld.shared.b32 %mb1, [%rd22 + 6544];\n\
             mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fg12, %fg13, %fg14, %fg15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fg12, %fg13, %fg14, %fg15};\n\
         L_B32GU_G_DONE:\n\
             add.u64 %rd20, %rd20, 8; add.u64 %rd21, %rd21, 1; add.u64 %rd22, %rd22, 32;\n\
             add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 8; @%p4 bra L_B32GU_SUB_G;\n\
             bar.warp.sync 0xffffffff;\n\
         \n\
             // Up weights + scales (loaded ONCE for up to 32 tokens!)\n\
             add.u64 %rd20, %rd12, %rd13;\n\
             ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20]; st.shared.v4.u32 [%rd32 +   0], {%r37, %r38, %r39, %r40};\n\
             add.u64 %rd20, %rd20, %rd11;\n\
             ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20]; st.shared.v4.u32 [%rd32 + 640], {%r37, %r38, %r39, %r40};\n\
             @!%p9 bra L_B32GU_WS_U;\n\
             add.u64 %rd21, %rd16, %rd15; ld.global.nc.u64 %rd37, [%rd21]; st.shared.u64 [%rd35], %rd37;\n\
         L_B32GU_WS_U:\n\
             bar.warp.sync 0xffffffff;\n\
         \n\
             mov.u64 %rd20, %rd33;\n\
             mov.u64 %rd21, %rd36;\n\
             mov.u64 %rd22, %rd30;\n\
             mov.u32 %r25, 0;\n\
         L_B32GU_SUB_U:\n\
             ld.shared.u8 %r26, [%rd21 +  0]; ld.shared.u8 %r27, [%rd21 + 64];\n\
             shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27; cvt.u16.u32 %he0, %r26;\n\
             // @E4M3X2_F16X2 %he0 %sc0\n\
             prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;\n\
             ld.shared.u8 %r26, [%rd20 +   0]; ld.shared.u8 %r27, [%rd20 +   4];\n\
             shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27;\n\
             // @E2M1X4_F16X2 %r26 %ma0 %ma2 %r28 %r29 %r30\n\
             mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;\n\
             ld.shared.u8 %r26, [%rd20 + 640]; ld.shared.u8 %r27, [%rd20 + 644];\n\
             shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27;\n\
             // @E2M1X4_F16X2 %r26 %ma1 %ma3 %r28 %r29 %r30\n\
             mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;\n\
             ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];\n\
             mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fu0, %fu1, %fu2, %fu3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fu0, %fu1, %fu2, %fu3};\n\
             @!%pt1 bra L_B32GU_U_DONE;\n\
             ld.shared.b32 %mb0, [%rd22 + 2176]; ld.shared.b32 %mb1, [%rd22 + 2192];\n\
             mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fu4, %fu5, %fu6, %fu7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fu4, %fu5, %fu6, %fu7};\n\
             @!%pt2 bra L_B32GU_U_DONE;\n\
             ld.shared.b32 %mb0, [%rd22 + 4352]; ld.shared.b32 %mb1, [%rd22 + 4368];\n\
             mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fu8, %fu9, %fu10, %fu11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fu8, %fu9, %fu10, %fu11};\n\
             @!%pt3 bra L_B32GU_U_DONE;\n\
             ld.shared.b32 %mb0, [%rd22 + 6528]; ld.shared.b32 %mb1, [%rd22 + 6544];\n\
             mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fu12, %fu13, %fu14, %fu15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fu12, %fu13, %fu14, %fu15};\n\
         L_B32GU_U_DONE:\n\
             add.u64 %rd20, %rd20, 8; add.u64 %rd21, %rd21, 1; add.u64 %rd22, %rd22, 32;\n\
             add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 8; @%p4 bra L_B32GU_SUB_U;\n\
             bar.warp.sync 0xffffffff;\n\
         \n\
             add.u32 %r23, %r23, 4;\n\
             bra L_B32GU_BLK;\n\
         \n\
         L_B32GU_RED:\n\
             // Reuse s_x[0..16384] for all 4 tiles' split-K reduction (4096 B per tile) in ONE bar.sync!\n\
             bar.sync 0;\n\
             mov.u64 %rd24, s_x;\n\
             cvt.u64.u32 %rd25, %r0; shl.b64 %rd25, %rd25, 4; add.u64 %rd24, %rd24, %rd25;\n\
             st.shared.v4.f32 [%rd24 +     0], {%fg0,  %fg1,  %fg2,  %fg3};\n\
             st.shared.v4.f32 [%rd24 +  2048], {%fu0,  %fu1,  %fu2,  %fu3};\n\
             @%pt1 st.shared.v4.f32 [%rd24 +  4096], {%fg4,  %fg5,  %fg6,  %fg7};\n\
             @%pt1 st.shared.v4.f32 [%rd24 +  6144], {%fu4,  %fu5,  %fu6,  %fu7};\n\
             @%pt2 st.shared.v4.f32 [%rd24 +  8192], {%fg8,  %fg9,  %fg10, %fg11};\n\
             @%pt2 st.shared.v4.f32 [%rd24 + 10240], {%fu8,  %fu9,  %fu10, %fu11};\n\
             @%pt3 st.shared.v4.f32 [%rd24 + 12288], {%fg12, %fg13, %fg14, %fg15};\n\
             @%pt3 st.shared.v4.f32 [%rd24 + 14336], {%fu12, %fu13, %fu14, %fu15};\n\
             bar.sync 0;\n\
         \n\
             // Parallel warp-per-tile reduction: warp w reduces tile w (4x faster epilogue!)\n\
             setp.eq.u32 %p5, %r1, 0; @%p5 bra L_B32GU_W_GO;\n\
             setp.eq.u32 %p5, %r1, 1; and.pred %p5, %p5, %pt1; @%p5 bra L_B32GU_W_GO;\n\
             setp.eq.u32 %p5, %r1, 2; and.pred %p5, %p5, %pt2; @%p5 bra L_B32GU_W_GO;\n\
             setp.eq.u32 %p5, %r1, 3; and.pred %p5, %p5, %pt3; @%p5 bra L_B32GU_W_GO;\n\
             bra L_B32GU_NEXT_T0;\n\
         L_B32GU_W_GO:\n\
             // Tile base in s_x: tile_id (%r1) * 4096 + lane (%r2) * 16\n\
             mov.u64 %rd24, s_x;\n\
             shl.b32 %r45, %r1, 12; shl.b32 %r26, %r2, 4; add.u32 %r45, %r45, %r26;\n\
             cvt.u64.u32 %rd25, %r45; add.u64 %rd24, %rd24, %rd25;\n\
             ld.shared.v4.f32 {%ft0,  %ft1,  %ft2,  %ft3},  [%rd24 +    0];\n\
             ld.shared.v4.f32 {%ft8,  %ft9,  %ft10, %ft11}, [%rd24 +  512];\n\
             ld.shared.v4.f32 {%ft12, %ft13, %ft14, %ft15}, [%rd24 + 1024];\n\
             ld.shared.v4.f32 {%ft16, %ft17, %ft18, %ft19}, [%rd24 + 1536];\n\
             add.f32 %ft0, %ft0, %ft8;  add.f32 %ft12, %ft12, %ft16; add.f32 %ft0, %ft0, %ft12; mul.f32 %ft0, %ft0, %f24;\n\
             add.f32 %ft1, %ft1, %ft9;  add.f32 %ft13, %ft13, %ft17; add.f32 %ft1, %ft1, %ft13; mul.f32 %ft1, %ft1, %f24;\n\
             add.f32 %ft2, %ft2, %ft10; add.f32 %ft14, %ft14, %ft18; add.f32 %ft2, %ft2, %ft14; mul.f32 %ft2, %ft2, %f24;\n\
             add.f32 %ft3, %ft3, %ft11; add.f32 %ft15, %ft15, %ft19; add.f32 %ft3, %ft3, %ft15; mul.f32 %ft3, %ft3, %f24;\n\
         \n\
             ld.shared.v4.f32 {%ft4,  %ft5,  %ft6,  %ft7},  [%rd24 + 2048];\n\
             ld.shared.v4.f32 {%ft8,  %ft9,  %ft10, %ft11}, [%rd24 + 2560];\n\
             ld.shared.v4.f32 {%ft12, %ft13, %ft14, %ft15}, [%rd24 + 3072];\n\
             ld.shared.v4.f32 {%ft16, %ft17, %ft18, %ft19}, [%rd24 + 3584];\n\
             add.f32 %ft4, %ft4, %ft8;  add.f32 %ft12, %ft12, %ft16; add.f32 %ft4, %ft4, %ft12; mul.f32 %ft4, %ft4, %f25;\n\
             add.f32 %ft5, %ft5, %ft9;  add.f32 %ft13, %ft13, %ft17; add.f32 %ft5, %ft5, %ft13; mul.f32 %ft5, %ft5, %f25;\n\
             add.f32 %ft6, %ft6, %ft10; add.f32 %ft14, %ft14, %ft18; add.f32 %ft6, %ft6, %ft14; mul.f32 %ft6, %ft6, %f25;\n\
             add.f32 %ft7, %ft7, %ft11; add.f32 %ft15, %ft15, %ft19; add.f32 %ft7, %ft7, %ft15; mul.f32 %ft7, %ft7, %f25;\n\
         \n\
             mul.f32 %f26, %ft0, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %ft0, %ft0, %f27; mul.f32 %ft0, %ft0, %ft4;\n\
             mul.f32 %f26, %ft1, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %ft1, %ft1, %f27; mul.f32 %ft1, %ft1, %ft5;\n\
             mul.f32 %f26, %ft2, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %ft2, %ft2, %f27; mul.f32 %ft2, %ft2, %ft6;\n\
             mul.f32 %f26, %ft3, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %ft3, %ft3, %f27; mul.f32 %ft3, %ft3, %ft7;\n\
         \n\
             shl.b32 %r45, %r1, 3; add.u32 %r45, %r20, %r45;\n\
             add.u32 %r31, %r45, %r18; add.u32 %r32, %r31, 1;\n\
             setp.lt.u32 %p6, %r31, %r17; setp.lt.u32 %p7, %r32, %r17;\n\
             @!%p6 bra L_B32GU_ST1;\n\
             cvt.u64.u32 %rd26, %r31; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd18, %rd26;\n\
             ld.global.nc.u32 %r33, [%rd26];\n\
             mul.wide.u32 %rd27, %r33, %r15; cvt.u64.u32 %rd26, %r7; add.u64 %rd27, %rd27, %rd26; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd5, %rd27;\n\
             st.global.f32 [%rd27 +  0], %ft0;\n\
             st.global.f32 [%rd27 + 32], %ft2;\n\
         L_B32GU_ST1:\n\
             @!%p7 bra L_B32GU_NEXT_T0;\n\
             cvt.u64.u32 %rd26, %r32; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd18, %rd26;\n\
             ld.global.nc.u32 %r34, [%rd26];\n\
             mul.wide.u32 %rd27, %r34, %r15; cvt.u64.u32 %rd26, %r7; add.u64 %rd27, %rd27, %rd26; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd5, %rd27;\n\
             st.global.f32 [%rd27 +  0], %ft1;\n\
             st.global.f32 [%rd27 + 32], %ft3;\n\
         \n\
         L_B32GU_NEXT_T0:\n\
             add.u32 %r20, %r20, 32;\n\
             setp.ge.u32 %p10, %r20, %r17;\n\
             @%p10 bra L_B32GU_EXIT;\n\
             bar.sync 0;\n\
             bra L_B32GU_T0;\n\
         \n\
         L_B32GU_EXIT:\n\
             ret;\n\
         }\n\n",
    );
}

fn emit_bm32_down_ptx(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 2. q4_nvfp4_moe_prefill_bm32_down (BM=32 x BN=16 BK=128 NVFP4 TC Down+Scatter)\n\
         //    Grid: (H/16, min(m*8, 256), 1), Block: (128, 1, 1).\n\
         //    0-ULP bit-identical to q4_nvfp4_moe_compact_tc_down; dual-mode slab / d_exp_ptrs.\n\
         // ============================================================================\n\
         .visible .entry q4_nvfp4_moe_prefill_bm32_down(\n\
             .param .u64 p_act_in,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_exp_ptrs,\n\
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
             .shared .align 8  .u64 s_xptr[32];\n\
             .shared .align 16 .b8  s_x[34816];\n\
             .shared .align 16 .b8  s_w[5120];\n\
             .shared .align 16 .b8  s_s[512];\n\
             .reg .pred %p<12>, %pt<4>;\n\
             .reg .u32 %r<46>;\n\
             .reg .u64 %rd<38>;\n\
             .reg .f32 %fd<16>, %ft<20>, %f20, %f21, %f22;\n\
             .reg .b16 %he0;\n\
             .reg .b32 %ma<4>, %mb<2>, %sc<3>, %hx<2>;\n\
         \n\
             ld.param.u64 %rd0, [p_act_in];\n\
             ld.param.u64 %rd1, [p_slab];\n\
             ld.param.u64 %rd2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_bucket_pairs];\n\
             ld.param.u64 %rd4, [p_bucket_wts];\n\
             ld.param.u64 %rd5, [p_bucket_cnt];\n\
             ld.param.u64 %rd6, [p_tmp_out];\n\
             ld.param.u64 %rd7, [p_stride];\n\
             ld.param.u32 %r10, [p_off_dw];\n\
             ld.param.u32 %r11, [p_off_ds];\n\
             ld.param.u32 %r14, [p_H];\n\
             ld.param.u32 %r15, [p_I];\n\
             ld.param.u32 %r16, [p_max_m];\n\
         \n\
             mov.u32 %r41, %ctaid.y;\n\
             add.u32 %r42, %r41, 256;\n\
             cvt.u64.u32 %rd8, %r42; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd5, %rd8;\n\
             ld.global.nc.u32 %r5, [%rd8];\n\
             setp.eq.u32 %p0, %r5, 0xffffffff;\n\
             @%p0 bra L_B32DN_EXIT;\n\
         \n\
             cvt.u64.u32 %rd8, %r5; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd5, %rd8;\n\
             ld.global.nc.u32 %r17, [%rd8];\n\
             setp.eq.u32 %p0, %r17, 0;\n\
             @%p0 bra L_B32DN_EXIT;\n\
         \n\
             mul.lo.u32 %r19, %r5, 3; add.u32 %r19, %r19, 2;\n\
             cvt.u64.u32 %rd8, %r19; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;\n\
             ld.global.nc.f32 %f22, [%rd8];\n\
         \n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2;\n\
             and.b32 %r4, %r2, 3;\n\
             shl.b32 %r18, %r4, 1;\n\
         \n\
             mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 4;\n\
             add.u32 %r7, %r6, %r3;\n\
         \n\
             setp.eq.u64 %p0, %rd7, 0;\n\
             @%p0 bra L_B32DN_PTRTBL;\n\
             cvt.u64.u32 %rd8, %r5; mul.lo.u64 %rd8, %rd8, %rd7; add.u64 %rd8, %rd1, %rd8;\n\
             bra L_B32DN_BASE_OK;\n\
         L_B32DN_PTRTBL:\n\
             ld.param.u64 %rd9, [p_exp_ptrs];\n\
             cvt.u64.u32 %rd8, %r5; shl.b64 %rd8, %rd8, 3; add.u64 %rd9, %rd9, %rd8;\n\
             ld.global.nc.u64 %rd8, [%rd9];\n\
         L_B32DN_BASE_OK:\n\
             shr.u32 %r9,  %r15, 1;\n\
             shr.u32 %r8,  %r15, 4;\n\
             shr.u32 %r19, %r15, 7;\n\
         \n\
             shl.b32 %r35, %r4, 4;\n\
             cvt.u64.u32 %rd9, %r35;\n\
             mul.wide.u32 %rd10, %r7, %r9; add.u64 %rd10, %rd10, %rd9;\n\
             cvt.u64.u32 %rd11, %r10; add.u64 %rd11, %rd8, %rd11; add.u64 %rd11, %rd11, %rd10;\n\
             cvt.u64.u32 %rd12, %r15; shl.b64 %rd12, %rd12, 2;\n\
         \n\
             setp.lt.u32 %p9, %r2, 16;\n\
             add.u32 %r36, %r6, %r2;\n\
             mul.wide.u32 %rd9, %r36, %r8;\n\
             cvt.u64.u32 %rd13, %r11; add.u64 %rd13, %rd8, %rd13; add.u64 %rd13, %rd13, %rd9;\n\
         \n\
             mul.wide.u32 %rd9, %r5, %r16; shl.b64 %rd9, %rd9, 2;\n\
             add.u64 %rd15, %rd3, %rd9;\n\
             add.u64 %rd16, %rd4, %rd9;\n\
         \n\
             mov.u64 %rd28, s_x;\n\
             mul.lo.u32 %r21, %r1, 8704;\n\
             shl.b32 %r22, %r2, 3; add.u32 %r22, %r21, %r22;\n\
             cvt.u64.u32 %rd29, %r22; add.u64 %rd29, %rd28, %rd29;\n\
             mul.lo.u32 %r22, %r3, 272; add.u32 %r22, %r21, %r22; shl.b32 %r24, %r4, 2; add.u32 %r22, %r22, %r24;\n\
             cvt.u64.u32 %rd30, %r22; add.u64 %rd30, %rd28, %rd30;\n\
         \n\
             mov.u64 %rd31, s_w;\n\
             mul.lo.u32 %r21, %r1, 1280;\n\
             mul.lo.u32 %r22, %r3, 80; add.u32 %r22, %r21, %r22;\n\
             add.u32 %r24, %r22, %r35; cvt.u64.u32 %rd32, %r24; add.u64 %rd32, %rd31, %rd32;\n\
             add.u32 %r24, %r22, %r4;  cvt.u64.u32 %rd33, %r24; add.u64 %rd33, %rd31, %rd33;\n\
         \n\
             mov.u64 %rd34, s_s;\n\
             shl.b32 %r21, %r1, 7;\n\
             shl.b32 %r22, %r2, 3; add.u32 %r22, %r21, %r22;\n\
             cvt.u64.u32 %rd35, %r22; add.u64 %rd35, %rd34, %rd35;\n\
             shl.b32 %r22, %r3, 3; add.u32 %r22, %r21, %r22;\n\
             cvt.u64.u32 %rd36, %r22; add.u64 %rd36, %rd34, %rd36;\n\
         \n\
             setp.lt.u32 %p8, %r0, 32;\n\
             mov.u32 %r20, 0;\n\
         L_B32DN_T0:\n\
             setp.ge.u32 %p1, %r20, %r17;\n\
             @%p1 bra L_B32DN_EXIT;\n\
         \n\
             sub.u32 %r43, %r17, %r20;\n\
             setp.gt.u32 %pt1, %r43, 8;\n\
             setp.gt.u32 %pt2, %r43, 16;\n\
             setp.gt.u32 %pt3, %r43, 24;\n\
             mov.u32 %r44, 8;\n\
             @%pt1 mov.u32 %r44, 16;\n\
             @%pt2 mov.u32 %r44, 24;\n\
             @%pt3 mov.u32 %r44, 32;\n\
         \n\
             @!%p8 bra L_B32DN_XP_SYNC;\n\
             add.u32 %r21, %r20, %r0;\n\
             setp.lt.u32 %p2, %r21, %r17;\n\
             mov.u64 %rd17, 0;\n\
             @!%p2 bra L_B32DN_XP_ST;\n\
             cvt.u64.u32 %rd18, %r21; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd15, %rd18;\n\
             ld.global.nc.u32 %r22, [%rd18];\n\
             mul.wide.u32 %rd17, %r22, %r15; shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd0, %rd17;\n\
         L_B32DN_XP_ST:\n\
             mov.u64 %rd18, s_xptr; cvt.u64.u32 %rd19, %r0; shl.b64 %rd19, %rd19, 3; add.u64 %rd18, %rd18, %rd19;\n\
             st.shared.u64 [%rd18], %rd17;\n\
         L_B32DN_XP_SYNC:\n\
             bar.sync 0;\n\n",
    );
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fd{i}, 0.0;");
    }
    out.push_str(
        "    mov.u32 %r23, %r1;\n\
         L_B32DN_BLK:\n\
             setp.ge.u32 %p3, %r23, %r19;\n\
             @%p3 bra L_B32DN_RED;\n\
         \n\
             shl.b32 %r24, %r23, 7;\n\
             shl.b32 %r25, %r2, 2; add.u32 %r25, %r24, %r25;\n\
             cvt.u64.u32 %rd18, %r25; shl.b64 %rd18, %rd18, 2;\n\
             mov.u64 %rd19, s_xptr;\n\
             mov.u64 %rd20, %rd29;\n\
             mov.u32 %r25, 0;\n\
         L_B32DN_LDX:\n\
             ld.shared.u64 %rd17, [%rd19];\n\
             setp.ne.u64 %p2, %rd17, 0;\n\
             mov.f32 %ft12, 0.0; mov.f32 %ft13, 0.0; mov.f32 %ft14, 0.0; mov.f32 %ft15, 0.0;\n\
             @!%p2 bra L_B32DN_LDX_ST;\n\
             add.u64 %rd21, %rd17, %rd18;\n\
             ld.global.nc.v4.f32 {%ft12, %ft13, %ft14, %ft15}, [%rd21];\n\
         L_B32DN_LDX_ST:\n\
             cvt.rn.f16x2.f32 %hx0, %ft13, %ft12;\n\
             cvt.rn.f16x2.f32 %hx1, %ft15, %ft14;\n\
             st.shared.v2.b32 [%rd20], {%hx0, %hx1};\n\
             add.u64 %rd19, %rd19, 8;\n\
             add.u64 %rd20, %rd20, 272;\n\
             add.u32 %r25, %r25, 1;\n\
             setp.lt.u32 %p4, %r25, %r44;\n\
             @%p4 bra L_B32DN_LDX;\n\
         \n\
             shl.b32 %r25, %r23, 6; cvt.u64.u32 %rd18, %r25;\n\
             shl.b32 %r25, %r23, 3; cvt.u64.u32 %rd19, %r25;\n\
             add.u64 %rd20, %rd11, %rd18;\n\
             ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20]; st.shared.v4.u32 [%rd32 +   0], {%r37, %r38, %r39, %r40};\n\
             add.u64 %rd20, %rd20, %rd12;\n\
             ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20]; st.shared.v4.u32 [%rd32 + 640], {%r37, %r38, %r39, %r40};\n\
             @!%p9 bra L_B32DN_WS;\n\
             add.u64 %rd21, %rd13, %rd19; ld.global.nc.u64 %rd37, [%rd21]; st.shared.u64 [%rd35], %rd37;\n\
         L_B32DN_WS:\n\
             bar.warp.sync 0xffffffff;\n\
         \n\
             mov.u64 %rd20, %rd33;\n\
             mov.u64 %rd21, %rd36;\n\
             mov.u64 %rd22, %rd30;\n\
             mov.u32 %r25, 0;\n\
         L_B32DN_SUB:\n\
             ld.shared.u8 %r26, [%rd21 +  0]; ld.shared.u8 %r27, [%rd21 + 64];\n\
             shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27; cvt.u16.u32 %he0, %r26;\n\
             // @E4M3X2_F16X2 %he0 %sc0\n\
             prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;\n\
             ld.shared.u8 %r26, [%rd20 +   0]; ld.shared.u8 %r27, [%rd20 +   4];\n\
             shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27;\n\
             // @E2M1X4_F16X2 %r26 %ma0 %ma2 %r28 %r29 %r30\n\
             mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;\n\
             ld.shared.u8 %r26, [%rd20 + 640]; ld.shared.u8 %r27, [%rd20 + 644];\n\
             shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27;\n\
             // @E2M1X4_F16X2 %r26 %ma1 %ma3 %r28 %r29 %r30\n\
             mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;\n\
             ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];\n\
             mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fd0, %fd1, %fd2, %fd3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fd0, %fd1, %fd2, %fd3};\n\
             @!%pt1 bra L_B32DN_D_DONE;\n\
             ld.shared.b32 %mb0, [%rd22 + 2176]; ld.shared.b32 %mb1, [%rd22 + 2192];\n\
             mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fd4, %fd5, %fd6, %fd7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fd4, %fd5, %fd6, %fd7};\n\
             @!%pt2 bra L_B32DN_D_DONE;\n\
             ld.shared.b32 %mb0, [%rd22 + 4352]; ld.shared.b32 %mb1, [%rd22 + 4368];\n\
             mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fd8, %fd9, %fd10, %fd11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fd8, %fd9, %fd10, %fd11};\n\
             @!%pt3 bra L_B32DN_D_DONE;\n\
             ld.shared.b32 %mb0, [%rd22 + 6528]; ld.shared.b32 %mb1, [%rd22 + 6544];\n\
             mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fd12, %fd13, %fd14, %fd15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fd12, %fd13, %fd14, %fd15};\n\
         L_B32DN_D_DONE:\n\
             add.u64 %rd20, %rd20, 8; add.u64 %rd21, %rd21, 1; add.u64 %rd22, %rd22, 32;\n\
             add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 8; @%p4 bra L_B32DN_SUB;\n\
             bar.warp.sync 0xffffffff;\n\
         \n\
             add.u32 %r23, %r23, 4;\n\
             bra L_B32DN_BLK;\n\
         \n\
         L_B32DN_RED:\n\
             bar.sync 0;\n\
             mov.u64 %rd22, s_x;\n\
             cvt.u64.u32 %rd23, %r0; shl.b64 %rd23, %rd23, 4; add.u64 %rd22, %rd22, %rd23;\n\
             st.shared.v4.f32 [%rd22 +    0], {%fd0,  %fd1,  %fd2,  %fd3};\n\
             @%pt1 st.shared.v4.f32 [%rd22 + 2048], {%fd4,  %fd5,  %fd6,  %fd7};\n\
             @%pt2 st.shared.v4.f32 [%rd22 + 4096], {%fd8,  %fd9,  %fd10, %fd11};\n\
             @%pt3 st.shared.v4.f32 [%rd22 + 6144], {%fd12, %fd13, %fd14, %fd15};\n\
             bar.sync 0;\n\
         \n\
             setp.eq.u32 %p5, %r1, 0; @%p5 bra L_B32DN_W_GO;\n\
             setp.eq.u32 %p5, %r1, 1; and.pred %p5, %p5, %pt1; @%p5 bra L_B32DN_W_GO;\n\
             setp.eq.u32 %p5, %r1, 2; and.pred %p5, %p5, %pt2; @%p5 bra L_B32DN_W_GO;\n\
             setp.eq.u32 %p5, %r1, 3; and.pred %p5, %p5, %pt3; @%p5 bra L_B32DN_W_GO;\n\
             bra L_B32DN_NEXT_T0;\n\
         L_B32DN_W_GO:\n\
             mov.u64 %rd22, s_x;\n\
             shl.b32 %r45, %r1, 11; shl.b32 %r26, %r2, 4; add.u32 %r45, %r45, %r26;\n\
             cvt.u64.u32 %rd23, %r45; add.u64 %rd22, %rd22, %rd23;\n\
             ld.shared.v4.f32 {%ft0,  %ft1,  %ft2,  %ft3},  [%rd22 +    0];\n\
             ld.shared.v4.f32 {%ft8,  %ft9,  %ft10, %ft11}, [%rd22 +  512];\n\
             ld.shared.v4.f32 {%ft12, %ft13, %ft14, %ft15}, [%rd22 + 1024];\n\
             ld.shared.v4.f32 {%ft16, %ft17, %ft18, %ft19}, [%rd22 + 1536];\n\
             add.f32 %ft0, %ft0, %ft8;  add.f32 %ft12, %ft12, %ft16; add.f32 %ft0, %ft0, %ft12;\n\
             add.f32 %ft1, %ft1, %ft9;  add.f32 %ft13, %ft13, %ft17; add.f32 %ft1, %ft1, %ft13;\n\
             add.f32 %ft2, %ft2, %ft10; add.f32 %ft14, %ft14, %ft18; add.f32 %ft2, %ft2, %ft14;\n\
             add.f32 %ft3, %ft3, %ft11; add.f32 %ft15, %ft15, %ft19; add.f32 %ft3, %ft3, %ft15;\n\
         \n\
             shl.b32 %r45, %r1, 3; add.u32 %r45, %r20, %r45;\n\
             add.u32 %r31, %r45, %r18; add.u32 %r32, %r31, 1;\n\
             setp.lt.u32 %p6, %r31, %r17; setp.lt.u32 %p7, %r32, %r17;\n\
             @!%p6 bra L_B32DN_ST1;\n\
             cvt.u64.u32 %rd23, %r31; shl.b64 %rd23, %rd23, 2;\n\
             add.u64 %rd24, %rd15, %rd23; ld.global.nc.u32 %r33, [%rd24];\n\
             add.u64 %rd24, %rd16, %rd23; ld.global.nc.f32 %f20, [%rd24];\n\
             mul.f32 %f20, %f20, %f22;\n\
             mul.f32 %ft0, %ft0, %f20; mul.f32 %ft2, %ft2, %f20;\n\
             mul.wide.u32 %rd25, %r33, %r14; cvt.u64.u32 %rd24, %r7; add.u64 %rd25, %rd25, %rd24; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd6, %rd25;\n\
             st.global.f32 [%rd25 +  0], %ft0;\n\
             st.global.f32 [%rd25 + 32], %ft2;\n\
         L_B32DN_ST1:\n\
             @!%p7 bra L_B32DN_NEXT_T0;\n\
             cvt.u64.u32 %rd23, %r32; shl.b64 %rd23, %rd23, 2;\n\
             add.u64 %rd24, %rd15, %rd23; ld.global.nc.u32 %r34, [%rd24];\n\
             add.u64 %rd24, %rd16, %rd23; ld.global.nc.f32 %f21, [%rd24];\n\
             mul.f32 %f21, %f21, %f22;\n\
             mul.f32 %ft1, %ft1, %f21; mul.f32 %ft3, %ft3, %f21;\n\
             mul.wide.u32 %rd25, %r34, %r14; cvt.u64.u32 %rd24, %r7; add.u64 %rd25, %rd25, %rd24; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd6, %rd25;\n\
             st.global.f32 [%rd25 +  0], %ft1;\n\
             st.global.f32 [%rd25 + 32], %ft3;\n\
         \n\
         L_B32DN_NEXT_T0:\n\
             add.u32 %r20, %r20, 32;\n\
             setp.ge.u32 %p10, %r20, %r17;\n\
             @%p10 bra L_B32DN_EXIT;\n\
             bar.sync 0;\n\
             bra L_B32DN_T0;\n\
         \n\
         L_B32DN_EXIT:\n\
             ret;\n\
         }\n",
    );
}

/// Build raw template PTX containing `// @E4M3X2_F16X2` and `// @E2M1X4_F16X2` macros.
pub fn build_raw_ptx() -> String {
    let mut out = String::with_capacity(28 * 1024);
    out.push_str(".version 8.0\n.target sm_80\n.address_size 64\n\n");
    emit_bm32_gu_ptx(&mut out);
    emit_bm32_down_ptx(&mut out);
    out
}
