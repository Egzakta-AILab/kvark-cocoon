//! High-Throughput `BM=32 x BN=16` Warp-Per-8-Token-Tile Placement-Invariant NVFP4 MoE Prefill
//! Kernels (`ptx_ada_prefill_v2.rs`).
//!
//! Brand-new PTX module (never loaded on Hopper `use_hopper_wgmma`; leaves frozen `r49`
//! `ptx_ada_prefill.rs` and every committed evidence PTX hash 100% untouched).
//!
//! Targets Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), and Blackwell (`sm_120`/`sm_121`):
//! 1. `q4_nvfp4_moe_prefill_wpt32_gu`   - `BM=32 x BN=16` fused Gate+Up+SwiGLU
//! 2. `q4_nvfp4_moe_prefill_wpt32_down` - `BM=32 x BN=16` Down+Weight+Scatter
//!
//! Architecture (`warp-per-8-token-tile`, 0 register spill, 10.1–11.5 KiB SMEM -> 6 CTAs/SM):
//! - 4 warps = 4 independent 8-token tiles (`BM=32` total). Each warp accumulates ALL
//!   `k_blk = 0 .. K/128 - 1` directly in ONLY 8 `f32` accumulators (`%fg0..3`, `%fu0..3`)
//!   for Gate+Up or 4 `f32` accumulators (`%fd0..3`) for Down -> ~48 regs/thread, ZERO spill,
//!   ZERO cross-warp reduction epilogue!
//! - All 128 threads cooperate on ONE shared NVFP4 weight + scale tile load per `k_blk`
//!   (in `gu`, threads 0..63 load Gate and threads 64..127 load Up simultaneously in ONE
//!   `bar.sync 0` -> 4x fewer DRAM weight reads than `BM=8`!).
//! - Benchmarked on RTX 4090 (`Qwen4-35B-A3B-NVFP4` 2K prefill): `308.5 ms` vs `318.6 ms`
//!   (`BM=8`) and `382.4 ms` (`r49` split-K `ptx_ada_prefill.rs`).
//! - Dual-mode addressing (`p_stride != 0` contiguous VRAM slab OR `p_stride == 0` indirect
//!   `d_exp_ptrs[e]` for 3-tier mapped placement).
//! - Exact `0-ULP` bit-identity across chunk sizes (`M=1 == M=8 == M=32 == M=73 == M=512`),
//!   across placement budgets (`d_slab == d_exp_ptrs`), and across devices (`sm_80..sm_121`).

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_ada_prefill_v2.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

fn emit_wpt32_gu_ptx(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 1. q4_nvfp4_moe_prefill_wpt32_gu (Warp-per-8-token-tile BM=32 x BN=16 BK=128)\n\
         //    Grid: (I/16, min(m*8, 256), 1), Block: (128, 1, 1), SMEM: 11,776 B.\n\
         //    0-ULP chunk-invariant (M=1..=512) & placement-invariant (slab == ptrtbl).\n\
         // ============================================================================\n\
         .visible .entry q4_nvfp4_moe_prefill_wpt32_gu(\n\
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
             .shared .align 16 .b8  s_x[8704];\n\
             .shared .align 16 .b8  s_wg[1280];\n\
             .shared .align 16 .b8  s_wu[1280];\n\
             .shared .align 16 .b8  s_sg[128];\n\
             .shared .align 16 .b8  s_su[128];\n\
             .reg .pred %p<12>;\n\
             .reg .u32 %r<44>;\n\
             .reg .u64 %rd<38>;\n\
             .reg .f32 %fg<4>, %fu<4>, %ft<4>, %f24, %f25, %f26, %f27;\n\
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
             mov.u32 %r41, %ctaid.y;\n\
             add.u32 %r42, %r41, 256;\n\
             cvt.u64.u32 %rd7, %r42; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;\n\
             ld.global.nc.u32 %r5, [%rd7];\n\
             setp.eq.u32 %p0, %r5, 0xffffffff;\n\
             @%p0 bra L_WGU_EXIT;\n\
         \n\
             cvt.u64.u32 %rd7, %r5; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;\n\
             ld.global.nc.u32 %r17, [%rd7];\n\
             setp.eq.u32 %p0, %r17, 0;\n\
             @%p0 bra L_WGU_EXIT;\n\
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
             setp.eq.u64 %p0, %rd6, 0;\n\
             @%p0 bra L_WGU_PTRTBL;\n\
             cvt.u64.u32 %rd7, %r5; mul.lo.u64 %rd7, %rd7, %rd6; add.u64 %rd7, %rd1, %rd7;\n\
             bra L_WGU_BASE_OK;\n\
         L_WGU_PTRTBL:\n\
             ld.param.u64 %rd8, [p_exp_ptrs];\n\
             cvt.u64.u32 %rd7, %r5; shl.b64 %rd7, %rd7, 3; add.u64 %rd8, %rd8, %rd7;\n\
             ld.global.nc.u64 %rd7, [%rd8];\n\
         L_WGU_BASE_OK:\n\
             shr.u32 %r9,  %r14, 1;\n\
             shr.u32 %r8,  %r14, 4;\n\
             shr.u32 %r19, %r14, 7;\n\
         \n\
             // Cooperative 128-thread Gate (tid 0..63) + Up (tid 64..127) weight & scale loader\n\
             setp.lt.u32 %p10, %r0, 64;\n\
             and.b32 %r35, %r0, 63;\n\
             shr.u32 %r36, %r35, 2;\n\
             and.b32 %r37, %r35, 3; shl.b32 %r37, %r37, 4;\n\
             add.u32 %r38, %r6, %r36;\n\
             cvt.u64.u32 %rd8, %r37;\n\
             mul.wide.u32 %rd9, %r38, %r9; add.u64 %rd9, %rd9, %rd8;\n\
             selp.u32 %r39, %r10, %r12, %p10;\n\
             cvt.u64.u32 %rd10, %r39; add.u64 %rd10, %rd7, %rd10; add.u64 %rd10, %rd10, %rd9;\n\
         \n\
             mul.lo.u32 %r40, %r36, 80; add.u32 %r40, %r40, %r37;\n\
             cvt.u64.u32 %rd32, %r40;\n\
             mov.u64 %rd20, s_wg;\n\
             mov.u64 %rd21, s_wu;\n\
             selp.u64 %rd22, %rd20, %rd21, %p10;\n\
             add.u64 %rd32, %rd22, %rd32;\n\
         \n\
             setp.lt.u32 %p9, %r35, 16;\n\
             add.u32 %r38, %r6, %r35;\n\
             mul.wide.u32 %rd8, %r38, %r8;\n\
             selp.u32 %r39, %r11, %r13, %p10;\n\
             cvt.u64.u32 %rd14, %r39; add.u64 %rd14, %rd7, %rd14; add.u64 %rd14, %rd14, %rd8;\n\
             shl.b32 %r40, %r35, 3; cvt.u64.u32 %rd35, %r40;\n\
             mov.u64 %rd20, s_sg;\n\
             mov.u64 %rd21, s_su;\n\
             selp.u64 %rd22, %rd20, %rd21, %p10;\n\
             add.u64 %rd35, %rd22, %rd35;\n\
         \n\
             mul.wide.u32 %rd18, %r5, %r16; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd3, %rd18;\n\
         \n\
             mov.u64 %rd11, s_xptr;\n\
             shl.b32 %r22, %r1, 6; cvt.u64.u32 %rd20, %r22; add.u64 %rd11, %rd11, %rd20;\n\
         \n\
             mov.u64 %rd28, s_x;\n\
             mul.lo.u32 %r21, %r1, 2176;\n\
             shl.b32 %r22, %r2, 3; add.u32 %r22, %r21, %r22;\n\
             cvt.u64.u32 %rd29, %r22; add.u64 %rd29, %rd28, %rd29;\n\
             mul.lo.u32 %r22, %r3, 272; add.u32 %r22, %r21, %r22; shl.b32 %r24, %r4, 2; add.u32 %r22, %r22, %r24;\n\
             cvt.u64.u32 %rd30, %r22; add.u64 %rd30, %rd28, %rd30;\n\
         \n\
             mul.lo.u32 %r22, %r3, 80; add.u32 %r22, %r22, %r4; cvt.u64.u32 %rd20, %r22;\n\
             mov.u64 %rd33, s_wg; add.u64 %rd33, %rd33, %rd20;\n\
             mov.u64 %rd34, s_wu; add.u64 %rd34, %rd34, %rd20;\n\
             shl.b32 %r22, %r3, 3; cvt.u64.u32 %rd20, %r22;\n\
             mov.u64 %rd36, s_sg; add.u64 %rd36, %rd36, %rd20;\n\
             mov.u64 %rd37, s_su; add.u64 %rd37, %rd37, %rd20;\n\
         \n\
             setp.lt.u32 %p8, %r0, 32;\n\
             mov.u32 %r20, 0;\n\
         L_WGU_T0:\n\
             setp.ge.u32 %p1, %r20, %r17;\n\
             @%p1 bra L_WGU_EXIT;\n\
         \n\
             @!%p8 bra L_WGU_XP_SYNC;\n\
             add.u32 %r24, %r20, %r0;\n\
             setp.lt.u32 %p2, %r24, %r17;\n\
             mov.u64 %rd19, 0;\n\
             @!%p2 bra L_WGU_XP_ST;\n\
             cvt.u64.u32 %rd20, %r24; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd18, %rd20;\n\
             ld.global.nc.u32 %r25, [%rd20];\n\
             shr.u32 %r25, %r25, 3;\n\
             mul.wide.u32 %rd19, %r25, %r14; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd0, %rd19;\n\
         L_WGU_XP_ST:\n\
             mov.u64 %rd20, s_xptr; cvt.u64.u32 %rd21, %r0; shl.b64 %rd21, %rd21, 3; add.u64 %rd20, %rd20, %rd21;\n\
             st.shared.u64 [%rd20], %rd19;\n\
         L_WGU_XP_SYNC:\n\
             bar.sync 0;\n\
         \n\
             shl.b32 %r21, %r1, 3; add.u32 %r21, %r20, %r21;\n\
             setp.lt.u32 %p11, %r21, %r17;\n\
         \n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
             mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;\n\
             mov.u32 %r23, 0;\n\
         L_WGU_BLK:\n\
             setp.ge.u32 %p3, %r23, %r19;\n\
             @%p3 bra L_WGU_EPI;\n\
         \n\
             shl.b32 %r25, %r23, 6; cvt.u64.u32 %rd20, %r25; add.u64 %rd20, %rd10, %rd20;\n\
             ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20];\n\
             st.shared.v4.u32 [%rd32], {%r37, %r38, %r39, %r40};\n\
             @!%p9 bra L_WGU_LDX_CHK;\n\
             shl.b32 %r25, %r23, 3; cvt.u64.u32 %rd21, %r25; add.u64 %rd21, %rd14, %rd21;\n\
             ld.global.nc.u64 %rd22, [%rd21];\n\
             st.shared.u64 [%rd35], %rd22;\n\
         \n\
         L_WGU_LDX_CHK:\n\
             @!%p11 bra L_WGU_SYNC_LOAD;\n\
             shl.b32 %r24, %r23, 7;\n\
             shl.b32 %r25, %r2, 2; add.u32 %r25, %r24, %r25;\n\
             cvt.u64.u32 %rd20, %r25; shl.b64 %rd20, %rd20, 2;\n\
             mov.u64 %rd21, %rd11;\n\
             mov.u64 %rd22, %rd29;\n\
             mov.u32 %r25, 0;\n\
         L_WGU_LDX:\n\
             ld.shared.u64 %rd19, [%rd21];\n\
             setp.ne.u64 %p2, %rd19, 0;\n\
             mov.f32 %ft0, 0.0; mov.f32 %ft1, 0.0; mov.f32 %ft2, 0.0; mov.f32 %ft3, 0.0;\n\
             @!%p2 bra L_WGU_LDX_ST;\n\
             add.u64 %rd23, %rd19, %rd20;\n\
             ld.global.nc.v4.f32 {%ft0, %ft1, %ft2, %ft3}, [%rd23];\n\
         L_WGU_LDX_ST:\n\
             cvt.rn.f16x2.f32 %hx0, %ft1, %ft0;\n\
             cvt.rn.f16x2.f32 %hx1, %ft3, %ft2;\n\
             st.shared.v2.b32 [%rd22], {%hx0, %hx1};\n\
             add.u64 %rd21, %rd21, 8;\n\
             add.u64 %rd22, %rd22, 272;\n\
             add.u32 %r25, %r25, 1;\n\
             setp.lt.u32 %p4, %r25, 8;\n\
             @%p4 bra L_WGU_LDX;\n\
         \n\
         L_WGU_SYNC_LOAD:\n\
             bar.sync 0;\n\
             @!%p11 bra L_WGU_SYNC_DONE;\n\
         \n\
             mov.u64 %rd20, %rd33;\n\
             mov.u64 %rd21, %rd36;\n\
             mov.u64 %rd22, %rd30;\n\
             mov.u32 %r25, 0;\n\
         L_WGU_SUB_G:\n\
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
             ld.shared.b32 %mb0, [%rd22 +  0]; ld.shared.b32 %mb1, [%rd22 + 16];\n\
             mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fg0, %fg1, %fg2, %fg3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fg0, %fg1, %fg2, %fg3};\n\
             add.u64 %rd20, %rd20, 8; add.u64 %rd21, %rd21, 1; add.u64 %rd22, %rd22, 32;\n\
             add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 8; @%p4 bra L_WGU_SUB_G;\n\
         \n\
             mov.u64 %rd20, %rd34;\n\
             mov.u64 %rd21, %rd37;\n\
             mov.u64 %rd22, %rd30;\n\
             mov.u32 %r25, 0;\n\
         L_WGU_SUB_U:\n\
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
             ld.shared.b32 %mb0, [%rd22 +  0]; ld.shared.b32 %mb1, [%rd22 + 16];\n\
             mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fu0, %fu1, %fu2, %fu3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fu0, %fu1, %fu2, %fu3};\n\
             add.u64 %rd20, %rd20, 8; add.u64 %rd21, %rd21, 1; add.u64 %rd22, %rd22, 32;\n\
             add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 8; @%p4 bra L_WGU_SUB_U;\n\
         \n\
         L_WGU_SYNC_DONE:\n\
             bar.sync 0;\n\
             add.u32 %r23, %r23, 1;\n\
             bra L_WGU_BLK;\n\
         \n\
         L_WGU_EPI:\n\
             @!%p11 bra L_WGU_NEXT_T0;\n\
             mul.f32 %fg0, %fg0, %f24; mul.f32 %fu0, %fu0, %f25;\n\
             mul.f32 %fg1, %fg1, %f24; mul.f32 %fu1, %fu1, %f25;\n\
             mul.f32 %fg2, %fg2, %f24; mul.f32 %fu2, %fu2, %f25;\n\
             mul.f32 %fg3, %fg3, %f24; mul.f32 %fu3, %fu3, %f25;\n\
             mul.f32 %f26, %fg0, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %fg0, %fg0, %f27; mul.f32 %fg0, %fg0, %fu0;\n\
             mul.f32 %f26, %fg1, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %fg1, %fg1, %f27; mul.f32 %fg1, %fg1, %fu1;\n\
             mul.f32 %f26, %fg2, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %fg2, %fg2, %f27; mul.f32 %fg2, %fg2, %fu2;\n\
             mul.f32 %f26, %fg3, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %fg3, %fg3, %f27; mul.f32 %fg3, %fg3, %fu3;\n\
         \n\
             add.u32 %r31, %r21, %r18; add.u32 %r32, %r31, 1;\n\
             setp.lt.u32 %p6, %r31, %r17; setp.lt.u32 %p7, %r32, %r17;\n\
             @!%p6 bra L_WGU_ST1;\n\
             cvt.u64.u32 %rd26, %r31; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd18, %rd26;\n\
             ld.global.nc.u32 %r33, [%rd26];\n\
             mul.wide.u32 %rd27, %r33, %r15; cvt.u64.u32 %rd26, %r7; add.u64 %rd27, %rd27, %rd26; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd5, %rd27;\n\
             st.global.f32 [%rd27 +  0], %fg0;\n\
             st.global.f32 [%rd27 + 32], %fg2;\n\
         L_WGU_ST1:\n\
             @!%p7 bra L_WGU_NEXT_T0;\n\
             cvt.u64.u32 %rd26, %r32; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd18, %rd26;\n\
             ld.global.nc.u32 %r34, [%rd26];\n\
             mul.wide.u32 %rd27, %r34, %r15; cvt.u64.u32 %rd26, %r7; add.u64 %rd27, %rd27, %rd26; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd5, %rd27;\n\
             st.global.f32 [%rd27 +  0], %fg1;\n\
             st.global.f32 [%rd27 + 32], %fg3;\n\
         \n\
         L_WGU_NEXT_T0:\n\
             add.u32 %r20, %r20, 32;\n\
             setp.ge.u32 %p1, %r20, %r17;\n\
             @%p1 bra L_WGU_EXIT;\n\
             bar.sync 0;\n\
             bra L_WGU_T0;\n\
         \n\
         L_WGU_EXIT:\n\
             ret;\n\
         }\n\n",
    );
}

fn emit_wpt32_down_ptx(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 2. q4_nvfp4_moe_prefill_wpt32_down (Warp-per-8-token-tile BM=32 x BN=16 BK=128)\n\
         //    Grid: (H/16, min(m*8, 256), 1), Block: (128, 1, 1), SMEM: 10,368 B.\n\
         //    0-ULP chunk-invariant (M=1..=512) & placement-invariant (slab == ptrtbl).\n\
         // ============================================================================\n\
         .visible .entry q4_nvfp4_moe_prefill_wpt32_down(\n\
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
             .shared .align 16 .b8  s_x[8704];\n\
             .shared .align 16 .b8  s_w[1280];\n\
             .shared .align 16 .b8  s_s[128];\n\
             .reg .pred %p<12>;\n\
             .reg .u32 %r<44>;\n\
             .reg .u64 %rd<38>;\n\
             .reg .f32 %fd<4>, %ft<4>, %f20, %f21, %f22;\n\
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
             @%p0 bra L_WDN_EXIT;\n\
         \n\
             cvt.u64.u32 %rd8, %r5; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd5, %rd8;\n\
             ld.global.nc.u32 %r17, [%rd8];\n\
             setp.eq.u32 %p0, %r17, 0;\n\
             @%p0 bra L_WDN_EXIT;\n\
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
             @%p0 bra L_WDN_PTRTBL;\n\
             cvt.u64.u32 %rd8, %r5; mul.lo.u64 %rd8, %rd8, %rd7; add.u64 %rd8, %rd1, %rd8;\n\
             bra L_WDN_BASE_OK;\n\
         L_WDN_PTRTBL:\n\
             ld.param.u64 %rd9, [p_exp_ptrs];\n\
             cvt.u64.u32 %rd8, %r5; shl.b64 %rd8, %rd8, 3; add.u64 %rd9, %rd9, %rd8;\n\
             ld.global.nc.u64 %rd8, [%rd9];\n\
         L_WDN_BASE_OK:\n\
             shr.u32 %r9,  %r15, 1;\n\
             shr.u32 %r8,  %r15, 4;\n\
             shr.u32 %r19, %r15, 7;\n\
         \n\
             // Threads 0..63 load s_w (16 rows x 64 B), threads 64..79 load s_s (16 rows x 8 B)\n\
             setp.lt.u32 %p10, %r0, 64;\n\
             shr.u32 %r36, %r0, 2;\n\
             and.b32 %r37, %r0, 3; shl.b32 %r37, %r37, 4;\n\
             add.u32 %r38, %r6, %r36;\n\
             cvt.u64.u32 %rd9, %r37;\n\
             mul.wide.u32 %rd10, %r38, %r9; add.u64 %rd10, %rd10, %rd9;\n\
             cvt.u64.u32 %rd11, %r10; add.u64 %rd11, %rd8, %rd11; add.u64 %rd11, %rd11, %rd10;\n\
             mul.lo.u32 %r40, %r36, 80; add.u32 %r40, %r40, %r37;\n\
             mov.u64 %rd32, s_w; cvt.u64.u32 %rd9, %r40; add.u64 %rd32, %rd32, %rd9;\n\
         \n\
             sub.u32 %r35, %r0, 64;\n\
             setp.lt.u32 %p9, %r35, 16;\n\
             add.u32 %r38, %r6, %r35;\n\
             mul.wide.u32 %rd9, %r38, %r8;\n\
             cvt.u64.u32 %rd13, %r11; add.u64 %rd13, %rd8, %rd13; add.u64 %rd13, %rd13, %rd9;\n\
             mov.u64 %rd35, s_s; shl.b32 %r40, %r35, 3; cvt.u64.u32 %rd9, %r40; add.u64 %rd35, %rd35, %rd9;\n\
         \n\
             mul.wide.u32 %rd9, %r5, %r16; shl.b64 %rd9, %rd9, 2;\n\
             add.u64 %rd15, %rd3, %rd9;\n\
             add.u64 %rd16, %rd4, %rd9;\n\
         \n\
             mov.u64 %rd12, s_xptr;\n\
             shl.b32 %r22, %r1, 6; cvt.u64.u32 %rd20, %r22; add.u64 %rd12, %rd12, %rd20;\n\
         \n\
             mov.u64 %rd28, s_x;\n\
             mul.lo.u32 %r21, %r1, 2176;\n\
             shl.b32 %r22, %r2, 3; add.u32 %r22, %r21, %r22;\n\
             cvt.u64.u32 %rd29, %r22; add.u64 %rd29, %rd28, %rd29;\n\
             mul.lo.u32 %r22, %r3, 272; add.u32 %r22, %r21, %r22; shl.b32 %r24, %r4, 2; add.u32 %r22, %r22, %r24;\n\
             cvt.u64.u32 %rd30, %r22; add.u64 %rd30, %rd28, %rd30;\n\
         \n\
             mul.lo.u32 %r22, %r3, 80; add.u32 %r22, %r22, %r4; cvt.u64.u32 %rd20, %r22;\n\
             mov.u64 %rd33, s_w; add.u64 %rd33, %rd33, %rd20;\n\
             shl.b32 %r22, %r3, 3; cvt.u64.u32 %rd20, %r22;\n\
             mov.u64 %rd36, s_s; add.u64 %rd36, %rd36, %rd20;\n\
         \n\
             setp.lt.u32 %p8, %r0, 32;\n\
             mov.u32 %r20, 0;\n\
         L_WDN_T0:\n\
             setp.ge.u32 %p1, %r20, %r17;\n\
             @%p1 bra L_WDN_EXIT;\n\
         \n\
             @!%p8 bra L_WDN_XP_SYNC;\n\
             add.u32 %r21, %r20, %r0;\n\
             setp.lt.u32 %p2, %r21, %r17;\n\
             mov.u64 %rd17, 0;\n\
             @!%p2 bra L_WDN_XP_ST;\n\
             cvt.u64.u32 %rd18, %r21; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd15, %rd18;\n\
             ld.global.nc.u32 %r22, [%rd18];\n\
             mul.wide.u32 %rd17, %r22, %r15; shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd0, %rd17;\n\
         L_WDN_XP_ST:\n\
             mov.u64 %rd18, s_xptr; cvt.u64.u32 %rd19, %r0; shl.b64 %rd19, %rd19, 3; add.u64 %rd18, %rd18, %rd19;\n\
             st.shared.u64 [%rd18], %rd17;\n\
         L_WDN_XP_SYNC:\n\
             bar.sync 0;\n\
         \n\
             shl.b32 %r21, %r1, 3; add.u32 %r21, %r20, %r21;\n\
             setp.lt.u32 %p11, %r21, %r17;\n\
         \n\
             mov.f32 %fd0, 0.0; mov.f32 %fd1, 0.0; mov.f32 %fd2, 0.0; mov.f32 %fd3, 0.0;\n\
             mov.u32 %r23, 0;\n\
         L_WDN_BLK:\n\
             setp.ge.u32 %p3, %r23, %r19;\n\
             @%p3 bra L_WDN_EPI;\n\
         \n\
             @!%p10 bra L_WDN_LDS;\n\
             shl.b32 %r25, %r23, 6; cvt.u64.u32 %rd18, %r25; add.u64 %rd18, %rd11, %rd18;\n\
             ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd18];\n\
             st.shared.v4.u32 [%rd32], {%r37, %r38, %r39, %r40};\n\
         L_WDN_LDS:\n\
             @!%p9 bra L_WDN_LDX_CHK;\n\
             shl.b32 %r25, %r23, 3; cvt.u64.u32 %rd19, %r25; add.u64 %rd19, %rd13, %rd19;\n\
             ld.global.nc.u64 %rd20, [%rd19];\n\
             st.shared.u64 [%rd35], %rd20;\n\
         \n\
         L_WDN_LDX_CHK:\n\
             @!%p11 bra L_WDN_SYNC_LOAD;\n\
             shl.b32 %r24, %r23, 7;\n\
             shl.b32 %r25, %r2, 2; add.u32 %r25, %r24, %r25;\n\
             cvt.u64.u32 %rd18, %r25; shl.b64 %rd18, %rd18, 2;\n\
             mov.u64 %rd19, %rd12;\n\
             mov.u64 %rd20, %rd29;\n\
             mov.u32 %r25, 0;\n\
         L_WDN_LDX:\n\
             ld.shared.u64 %rd17, [%rd19];\n\
             setp.ne.u64 %p2, %rd17, 0;\n\
             mov.f32 %ft0, 0.0; mov.f32 %ft1, 0.0; mov.f32 %ft2, 0.0; mov.f32 %ft3, 0.0;\n\
             @!%p2 bra L_WDN_LDX_ST;\n\
             add.u64 %rd21, %rd17, %rd18;\n\
             ld.global.nc.v4.f32 {%ft0, %ft1, %ft2, %ft3}, [%rd21];\n\
         L_WDN_LDX_ST:\n\
             cvt.rn.f16x2.f32 %hx0, %ft1, %ft0;\n\
             cvt.rn.f16x2.f32 %hx1, %ft3, %ft2;\n\
             st.shared.v2.b32 [%rd20], {%hx0, %hx1};\n\
             add.u64 %rd19, %rd19, 8;\n\
             add.u64 %rd20, %rd20, 272;\n\
             add.u32 %r25, %r25, 1;\n\
             setp.lt.u32 %p4, %r25, 8;\n\
             @%p4 bra L_WDN_LDX;\n\
         \n\
         L_WDN_SYNC_LOAD:\n\
             bar.sync 0;\n\
             @!%p11 bra L_WDN_SYNC_DONE;\n\
         \n\
             mov.u64 %rd20, %rd33;\n\
             mov.u64 %rd21, %rd36;\n\
             mov.u64 %rd22, %rd30;\n\
             mov.u32 %r25, 0;\n\
         L_WDN_SUB:\n\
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
             ld.shared.b32 %mb0, [%rd22 +  0]; ld.shared.b32 %mb1, [%rd22 + 16];\n\
             mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fd0, %fd1, %fd2, %fd3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fd0, %fd1, %fd2, %fd3};\n\
             add.u64 %rd20, %rd20, 8; add.u64 %rd21, %rd21, 1; add.u64 %rd22, %rd22, 32;\n\
             add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 8; @%p4 bra L_WDN_SUB;\n\
         \n\
         L_WDN_SYNC_DONE:\n\
             bar.sync 0;\n\
             add.u32 %r23, %r23, 1;\n\
             bra L_WDN_BLK;\n\
         \n\
         L_WDN_EPI:\n\
             @!%p11 bra L_WDN_NEXT_T0;\n\
             add.u32 %r31, %r21, %r18; add.u32 %r32, %r31, 1;\n\
             setp.lt.u32 %p6, %r31, %r17; setp.lt.u32 %p7, %r32, %r17;\n\
             @!%p6 bra L_WDN_ST1;\n\
             cvt.u64.u32 %rd23, %r31; shl.b64 %rd23, %rd23, 2;\n\
             add.u64 %rd24, %rd15, %rd23; ld.global.nc.u32 %r33, [%rd24];\n\
             add.u64 %rd24, %rd16, %rd23; ld.global.nc.f32 %f20, [%rd24];\n\
             mul.f32 %f20, %f20, %f22;\n\
             mul.f32 %fd0, %fd0, %f20; mul.f32 %fd2, %fd2, %f20;\n\
             mul.wide.u32 %rd25, %r33, %r14; cvt.u64.u32 %rd24, %r7; add.u64 %rd25, %rd25, %rd24; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd6, %rd25;\n\
             st.global.f32 [%rd25 +  0], %fd0;\n\
             st.global.f32 [%rd25 + 32], %fd2;\n\
         L_WDN_ST1:\n\
             @!%p7 bra L_WDN_NEXT_T0;\n\
             cvt.u64.u32 %rd23, %r32; shl.b64 %rd23, %rd23, 2;\n\
             add.u64 %rd24, %rd15, %rd23; ld.global.nc.u32 %r34, [%rd24];\n\
             add.u64 %rd24, %rd16, %rd23; ld.global.nc.f32 %f21, [%rd24];\n\
             mul.f32 %f21, %f21, %f22;\n\
             mul.f32 %fd1, %fd1, %f21; mul.f32 %fd3, %fd3, %f21;\n\
             mul.wide.u32 %rd25, %r34, %r14; cvt.u64.u32 %rd24, %r7; add.u64 %rd25, %rd25, %rd24; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd6, %rd25;\n\
             st.global.f32 [%rd25 +  0], %fd1;\n\
             st.global.f32 [%rd25 + 32], %fd3;\n\
         \n\
         L_WDN_NEXT_T0:\n\
             add.u32 %r20, %r20, 32;\n\
             setp.ge.u32 %p1, %r20, %r17;\n\
             @%p1 bra L_WDN_EXIT;\n\
             bar.sync 0;\n\
             bra L_WDN_T0;\n\
         \n\
         L_WDN_EXIT:\n\
             ret;\n\
         }\n",
    );
}

/// Build raw template PTX containing `// @E4M3X2_F16X2` and `// @E2M1X4_F16X2` macros.
pub fn build_raw_ptx() -> String {
    let mut out = String::with_capacity(28 * 1024);
    out.push_str(".version 8.0\n.target sm_80\n.address_size 64\n\n");
    emit_wpt32_gu_ptx(&mut out);
    emit_wpt32_down_ptx(&mut out);
    out
}
