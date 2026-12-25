//! Arena B V5 High-Throughput Decode, Dual-Mode MoE, and K=128 Prefill Kernels (`ptx_sm120_fast5.rs`).
//!
//! Brand-new PTX module (never loaded on Hopper `use_hopper_wgmma`, leaving all frozen Hopper
//! and prior PTX module hashes 0-ULP untouched):
//!
//! Portable (`sm_80`/`sm_86`/`sm_89`) + Native Blackwell (`sm_120a`/`sm_121a`):
//! 1. `sm120_nvfp4_moe_ptrtbl_reg_gu`               - Dual-mode (VRAM slab OR ptr table) register-only m16n8k16 MoE GU+SwiGLU
//! 2. `sm120_nvfp4_moe_ptrtbl_reg_down`             - Dual-mode (VRAM slab OR ptr table) register-only m16n8k16 MoE Down+Weight+Scatter
//! 3. `sm120_nvfp4_reg_hmma_gemm_bm8_bn16_sk8_f32`  - 8-warp Split-K (SK=8, 256 th) BM=8 BN=16 register-only NVFP4 GEMM (0-ULP M=1..64)
//! 4. `sm120_nvfp4_reg_hmma_swiglu_gu_bm8_bn16_sk8_f32` - 8-warp Split-K (SK=8, 256 th) BM=8 BN=16 register-only NVFP4 Gate+Up+SwiGLU
//! 5. `sm86_fp8_reg_hmma_gemm_bm8_bn16_sk4_f32`     - Low-register BM=8 BN=16 SK=4 FP8-b128 HMMA decode (3x occupancy on Ampere sm_86)
//!
//! Native Blackwell (`sm_120a`/`sm_121a`) ONLY (PTX 8.7 `mxf4nvf4`):
//! 6. `sm120_mxf4_decode_bm8_bn16_sk8_f32`          - 8-warp Split-K native mxf4nvf4 m16n8k64 decode GEMM (0-ULP M=1..64)
//! 7. `sm120_mxf4_swiglu_gu_bm8_bn16_sk8_f32`       - 8-warp Split-K native mxf4nvf4 m16n8k64 fused Gate+Up+SwiGLU (0-ULP M=1..64)
//! 8. `sm120_nvfp4_moe_ptrtbl_mxf4_gu_f32`          - Dual-mode (VRAM slab OR ptr table) native mxf4nvf4 MoE Prefill GU+SwiGLU
//! 9. `sm120_nvfp4_moe_ptrtbl_mxf4_down_f32`        - Dual-mode (VRAM slab OR ptr table) native mxf4nvf4 MoE Prefill Down+Weight+Scatter
//! 10. `sm120_mxf4_prefill_128x128_k128_2s_f32`     - 128N x 128M x 128K 2-stage cp.async.cg mxf4nvf4 prefill (32 MMAs/step, 36 KiB SMEM)
//! 11. `sm120_mxf4_swiglu_gu_64x128_k128_2s_f32`    - 64I x 128M x 128K 2-stage cp.async.cg fused Gate+Up+SwiGLU (32 MMAs/step, 36 KiB SMEM)

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_fast5.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

fn emit_reg_substeps_gemm(out: &mut String) {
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
        let x_off0 = sub * 64;
        let x_off1 = x_off0 + 32;
        let src_reg = match src_off {
            0 => "%r19",
            1 => "%r21",
            2 => "%r22",
            _ => "%r23",
        };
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
             \x20   mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%pr0 ld.global.nc.v2.f32 {{%fx0, %fx1}}, [%rd24 + {x_off0}];\n\
             \x20   @%pr0 ld.global.nc.v2.f32 {{%fx2, %fx3}}, [%rd24 + {x_off1}];\n\
             \x20   @%pr0 cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;\n\
             \x20   @%pr0 cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
}

fn emit_reg_substeps_preloaded_x(out: &mut String, acc: &str) {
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
        let xb0 = sub * 2;
        let xb1 = sub * 2 + 1;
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
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{xb0}, %xb{xb1}}}, {acc};"
        );
    }
}

/// Emit deterministic 8-warp binary tree reduction from `[ptr + 0..3584]` (stride 512 B) into `dst0..dst3`.
fn emit_sk8_tree_reduce(out: &mut String, ptr: &str, d0: &str, d1: &str, d2: &str, d3: &str) {
    let _ = writeln!(
        out,
        "    ld.shared.v4.f32 {{{d0}, {d1}, {d2}, {d3}}}, [{ptr} +    0];\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{ptr} +  512];\n\
         \x20   add.rn.f32 {d0}, {d0}, %fx0; add.rn.f32 {d1}, {d1}, %fx1; add.rn.f32 {d2}, {d2}, %fx2; add.rn.f32 {d3}, {d3}, %fx3;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{ptr} + 1024];\n\
         \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [{ptr} + 1536];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5; add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
         \x20   add.rn.f32 {d0}, {d0}, %fx0; add.rn.f32 {d1}, {d1}, %fx1; add.rn.f32 {d2}, {d2}, %fx2; add.rn.f32 {d3}, {d3}, %fx3;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{ptr} + 2048];\n\
         \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [{ptr} + 2560];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5; add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
         \x20   add.rn.f32 {d0}, {d0}, %fx0; add.rn.f32 {d1}, {d1}, %fx1; add.rn.f32 {d2}, {d2}, %fx2; add.rn.f32 {d3}, {d3}, %fx3;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{ptr} + 3072];\n\
         \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [{ptr} + 3584];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5; add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
         \x20   add.rn.f32 {d0}, {d0}, %fx0; add.rn.f32 {d1}, {d1}, %fx1; add.rn.f32 {d2}, {d2}, %fx2; add.rn.f32 {d3}, {d3}, %fx3;"
    );
}

/// Raw PTX containing the 5 portable/Blackwell register-only HMMA decode & dual-mode MoE kernels.
fn build_raw_portable_ptx() -> String {
    let mut s = String::with_capacity(64_000);
    s.push_str(
        r#".version 8.0
.target sm_80
.address_size 64

// ============================================================================
// 1. sm120_nvfp4_moe_ptrtbl_reg_gu
//    Dual-mode (p_slab when p_ptrs == 0, else p_ptrs[eid]) zero-SMEM register-only
//    m16n8k16 NVFP4 MoE Gate+Up+SwiGLU. 0-ULP placement-invariant & B=1..64 BI!
//    Grid: (I/16, min(m*8, 256), 1), Block: (128, 1, 1), SMEM: 4 KB (epilogue only).
// ============================================================================
.visible .entry sm120_nvfp4_moe_ptrtbl_reg_gu(
    .param .u64 p_x,
    .param .u64 p_slab,
    .param .u64 p_ptrs,
    .param .u64 p_scale2,
    .param .u64 p_bucket_pairs,
    .param .u64 p_bucket_cnt,
    .param .u64 p_act_out,
    .param .u64 p_stride,
    .param .u32 p_off_gw,
    .param .u32 p_off_gs,
    .param .u32 p_off_uw,
    .param .u32 p_off_us,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .u32 p_max_m
)
{
    .shared .align 16 .b8 s_red[4096];
    .reg .pred %p<14>, %pr0;
    .reg .b16  %he0;
    .reg .b32  %ma<4>, %sc<3>, %xb<16>;
    .reg .u32  %r<44>, %rw<8>, %rs<2>, %sg<2>, %sh<2>;
    .reg .u64  %rd<34>;
    .reg .f32  %fg<4>, %fu<4>, %fx<8>, %ft<4>, %fgsc2, %fusc2;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd32, [p_ptrs];
    ld.param.u64 %rd2, [p_scale2];
    ld.param.u64 %rd3, [p_bucket_pairs];
    ld.param.u64 %rd13, [p_bucket_cnt];
    ld.param.u64 %rd17, [p_act_out];
    ld.param.u64 %rd18, [p_stride];
    ld.param.u32 %r26, [p_off_gw];
    ld.param.u32 %r27, [p_off_gs];
    ld.param.u32 %r32, [p_off_uw];
    ld.param.u32 %r33, [p_off_us];
    ld.param.u32 %r12, [p_H];
    ld.param.u32 %r11, [p_I];
    ld.param.u32 %r34, [p_max_m];

    mov.u32 %r35, %ctaid.y;
    add.u32 %r35, %r35, 256;
    cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;
    ld.global.nc.u32 %r35, [%rd8];
    setp.eq.u32 %p0, %r35, 0xffffffff;
    @%p0 bra L_PMGU_EXIT;

    cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;
    ld.global.nc.u32 %r10, [%rd8];
    setp.eq.u32 %p0, %r10, 0;
    @%p0 bra L_PMGU_EXIT;

    mul.lo.u32 %r37, %r35, 3;
    cvt.u64.u32 %rd8, %r37; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;
    ld.global.nc.f32 %fgsc2, [%rd8 + 0];
    ld.global.nc.f32 %fusc2, [%rd8 + 4];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    shr.u32 %r3, %r2, 2;
    and.b32 %r4, %r2, 3;
    shl.b32 %r19, %r3, 2;
    add.u32 %r21, %r19, 1;
    add.u32 %r22, %r19, 2;
    add.u32 %r23, %r19, 3;
    mul.lo.u32 %r20, %r4, 0x0011;
    add.u32 %r20, %r20, 0x0040;

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;
    add.u32 %r7, %r5, %r3;
    add.u32 %r8, %r7, 8;

    // Dual-mode expert base: ptrtbl when p_ptrs != 0 else slab + eid * stride
    setp.ne.u64 %p0, %rd32, 0;
    @%p0 bra L_PMGU_PTRS;
    cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd18; add.u64 %rd8, %rd1, %rd8;
    bra L_PMGU_BASE_OK;
L_PMGU_PTRS:
    cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd32, %rd8;
    ld.global.nc.u64 %rd8, [%rd8];
L_PMGU_BASE_OK:
    shr.u32 %r14, %r12, 1;
    shl.b32 %r9, %r4, 4;
    mul.wide.u32 %rd9, %r7, %r14; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;
    cvt.u64.u32 %rd5, %r26; add.u64 %rd5, %rd8, %rd5; add.u64 %rd5, %rd5, %rd9;
    cvt.u64.u32 %rd26, %r32; add.u64 %rd26, %rd8, %rd26; add.u64 %rd26, %rd26, %rd9;
    shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;

    shr.u32 %r13, %r12, 4;
    setp.eq.u32 %p6, %r4, 0;
    setp.lt.u32 %p11, %r4, 2;
    selp.u32 %r16, %r7, %r8, %p6;
    mul.wide.u32 %rd9, %r16, %r13;
    cvt.u64.u32 %rd6, %r27; add.u64 %rd6, %rd8, %rd6; add.u64 %rd6, %rd6, %rd9;
    cvt.u64.u32 %rd27, %r33; add.u64 %rd27, %rd8, %rd27; add.u64 %rd27, %rd27, %rd9;

    mul.wide.u32 %rd9, %r35, %r34; shl.b64 %rd9, %rd9, 2; add.u64 %rd14, %rd3, %rd9;
    shr.u32 %r15, %r12, 7;

    mov.u32 %r6, 0;
L_PMGU_T0:
    setp.ge.u32 %p0, %r6, %r10;
    @%p0 bra L_PMGU_EXIT;

    add.u32 %r17, %r6, %r3;
    setp.lt.u32 %pr0, %r17, %r10;
    mov.u64 %rd7, %rd0;
    @!%pr0 bra L_PMGU_XP_OK;
    cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd14, %rd9;
    ld.global.nc.u32 %r17, [%rd9];
    shr.u32 %r17, %r17, 3;
    shl.b32 %r18, %r4, 1;
    mul.wide.u32 %rd7, %r17, %r12; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;
    shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;
L_PMGU_XP_OK:

    mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;
    mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;

    mov.u32 %r25, %r1;
L_PMGU_KB:
    setp.ge.u32 %p1, %r25, %r15;
    @%p1 bra L_PMGU_RED;

    cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;
    mov.b32 %xb0,  0; mov.b32 %xb1,  0; mov.b32 %xb2,  0; mov.b32 %xb3,  0;
    mov.b32 %xb4,  0; mov.b32 %xb5,  0; mov.b32 %xb6,  0; mov.b32 %xb7,  0;
    mov.b32 %xb8,  0; mov.b32 %xb9,  0; mov.b32 %xb10, 0; mov.b32 %xb11, 0;
    mov.b32 %xb12, 0; mov.b32 %xb13, 0; mov.b32 %xb14, 0; mov.b32 %xb15, 0;
    @!%pr0 bra L_PMGU_XD;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 +   0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 +  32]; cvt.rn.f16x2.f32 %xb0,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb1,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 +  64]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 +  96]; cvt.rn.f16x2.f32 %xb2,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb3,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 128]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 160]; cvt.rn.f16x2.f32 %xb4,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb5,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 192]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 224]; cvt.rn.f16x2.f32 %xb6,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb7,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 256]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 288]; cvt.rn.f16x2.f32 %xb8,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb9,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 320]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 352]; cvt.rn.f16x2.f32 %xb10, %fx1, %fx0; cvt.rn.f16x2.f32 %xb11, %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 384]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 416]; cvt.rn.f16x2.f32 %xb12, %fx1, %fx0; cvt.rn.f16x2.f32 %xb13, %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 448]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 480]; cvt.rn.f16x2.f32 %xb14, %fx1, %fx0; cvt.rn.f16x2.f32 %xb15, %fx3, %fx2;
L_PMGU_XD:
    shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;
    ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];
    add.u64 %rd20, %rd20, %rd16;
    ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];
    mov.u32 %rs0, 0; mov.u32 %rs1, 0;
    shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;
    @%p11 ld.global.nc.v2.u32 {%rs0, %rs1}, [%rd19];
    shfl.sync.idx.b32 %sg0, %rs0, %r19, 31, 0xffffffff;
    shfl.sync.idx.b32 %sg1, %rs1, %r19, 31, 0xffffffff;
    shfl.sync.idx.b32 %sh0, %rs0, %r21, 31, 0xffffffff;
    shfl.sync.idx.b32 %sh1, %rs1, %r21, 31, 0xffffffff;
"#,
    );
    emit_reg_substeps_preloaded_x(&mut s, "{%fg0, %fg1, %fg2, %fg3}");
    s.push_str(
        r#"
    shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd26, %rd20;
    ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];
    add.u64 %rd20, %rd20, %rd16;
    ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];
    mov.u32 %rs0, 0; mov.u32 %rs1, 0;
    shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd27, %rd19;
    @%p11 ld.global.nc.v2.u32 {%rs0, %rs1}, [%rd19];
    shfl.sync.idx.b32 %sg0, %rs0, %r19, 31, 0xffffffff;
    shfl.sync.idx.b32 %sg1, %rs1, %r19, 31, 0xffffffff;
    shfl.sync.idx.b32 %sh0, %rs0, %r21, 31, 0xffffffff;
    shfl.sync.idx.b32 %sh1, %rs1, %r21, 31, 0xffffffff;
"#,
    );
    emit_reg_substeps_preloaded_x(&mut s, "{%fu0, %fu1, %fu2, %fu3}");
    s.push_str(
        r#"
    add.u32 %r25, %r25, 4;
    bra L_PMGU_KB;

L_PMGU_RED:
    mov.u64 %rd8, s_red;
    shl.b32 %r28, %r1, 9;
    shl.b32 %r29, %r2, 4;
    add.u32 %r28, %r28, %r29;
    cvt.u64.u32 %rd9, %r28; add.u64 %rd9, %rd8, %rd9;
    st.shared.v4.f32 [%rd9 +    0], {%fg0, %fg1, %fg2, %fg3};
    st.shared.v4.f32 [%rd9 + 2048], {%fu0, %fu1, %fu2, %fu3};
    bar.sync 0;

    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra L_PMGU_NEXT_T0;

    cvt.u64.u32 %rd10, %r29; add.u64 %rd10, %rd8, %rd10;
    ld.shared.v4.f32 {%fg0, %fg1, %fg2, %fg3}, [%rd10 +    0];
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd10 +  512];
    add.rn.f32 %fg0, %fg0, %fx0; add.rn.f32 %fg1, %fg1, %fx1; add.rn.f32 %fg2, %fg2, %fx2; add.rn.f32 %fg3, %fg3, %fx3;
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd10 + 1024];
    ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd10 + 1536];
    add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5; add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;
    add.rn.f32 %fg0, %fg0, %fx0; add.rn.f32 %fg1, %fg1, %fx1; add.rn.f32 %fg2, %fg2, %fx2; add.rn.f32 %fg3, %fg3, %fx3;
    mul.rn.f32 %fg0, %fg0, %fgsc2; mul.rn.f32 %fg1, %fg1, %fgsc2; mul.rn.f32 %fg2, %fg2, %fgsc2; mul.rn.f32 %fg3, %fg3, %fgsc2;

    add.u64 %rd10, %rd10, 2048;
    ld.shared.v4.f32 {%fu0, %fu1, %fu2, %fu3}, [%rd10 +    0];
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd10 +  512];
    add.rn.f32 %fu0, %fu0, %fx0; add.rn.f32 %fu1, %fu1, %fx1; add.rn.f32 %fu2, %fu2, %fx2; add.rn.f32 %fu3, %fu3, %fx3;
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd10 + 1024];
    ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd10 + 1536];
    add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5; add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;
    add.rn.f32 %fu0, %fu0, %fx0; add.rn.f32 %fu1, %fu1, %fx1; add.rn.f32 %fu2, %fu2, %fx2; add.rn.f32 %fu3, %fu3, %fx3;
    mul.rn.f32 %fu0, %fu0, %fusc2; mul.rn.f32 %fu1, %fu1, %fusc2; mul.rn.f32 %fu2, %fu2, %fusc2; mul.rn.f32 %fu3, %fu3, %fusc2;

    mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;
    mul.rn.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fg1, %fg1, %ft1; mul.rn.f32 %fg1, %fg1, %fu1;
    mul.rn.f32 %ft2, %fg2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 %fg2, %fg2, %ft2; mul.rn.f32 %fg2, %fg2, %fu2;
    mul.rn.f32 %ft3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 %fg3, %fg3, %ft3; mul.rn.f32 %fg3, %fg3, %fu3;

    shl.b32 %r28, %r4, 1; add.u32 %r28, %r6, %r28;
    setp.lt.u32 %p3, %r28, %r10;
    @!%p3 bra L_PMGU_NEXT_T0;
    cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;
    ld.global.nc.u32 %r29, [%rd11];
    mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;
    st.global.f32 [%rd11 +  0], %fg0;
    st.global.f32 [%rd11 + 32], %fg2;

    add.u32 %r28, %r28, 1;
    setp.lt.u32 %p4, %r28, %r10;
    @!%p4 bra L_PMGU_NEXT_T0;
    cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;
    ld.global.nc.u32 %r29, [%rd11];
    mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;
    st.global.f32 [%rd11 +  0], %fg1;
    st.global.f32 [%rd11 + 32], %fg3;

L_PMGU_NEXT_T0:
    add.u32 %r6, %r6, 8;
    setp.ge.u32 %p7, %r6, %r10;
    @%p7 bra L_PMGU_EXIT;
    bar.sync 0;
    bra L_PMGU_T0;

L_PMGU_EXIT:
    ret;
}

// ============================================================================
// 2. sm120_nvfp4_moe_ptrtbl_reg_down
//    Dual-mode (p_slab when p_ptrs == 0, else p_ptrs[eid]) zero-SMEM register-only
//    m16n8k16 NVFP4 MoE Down+Weight+Scatter. 0-ULP placement-invariant & B=1..64 BI!
//    Grid: (H/16, min(m*8, 256), 1), Block: (128, 1, 1), SMEM: 2 KB (epilogue only).
// ============================================================================
.visible .entry sm120_nvfp4_moe_ptrtbl_reg_down(
    .param .u64 p_act_in,
    .param .u64 p_slab,
    .param .u64 p_ptrs,
    .param .u64 p_scale2,
    .param .u64 p_bucket_pairs,
    .param .u64 p_bucket_wts,
    .param .u64 p_bucket_cnt,
    .param .u64 p_tmp_out,
    .param .u64 p_stride,
    .param .u32 p_off_dw,
    .param .u32 p_off_ds,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .u32 p_max_m
)
{
    .shared .align 16 .b8 s_red[2048];
    .reg .pred %p<14>, %pr0;
    .reg .b16  %he0;
    .reg .b32  %ma<4>, %sc<3>, %xb<16>;
    .reg .u32  %r<44>, %rw<8>, %rs<2>, %sg<2>, %sh<2>;
    .reg .u64  %rd<34>;
    .reg .f32  %fa<4>, %fx<8>, %fsc2, %fw;

    ld.param.u64 %rd0, [p_act_in];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd32, [p_ptrs];
    ld.param.u64 %rd2, [p_scale2];
    ld.param.u64 %rd3, [p_bucket_pairs];
    ld.param.u64 %rd4, [p_bucket_wts];
    ld.param.u64 %rd13, [p_bucket_cnt];
    ld.param.u64 %rd17, [p_tmp_out];
    ld.param.u64 %rd18, [p_stride];
    ld.param.u32 %r26, [p_off_dw];
    ld.param.u32 %r27, [p_off_ds];
    ld.param.u32 %r11, [p_H];
    ld.param.u32 %r12, [p_I];
    ld.param.u32 %r34, [p_max_m];

    mov.u32 %r35, %ctaid.y;
    add.u32 %r35, %r35, 256;
    cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;
    ld.global.nc.u32 %r35, [%rd8];
    setp.eq.u32 %p0, %r35, 0xffffffff;
    @%p0 bra L_PMDN_EXIT;

    cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;
    ld.global.nc.u32 %r10, [%rd8];
    setp.eq.u32 %p0, %r10, 0;
    @%p0 bra L_PMDN_EXIT;

    mul.lo.u32 %r37, %r35, 3; add.u32 %r37, %r37, 2;
    cvt.u64.u32 %rd8, %r37; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;
    ld.global.nc.f32 %fsc2, [%rd8];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    shr.u32 %r3, %r2, 2;
    and.b32 %r4, %r2, 3;
    shl.b32 %r19, %r3, 2;
    add.u32 %r21, %r19, 1;
    add.u32 %r22, %r19, 2;
    add.u32 %r23, %r19, 3;
    mul.lo.u32 %r20, %r4, 0x0011;
    add.u32 %r20, %r20, 0x0040;

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;
    add.u32 %r7, %r5, %r3;
    add.u32 %r8, %r7, 8;

    // Dual-mode expert base: ptrtbl when p_ptrs != 0 else slab + eid * stride
    setp.ne.u64 %p0, %rd32, 0;
    @%p0 bra L_PMDN_PTRS;
    cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd18; add.u64 %rd8, %rd1, %rd8;
    bra L_PMDN_BASE_OK;
L_PMDN_PTRS:
    cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd32, %rd8;
    ld.global.nc.u64 %rd8, [%rd8];
L_PMDN_BASE_OK:
    shr.u32 %r14, %r12, 1;
    shl.b32 %r9, %r4, 4;
    mul.wide.u32 %rd9, %r7, %r14; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;
    cvt.u64.u32 %rd5, %r26; add.u64 %rd5, %rd8, %rd5; add.u64 %rd5, %rd5, %rd9;
    shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;

    shr.u32 %r13, %r12, 4;
    setp.eq.u32 %p6, %r4, 0;
    setp.lt.u32 %p11, %r4, 2;
    selp.u32 %r16, %r7, %r8, %p6;
    mul.wide.u32 %rd9, %r16, %r13;
    cvt.u64.u32 %rd6, %r27; add.u64 %rd6, %rd8, %rd6; add.u64 %rd6, %rd6, %rd9;

    mul.wide.u32 %rd9, %r35, %r34; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd14, %rd3, %rd9;
    add.u64 %rd15, %rd4, %rd9;
    shr.u32 %r15, %r12, 7;

    mov.u32 %r6, 0;
L_PMDN_T0:
    setp.ge.u32 %p0, %r6, %r10;
    @%p0 bra L_PMDN_EXIT;

    add.u32 %r17, %r6, %r3;
    setp.lt.u32 %pr0, %r17, %r10;
    mov.u64 %rd7, %rd0;
    @!%pr0 bra L_PMDN_XP_OK;
    cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd14, %rd9;
    ld.global.nc.u32 %r17, [%rd9];
    shl.b32 %r18, %r4, 1;
    mul.wide.u32 %rd7, %r17, %r12; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;
    shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;
L_PMDN_XP_OK:

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;

    mov.u32 %r25, %r1;
L_PMDN_KB:
    setp.ge.u32 %p1, %r25, %r15;
    @%p1 bra L_PMDN_RED;

    cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;
    mov.b32 %xb0,  0; mov.b32 %xb1,  0; mov.b32 %xb2,  0; mov.b32 %xb3,  0;
    mov.b32 %xb4,  0; mov.b32 %xb5,  0; mov.b32 %xb6,  0; mov.b32 %xb7,  0;
    mov.b32 %xb8,  0; mov.b32 %xb9,  0; mov.b32 %xb10, 0; mov.b32 %xb11, 0;
    mov.b32 %xb12, 0; mov.b32 %xb13, 0; mov.b32 %xb14, 0; mov.b32 %xb15, 0;
    @!%pr0 bra L_PMDN_XD;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 +   0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 +  32]; cvt.rn.f16x2.f32 %xb0,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb1,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 +  64]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 +  96]; cvt.rn.f16x2.f32 %xb2,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb3,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 128]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 160]; cvt.rn.f16x2.f32 %xb4,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb5,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 192]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 224]; cvt.rn.f16x2.f32 %xb6,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb7,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 256]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 288]; cvt.rn.f16x2.f32 %xb8,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb9,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 320]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 352]; cvt.rn.f16x2.f32 %xb10, %fx1, %fx0; cvt.rn.f16x2.f32 %xb11, %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 384]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 416]; cvt.rn.f16x2.f32 %xb12, %fx1, %fx0; cvt.rn.f16x2.f32 %xb13, %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 448]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 480]; cvt.rn.f16x2.f32 %xb14, %fx1, %fx0; cvt.rn.f16x2.f32 %xb15, %fx3, %fx2;
L_PMDN_XD:
    shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;
    ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];
    add.u64 %rd20, %rd20, %rd16;
    ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];
    mov.u32 %rs0, 0; mov.u32 %rs1, 0;
    shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;
    @%p11 ld.global.nc.v2.u32 {%rs0, %rs1}, [%rd19];
    shfl.sync.idx.b32 %sg0, %rs0, %r19, 31, 0xffffffff;
    shfl.sync.idx.b32 %sg1, %rs1, %r19, 31, 0xffffffff;
    shfl.sync.idx.b32 %sh0, %rs0, %r21, 31, 0xffffffff;
    shfl.sync.idx.b32 %sh1, %rs1, %r21, 31, 0xffffffff;
"#,
    );
    emit_reg_substeps_preloaded_x(&mut s, "{%fa0, %fa1, %fa2, %fa3}");
    s.push_str(
        r#"
    add.u32 %r25, %r25, 4;
    bra L_PMDN_KB;

L_PMDN_RED:
    mov.u64 %rd8, s_red;
    shl.b32 %r28, %r1, 9;
    shl.b32 %r29, %r2, 4;
    add.u32 %r28, %r28, %r29;
    cvt.u64.u32 %rd9, %r28; add.u64 %rd9, %rd8, %rd9;
    st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};
    bar.sync 0;

    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra L_PMDN_NEXT_T0;

    cvt.u64.u32 %rd10, %r29; add.u64 %rd10, %rd8, %rd10;
    ld.shared.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd10 +    0];
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd10 +  512];
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1; add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd10 + 1024];
    ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd10 + 1536];
    add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5; add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1; add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;
    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2; mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;

    shl.b32 %r28, %r4, 1; add.u32 %r28, %r6, %r28;
    setp.lt.u32 %p3, %r28, %r10;
    @!%p3 bra L_PMDN_NEXT_T0;
    cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd14, %rd11; ld.global.nc.u32 %r29, [%rd12];
    add.u64 %rd12, %rd15, %rd11; ld.global.nc.f32 %fw,  [%rd12];
    mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;
    mul.rn.f32 %fa0, %fa0, %fw; mul.rn.f32 %fa2, %fa2, %fw;
    st.global.f32 [%rd11 +  0], %fa0;
    st.global.f32 [%rd11 + 32], %fa2;

    add.u32 %r28, %r28, 1;
    setp.lt.u32 %p4, %r28, %r10;
    @!%p4 bra L_PMDN_NEXT_T0;
    cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd14, %rd11; ld.global.nc.u32 %r29, [%rd12];
    add.u64 %rd12, %rd15, %rd11; ld.global.nc.f32 %fw,  [%rd12];
    mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;
    mul.rn.f32 %fa1, %fa1, %fw; mul.rn.f32 %fa3, %fa3, %fw;
    st.global.f32 [%rd11 +  0], %fa1;
    st.global.f32 [%rd11 + 32], %fa3;

L_PMDN_NEXT_T0:
    add.u32 %r6, %r6, 8;
    setp.ge.u32 %p7, %r6, %r10;
    @%p7 bra L_PMDN_EXIT;
    bar.sync 0;
    bra L_PMDN_T0;

L_PMDN_EXIT:
    ret;
}

// ============================================================================
// 3. sm120_nvfp4_reg_hmma_gemm_bm8_bn16_sk8_f32
//    Grid: (ceil(N/16), ceil(M/8), 1), Block: (256, 1, 1) (8-warp Split-K!).
//    SMEM: 4 KB (epilogue only). 512B contiguous W/row across 8 warps! 0-ULP M=1..64.
// ============================================================================
.visible .entry sm120_nvfp4_reg_hmma_gemm_bm8_bn16_sk8_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_s,
    .param .f32 p_scale2,
    .param .u64 p_out,
    .param .u64 p_accum_scale,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K
)
{
    .shared .align 16 .b8 s_red[4096];
    .reg .pred %p<14>, %pr0;
    .reg .b16  %he0;
    .reg .b32  %ma<4>, %mb<2>, %sc<3>;
    .reg .u32  %r<44>, %rw<8>, %rs<2>, %sg<2>, %sh<2>;
    .reg .u64  %rd<26>;
    .reg .f32  %fa<4>, %fx<8>, %fsc2;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_s];
    ld.param.f32 %fsc2, [p_scale2];
    ld.param.u64 %rd3, [p_out];
    ld.param.u64 %rd4, [p_accum_scale];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_N];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;            // warp 0..7
    and.b32 %r2, %r0, 31;           // lane 0..31
    shr.u32 %r3, %r2, 2;            // g 0..7
    and.b32 %r4, %r2, 3;            // t 0..3
    shl.b32 %r19, %r3, 2;
    add.u32 %r21, %r19, 1;
    add.u32 %r22, %r19, 2;
    add.u32 %r23, %r19, 3;
    mul.lo.u32 %r20, %r4, 0x0011;
    add.u32 %r20, %r20, 0x0040;

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4; // cta_n
    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3; // cta_m
    setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_SK8D_EXIT;
    sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8; // r_lim in 1..8
    setp.lt.u32 %pr0, %r3, %r24;

    add.u32 %r7, %r5, %r3;
    add.u32 %r8, %r7, 8;
    setp.lt.u32 %p9, %r7, %r11;
    setp.lt.u32 %p10, %r8, %r11;
    shr.u32 %r14, %r12, 1;
    shl.b32 %r9, %r4, 4;
    mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;
    shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;

    shr.u32 %r13, %r12, 4;
    setp.eq.u32 %p6, %r4, 0;
    setp.eq.u32 %p7, %r4, 1;
    and.pred %p12, %p6, %p9;
    and.pred %p13, %p7, %p10;
    or.pred %p11, %p12, %p13;
    selp.u32 %r16, %r7, %r8, %p6;
    mul.wide.u32 %rd6, %r16, %r13; add.u64 %rd6, %rd2, %rd6;

    sub.u32 %r17, %r24, 1; min.u32 %r17, %r3, %r17; add.u32 %r17, %r6, %r17;
    shl.b32 %r18, %r4, 1;
    mul.wide.u32 %rd7, %r17, %r12; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;
    shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;

    shr.u32 %r15, %r12, 7;
    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;

    mov.u32 %r25, %r1;              // kb = warp (0..7), step +8
L_SK8D_KB:
    setp.ge.u32 %p1, %r25, %r15;
    @%p1 bra L_SK8D_RED;

    shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;
    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;
    @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];
    add.u64 %rd20, %rd20, %rd16;
    mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;
    @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];

    mov.u32 %rs0, 0; mov.u32 %rs1, 0;
    shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;
    @%p11 ld.global.nc.v2.u32 {%rs0, %rs1}, [%rd19];
    shfl.sync.idx.b32 %sg0, %rs0, %r19, 31, 0xffffffff;
    shfl.sync.idx.b32 %sg1, %rs1, %r19, 31, 0xffffffff;
    shfl.sync.idx.b32 %sh0, %rs0, %r21, 31, 0xffffffff;
    shfl.sync.idx.b32 %sh1, %rs1, %r21, 31, 0xffffffff;

    cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;
"#,
    );
    emit_reg_substeps_gemm(&mut s);
    s.push_str(
        r#"
    add.u32 %r25, %r25, 8;
    bra L_SK8D_KB;

L_SK8D_RED:
    mov.u64 %rd8, s_red;
    shl.b32 %r26, %r1, 9;
    shl.b32 %r27, %r2, 4;
    add.u32 %r26, %r26, %r27;
    cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;
    st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};
    bar.sync 0;

    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra L_SK8D_EXIT;

    cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;
"#,
    );
    emit_sk8_tree_reduce(&mut s, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    s.push_str(
        r#"    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2; mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;

    setp.ne.u64 %p5, %rd4, 0;
    shl.b32 %r28, %r4, 1;
    setp.lt.u32 %p3, %r28, %r24;
    @!%p3 bra L_SK8D_EXIT;
    add.u32 %r29, %r6, %r28;
    mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    @!%p5 bra L_SK8D_S0;
    cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];
    @%p9  ld.global.f32 %fx1, [%rd11];      @%p9  fma.rn.f32 %fa0, %fa0, %fx0, %fx1;
    @%p10 ld.global.f32 %fx2, [%rd11 + 32]; @%p10 fma.rn.f32 %fa2, %fa2, %fx0, %fx2;
L_SK8D_S0:
    @%p9  st.global.f32 [%rd11], %fa0;
    @%p10 st.global.f32 [%rd11 + 32], %fa2;

    add.u32 %r28, %r28, 1;
    setp.lt.u32 %p4, %r28, %r24;
    @!%p4 bra L_SK8D_EXIT;
    add.u32 %r29, %r6, %r28;
    mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    @!%p5 bra L_SK8D_S1;
    cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];
    @%p9  ld.global.f32 %fx1, [%rd11];      @%p9  fma.rn.f32 %fa1, %fa1, %fx0, %fx1;
    @%p10 ld.global.f32 %fx2, [%rd11 + 32]; @%p10 fma.rn.f32 %fa3, %fa3, %fx0, %fx2;
L_SK8D_S1:
    @%p9  st.global.f32 [%rd11], %fa1;
    @%p10 st.global.f32 [%rd11 + 32], %fa3;

L_SK8D_EXIT:
    ret;
}

// ============================================================================
// 4. sm120_nvfp4_reg_hmma_swiglu_gu_bm8_bn16_sk8_f32
//    Grid: (ceil(I/16), ceil(M/8), 1), Block: (256, 1, 1) (8-warp Split-K!).
//    SMEM: 8 KB (epilogue only). Preloads X once into registers, computes Gate+Up+SwiGLU.
// ============================================================================
.visible .entry sm120_nvfp4_reg_hmma_swiglu_gu_bm8_bn16_sk8_f32(
    .param .u64 p_x,
    .param .u64 p_wg,
    .param .u64 p_sg,
    .param .f32 p_s2g,
    .param .u64 p_wu,
    .param .u64 p_su,
    .param .f32 p_s2u,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_I,
    .param .u32 p_K
)
{
    .shared .align 16 .b8 s_red[8192];
    .reg .pred %p<14>, %pr0;
    .reg .b16  %he0;
    .reg .b32  %ma<4>, %sc<3>, %xb<16>;
    .reg .u32  %r<44>, %rw<8>, %rs<2>, %sg<2>, %sh<2>;
    .reg .u64  %rd<30>;
    .reg .f32  %fg<4>, %fu<4>, %fx<8>, %ft<4>, %fgsc2, %fusc2;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_wg];
    ld.param.u64 %rd2, [p_sg];
    ld.param.f32 %fgsc2, [p_s2g];
    ld.param.u64 %rd26, [p_wu];
    ld.param.u64 %rd27, [p_su];
    ld.param.f32 %fusc2, [p_s2u];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_I];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    shr.u32 %r3, %r2, 2;
    and.b32 %r4, %r2, 3;
    shl.b32 %r19, %r3, 2;
    add.u32 %r21, %r19, 1;
    add.u32 %r22, %r19, 2;
    add.u32 %r23, %r19, 3;
    mul.lo.u32 %r20, %r4, 0x0011;
    add.u32 %r20, %r20, 0x0040;

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;
    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;
    setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_SK8S_EXIT;
    sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;
    setp.lt.u32 %pr0, %r3, %r24;

    add.u32 %r7, %r5, %r3;
    add.u32 %r8, %r7, 8;
    setp.lt.u32 %p9, %r7, %r11;
    setp.lt.u32 %p10, %r8, %r11;
    shr.u32 %r14, %r12, 1;
    shl.b32 %r9, %r4, 4;
    mul.wide.u32 %rd9, %r7, %r14; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;
    add.u64 %rd5, %rd1, %rd9;
    add.u64 %rd28, %rd26, %rd9;
    shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;

    shr.u32 %r13, %r12, 4;
    setp.eq.u32 %p6, %r4, 0;
    setp.eq.u32 %p7, %r4, 1;
    and.pred %p12, %p6, %p9;
    and.pred %p13, %p7, %p10;
    or.pred %p11, %p12, %p13;
    selp.u32 %r16, %r7, %r8, %p6;
    mul.wide.u32 %rd9, %r16, %r13;
    add.u64 %rd6, %rd2, %rd9;
    add.u64 %rd29, %rd27, %rd9;

    sub.u32 %r17, %r24, 1; min.u32 %r17, %r3, %r17; add.u32 %r17, %r6, %r17;
    shl.b32 %r18, %r4, 1;
    mul.wide.u32 %rd7, %r17, %r12; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;
    shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;

    shr.u32 %r15, %r12, 7;
    mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;
    mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;

    mov.u32 %r25, %r1;
L_SK8S_KB:
    setp.ge.u32 %p1, %r25, %r15;
    @%p1 bra L_SK8S_RED;

    cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;
    mov.b32 %xb0,  0; mov.b32 %xb1,  0; mov.b32 %xb2,  0; mov.b32 %xb3,  0;
    mov.b32 %xb4,  0; mov.b32 %xb5,  0; mov.b32 %xb6,  0; mov.b32 %xb7,  0;
    mov.b32 %xb8,  0; mov.b32 %xb9,  0; mov.b32 %xb10, 0; mov.b32 %xb11, 0;
    mov.b32 %xb12, 0; mov.b32 %xb13, 0; mov.b32 %xb14, 0; mov.b32 %xb15, 0;
    @!%pr0 bra L_SK8S_XD;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 +   0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 +  32]; cvt.rn.f16x2.f32 %xb0,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb1,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 +  64]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 +  96]; cvt.rn.f16x2.f32 %xb2,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb3,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 128]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 160]; cvt.rn.f16x2.f32 %xb4,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb5,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 192]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 224]; cvt.rn.f16x2.f32 %xb6,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb7,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 256]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 288]; cvt.rn.f16x2.f32 %xb8,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb9,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 320]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 352]; cvt.rn.f16x2.f32 %xb10, %fx1, %fx0; cvt.rn.f16x2.f32 %xb11, %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 384]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 416]; cvt.rn.f16x2.f32 %xb12, %fx1, %fx0; cvt.rn.f16x2.f32 %xb13, %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 448]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 480]; cvt.rn.f16x2.f32 %xb14, %fx1, %fx0; cvt.rn.f16x2.f32 %xb15, %fx3, %fx2;
L_SK8S_XD:
    shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;
    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;
    @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];
    add.u64 %rd20, %rd20, %rd16;
    mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;
    @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];
    mov.u32 %rs0, 0; mov.u32 %rs1, 0;
    shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;
    @%p11 ld.global.nc.v2.u32 {%rs0, %rs1}, [%rd19];
    shfl.sync.idx.b32 %sg0, %rs0, %r19, 31, 0xffffffff;
    shfl.sync.idx.b32 %sg1, %rs1, %r19, 31, 0xffffffff;
    shfl.sync.idx.b32 %sh0, %rs0, %r21, 31, 0xffffffff;
    shfl.sync.idx.b32 %sh1, %rs1, %r21, 31, 0xffffffff;
"#,
    );
    emit_reg_substeps_preloaded_x(&mut s, "{%fg0, %fg1, %fg2, %fg3}");
    s.push_str(
        r#"
    shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd28, %rd20;
    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;
    @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];
    add.u64 %rd20, %rd20, %rd16;
    mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;
    @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];
    mov.u32 %rs0, 0; mov.u32 %rs1, 0;
    shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd29, %rd19;
    @%p11 ld.global.nc.v2.u32 {%rs0, %rs1}, [%rd19];
    shfl.sync.idx.b32 %sg0, %rs0, %r19, 31, 0xffffffff;
    shfl.sync.idx.b32 %sg1, %rs1, %r19, 31, 0xffffffff;
    shfl.sync.idx.b32 %sh0, %rs0, %r21, 31, 0xffffffff;
    shfl.sync.idx.b32 %sh1, %rs1, %r21, 31, 0xffffffff;
"#,
    );
    emit_reg_substeps_preloaded_x(&mut s, "{%fu0, %fu1, %fu2, %fu3}");
    s.push_str(
        r#"
    add.u32 %r25, %r25, 8;
    bra L_SK8S_KB;

L_SK8S_RED:
    mov.u64 %rd8, s_red;
    shl.b32 %r26, %r1, 9;
    shl.b32 %r27, %r2, 4;
    add.u32 %r26, %r26, %r27;
    cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;
    st.shared.v4.f32 [%rd9 +    0], {%fg0, %fg1, %fg2, %fg3};
    st.shared.v4.f32 [%rd9 + 4096], {%fu0, %fu1, %fu2, %fu3};
    bar.sync 0;

    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra L_SK8S_EXIT;

    cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;
"#,
    );
    emit_sk8_tree_reduce(&mut s, "%rd10", "%fg0", "%fg1", "%fg2", "%fg3");
    s.push_str(
        r#"    mul.rn.f32 %fg0, %fg0, %fgsc2; mul.rn.f32 %fg1, %fg1, %fgsc2; mul.rn.f32 %fg2, %fg2, %fgsc2; mul.rn.f32 %fg3, %fg3, %fgsc2;
    add.u64 %rd10, %rd10, 4096;
"#,
    );
    emit_sk8_tree_reduce(&mut s, "%rd10", "%fu0", "%fu1", "%fu2", "%fu3");
    s.push_str(
        r#"    mul.rn.f32 %fu0, %fu0, %fusc2; mul.rn.f32 %fu1, %fu1, %fusc2; mul.rn.f32 %fu2, %fu2, %fusc2; mul.rn.f32 %fu3, %fu3, %fusc2;

    mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;
    mul.rn.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fg1, %fg1, %ft1; mul.rn.f32 %fg1, %fg1, %fu1;
    mul.rn.f32 %ft2, %fg2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 %fg2, %fg2, %ft2; mul.rn.f32 %fg2, %fg2, %fu2;
    mul.rn.f32 %ft3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 %fg3, %fg3, %ft3; mul.rn.f32 %fg3, %fg3, %fu3;

    shl.b32 %r28, %r4, 1;
    setp.lt.u32 %p3, %r28, %r24;
    @!%p3 bra L_SK8S_EXIT;
    add.u32 %r29, %r6, %r28;
    mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    @%p9  st.global.f32 [%rd11 +  0], %fg0;
    @%p10 st.global.f32 [%rd11 + 32], %fg2;

    add.u32 %r28, %r28, 1;
    setp.lt.u32 %p4, %r28, %r24;
    @!%p4 bra L_SK8S_EXIT;
    add.u32 %r29, %r6, %r28;
    mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    @%p9  st.global.f32 [%rd11 +  0], %fg1;
    @%p10 st.global.f32 [%rd11 + 32], %fg3;

L_SK8S_EXIT:
    ret;
}

// ============================================================================
// 5. sm86_fp8_reg_hmma_gemm_bm8_bn16_sk4_f32
//    Low-register BM=8, BN=16, SK=4 FP8-b128 HMMA decode for Ampere (sm_80/sm_86).
//    Only 8 accumulators (vs 64 in bm64) and 9.2 KB SMEM -> 3.3x higher occupancy!
//    Grid: (ceil(N/16), ceil(M/8), 1), Block: (128, 1, 1). 0-ULP identical to bm64 across M=1..64!
// ============================================================================
.visible .entry sm86_fp8_reg_hmma_gemm_bm8_bn16_sk4_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_s,
    .param .u64 p_out,
    .param .u64 p_accum_scale,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K
)
{
    .shared .align 16 .b8 s_buf[9216]; // K-loop: s_w[4][16][144B]=9216B; Epilogue: s_red[4][32][16B]=2048B
    .reg .pred %p<12>, %pr0;
    .reg .b16  %he<4>;
    .reg .b32  %ma<4>, %mb<2>;
    .reg .u32  %r<42>, %rw<8>;
    .reg .u64  %rd<26>, %rd_swl, %rd_swr;
    .reg .f32  %fa<4>, %ft<4>, %fx<8>, %fws;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_s];
    ld.param.u64 %rd3, [p_out];
    ld.param.u64 %rd4, [p_accum_scale];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_N];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    shr.u32 %r3, %r2, 2;
    and.b32 %r4, %r2, 3;

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;
    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;
    setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_S86F_EXIT;
    sub.u32 %r34, %r10, %r6; min.u32 %r34, %r34, 8;
    setp.lt.u32 %pr0, %r3, %r34;

    shr.u32 %r7, %r2, 1;
    and.b32 %r8, %r2, 1; shl.b32 %r8, %r8, 6;
    add.u32 %r9, %r5, %r7;
    setp.lt.u32 %p9, %r9, %r11;
    mul.wide.u32 %rd5, %r9, %r12; cvt.u64.u32 %rd6, %r8; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;

    mov.u64 %rd8, s_buf;
    mul.lo.u32 %r16, %r1, 2304;
    mul.lo.u32 %r17, %r7, 144; add.u32 %r17, %r16, %r17; add.u32 %r17, %r17, %r8;
    cvt.u64.u32 %rd9, %r17; add.u64 %rd_swl, %rd8, %rd9;
    mul.lo.u32 %r18, %r3, 144; add.u32 %r18, %r16, %r18; shl.b32 %r19, %r4, 1; add.u32 %r18, %r18, %r19;
    cvt.u64.u32 %rd9, %r18; add.u64 %rd_swr, %rd8, %rd9;

    sub.u32 %r20, %r34, 1; min.u32 %r20, %r3, %r20; add.u32 %r20, %r6, %r20;
    shl.b32 %r21, %r4, 1;
    mul.wide.u32 %rd7, %r20, %r12; cvt.u64.u32 %rd9, %r21; add.u64 %rd7, %rd7, %rd9;
    shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;

    shr.u32 %r13, %r5, 7;
    shr.u32 %r15, %r12, 7;
    mul.wide.u32 %rd6, %r13, %r15; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.u32 %r25, %r1;
L_S86F_KB:
    setp.ge.u32 %p1, %r25, %r15;
    @%p1 bra L_S86F_RED;

    cvt.u64.u32 %rd10, %r25; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd6, %rd10;
    ld.global.nc.f32 %fws, [%rd10];

    shl.b32 %r28, %r25, 7; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;
    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;
    mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;
    @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20 +  0];
    @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20 + 16];
    st.shared.v4.u32 [%rd_swl +  0], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.u32 [%rd_swl + 16], {%rw4, %rw5, %rw6, %rw7};
    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;
    mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;
    @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20 + 32];
    @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20 + 48];
    st.shared.v4.u32 [%rd_swl + 32], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.u32 [%rd_swl + 48], {%rw4, %rw5, %rw6, %rw7};
    bar.warp.sync 0xffffffff;

    cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;
    mov.f32 %ft0, 0.0; mov.f32 %ft1, 0.0; mov.f32 %ft2, 0.0; mov.f32 %ft3, 0.0;
    mov.u64 %rd21, %rd_swr;
    mov.u64 %rd22, %rd24;
    mov.u32 %r29, 0;
L_S86F_SUB:
    ld.shared.u16 %he0, [%rd21 +    0]; ld.shared.u16 %he1, [%rd21 + 1152];
    ld.shared.u16 %he2, [%rd21 +    8]; ld.shared.u16 %he3, [%rd21 + 1160];
    // @E4M3X2_F16X2 %he0 %ma0
    // @E4M3X2_F16X2 %he1 %ma1
    // @E4M3X2_F16X2 %he2 %ma2
    // @E4M3X2_F16X2 %he3 %ma3
    mov.b32 %mb0, 0; mov.b32 %mb1, 0;
    @%pr0 ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd22 +  0];
    @%pr0 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd22 + 32];
    @%pr0 cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    @%pr0 cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft0, %ft1, %ft2, %ft3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft0, %ft1, %ft2, %ft3};
    add.u64 %rd21, %rd21, 16;
    add.u64 %rd22, %rd22, 64;
    add.u32 %r29, %r29, 1; setp.lt.u32 %p8, %r29, 8; @%p8 bra L_S86F_SUB;

    fma.rn.f32 %fa0, %ft0, %fws, %fa0;
    fma.rn.f32 %fa1, %ft1, %fws, %fa1;
    fma.rn.f32 %fa2, %ft2, %fws, %fa2;
    fma.rn.f32 %fa3, %ft3, %fws, %fa3;
    add.u32 %r25, %r25, 4;
    bra L_S86F_KB;

L_S86F_RED:
    bar.sync 0;
    mov.u64 %rd8, s_buf;
    shl.b32 %r26, %r1, 9;
    shl.b32 %r27, %r2, 4;
    add.u32 %r26, %r26, %r27;
    cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;
    st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};
    bar.sync 0;

    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra L_S86F_EXIT;

    cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;
    ld.shared.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd10 +    0];
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd10 +  512];
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1; add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd10 + 1024];
    ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd10 + 1536];
    add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5; add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1; add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;

    add.u32 %r30, %r5, %r3;
    add.u32 %r31, %r30, 8;
    setp.lt.u32 %p6, %r30, %r11;
    setp.lt.u32 %p7, %r31, %r11;
    setp.ne.u64 %p5, %rd4, 0;

    shl.b32 %r28, %r4, 1;
    setp.lt.u32 %p3, %r28, %r34;
    @!%p3 bra L_S86F_EXIT;
    add.u32 %r29, %r6, %r28;
    mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r30; add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    @!%p5 bra L_S86F_S0;
    cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];
    @%p6 ld.global.f32 %fx1, [%rd11 +  0]; @%p6 fma.rn.f32 %fa0, %fa0, %fx0, %fx1;
    @%p7 ld.global.f32 %fx2, [%rd11 + 32]; @%p7 fma.rn.f32 %fa2, %fa2, %fx0, %fx2;
L_S86F_S0:
    @%p6 st.global.f32 [%rd11 +  0], %fa0;
    @%p7 st.global.f32 [%rd11 + 32], %fa2;

    add.u32 %r28, %r28, 1;
    setp.lt.u32 %p4, %r28, %r34;
    @!%p4 bra L_S86F_EXIT;
    add.u32 %r29, %r6, %r28;
    mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r30; add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    @!%p5 bra L_S86F_S1;
    cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];
    @%p6 ld.global.f32 %fx1, [%rd11 +  0]; @%p6 fma.rn.f32 %fa1, %fa1, %fx0, %fx1;
    @%p7 ld.global.f32 %fx2, [%rd11 + 32]; @%p7 fma.rn.f32 %fa3, %fa3, %fx0, %fx2;
L_S86F_S1:
    @%p6 st.global.f32 [%rd11 +  0], %fa1;
    @%p7 st.global.f32 [%rd11 + 32], %fa3;

L_S86F_EXIT:
    ret;
}
"#,
    );
    s
}

/// Emit one stage of async loads for `sm120_mxf4_prefill_128x128_k128_2s_f32` (`BN=128, BM=128, BK=128`).
fn emit_mxf4_128x128_k128_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r33, {kb_reg}, 6; cvt.u64.u32 %rd25, %r33;\n\
         \x20   shl.b32 %r34, {kb_reg}, 3; cvt.u64.u32 %rd26, %r34;\n\
         \x20   shl.b32 %r35, {stg_reg}, 13; cvt.u64.u32 %rd28, %r35;\n\
         \x20   add.u64 %rd27, %rd6, %rd25;  add.u64 %rd29, %rd13, %rd28;\n\
         \x20   cp.async.cg.shared.global [%rd29 +    0], [%rd27], 16, %r_szw0;\n\
         \x20   add.u64 %rd27, %rd34, %rd25;\n\
         \x20   cp.async.cg.shared.global [%rd29 + 4096], [%rd27], 16, %r_szw1;\n\
         \x20   add.u64 %rd27, %rd7, %rd25;  add.u64 %rd29, %rd15, %rd28;\n\
         \x20   cp.async.cg.shared.global [%rd29 +    0], [%rd27], 16, %r_szx0;\n\
         \x20   add.u64 %rd27, %rd35, %rd25;\n\
         \x20   cp.async.cg.shared.global [%rd29 + 4096], [%rd27], 16, %r_szx1;\n\
         \x20   shl.b32 %r35, {stg_reg}, 10; cvt.u64.u32 %rd28, %r35;\n\
         \x20   add.u64 %rd27, %rd9, %rd26;  add.u64 %rd29, %rd18, %rd28;\n\
         \x20   @%p_tws cp.async.ca.shared.global [%rd29], [%rd27], 8, %r_szws;\n\
         \x20   add.u64 %rd27, %rd10, %rd26; add.u64 %rd29, %rd20, %rd28;\n\
         \x20   @%p_tws cp.async.ca.shared.global [%rd29], [%rd27], 8, %r_szxs;\n\
         \x20   cp.async.commit_group;"
    );
}

/// Emit one stage of async loads for `sm120_mxf4_swiglu_gu_64x128_k128_2s_f32` (`BN=64I, BM=128, BK=128`).
fn emit_mxf4_sw64x128_k128_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r33, {kb_reg}, 6; cvt.u64.u32 %rd25, %r33;\n\
         \x20   shl.b32 %r34, {kb_reg}, 3; cvt.u64.u32 %rd26, %r34;\n\
         \x20   shl.b32 %r35, {stg_reg}, 13; cvt.u64.u32 %rd28, %r35;\n\
         \x20   add.u64 %rd27, %rd7, %rd25;  add.u64 %rd29, %rd15, %rd28;\n\
         \x20   cp.async.cg.shared.global [%rd29 +    0], [%rd27], 16, %r_szx0;\n\
         \x20   add.u64 %rd27, %rd36, %rd25;\n\
         \x20   cp.async.cg.shared.global [%rd29 + 4096], [%rd27], 16, %r_szx1;\n\
         \x20   shl.b32 %r35, {stg_reg}, 12; cvt.u64.u32 %rd28, %r35;\n\
         \x20   add.u64 %rd27, %rd8, %rd25;  add.u64 %rd29, %rd13, %rd28;\n\
         \x20   cp.async.cg.shared.global [%rd29], [%rd27], 16, %r_szw;\n\
         \x20   add.u64 %rd27, %rd9, %rd25;  add.u64 %rd29, %rd14, %rd28;\n\
         \x20   cp.async.cg.shared.global [%rd29], [%rd27], 16, %r_szw;\n\
         \x20   shl.b32 %r35, {stg_reg}, 10; cvt.u64.u32 %rd28, %r35;\n\
         \x20   add.u64 %rd27, %rd10, %rd26; add.u64 %rd29, %rd18, %rd28;\n\
         \x20   @%p_txs cp.async.ca.shared.global [%rd29], [%rd27], 8, %r_szxs;\n\
         \x20   shl.b32 %r35, {stg_reg}, 9;  cvt.u64.u32 %rd28, %r35;\n\
         \x20   add.u64 %rd27, %rd11, %rd26; add.u64 %rd29, %rd19, %rd28;\n\
         \x20   @%p_tws cp.async.ca.shared.global [%rd29], [%rd27], 8, %r_szws;\n\
         \x20   add.u64 %rd27, %rd12, %rd26; add.u64 %rd29, %rd20, %rd28;\n\
         \x20   @%p_tws cp.async.ca.shared.global [%rd29], [%rd27], 8, %r_szws;\n\
         \x20   cp.async.commit_group;"
    );
}

/// Native Blackwell (`sm_120a`/`sm_121a`) ONLY PTX 8.7 `mxf4nvf4` kernels (6..11).
fn build_sm120_mxf4_extra_ptx() -> String {
    let mut out = String::with_capacity(64_000);

    // ========================================================================
    // 6. sm120_mxf4_decode_bm8_bn16_sk8_f32
    //    Grid: (ceil(N/16), ceil(M/8), 1), Block: (256, 1, 1) (8 warps = SK=8).
    //    K % 64 == 0. 0-ULP bit-identical across M=1..64. Supports optional p_accum_scale.
    // ========================================================================
    out.push_str(
        r#"
// ============================================================================
// 6. sm120_mxf4_decode_bm8_bn16_sk8_f32
// ============================================================================
.visible .entry sm120_mxf4_decode_bm8_bn16_sk8_f32(
    .param .u64 p_xb,
    .param .u64 p_xs,
    .param .u64 p_w,
    .param .u64 p_ws,
    .param .f32 p_scale2,
    .param .u64 p_out,
    .param .u64 p_accum_scale,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K
)
{
    .shared .align 16 .b8 s_red[4096];
    .reg .pred %p<14>, %pr0;
    .reg .b32  %a<4>, %b<2>, %sfa, %sfb;
    .reg .u32  %r<28>;
    .reg .u64  %rd<24>;
    .reg .f32  %c<4>, %fx<8>, %fsc2;

    ld.param.u64 %rd0, [p_xb];
    ld.param.u64 %rd1, [p_xs];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_ws];
    ld.param.f32 %fsc2, [p_scale2];
    ld.param.u64 %rd4, [p_out];
    ld.param.u64 %rd20, [p_accum_scale];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_N];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;            // warp 0..7
    and.b32 %r2, %r0, 31;           // lane 0..31
    shr.u32 %r3, %r2, 2;            // g 0..7
    and.b32 %r4, %r2, 3;            // t 0..3

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4; // cta_n
    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3; // cta_m
    setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_MX8D_EXIT;
    sub.u32 %r19, %r10, %r6; min.u32 %r19, %r19, 8;
    setp.lt.u32 %pr0, %r3, %r19;

    add.u32 %r7, %r5, %r3;
    add.u32 %r8, %r7, 8;
    setp.lt.u32 %p9, %r7, %r11;
    setp.lt.u32 %p10, %r8, %r11;

    shr.u32 %r14, %r12, 1;
    shl.b32 %r9, %r4, 2;
    mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd2, %rd5;
    shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;

    shr.u32 %r13, %r12, 4;
    setp.eq.u32 %p6, %r4, 0;
    setp.eq.u32 %p7, %r4, 1;
    and.pred %p4, %p6, %p9;
    and.pred %p5, %p7, %p10;
    or.pred %p11, %p4, %p5;
    selp.u32 %r16, %r7, %r8, %p6;
    mul.wide.u32 %rd6, %r16, %r13; add.u64 %rd6, %rd3, %rd6;

    add.u32 %r17, %r6, %r3;
    mul.wide.u32 %rd7, %r17, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd0, %rd7;
    mul.wide.u32 %rd9, %r17, %r13; add.u64 %rd9, %rd1, %rd9;
    and.pred %p8, %p6, %pr0;

    shr.u32 %r15, %r12, 6;          // n_kb = K / 64
    mov.f32 %c0, 0.0; mov.f32 %c1, 0.0; mov.f32 %c2, 0.0; mov.f32 %c3, 0.0;

    mov.u32 %r18, %r1;              // kb = warp (0..7), step +8
L_MX8D_KB:
    setp.ge.u32 %p1, %r18, %r15;
    @%p1 bra L_MX8D_RED;

    shl.b32 %r20, %r18, 5; cvt.u64.u32 %rd10, %r20;
    shl.b32 %r21, %r18, 2; cvt.u64.u32 %rd11, %r21;

    mov.b32 %a0, 0; mov.b32 %a2, 0; mov.b32 %a1, 0; mov.b32 %a3, 0;
    add.u64 %rd12, %rd5, %rd10;
    @%p9 ld.global.nc.u32 %a0, [%rd12 +  0];
    @%p9 ld.global.nc.u32 %a2, [%rd12 + 16];
    add.u64 %rd12, %rd12, %rd16;
    @%p10 ld.global.nc.u32 %a1, [%rd12 +  0];
    @%p10 ld.global.nc.u32 %a3, [%rd12 + 16];

    mov.b32 %b0, 0; mov.b32 %b1, 0;
    add.u64 %rd13, %rd7, %rd10;
    @%pr0 ld.global.nc.u32 %b0, [%rd13 +  0];
    @%pr0 ld.global.nc.u32 %b1, [%rd13 + 16];

    mov.b32 %sfa, 0; mov.b32 %sfb, 0;
    add.u64 %rd14, %rd6, %rd11;
    @%p11 ld.global.nc.u32 %sfa, [%rd14];
    add.u64 %rd15, %rd9, %rd11;
    @%p8  ld.global.nc.u32 %sfb, [%rd15];

    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
        {%c0, %c1, %c2, %c3},
        {%a0, %a1, %a2, %a3},
        {%b0, %b1},
        {%c0, %c1, %c2, %c3},
        %sfa, {0, 0},
        %sfb, {0, 0};

    add.u32 %r18, %r18, 8;
    bra L_MX8D_KB;

L_MX8D_RED:
    mov.u64 %rd17, s_red;
    shl.b32 %r22, %r1, 9; shl.b32 %r23, %r2, 4; add.u32 %r22, %r22, %r23;
    cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;
    st.shared.v4.f32 [%rd18], {%c0, %c1, %c2, %c3};
    bar.sync 0;

    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra L_MX8D_EXIT;

    cvt.u64.u32 %rd18, %r23; add.u64 %rd18, %rd17, %rd18;
"#,
    );
    emit_sk8_tree_reduce(&mut out, "%rd18", "%c0", "%c1", "%c2", "%c3");
    out.push_str(
        r#"    mul.rn.f32 %c0, %c0, %fsc2; mul.rn.f32 %c1, %c1, %fsc2; mul.rn.f32 %c2, %c2, %fsc2; mul.rn.f32 %c3, %c3, %fsc2;

    setp.ne.u64 %p12, %rd20, 0;
    shl.b32 %r24, %r4, 1;
    setp.lt.u32 %p3, %r24, %r19;
    @!%p3 bra L_MX8D_EXIT;
    add.u32 %r25, %r6, %r24;
    mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd18, %r7; add.u64 %rd19, %rd19, %rd18;
    shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;
    @!%p12 bra L_MX8D_S0;
    cvt.u64.u32 %rd21, %r25; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd20, %rd21; ld.global.nc.f32 %fx0, [%rd21];
    @%p9  ld.global.f32 %fx1, [%rd19 +  0]; @%p9  fma.rn.f32 %c0, %c0, %fx0, %fx1;
    @%p10 ld.global.f32 %fx2, [%rd19 + 32]; @%p10 fma.rn.f32 %c2, %c2, %fx0, %fx2;
L_MX8D_S0:
    @%p9  st.global.f32 [%rd19 +  0], %c0;
    @%p10 st.global.f32 [%rd19 + 32], %c2;

    add.u32 %r24, %r24, 1;
    setp.lt.u32 %p4, %r24, %r19;
    @!%p4 bra L_MX8D_EXIT;
    add.u32 %r25, %r6, %r24;
    mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd18, %r7; add.u64 %rd19, %rd19, %rd18;
    shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;
    @!%p12 bra L_MX8D_S1;
    cvt.u64.u32 %rd21, %r25; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd20, %rd21; ld.global.nc.f32 %fx0, [%rd21];
    @%p9  ld.global.f32 %fx1, [%rd19 +  0]; @%p9  fma.rn.f32 %c1, %c1, %fx0, %fx1;
    @%p10 ld.global.f32 %fx2, [%rd19 + 32]; @%p10 fma.rn.f32 %c3, %c3, %fx0, %fx2;
L_MX8D_S1:
    @%p9  st.global.f32 [%rd19 +  0], %c1;
    @%p10 st.global.f32 [%rd19 + 32], %c3;

L_MX8D_EXIT:
    ret;
}

// ============================================================================
// 7. sm120_mxf4_swiglu_gu_bm8_bn16_sk8_f32
//    Grid: (ceil(I/16), ceil(M/8), 1), Block: (256, 1, 1) (8 warps = SK=8).
//    K % 64 == 0. Loads X once per kb for both Gate and Up, 0-ULP M=1..64.
// ============================================================================
.visible .entry sm120_mxf4_swiglu_gu_bm8_bn16_sk8_f32(
    .param .u64 p_xb,
    .param .u64 p_xs,
    .param .u64 p_wg,
    .param .u64 p_wgs,
    .param .f32 p_s2g,
    .param .u64 p_wu,
    .param .u64 p_wus,
    .param .f32 p_s2u,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_I,
    .param .u32 p_K
)
{
    .shared .align 16 .b8 s_red[8192];
    .reg .pred %p<14>, %pr0;
    .reg .b32  %a<4>, %b<2>, %sfa, %sfb;
    .reg .u32  %r<28>;
    .reg .u64  %rd<28>;
    .reg .f32  %cg<4>, %cu<4>, %fx<8>, %ft<4>, %fs2g, %fs2u;

    ld.param.u64 %rd0, [p_xb];
    ld.param.u64 %rd1, [p_xs];
    ld.param.u64 %rd2, [p_wg];
    ld.param.u64 %rd3, [p_wgs];
    ld.param.f32 %fs2g, [p_s2g];
    ld.param.u64 %rd20, [p_wu];
    ld.param.u64 %rd21, [p_wus];
    ld.param.f32 %fs2u, [p_s2u];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_I];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    shr.u32 %r3, %r2, 2;
    and.b32 %r4, %r2, 3;

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;
    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;
    setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_MX8S_EXIT;
    sub.u32 %r19, %r10, %r6; min.u32 %r19, %r19, 8;
    setp.lt.u32 %pr0, %r3, %r19;

    add.u32 %r7, %r5, %r3;
    add.u32 %r8, %r7, 8;
    setp.lt.u32 %p9, %r7, %r11;
    setp.lt.u32 %p10, %r8, %r11;

    shr.u32 %r14, %r12, 1;
    shl.b32 %r9, %r4, 2;
    mul.wide.u32 %rd12, %r7, %r14; cvt.u64.u32 %rd13, %r9; add.u64 %rd12, %rd12, %rd13;
    add.u64 %rd5, %rd2, %rd12;
    add.u64 %rd22, %rd20, %rd12;
    shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;

    shr.u32 %r13, %r12, 4;
    setp.eq.u32 %p6, %r4, 0;
    setp.eq.u32 %p7, %r4, 1;
    and.pred %p4, %p6, %p9;
    and.pred %p5, %p7, %p10;
    or.pred %p11, %p4, %p5;
    selp.u32 %r16, %r7, %r8, %p6;
    mul.wide.u32 %rd12, %r16, %r13;
    add.u64 %rd6, %rd3, %rd12;
    add.u64 %rd23, %rd21, %rd12;

    add.u32 %r17, %r6, %r3;
    mul.wide.u32 %rd7, %r17, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd0, %rd7;
    mul.wide.u32 %rd9, %r17, %r13; add.u64 %rd9, %rd1, %rd9;
    and.pred %p8, %p6, %pr0;

    shr.u32 %r15, %r12, 6;
    mov.f32 %cg0, 0.0; mov.f32 %cg1, 0.0; mov.f32 %cg2, 0.0; mov.f32 %cg3, 0.0;
    mov.f32 %cu0, 0.0; mov.f32 %cu1, 0.0; mov.f32 %cu2, 0.0; mov.f32 %cu3, 0.0;

    mov.u32 %r18, %r1;
L_MX8S_KB:
    setp.ge.u32 %p1, %r18, %r15;
    @%p1 bra L_MX8S_RED;

    shl.b32 %r20, %r18, 5; cvt.u64.u32 %rd10, %r20;
    shl.b32 %r21, %r18, 2; cvt.u64.u32 %rd11, %r21;

    mov.b32 %b0, 0; mov.b32 %b1, 0; mov.b32 %sfb, 0;
    add.u64 %rd13, %rd7, %rd10;
    @%pr0 ld.global.nc.u32 %b0, [%rd13 +  0];
    @%pr0 ld.global.nc.u32 %b1, [%rd13 + 16];
    add.u64 %rd15, %rd9, %rd11;
    @%p8  ld.global.nc.u32 %sfb, [%rd15];

    // Gate
    mov.b32 %a0, 0; mov.b32 %a2, 0; mov.b32 %a1, 0; mov.b32 %a3, 0; mov.b32 %sfa, 0;
    add.u64 %rd12, %rd5, %rd10;
    @%p9 ld.global.nc.u32 %a0, [%rd12 +  0];
    @%p9 ld.global.nc.u32 %a2, [%rd12 + 16];
    add.u64 %rd12, %rd12, %rd16;
    @%p10 ld.global.nc.u32 %a1, [%rd12 +  0];
    @%p10 ld.global.nc.u32 %a3, [%rd12 + 16];
    add.u64 %rd14, %rd6, %rd11;
    @%p11 ld.global.nc.u32 %sfa, [%rd14];
    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
        {%cg0, %cg1, %cg2, %cg3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%cg0, %cg1, %cg2, %cg3}, %sfa, {0, 0}, %sfb, {0, 0};

    // Up
    mov.b32 %a0, 0; mov.b32 %a2, 0; mov.b32 %a1, 0; mov.b32 %a3, 0; mov.b32 %sfa, 0;
    add.u64 %rd12, %rd22, %rd10;
    @%p9 ld.global.nc.u32 %a0, [%rd12 +  0];
    @%p9 ld.global.nc.u32 %a2, [%rd12 + 16];
    add.u64 %rd12, %rd12, %rd16;
    @%p10 ld.global.nc.u32 %a1, [%rd12 +  0];
    @%p10 ld.global.nc.u32 %a3, [%rd12 + 16];
    add.u64 %rd14, %rd23, %rd11;
    @%p11 ld.global.nc.u32 %sfa, [%rd14];
    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
        {%cu0, %cu1, %cu2, %cu3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%cu0, %cu1, %cu2, %cu3}, %sfa, {0, 0}, %sfb, {0, 0};

    add.u32 %r18, %r18, 8;
    bra L_MX8S_KB;

L_MX8S_RED:
    mov.u64 %rd17, s_red;
    shl.b32 %r22, %r1, 9; shl.b32 %r23, %r2, 4; add.u32 %r22, %r22, %r23;
    cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;
    st.shared.v4.f32 [%rd18 +    0], {%cg0, %cg1, %cg2, %cg3};
    st.shared.v4.f32 [%rd18 + 4096], {%cu0, %cu1, %cu2, %cu3};
    bar.sync 0;

    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra L_MX8S_EXIT;

    cvt.u64.u32 %rd18, %r23; add.u64 %rd18, %rd17, %rd18;
"#,
    );
    emit_sk8_tree_reduce(&mut out, "%rd18", "%cg0", "%cg1", "%cg2", "%cg3");
    out.push_str(
        r#"    mul.rn.f32 %cg0, %cg0, %fs2g; mul.rn.f32 %cg1, %cg1, %fs2g; mul.rn.f32 %cg2, %cg2, %fs2g; mul.rn.f32 %cg3, %cg3, %fs2g;
    add.u64 %rd18, %rd18, 4096;
"#,
    );
    emit_sk8_tree_reduce(&mut out, "%rd18", "%cu0", "%cu1", "%cu2", "%cu3");
    out.push_str(
        r#"    mul.rn.f32 %cu0, %cu0, %fs2u; mul.rn.f32 %cu1, %cu1, %fs2u; mul.rn.f32 %cu2, %cu2, %fs2u; mul.rn.f32 %cu3, %cu3, %fs2u;

    mul.rn.f32 %ft0, %cg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0; mul.rn.f32 %cg0, %cg0, %ft0; mul.rn.f32 %cg0, %cg0, %cu0;
    mul.rn.f32 %ft1, %cg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1; mul.rn.f32 %cg1, %cg1, %ft1; mul.rn.f32 %cg1, %cg1, %cu1;
    mul.rn.f32 %ft2, %cg2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.rn.f32 %ft2, %ft2; mul.rn.f32 %cg2, %cg2, %ft2; mul.rn.f32 %cg2, %cg2, %cu2;
    mul.rn.f32 %ft3, %cg3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.rn.f32 %ft3, %ft3; mul.rn.f32 %cg3, %cg3, %ft3; mul.rn.f32 %cg3, %cg3, %cu3;

    shl.b32 %r24, %r4, 1;
    setp.lt.u32 %p3, %r24, %r19;
    @!%p3 bra L_MX8S_EXIT;
    add.u32 %r25, %r6, %r24;
    mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd18, %r7; add.u64 %rd19, %rd19, %rd18;
    shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;
    @%p9  st.global.f32 [%rd19 +  0], %cg0;
    @%p10 st.global.f32 [%rd19 + 32], %cg2;

    add.u32 %r24, %r24, 1;
    setp.lt.u32 %p4, %r24, %r19;
    @!%p4 bra L_MX8S_EXIT;
    add.u32 %r25, %r6, %r24;
    mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd18, %r7; add.u64 %rd19, %rd19, %rd18;
    shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;
    @%p9  st.global.f32 [%rd19 +  0], %cg1;
    @%p10 st.global.f32 [%rd19 + 32], %cg3;

L_MX8S_EXIT:
    ret;
}
"#,
    );

    // ========================================================================
    // 8. sm120_nvfp4_moe_ptrtbl_mxf4_gu_f32 (Dual-mode p_slab / p_ptrs!)
    //    Grid: (ceil(I/32), active_cap, 1), Block: (128, 1, 1)
    // ========================================================================
    out.push_str(
        "\n// ============================================================================\n\
         // 8. sm120_nvfp4_moe_ptrtbl_mxf4_gu_f32 (Dual-mode slab OR ptrtbl)\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_moe_ptrtbl_mxf4_gu_f32(\n\
             .param .u64 p_xb,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_ptrs,\n\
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
             .reg .u64  %rd<36>;\n\
             .reg .f32  %cg<16>, %cu<16>, %fs2g, %fs2u, %finvb, %ft;\n\
             ld.param.u64 %rd5, [p_cnt];\n\
             mov.u32 %r35, %ctaid.y;\n\
             add.u32 %r36, %r35, 256; cvt.u64.u32 %rd30, %r36; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd5, %rd30;\n\
             ld.global.nc.u32 %r37, [%rd30];\n\
             setp.ge.u32 %p0, %r37, 256; @%p0 bra L_PMXGU_EXIT;\n\
             cvt.u64.u32 %rd30, %r37; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd5, %rd30;\n\
             ld.global.nc.u32 %r38, [%rd30];\n\
             setp.eq.u32 %p0, %r38, 0; @%p0 bra L_PMXGU_EXIT;\n\
             ld.param.u64 %rd0, [p_xb];\n\
             ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd31, [p_slab];\n\
             ld.param.u64 %rd34, [p_ptrs];\n\
             ld.param.u64 %rd32, [p_scale2];\n\
             ld.param.u64 %rd33, [p_pairs];\n\
             ld.param.u64 %rd6, [p_act];\n\
             ld.param.u64 %rd29, [p_stride];\n\
             ld.param.u32 %r12, [p_H];\n\
             ld.param.u32 %r11, [p_I];\n\
             ld.param.u32 %r39, [p_max_m];\n\
             ld.param.f32 %finvb, [p_inv_boost];\n\
             setp.ne.u64 %p0, %rd34, 0;\n\
             @%p0 bra L_PMXGU_PTRS;\n\
             cvt.u64.u32 %rd30, %r37; mul.lo.u64 %rd30, %rd30, %rd29; add.u64 %rd31, %rd31, %rd30;\n\
             bra L_PMXGU_BOK;\n\
         L_PMXGU_PTRS:\n\
             cvt.u64.u32 %rd30, %r37; shl.b64 %rd30, %rd30, 3; add.u64 %rd30, %rd34, %rd30;\n\
             ld.global.nc.u64 %rd31, [%rd30];\n\
         L_PMXGU_BOK:\n\
             mul.lo.u32 %r40, %r37, 3; cvt.u64.u32 %rd30, %r40; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd32, %rd30;\n\
             ld.global.nc.f32 %fs2g, [%rd30 + 0]; mul.rn.f32 %fs2g, %fs2g, %finvb;\n\
             ld.global.nc.f32 %fs2u, [%rd30 + 4]; mul.rn.f32 %fs2u, %fs2u, %finvb;\n\
             ld.param.u32 %r40, [p_off_gw]; cvt.u64.u32 %rd2, %r40; add.u64 %rd2, %rd31, %rd2;\n\
             ld.param.u32 %r40, [p_off_gs]; cvt.u64.u32 %rd3, %r40; add.u64 %rd3, %rd31, %rd3;\n\
             ld.param.u32 %r40, [p_off_uw]; cvt.u64.u32 %rd4, %r40; add.u64 %rd4, %rd31, %rd4;\n\
             ld.param.u32 %r40, [p_off_us]; cvt.u64.u32 %rd5, %r40; add.u64 %rd5, %rd31, %rd5;\n\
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
             mov.u32 %r6, 0;\n\
         L_PMXGU_TILE:\n\
             setp.ge.u32 %p0, %r6, %r38; @%p0 bra L_PMXGU_EXIT;\n\
             sub.u32 %r10, %r38, %r6; min.u32 %r10, %r10, 64;\n\
             setp.lt.u32 %p0, %r0, %r10;\n\
             @!%p0 bra L_PMXGU_META_SYNC;\n\
             add.u32 %r41, %r6, %r0; cvt.u64.u32 %rd30, %r41; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd33, %rd30;\n\
             ld.global.nc.u32 %r42, [%rd30];\n\
             shr.u32 %r43, %r42, 3;\n\
             mov.u64 %rd30, s_m;    cvt.u64.u32 %rd31, %r0; shl.b64 %rd31, %rd31, 2; add.u64 %rd30, %rd30, %rd31; st.shared.u32 [%rd30], %r43;\n\
             mov.u64 %rd30, s_orow; add.u64 %rd30, %rd30, %rd31; st.shared.u32 [%rd30], %r42;\n\
         L_PMXGU_META_SYNC:\n\
             bar.sync 0;\n\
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
         L_PMXGU_KB:\n\
             setp.ge.u32 %p0, %r32, %r15; @%p0 bra L_PMXGU_EPI;\n\
             shl.b32 %r33, %r32, 5; cvt.u64.u32 %rd12, %r33;\n\
             shl.b32 %r34, %r32, 2; cvt.u64.u32 %rd29, %r34;\n\
             mov.u32 %v0, 0; mov.u32 %v1, 0; mov.u32 %v2, 0; mov.u32 %v3, 0;\n\
             add.u64 %rd8, %rd7, %rd12; @%p_lx ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd8];\n\
             st.shared.v4.u32 [%rd14], {%v0, %v1, %v2, %v3};\n\
             mov.u32 %v0, 0; mov.u32 %v1, 0; mov.u32 %v2, 0; mov.u32 %v3, 0;\n\
             add.u64 %rd8, %rd10, %rd12; @%p_lw ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd8];\n\
             st.shared.v4.u32 [%rd19], {%v0, %v1, %v2, %v3};\n\
             setp.lt.u32 %p0, %r0, 64; @!%p0 bra L_PMXGU_WS;\n\
             mov.u32 %v0, 0; add.u64 %rd8, %rd9, %rd29; @%p_lxs ld.global.nc.u32 %v0, [%rd8]; st.shared.u32 [%rd16], %v0;\n\
         L_PMXGU_WS:\n\
             setp.lt.u32 %p1, %r20, 32; @!%p1 bra L_PMXGU_SYNC;\n\
             mov.u32 %v1, 0; add.u64 %rd8, %rd11, %rd29; @%p_lws ld.global.nc.u32 %v1, [%rd8]; st.shared.u32 [%rd22], %v1;\n\
         L_PMXGU_SYNC:\n\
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
             bra L_PMXGU_KB;\n\
         L_PMXGU_EPI:\n\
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
             \x20   setp.lt.u32 %p6, %r30, %r10; @!%p6 bra L_PMXGU_E{bm}_R1;\n\
             \x20   mov.u64 %rd30, s_orow; cvt.u64.u32 %rd31, %r30; shl.b64 %rd31, %rd31, 2; add.u64 %rd30, %rd30, %rd31;\n\
             \x20   ld.shared.u32 %r41, [%rd30];\n\
             \x20   mul.wide.u32 %rd30, %r41, %r11; cvt.u64.u32 %rd31, %r28; add.u64 %rd30, %rd30, %rd31;\n\
             \x20   shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd6, %rd30;\n\
             \x20   @%p4 st.global.f32 [%rd30 +  0], %cg{c0};\n\
             \x20   @%p5 st.global.f32 [%rd30 + 32], %cg{c2};\n\
             L_PMXGU_E{bm}_R1:\n\
             \x20   add.u32 %r30, %r30, 1;\n\
             \x20   setp.lt.u32 %p7, %r30, %r10; @!%p7 bra L_PMXGU_E{bm}_DN;\n\
             \x20   mov.u64 %rd30, s_orow; cvt.u64.u32 %rd31, %r30; shl.b64 %rd31, %rd31, 2; add.u64 %rd30, %rd30, %rd31;\n\
             \x20   ld.shared.u32 %r41, [%rd30];\n\
             \x20   mul.wide.u32 %rd30, %r41, %r11; cvt.u64.u32 %rd31, %r28; add.u64 %rd30, %rd30, %rd31;\n\
             \x20   shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd6, %rd30;\n\
             \x20   @%p4 st.global.f32 [%rd30 +  0], %cg{c1};\n\
             \x20   @%p5 st.global.f32 [%rd30 + 32], %cg{c3};\n\
             L_PMXGU_E{bm}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r6, %r6, 64;\n\
             bra L_PMXGU_TILE;\n\
         L_PMXGU_EXIT:\n\
             ret;\n\
         }\n",
    );

    // ========================================================================
    // 9. sm120_nvfp4_moe_ptrtbl_mxf4_down_f32 (Dual-mode p_slab / p_ptrs!)
    //    Grid: (ceil(H/64), active_cap, 1), Block: (128, 1, 1)
    // ========================================================================
    out.push_str(
        "\n// ============================================================================\n\
         // 9. sm120_nvfp4_moe_ptrtbl_mxf4_down_f32 (Dual-mode slab OR ptrtbl)\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_moe_ptrtbl_mxf4_down_f32(\n\
             .param .u64 p_ab,\n\
             .param .u64 p_as,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_ptrs,\n\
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
             .reg .u64  %rd<36>;\n\
             .reg .f32  %c<32>, %fsc2, %finvb, %fwt;\n\
             ld.param.u64 %rd5, [p_cnt];\n\
             mov.u32 %r35, %ctaid.y;\n\
             add.u32 %r36, %r35, 256; cvt.u64.u32 %rd30, %r36; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd5, %rd30;\n\
             ld.global.nc.u32 %r37, [%rd30];\n\
             setp.ge.u32 %p0, %r37, 256; @%p0 bra L_PMXDN_EXIT;\n\
             cvt.u64.u32 %rd30, %r37; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd5, %rd30;\n\
             ld.global.nc.u32 %r38, [%rd30];\n\
             setp.eq.u32 %p0, %r38, 0; @%p0 bra L_PMXDN_EXIT;\n\
             ld.param.u64 %rd0, [p_ab];\n\
             ld.param.u64 %rd1, [p_as];\n\
             ld.param.u64 %rd31, [p_slab];\n\
             ld.param.u64 %rd34, [p_ptrs];\n\
             ld.param.u64 %rd32, [p_scale2];\n\
             ld.param.u64 %rd33, [p_pairs];\n\
             ld.param.u64 %rd28, [p_wts];\n\
             ld.param.u64 %rd4, [p_tmp];\n\
             ld.param.u64 %rd29, [p_stride];\n\
             ld.param.u32 %r11, [p_H];\n\
             ld.param.u32 %r12, [p_I];\n\
             ld.param.u32 %r39, [p_max_m];\n\
             ld.param.f32 %finvb, [p_inv_boost];\n\
             setp.ne.u64 %p0, %rd34, 0;\n\
             @%p0 bra L_PMXDN_PTRS;\n\
             cvt.u64.u32 %rd30, %r37; mul.lo.u64 %rd30, %rd30, %rd29; add.u64 %rd31, %rd31, %rd30;\n\
             bra L_PMXDN_BOK;\n\
         L_PMXDN_PTRS:\n\
             cvt.u64.u32 %rd30, %r37; shl.b64 %rd30, %rd30, 3; add.u64 %rd30, %rd34, %rd30;\n\
             ld.global.nc.u64 %rd31, [%rd30];\n\
         L_PMXDN_BOK:\n\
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
         L_PMXDN_TILE:\n\
             setp.ge.u32 %p0, %r6, %r38; @%p0 bra L_PMXDN_EXIT;\n\
             sub.u32 %r10, %r38, %r6; min.u32 %r10, %r10, 64;\n\
             setp.lt.u32 %p0, %r0, %r10; @!%p0 bra L_PMXDN_META_SYNC;\n\
             add.u32 %r41, %r6, %r0; cvt.u64.u32 %rd30, %r41; shl.b64 %rd30, %rd30, 2;\n\
             add.u64 %rd31, %rd33, %rd30; ld.global.nc.u32 %r42, [%rd31];\n\
             add.u64 %rd31, %rd28, %rd30; ld.global.nc.f32 %fwt, [%rd31];\n\
             cvt.u64.u32 %rd31, %r0; shl.b64 %rd31, %rd31, 2;\n\
             mov.u64 %rd30, s_orow; add.u64 %rd30, %rd30, %rd31; st.shared.u32 [%rd30], %r42;\n\
             mov.u64 %rd30, s_wt;   add.u64 %rd30, %rd30, %rd31; st.shared.f32 [%rd30], %fwt;\n\
         L_PMXDN_META_SYNC:\n\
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
         L_PMXDN_KB:\n\
             setp.ge.u32 %p0, %r32, %r15; @%p0 bra L_PMXDN_EPI;\n\
             shl.b32 %r33, %r32, 5; cvt.u64.u32 %rd12, %r33;\n\
             shl.b32 %r34, %r32, 2; cvt.u64.u32 %rd29, %r34;\n\
             mov.u32 %v0, 0; mov.u32 %v1, 0; mov.u32 %v2, 0; mov.u32 %v3, 0;\n\
             add.u64 %rd8, %rd7, %rd12; @%p_lx ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd8];\n\
             st.shared.v4.u32 [%rd14], {%v0, %v1, %v2, %v3};\n\
             mov.u32 %v0, 0; mov.u32 %v1, 0; mov.u32 %v2, 0; mov.u32 %v3, 0;\n\
             add.u64 %rd8, %rd10, %rd12; @%p_lw ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd8];\n\
             st.shared.v4.u32 [%rd18], {%v0, %v1, %v2, %v3};\n\
             setp.lt.u32 %p0, %r0, 64; @!%p0 bra L_PMXDN_SYNC;\n\
             mov.u32 %v0, 0; add.u64 %rd8, %rd9, %rd29; @%p_lxs ld.global.nc.u32 %v0, [%rd8]; st.shared.u32 [%rd16], %v0;\n\
             mov.u32 %v1, 0; add.u64 %rd8, %rd11, %rd29; @%p_lws ld.global.nc.u32 %v1, [%rd8]; st.shared.u32 [%rd20], %v1;\n\
         L_PMXDN_SYNC:\n\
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
        let off_a0 = an * 512;
        let off_a1 = off_a0 + 256;
        let off_sa = an * 64;
        let _ = writeln!(
            out,
            "    ld.shared.b32 %a0, [%rd23 + {}]; ld.shared.b32 %a2, [%rd23 + {}];\n\
             \x20   ld.shared.b32 %a1, [%rd23 + {}]; ld.shared.b32 %a3, [%rd23 + {}];\n\
             \x20   ld.shared.b32 %sfa, [%rd24 + {off_sa}];",
            off_a0, off_a0 + 16, off_a1, off_a1 + 16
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
             bra L_PMXDN_KB;\n\
         L_PMXDN_EPI:\n",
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
            let lbl = format!("PMXD_{an}_{bm}");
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
             bra L_PMXDN_TILE;\n\
         L_PMXDN_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    // ========================================================================
    // 10. sm120_mxf4_prefill_128x128_k128_2s_f32
    //     Grid: (ceil(N/128), ceil(M/128), 1), Block: 256 (8 warps: 4N x 2M).
    //     Each warp computes 32N x 64M = 2 x 8 tiles (64 accs). BK=128 (32 MMAs/step!).
    //     SMEM: 2*(8192 + 8192 + 1024 + 1024) = 36,864 B (36 KiB -> 2 CTAs/SM!).
    //     Requires K % 128 == 0.
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_mxf4_prefill_128x128_k128_2s_f32(\n\
             .param .u64 p_xb,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_w,\n\
             .param .u64 p_ws,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_out,\n\
             .param .u64 p_accum_scale,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_w[16384];\n\
             .shared .align 16 .b8  s_x[16384];\n\
             .shared .align 16 .u32 s_ws[512];\n\
             .shared .align 16 .u32 s_xs[512];\n\
             .reg .pred %p<12>, %p_acc, %p_t0, %p_tws;\n\
             .reg .b32  %a<8>, %b<2>, %sfa<2>, %sfb;\n\
             .reg .u32  %r<44>, %r_szw0, %r_szw1, %r_szx0, %r_szx1, %r_szws, %r_szxs, %r_st, %r_nx, %r_st2;\n\
             .reg .u64  %rd<38>;\n\
             .reg .f32  %c<64>, %fsc2, %fa_sc, %f_old;\n\
             ld.param.u64 %rd0, [p_xb];\n\
             ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd2, [p_w];\n\
             ld.param.u64 %rd3, [p_ws];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd4, [p_out];\n\
             ld.param.u64 %rd5, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_N];\n\
             ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2;\n\
             and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_t0, %r4, 0;\n\
             setp.ne.u64 %p_acc, %rd5, 0;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 7;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 7;\n\
             shr.u32 %r7, %r1, 1; shl.b32 %r7, %r7, 5;\n\
             and.b32 %r8, %r1, 1; shl.b32 %r8, %r8, 6;\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r14, %r12, 4; shr.u32 %r15, %r12, 7;\n\
             sub.u32 %r36, %r11, 1; sub.u32 %r37, %r10, 1;\n\
             // Cooperative cp.async pointers: row_local = tid >> 2 (0..63), col_b = (tid & 3) * 16\n\
             shr.u32 %r16, %r0, 2; and.b32 %r17, %r0, 3; shl.b32 %r17, %r17, 4;\n\
             cvt.u64.u32 %rd8, %r17;\n\
             add.u32 %r18, %r5, %r16; setp.lt.u32 %p0, %r18, %r11; selp.u32 %r_szw0, 16, 0, %p0; min.u32 %r18, %r18, %r36;\n\
             mul.wide.u32 %rd6, %r18, %r13; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             add.u32 %r18, %r5, %r16; add.u32 %r18, %r18, 64; setp.lt.u32 %p0, %r18, %r11; selp.u32 %r_szw1, 16, 0, %p0; min.u32 %r18, %r18, %r36;\n\
             mul.wide.u32 %rd34, %r18, %r13; add.u64 %rd34, %rd34, %rd8; add.u64 %rd34, %rd2, %rd34;\n\
             add.u32 %r19, %r6, %r16; setp.lt.u32 %p0, %r19, %r10; selp.u32 %r_szx0, 16, 0, %p0; min.u32 %r19, %r19, %r37;\n\
             mul.wide.u32 %rd7, %r19, %r13; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd0, %rd7;\n\
             add.u32 %r19, %r6, %r16; add.u32 %r19, %r19, 64; setp.lt.u32 %p0, %r19, %r10; selp.u32 %r_szx1, 16, 0, %p0; min.u32 %r19, %r19, %r37;\n\
             mul.wide.u32 %rd35, %r19, %r13; add.u64 %rd35, %rd35, %rd8; add.u64 %rd35, %rd0, %rd35;\n\
             setp.lt.u32 %p_tws, %r0, 128;\n\
             add.u32 %r20, %r5, %r0; setp.lt.u32 %p0, %r20, %r11; selp.u32 %r_szws, 8, 0, %p0; min.u32 %r20, %r20, %r36;\n\
             mul.wide.u32 %rd9, %r20, %r14; add.u64 %rd9, %rd3, %rd9;\n\
             add.u32 %r21, %r6, %r0; setp.lt.u32 %p0, %r21, %r10; selp.u32 %r_szxs, 8, 0, %p0; min.u32 %r21, %r21, %r37;\n\
             mul.wide.u32 %rd10, %r21, %r14; add.u64 %rd10, %rd1, %rd10;\n\
             mov.u64 %rd11, s_w;  shl.b32 %r22, %r0, 4; cvt.u64.u32 %rd12, %r22; add.u64 %rd13, %rd11, %rd12;\n\
             mov.u64 %rd14, s_x;  add.u64 %rd15, %rd14, %rd12;\n\
             mov.u64 %rd16, s_ws; shl.b32 %r23, %r0, 3; cvt.u64.u32 %rd17, %r23; add.u64 %rd18, %rd16, %rd17;\n\
             mov.u64 %rd19, s_xs; add.u64 %rd20, %rd19, %rd17;\n\
             // SMEM read base offsets for this lane (row stride = 64B, scale row stride = 8B)\n\
             add.u32 %r24, %r8, %r3; shl.b32 %r25, %r24, 6; shl.b32 %r26, %r4, 2; add.u32 %r25, %r25, %r26;\n\
             cvt.u64.u32 %rd21, %r25; add.u64 %rd21, %rd14, %rd21;\n\
             shl.b32 %r27, %r24, 3; cvt.u64.u32 %rd22, %r27; add.u64 %rd22, %rd19, %rd22;\n\
             add.u32 %r28, %r7, %r3; shl.b32 %r29, %r28, 6; add.u32 %r29, %r29, %r26;\n\
             cvt.u64.u32 %rd23, %r29; add.u64 %rd23, %rd11, %rd23;\n\
             add.u32 %r30, %r28, 8; selp.u32 %r31, %r28, %r30, %p_t0;\n\
             shl.b32 %r31, %r31, 3; cvt.u64.u32 %rd24, %r31; add.u64 %rd24, %rd16, %rd24;\n",
    );
    for i in 0..64 {
        let _ = writeln!(out, "    mov.f32 %c{i}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p0, %r15, 0; @%p0 bra L_MPK_EPI;\n\
             mov.u32 %r32, 0; mov.u32 %r_st, 0;\n",
    );
    emit_mxf4_128x128_k128_cp_async(&mut out, "%r32", "%r_st");
    out.push_str(
        "    setp.le.u32 %p0, %r15, 1; @%p0 bra L_MPK_LOOP;\n\
             mov.u32 %r_nx, 1; mov.u32 %r_st2, 1;\n",
    );
    emit_mxf4_128x128_k128_cp_async(&mut out, "%r_nx", "%r_st2");
    out.push_str(
        "L_MPK_LOOP:\n\
             setp.ge.u32 %p0, %r32, %r15; @%p0 bra L_MPK_EPI;\n\
             add.u32 %r_nx, %r32, 1;\n\
             setp.lt.u32 %p0, %r_nx, %r15;\n\
             @%p0 cp.async.wait_group 1;\n\
             @!%p0 cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             and.b32 %r_st, %r32, 1;\n\
             shl.b32 %r35, %r_st, 13; cvt.u64.u32 %rd28, %r35; add.u64 %rd30, %rd21, %rd28; add.u64 %rd32, %rd23, %rd28;\n\
             shl.b32 %r35, %r_st, 10; cvt.u64.u32 %rd28, %r35; add.u64 %rd31, %rd22, %rd28; add.u64 %rd33, %rd24, %rd28;\n",
    );
    for ksub in 0..2usize {
        let kb_b = ksub * 32;
        let kb_s = ksub * 4;
        // Load A for an=0 (rows 0..15) and an=1 (rows 16..31) once, stream B across bm=0..8!
        let _ = writeln!(
            out,
            "    ld.shared.b32 %a0, [%rd32 + {}]; ld.shared.b32 %a2, [%rd32 + {}];\n\
             \x20   ld.shared.b32 %a1, [%rd32 + {}]; ld.shared.b32 %a3, [%rd32 + {}];\n\
             \x20   ld.shared.b32 %sfa0, [%rd33 + {}];\n\
             \x20   ld.shared.b32 %a4, [%rd32 + {}]; ld.shared.b32 %a6, [%rd32 + {}];\n\
             \x20   ld.shared.b32 %a5, [%rd32 + {}]; ld.shared.b32 %a7, [%rd32 + {}];\n\
             \x20   ld.shared.b32 %sfa1, [%rd33 + {}];",
            kb_b,
            kb_b + 16,
            512 + kb_b,
            512 + kb_b + 16,
            kb_s,
            1024 + kb_b,
            1024 + kb_b + 16,
            1536 + kb_b,
            1536 + kb_b + 16,
            128 + kb_s
        );
        for bm in 0..8usize {
            let off_b = bm * 512 + kb_b;
            let off_s = bm * 64 + kb_s;
            let c0 = bm * 4;
            let c1 = (8 + bm) * 4;
            let _ = writeln!(
                out,
                "    ld.shared.b32 %b0, [%rd30 + {}]; ld.shared.b32 %b1, [%rd30 + {}];\n\
                 \x20   ld.shared.b32 %sfb, [%rd31 + {off_s}];\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{}, %c{}, %c{}, %c{}}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%c{}, %c{}, %c{}, %c{}}}, %sfa0, {{0, 0}}, %sfb, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{}, %c{}, %c{}, %c{}}}, {{%a4, %a5, %a6, %a7}}, {{%b0, %b1}}, {{%c{}, %c{}, %c{}, %c{}}}, %sfa1, {{0, 0}}, %sfb, {{0, 0}};",
                off_b,
                off_b + 16,
                c0, c0 + 1, c0 + 2, c0 + 3, c0, c0 + 1, c0 + 2, c0 + 3,
                c1, c1 + 1, c1 + 2, c1 + 3, c1, c1 + 1, c1 + 2, c1 + 3
            );
        }
    }
    out.push_str(
        "    add.u32 %r_nx, %r32, 2;\n\
             setp.ge.u32 %p0, %r_nx, %r15; @%p0 bra L_MPK_NEXT;\n\
             bar.sync 0;\n",
    );
    emit_mxf4_128x128_k128_cp_async(&mut out, "%r_nx", "%r_st");
    out.push_str(
        "L_MPK_NEXT:\n\
             add.u32 %r32, %r32, 1;\n\
             bra L_MPK_LOOP;\n\
         L_MPK_EPI:\n",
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
        for bm in 0..8usize {
            let c = (an * 8 + bm) * 4;
            let m_off = bm * 8;
            let lbl = format!("MPKE_{an}_{bm}");
            let _ = writeln!(
                out,
                "    mul.rn.f32 %c{c0}, %c{c0}, %fsc2; mul.rn.f32 %c{c1}, %c{c1}, %fsc2;\n\
                 \x20   mul.rn.f32 %c{c2}, %c{c2}, %fsc2; mul.rn.f32 %c{c3}, %c{c3}, %fsc2;\n\
                 \x20   shl.b32 %r30, %r4, 1; add.u32 %r30, %r30, %r6; add.u32 %r30, %r30, %r8; add.u32 %r30, %r30, {m_off};\n\
                 \x20   setp.lt.u32 %p6, %r30, %r10;\n\
                 \x20   @!%p6 bra L_{lbl}_R1;\n\
                 \x20   mul.wide.u32 %rd25, %r30, %r11; cvt.u64.u32 %rd26, %r28; add.u64 %rd25, %rd25, %rd26;\n\
                 \x20   shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;\n\
                 \x20   @!%p_acc bra L_{lbl}_S0;\n\
                 \x20   cvt.u64.u32 %rd27, %r30; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd5, %rd27; ld.global.nc.f32 %fa_sc, [%rd27];\n\
                 \x20   @%p4 ld.global.f32 %f_old, [%rd25 +  0]; @%p4 fma.rn.f32 %c{c0}, %c{c0}, %fa_sc, %f_old;\n\
                 \x20   @%p5 ld.global.f32 %f_old, [%rd25 + 32]; @%p5 fma.rn.f32 %c{c2}, %c{c2}, %fa_sc, %f_old;\n\
                 L_{lbl}_S0:\n\
                 \x20   @%p4 st.global.f32 [%rd25 +  0], %c{c0};\n\
                 \x20   @%p5 st.global.f32 [%rd25 + 32], %c{c2};\n\
                 L_{lbl}_R1:\n\
                 \x20   add.u32 %r30, %r30, 1;\n\
                 \x20   setp.lt.u32 %p7, %r30, %r10;\n\
                 \x20   @!%p7 bra L_{lbl}_DN;\n\
                 \x20   mul.wide.u32 %rd25, %r30, %r11; cvt.u64.u32 %rd26, %r28; add.u64 %rd25, %rd25, %rd26;\n\
                 \x20   shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;\n\
                 \x20   @!%p_acc bra L_{lbl}_S1;\n\
                 \x20   cvt.u64.u32 %rd27, %r30; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd5, %rd27; ld.global.nc.f32 %fa_sc, [%rd27];\n\
                 \x20   @%p4 ld.global.f32 %f_old, [%rd25 +  0]; @%p4 fma.rn.f32 %c{c1}, %c{c1}, %fa_sc, %f_old;\n\
                 \x20   @%p5 ld.global.f32 %f_old, [%rd25 + 32]; @%p5 fma.rn.f32 %c{c3}, %c{c3}, %fa_sc, %f_old;\n\
                 L_{lbl}_S1:\n\
                 \x20   @%p4 st.global.f32 [%rd25 +  0], %c{c1};\n\
                 \x20   @%p5 st.global.f32 [%rd25 + 32], %c{c3};\n\
                 L_{lbl}_DN:",
                c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
            );
        }
    }
    out.push_str("    ret;\n}\n\n");

    // ========================================================================
    // 11. sm120_mxf4_swiglu_gu_64x128_k128_2s_f32
    //     Grid: (ceil(I/64), ceil(M/128), 1), Block: 256 (8 warps: 4N x 2M).
    //     Each warp computes 16I x 64M Gate (32 accs) + Up (32 accs), BK=128 (32 MMAs/step!).
    //     SMEM: 2*(8192 + 4096 + 4096 + 1024 + 512 + 512) = 36,864 B (36 KiB -> 2 CTAs/SM!).
    //     Requires K % 128 == 0.
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_mxf4_swiglu_gu_64x128_k128_2s_f32(\n\
             .param .u64 p_xb,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_wg,\n\
             .param .u64 p_wgs,\n\
             .param .f32 p_s2g,\n\
             .param .u64 p_wu,\n\
             .param .u64 p_wus,\n\
             .param .f32 p_s2u,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_I,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_x[16384];\n\
             .shared .align 16 .b8  s_wg[8192];\n\
             .shared .align 16 .b8  s_wu[8192];\n\
             .shared .align 16 .u32 s_xs[512];\n\
             .shared .align 16 .u32 s_wgs[256];\n\
             .shared .align 16 .u32 s_wus[256];\n\
             .reg .pred %p<12>, %p_t0, %p_txs, %p_tws;\n\
             .reg .b32  %a<8>, %b<2>, %sfa<2>, %sfb;\n\
             .reg .u32  %r<44>, %r_szw, %r_szx0, %r_szx1, %r_szws, %r_szxs, %r_st, %r_nx, %r_st2;\n\
             .reg .u64  %rd<38>;\n\
             .reg .f32  %cg<32>, %cu<32>, %fs2g, %fs2u, %ft;\n\
             ld.param.u64 %rd0, [p_xb];\n\
             ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd2, [p_wg];\n\
             ld.param.u64 %rd3, [p_wgs];\n\
             ld.param.f32 %fs2g, [p_s2g];\n\
             ld.param.u64 %rd4, [p_wu];\n\
             ld.param.u64 %rd5, [p_wus];\n\
             ld.param.f32 %fs2u, [p_s2u];\n\
             ld.param.u64 %rd6, [p_out];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_I];\n\
             ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2;\n\
             and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_t0, %r4, 0;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 7;\n\
             shr.u32 %r7, %r1, 1; shl.b32 %r7, %r7, 4;\n\
             and.b32 %r8, %r1, 1; shl.b32 %r8, %r8, 6;\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r14, %r12, 4; shr.u32 %r15, %r12, 7;\n\
             sub.u32 %r36, %r11, 1; sub.u32 %r37, %r10, 1;\n\
             setp.lt.u32 %p_txs, %r0, 128;\n\
             setp.lt.u32 %p_tws, %r0, 64;\n\
             shr.u32 %r16, %r0, 2; and.b32 %r17, %r0, 3; shl.b32 %r17, %r17, 4;\n\
             cvt.u64.u32 %rd34, %r17;\n\
             add.u32 %r19, %r6, %r16; setp.lt.u32 %p0, %r19, %r10; selp.u32 %r_szx0, 16, 0, %p0; min.u32 %r19, %r19, %r37;\n\
             mul.wide.u32 %rd7, %r19, %r13; add.u64 %rd7, %rd7, %rd34; add.u64 %rd7, %rd0, %rd7;\n\
             add.u32 %r19, %r6, %r16; add.u32 %r19, %r19, 64; setp.lt.u32 %p0, %r19, %r10; selp.u32 %r_szx1, 16, 0, %p0; min.u32 %r19, %r19, %r37;\n\
             mul.wide.u32 %rd36, %r19, %r13; add.u64 %rd36, %rd36, %rd34; add.u64 %rd36, %rd0, %rd36;\n\
             add.u32 %r18, %r5, %r16; setp.lt.u32 %p0, %r18, %r11; selp.u32 %r_szw, 16, 0, %p0; min.u32 %r18, %r18, %r36;\n\
             mul.wide.u32 %rd35, %r18, %r13; add.u64 %rd35, %rd35, %rd34;\n\
             add.u64 %rd8, %rd2, %rd35; add.u64 %rd9, %rd4, %rd35;\n\
             add.u32 %r21, %r6, %r0; setp.lt.u32 %p0, %r21, %r10; selp.u32 %r_szxs, 8, 0, %p0; min.u32 %r21, %r21, %r37;\n\
             mul.wide.u32 %rd10, %r21, %r14; add.u64 %rd10, %rd1, %rd10;\n\
             add.u32 %r20, %r5, %r0; setp.lt.u32 %p0, %r20, %r11; selp.u32 %r_szws, 8, 0, %p0; min.u32 %r20, %r20, %r36;\n\
             mul.wide.u32 %rd35, %r20, %r14;\n\
             add.u64 %rd11, %rd3, %rd35; add.u64 %rd12, %rd5, %rd35;\n\
             shl.b32 %r22, %r0, 4; cvt.u64.u32 %rd34, %r22;\n\
             mov.u64 %rd13, s_wg; add.u64 %rd13, %rd13, %rd34;\n\
             mov.u64 %rd14, s_wu; add.u64 %rd14, %rd14, %rd34;\n\
             mov.u64 %rd15, s_x;  add.u64 %rd15, %rd15, %rd34;\n\
             shl.b32 %r23, %r0, 3; cvt.u64.u32 %rd34, %r23;\n\
             mov.u64 %rd18, s_xs;  add.u64 %rd18, %rd18, %rd34;\n\
             mov.u64 %rd19, s_wgs; add.u64 %rd19, %rd19, %rd34;\n\
             mov.u64 %rd20, s_wus; add.u64 %rd20, %rd20, %rd34;\n\
             add.u32 %r24, %r8, %r3; shl.b32 %r25, %r24, 6; shl.b32 %r26, %r4, 2; add.u32 %r25, %r25, %r26;\n\
             mov.u64 %rd21, s_x;  cvt.u64.u32 %rd34, %r25; add.u64 %rd21, %rd21, %rd34;\n\
             shl.b32 %r27, %r24, 3; mov.u64 %rd22, s_xs; cvt.u64.u32 %rd34, %r27; add.u64 %rd22, %rd22, %rd34;\n\
             add.u32 %r28, %r7, %r3; shl.b32 %r29, %r28, 6; add.u32 %r29, %r29, %r26;\n\
             cvt.u64.u32 %rd34, %r29;\n\
             mov.u64 %rd23, s_wg; add.u64 %rd23, %rd23, %rd34;\n\
             mov.u64 %rd24, s_wu; add.u64 %rd24, %rd24, %rd34;\n\
             add.u32 %r30, %r28, 8; selp.u32 %r31, %r28, %r30, %p_t0; shl.b32 %r31, %r31, 3; cvt.u64.u32 %rd34, %r31;\n\
             mov.u64 %rd16, s_wgs; add.u64 %rd16, %rd16, %rd34;\n\
             mov.u64 %rd17, s_wus; add.u64 %rd17, %rd17, %rd34;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %cg{i}, 0.0; mov.f32 %cu{i}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p0, %r15, 0; @%p0 bra L_MSWK_EPI;\n\
             mov.u32 %r32, 0; mov.u32 %r_st, 0;\n",
    );
    emit_mxf4_sw64x128_k128_cp_async(&mut out, "%r32", "%r_st");
    out.push_str(
        "    setp.le.u32 %p0, %r15, 1; @%p0 bra L_MSWK_LOOP;\n\
             mov.u32 %r_nx, 1; mov.u32 %r_st2, 1;\n",
    );
    emit_mxf4_sw64x128_k128_cp_async(&mut out, "%r_nx", "%r_st2");
    out.push_str(
        "L_MSWK_LOOP:\n\
             setp.ge.u32 %p0, %r32, %r15; @%p0 bra L_MSWK_EPI;\n\
             add.u32 %r_nx, %r32, 1;\n\
             setp.lt.u32 %p0, %r_nx, %r15;\n\
             @%p0 cp.async.wait_group 1;\n\
             @!%p0 cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             and.b32 %r_st, %r32, 1;\n\
             shl.b32 %r35, %r_st, 13; cvt.u64.u32 %rd28, %r35; add.u64 %rd30, %rd21, %rd28;\n\
             shl.b32 %r35, %r_st, 10; cvt.u64.u32 %rd29, %r35; add.u64 %rd31, %rd22, %rd29;\n\
             shl.b32 %r35, %r_st, 12; cvt.u64.u32 %rd28, %r35; add.u64 %rd32, %rd23, %rd28; add.u64 %rd33, %rd24, %rd28;\n\
             shl.b32 %r35, %r_st, 9;  cvt.u64.u32 %rd29, %r35; add.u64 %rd34, %rd16, %rd29; add.u64 %rd35, %rd17, %rd29;\n",
    );
    for ksub in 0..2usize {
        let kb_b = ksub * 32;
        let kb_s = ksub * 4;
        let _ = writeln!(
            out,
            "    ld.shared.b32 %a0, [%rd32 + {}]; ld.shared.b32 %a2, [%rd32 + {}];\n\
             \x20   ld.shared.b32 %a1, [%rd32 + {}]; ld.shared.b32 %a3, [%rd32 + {}];\n\
             \x20   ld.shared.b32 %sfa0, [%rd34 + {}];\n\
             \x20   ld.shared.b32 %a4, [%rd33 + {}]; ld.shared.b32 %a6, [%rd33 + {}];\n\
             \x20   ld.shared.b32 %a5, [%rd33 + {}]; ld.shared.b32 %a7, [%rd33 + {}];\n\
             \x20   ld.shared.b32 %sfa1, [%rd35 + {}];",
            kb_b,
            kb_b + 16,
            512 + kb_b,
            512 + kb_b + 16,
            kb_s,
            kb_b,
            kb_b + 16,
            512 + kb_b,
            512 + kb_b + 16,
            kb_s
        );
        for bm in 0..8usize {
            let off_b = bm * 512 + kb_b;
            let off_s = bm * 64 + kb_s;
            let c = bm * 4;
            let _ = writeln!(
                out,
                "    ld.shared.b32 %b0, [%rd30 + {}]; ld.shared.b32 %b1, [%rd30 + {}];\n\
                 \x20   ld.shared.b32 %sfb, [%rd31 + {off_s}];\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%cg{}, %cg{}, %cg{}, %cg{}}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%cg{}, %cg{}, %cg{}, %cg{}}}, %sfa0, {{0, 0}}, %sfb, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%cu{}, %cu{}, %cu{}, %cu{}}}, {{%a4, %a5, %a6, %a7}}, {{%b0, %b1}}, {{%cu{}, %cu{}, %cu{}, %cu{}}}, %sfa1, {{0, 0}}, %sfb, {{0, 0}};",
                off_b,
                off_b + 16,
                c, c + 1, c + 2, c + 3, c, c + 1, c + 2, c + 3,
                c, c + 1, c + 2, c + 3, c, c + 1, c + 2, c + 3
            );
        }
    }
    out.push_str(
        "    add.u32 %r_nx, %r32, 2;\n\
             setp.ge.u32 %p0, %r_nx, %r15; @%p0 bra L_MSWK_NEXT;\n\
             bar.sync 0;\n",
    );
    emit_mxf4_sw64x128_k128_cp_async(&mut out, "%r_nx", "%r_st");
    out.push_str(
        "L_MSWK_NEXT:\n\
             add.u32 %r32, %r32, 1;\n\
             bra L_MSWK_LOOP;\n\
         L_MSWK_EPI:\n\
             add.u32 %r28, %r5, %r7; add.u32 %r28, %r28, %r3;\n\
             add.u32 %r29, %r28, 8;\n\
             setp.lt.u32 %p4, %r28, %r11;\n\
             setp.lt.u32 %p5, %r29, %r11;\n",
    );
    for bm in 0..8usize {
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
            "    shl.b32 %r30, %r4, 1; add.u32 %r30, %r30, %r6; add.u32 %r30, %r30, %r8; add.u32 %r30, %r30, {m_off};\n\
             \x20   setp.lt.u32 %p6, %r30, %r10;\n\
             \x20   @!%p6 bra L_MSWK_E{bm}_R1;\n\
             \x20   mul.wide.u32 %rd25, %r30, %r11; cvt.u64.u32 %rd26, %r28; add.u64 %rd25, %rd25, %rd26;\n\
             \x20   shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd6, %rd25;\n\
             \x20   @%p4 st.global.f32 [%rd25 +  0], %cg{c0};\n\
             \x20   @%p5 st.global.f32 [%rd25 + 32], %cg{c2};\n\
             L_MSWK_E{bm}_R1:\n\
             \x20   add.u32 %r30, %r30, 1;\n\
             \x20   setp.lt.u32 %p7, %r30, %r10;\n\
             \x20   @!%p7 bra L_MSWK_E{bm}_DN;\n\
             \x20   mul.wide.u32 %rd25, %r30, %r11; cvt.u64.u32 %rd26, %r28; add.u64 %rd25, %rd25, %rd26;\n\
             \x20   shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd6, %rd25;\n\
             \x20   @%p4 st.global.f32 [%rd25 +  0], %cg{c1};\n\
             \x20   @%p5 st.global.f32 [%rd25 + 32], %cg{c3};\n\
             L_MSWK_E{bm}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str("    ret;\n}\n");
    out
}

/// Build native Blackwell PTX 8.7 (`sm_120a` or `sm_121a`) with hardware FP4/FP8 converts + `mxf4nvf4` kernels.
pub fn build_native_blackwell_ptx(target_arch: &str) -> String {
    let raw = build_raw_portable_ptx();
    let extra = build_sm120_mxf4_extra_ptx();
    let mut out = String::with_capacity(raw.len() + extra.len() + 4096);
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
    out.push_str(&extra);
    out
}

/// Build portable SM80/SM86/SM89 fallback PTX (kernels 1..5; bit-exact PRMT decode on Ampere/Ada).
pub fn build_portable_ptx(cc_major: u32, cc_minor: u32) -> String {
    let raw = build_raw_portable_ptx();
    let mut pre = String::with_capacity(raw.len() + 4096);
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
