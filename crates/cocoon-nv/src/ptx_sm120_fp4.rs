//! Blackwell `sm_120a`/`sm_121a` native FP4 + Zero-SMEM Register-Only Low-Register NVFP4 Kernels (`ptx_sm120_fp4.rs`).
//!
//! Brand-new PTX module (leaves all frozen Hopper/SM80/SM89 PTX module hashes untouched):
//! 1. `q4_nvfp4_reg_hmma_gemm_bm8_bn16_sk4_f32`       - BM=8, BN=16, 4-warp Split-K zero-SMEM register-only NVFP4 GEMM
//!                                                      (0-ULP bit-identical to `q4_nvfp4_hmma_gemm_bm64_bn16_sk4_f32` across B=1..64!)
//! 2. `q4_nvfp4_reg_hmma_swiglu_gu_bm8_bn16_sk4_f32`  - BM=8, BN=16, 4-warp Split-K zero-SMEM register-only fused Gate+Up+SwiGLU
//!                                                      (preloads X once into registers; 0-ULP bit-identical to `bm64` across B=1..64!)
//! 3. `q4_nvfp4_moe_tasks_reg_gu`                     - Zero-SMEM register-only 3-Tier `Qwen4ExpertTask` NVFP4 Gate+Up+SwiGLU
//! 4. `q4_nvfp4_moe_tasks_reg_down`                   - Zero-SMEM register-only 3-Tier `Qwen4ExpertTask` NVFP4 Down+Weight+Scatter
//! 5. `q4_sm120_mxf4_gemm_16x8x64` (`sm_120a`/`sm_121a` only) - Native Blackwell `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`
//!
//! Architecture probing (Amendment 1 A4):
//! - `sm_120` (`major == 12 && minor == 0`): targets `.version 8.7` / `.target sm_120a` with native `cvt.rn.f16x2.e2m1x2` + `mxf4nvf4`.
//! - `sm_121` (`major == 12 && minor == 1`, DGX Spark): probes `.version 8.7` / `.target sm_121a` independently; falls back cleanly to `sm_89`.
//! - `sm_89` (RTX 4090 / 6000 Ada) and `sm_80`/`sm_86` (RTX 3090 / 3060): expands through `build_sm80_safe_fp8_fp4_ptx`.

use std::fmt::Write;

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
            "    // sub={sub}\n\
             \x20   prmt.b32 %r36, {sg}, {sh}, {sp}; cvt.u16.u32 %he0, %r36;\n\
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

fn emit_reg_substeps_swiglu(out: &mut String, is_gate: bool) {
    let sc_prmt = ["0x0040", "0x0051", "0x0062", "0x0073"];
    let acc = if is_gate {
        "{%fg0, %fg1, %fg2, %fg3}"
    } else {
        "{%fu0, %fu1, %fu2, %fu3}"
    };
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

fn emit_reg_substeps_moe(out: &mut String, acc: &str) {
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

/// Deterministic canonical PTX template (hashed for `ptx_module_hashes["ptx_sm120_fp4"]`).
pub fn canonical_template_ptx() -> String {
    let mut s = String::with_capacity(65536);
    s.push_str(
        r#".version 8.0
.target sm_80
.address_size 64

// ============================================================================
// 1. q4_nvfp4_reg_hmma_gemm_bm8_bn16_sk4_f32
//    Grid: (ceil(N/16), 1, 1), Block: (128, 1, 1). SMEM: 2 KB (epilogue only!).
//    M in 1..=8, K % 128 == 0. 0-ULP bit-identical to bm64_bn16_sk4 across B=1..64.
// ============================================================================
.visible .entry q4_nvfp4_reg_hmma_gemm_bm8_bn16_sk4_f32(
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
    .shared .align 16 .b8 s_red[2048];
    .reg .pred %p<14>, %pr0;
    .reg .b16  %he0;
    .reg .b32  %ma<4>, %mb<2>, %sc<3>;
    .reg .u32  %r<42>, %rw<8>, %rs<2>, %sg<2>, %sh<2>;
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
    shr.u32 %r1, %r0, 5;            // warp 0..3
    and.b32 %r2, %r0, 31;           // lane 0..31
    shr.u32 %r3, %r2, 2;            // g 0..7
    and.b32 %r4, %r2, 3;            // t 0..3
    shl.b32 %r19, %r3, 2;           // g_base = 4*g
    add.u32 %r21, %r19, 1;
    add.u32 %r22, %r19, 2;
    add.u32 %r23, %r19, 3;
    mul.lo.u32 %r20, %r4, 0x0011;
    add.u32 %r20, %r20, 0x0040;     // pm_w = 0x0040 + t*0x0011

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4; // cta_n
    setp.lt.u32 %pr0, %r3, %r10;                // g < M

    add.u32 %r7, %r5, %r3;
    add.u32 %r8, %r7, 8;
    setp.lt.u32 %p9, %r7, %r11;
    setp.lt.u32 %p10, %r8, %r11;
    shr.u32 %r14, %r12, 1;          // K / 2
    shl.b32 %r9, %r4, 4;            // t * 16
    mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;
    shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13; // 8 * (K/2)

    // Scale pointer: t==0 loads row g, t==1 loads row g+8 (always 8-byte aligned since K%128==0)
    shr.u32 %r13, %r12, 4;          // K / 16
    setp.eq.u32 %p6, %r4, 0;
    setp.eq.u32 %p7, %r4, 1;
    and.pred %p12, %p6, %p9;
    and.pred %p13, %p7, %p10;
    or.pred %p11, %p12, %p13;
    selp.u32 %r16, %r7, %r8, %p6;
    mul.wide.u32 %rd6, %r16, %r13; add.u64 %rd6, %rd2, %rd6;

    // X pointer: &X[min(g, M-1) * K + t*2]
    sub.u32 %r17, %r10, 1; min.u32 %r17, %r3, %r17;
    shl.b32 %r18, %r4, 1;
    mul.wide.u32 %rd7, %r17, %r12; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;
    shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;

    shr.u32 %r15, %r12, 7;          // n_kb = K / 128
    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;

    mov.u32 %r25, %r1;              // kb = warp, step +4
L_R4D_KB:
    setp.ge.u32 %p1, %r25, %r15;
    @%p1 bra L_R4D_RED;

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
    add.u32 %r25, %r25, 4;
    bra L_R4D_KB;

L_R4D_RED:
    mov.u64 %rd8, s_red;
    shl.b32 %r26, %r1, 9;           // warp * 512
    shl.b32 %r27, %r2, 4;           // lane * 16
    add.u32 %r26, %r26, %r27;
    cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;
    st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};
    bar.sync 0;

    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra L_R4D_EXIT;

    cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;
    ld.shared.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd10 +    0];
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd10 +  512];
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1; add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd10 + 1024];
    ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd10 + 1536];
    add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5; add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1; add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;
    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2; mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;

    setp.ne.u64 %p5, %rd4, 0;
    shl.b32 %r28, %r4, 1;           // m0 = 2*t
    setp.lt.u32 %p3, %r28, %r10;
    @!%p3 bra L_R4D_EXIT;
    mul.wide.u32 %rd11, %r28, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    @!%p5 bra L_R4D_S0;
    cvt.u64.u32 %rd13, %r28; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];
    @%p9  ld.global.f32 %fx1, [%rd11];      @%p9  fma.rn.f32 %fa0, %fa0, %fx0, %fx1;
    @%p10 ld.global.f32 %fx2, [%rd11 + 32]; @%p10 fma.rn.f32 %fa2, %fa2, %fx0, %fx2;
L_R4D_S0:
    @%p9  st.global.f32 [%rd11], %fa0;
    @%p10 st.global.f32 [%rd11 + 32], %fa2;

    add.u32 %r28, %r28, 1;
    setp.lt.u32 %p4, %r28, %r10;
    @!%p4 bra L_R4D_EXIT;
    mul.wide.u32 %rd11, %r28, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    @!%p5 bra L_R4D_S1;
    cvt.u64.u32 %rd13, %r28; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];
    @%p9  ld.global.f32 %fx1, [%rd11];      @%p9  fma.rn.f32 %fa1, %fa1, %fx0, %fx1;
    @%p10 ld.global.f32 %fx2, [%rd11 + 32]; @%p10 fma.rn.f32 %fa3, %fa3, %fx0, %fx2;
L_R4D_S1:
    @%p9  st.global.f32 [%rd11], %fa1;
    @%p10 st.global.f32 [%rd11 + 32], %fa3;

L_R4D_EXIT:
    ret;
}

// ============================================================================
// 2. q4_nvfp4_reg_hmma_swiglu_gu_bm8_bn16_sk4_f32
//    Grid: (ceil(I/16), 1, 1), Block: (128, 1, 1). SMEM: 4 KB (epilogue only!).
//    M in 1..=8, K % 128 == 0. Preloads X once into %xb0..%xb15 (reused by Up!).
//    0-ULP bit-identical to q4_nvfp4_hmma_swiglu_gu_bm64_bn16_sk4_f32 across B=1..64.
// ============================================================================
.visible .entry q4_nvfp4_reg_hmma_swiglu_gu_bm8_bn16_sk4_f32(
    .param .u64 p_x,
    .param .u64 p_gw,
    .param .u64 p_gs,
    .param .f32 p_g_scale2,
    .param .u64 p_uw,
    .param .u64 p_us,
    .param .f32 p_u_scale2,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_I,
    .param .u32 p_K
)
{
    .shared .align 16 .b8 s_red[4096];
    .reg .pred %p<14>, %pr0;
    .reg .b16  %he0;
    .reg .b32  %ma<4>, %sc<3>, %xb<16>;
    .reg .u32  %r<42>, %rw<8>, %rs<2>, %sg<2>, %sh<2>;
    .reg .u64  %rd<34>;
    .reg .f32  %fg<4>, %fu<4>, %fx<8>, %fgsc2, %fusc2, %ft<4>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_gw];
    ld.param.u64 %rd2, [p_gs];
    ld.param.f32 %fgsc2, [p_g_scale2];
    ld.param.u64 %rd28, [p_uw];
    ld.param.u64 %rd29, [p_us];
    ld.param.f32 %fusc2, [p_u_scale2];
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
    setp.lt.u32 %pr0, %r3, %r10;

    add.u32 %r7, %r5, %r3;
    add.u32 %r8, %r7, 8;
    setp.lt.u32 %p9, %r7, %r11;
    setp.lt.u32 %p10, %r8, %r11;
    shr.u32 %r14, %r12, 1;
    shl.b32 %r9, %r4, 4;
    mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6;
    add.u64 %rd30, %rd28, %rd5;     // uw
    add.u64 %rd5,  %rd1,  %rd5;     // gw
    shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;

    shr.u32 %r13, %r12, 4;
    setp.eq.u32 %p6, %r4, 0;
    setp.eq.u32 %p7, %r4, 1;
    and.pred %p12, %p6, %p9;
    and.pred %p13, %p7, %p10;
    or.pred %p11, %p12, %p13;
    selp.u32 %r16, %r7, %r8, %p6;
    mul.wide.u32 %rd6, %r16, %r13;
    add.u64 %rd31, %rd29, %rd6;     // us
    add.u64 %rd6,  %rd2,  %rd6;     // gs

    sub.u32 %r17, %r10, 1; min.u32 %r17, %r3, %r17;
    shl.b32 %r18, %r4, 1;
    mul.wide.u32 %rd7, %r17, %r12; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;
    shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;

    shr.u32 %r15, %r12, 7;
    mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;
    mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;

    mov.u32 %r25, %r1;
L_R4GU_KB:
    setp.ge.u32 %p1, %r25, %r15;
    @%p1 bra L_R4GU_RED;

    // Preload all 8 K=16 tiles of X once into %xb0..%xb15 (reused across Gate + Up!)
    cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;
    mov.b32 %xb0,  0; mov.b32 %xb1,  0; mov.b32 %xb2,  0; mov.b32 %xb3,  0;
    mov.b32 %xb4,  0; mov.b32 %xb5,  0; mov.b32 %xb6,  0; mov.b32 %xb7,  0;
    mov.b32 %xb8,  0; mov.b32 %xb9,  0; mov.b32 %xb10, 0; mov.b32 %xb11, 0;
    mov.b32 %xb12, 0; mov.b32 %xb13, 0; mov.b32 %xb14, 0; mov.b32 %xb15, 0;
    @!%pr0 bra L_R4GU_XDONE;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 +   0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 +  32]; cvt.rn.f16x2.f32 %xb0,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb1,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 +  64]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 +  96]; cvt.rn.f16x2.f32 %xb2,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb3,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 128]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 160]; cvt.rn.f16x2.f32 %xb4,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb5,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 192]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 224]; cvt.rn.f16x2.f32 %xb6,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb7,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 256]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 288]; cvt.rn.f16x2.f32 %xb8,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb9,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 320]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 352]; cvt.rn.f16x2.f32 %xb10, %fx1, %fx0; cvt.rn.f16x2.f32 %xb11, %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 384]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 416]; cvt.rn.f16x2.f32 %xb12, %fx1, %fx0; cvt.rn.f16x2.f32 %xb13, %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 448]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 480]; cvt.rn.f16x2.f32 %xb14, %fx1, %fx0; cvt.rn.f16x2.f32 %xb15, %fx3, %fx2;
L_R4GU_XDONE:

    shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd32, %r28;
    shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd33, %r28;

    // --- GATE pass ---
    add.u64 %rd20, %rd5, %rd32;
    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;
    @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];
    add.u64 %rd20, %rd20, %rd16;
    mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;
    @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];
    mov.u32 %rs0, 0; mov.u32 %rs1, 0;
    add.u64 %rd19, %rd6, %rd33;
    @%p11 ld.global.nc.v2.u32 {%rs0, %rs1}, [%rd19];
    shfl.sync.idx.b32 %sg0, %rs0, %r19, 31, 0xffffffff;
    shfl.sync.idx.b32 %sg1, %rs1, %r19, 31, 0xffffffff;
    shfl.sync.idx.b32 %sh0, %rs0, %r21, 31, 0xffffffff;
    shfl.sync.idx.b32 %sh1, %rs1, %r21, 31, 0xffffffff;
"#,
    );
    emit_reg_substeps_swiglu(&mut s, true);
    s.push_str(
        r#"
    // --- UP pass ---
    add.u64 %rd20, %rd30, %rd32;
    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;
    @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];
    add.u64 %rd20, %rd20, %rd16;
    mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;
    @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];
    mov.u32 %rs0, 0; mov.u32 %rs1, 0;
    add.u64 %rd19, %rd31, %rd33;
    @%p11 ld.global.nc.v2.u32 {%rs0, %rs1}, [%rd19];
    shfl.sync.idx.b32 %sg0, %rs0, %r19, 31, 0xffffffff;
    shfl.sync.idx.b32 %sg1, %rs1, %r19, 31, 0xffffffff;
    shfl.sync.idx.b32 %sh0, %rs0, %r21, 31, 0xffffffff;
    shfl.sync.idx.b32 %sh1, %rs1, %r21, 31, 0xffffffff;
"#,
    );
    emit_reg_substeps_swiglu(&mut s, false);
    s.push_str(
        r#"
    add.u32 %r25, %r25, 4;
    bra L_R4GU_KB;

L_R4GU_RED:
    mov.u64 %rd8, s_red;
    shl.b32 %r26, %r1, 9;
    shl.b32 %r27, %r2, 4;
    add.u32 %r26, %r26, %r27;
    cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;
    st.shared.v4.f32 [%rd9 +    0], {%fg0, %fg1, %fg2, %fg3};
    st.shared.v4.f32 [%rd9 + 2048], {%fu0, %fu1, %fu2, %fu3};
    bar.sync 0;

    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra L_R4GU_EXIT;

    cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;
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

    mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0; mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;
    mul.rn.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1; mul.rn.f32 %fg1, %fg1, %ft1; mul.rn.f32 %fg1, %fg1, %fu1;
    mul.rn.f32 %ft2, %fg2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.rn.f32 %ft2, %ft2; mul.rn.f32 %fg2, %fg2, %ft2; mul.rn.f32 %fg2, %fg2, %fu2;
    mul.rn.f32 %ft3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.rn.f32 %ft3, %ft3; mul.rn.f32 %fg3, %fg3, %ft3; mul.rn.f32 %fg3, %fg3, %fu3;

    shl.b32 %r28, %r4, 1;
    setp.lt.u32 %p3, %r28, %r10;
    @!%p3 bra L_R4GU_EXIT;
    mul.wide.u32 %rd11, %r28, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    @%p9  st.global.f32 [%rd11], %fg0;
    @%p10 st.global.f32 [%rd11 + 32], %fg2;

    add.u32 %r28, %r28, 1;
    setp.lt.u32 %p4, %r28, %r10;
    @!%p4 bra L_R4GU_EXIT;
    mul.wide.u32 %rd11, %r28, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    @%p9  st.global.f32 [%rd11], %fg1;
    @%p10 st.global.f32 [%rd11 + 32], %fg3;

L_R4GU_EXIT:
    ret;
}

// ============================================================================
// 3. q4_nvfp4_moe_tasks_reg_gu
//    Zero-SMEM register-only 3-Tier Qwen4ExpertTask Gate+Up+SwiGLU (n_toks <= 8).
//    Grid: (I/16, num_tasks, 1), Block: (128, 1, 1). SMEM: 4 KB (epilogue only!).
//    0-ULP bit-identical to q4_nvfp4_moe_tasks_tc_gu!
// ============================================================================
.visible .entry q4_nvfp4_moe_tasks_reg_gu(
    .param .u64 p_x,
    .param .u64 p_descs,
    .param .u64 p_act_out,
    .param .u32 p_H,
    .param .u32 p_I
)
{
    .shared .align 16 .b8 s_red[4096];
    .reg .pred %p<14>, %pr0;
    .reg .b16  %he0;
    .reg .b32  %ma<4>, %sc<3>, %xb<16>;
    .reg .u32  %r<42>, %rw<8>, %rs<2>, %sg<2>, %sh<2>;
    .reg .u64  %rd<34>;
    .reg .f32  %fg<4>, %fu<4>, %fx<8>, %fgsc2, %fusc2, %ft<4>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_descs];
    ld.param.u64 %rd2, [p_act_out];
    ld.param.u32 %r12, [p_H];
    ld.param.u32 %r11, [p_I];

    // Qwen4ExpertTask stride = 144 bytes:
    // +0: d_gate_w, +8: d_gate_s, +16: d_up_w, +24: d_up_s, +48: scale2_gate, +52: scale2_up,
    // +60: n_toks, +64: row_off, +72: tok_idx[8] (u32)
    mov.u32 %r28, %ctaid.y;
    mul.wide.u32 %rd3, %r28, 144; add.u64 %rd3, %rd1, %rd3;
    ld.global.nc.u32 %r10, [%rd3 + 60];     // n_toks in 1..8
    setp.eq.u32 %p0, %r10, 0;
    @%p0 bra L_MTGU_EXIT;
    ld.global.nc.u32 %r6,  [%rd3 + 64];     // row_off
    ld.global.nc.u64 %rd5,  [%rd3 + 0];     // d_gate_w
    ld.global.nc.u64 %rd6,  [%rd3 + 8];     // d_gate_s
    ld.global.nc.u64 %rd30, [%rd3 + 16];    // d_up_w
    ld.global.nc.u64 %rd31, [%rd3 + 24];    // d_up_s
    ld.global.nc.f32 %fgsc2, [%rd3 + 48];
    ld.global.nc.f32 %fusc2, [%rd3 + 52];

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
    setp.lt.u32 %pr0, %r3, %r10;

    add.u32 %r7, %r5, %r3;
    add.u32 %r8, %r7, 8;
    shr.u32 %r14, %r12, 1;
    shl.b32 %r9, %r4, 4;
    mul.wide.u32 %rd4, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd4, %rd4, %rd8;
    add.u64 %rd5,  %rd5,  %rd4;
    add.u64 %rd30, %rd30, %rd4;
    shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;

    shr.u32 %r13, %r12, 4;
    setp.eq.u32 %p6, %r4, 0;
    setp.lt.u32 %p11, %r4, 2;
    selp.u32 %r16, %r7, %r8, %p6;
    mul.wide.u32 %rd4, %r16, %r13;
    add.u64 %rd6,  %rd6,  %rd4;
    add.u64 %rd31, %rd31, %rd4;

    // Gather X row pointer for token g (predicated on g < n_toks)
    mov.u64 %rd7, %rd0;
    @!%pr0 bra L_MTGU_XP_OK;
    shl.b32 %r17, %r3, 2; add.u32 %r17, %r17, 72;
    cvt.u64.u32 %rd9, %r17; add.u64 %rd9, %rd3, %rd9;
    ld.global.nc.u32 %r17, [%rd9];          // tok_idx[g]
    shl.b32 %r18, %r4, 1;
    mul.wide.u32 %rd7, %r17, %r12; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;
    shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;
L_MTGU_XP_OK:

    shr.u32 %r15, %r12, 7;
    mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;
    mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;

    mov.u32 %r25, %r1;
L_MTGU_KB:
    setp.ge.u32 %p1, %r25, %r15;
    @%p1 bra L_MTGU_RED;

    cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;
    mov.b32 %xb0,  0; mov.b32 %xb1,  0; mov.b32 %xb2,  0; mov.b32 %xb3,  0;
    mov.b32 %xb4,  0; mov.b32 %xb5,  0; mov.b32 %xb6,  0; mov.b32 %xb7,  0;
    mov.b32 %xb8,  0; mov.b32 %xb9,  0; mov.b32 %xb10, 0; mov.b32 %xb11, 0;
    mov.b32 %xb12, 0; mov.b32 %xb13, 0; mov.b32 %xb14, 0; mov.b32 %xb15, 0;
    @!%pr0 bra L_MTGU_XD;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 +   0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 +  32]; cvt.rn.f16x2.f32 %xb0,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb1,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 +  64]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 +  96]; cvt.rn.f16x2.f32 %xb2,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb3,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 128]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 160]; cvt.rn.f16x2.f32 %xb4,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb5,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 192]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 224]; cvt.rn.f16x2.f32 %xb6,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb7,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 256]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 288]; cvt.rn.f16x2.f32 %xb8,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb9,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 320]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 352]; cvt.rn.f16x2.f32 %xb10, %fx1, %fx0; cvt.rn.f16x2.f32 %xb11, %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 384]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 416]; cvt.rn.f16x2.f32 %xb12, %fx1, %fx0; cvt.rn.f16x2.f32 %xb13, %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 448]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 480]; cvt.rn.f16x2.f32 %xb14, %fx1, %fx0; cvt.rn.f16x2.f32 %xb15, %fx3, %fx2;
L_MTGU_XD:
    shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd32, %r28;
    shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd33, %r28;

    add.u64 %rd20, %rd5, %rd32;
    ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];
    add.u64 %rd20, %rd20, %rd16;
    ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];
    mov.u32 %rs0, 0; mov.u32 %rs1, 0;
    add.u64 %rd19, %rd6, %rd33;
    @%p11 ld.global.nc.v2.u32 {%rs0, %rs1}, [%rd19];
    shfl.sync.idx.b32 %sg0, %rs0, %r19, 31, 0xffffffff;
    shfl.sync.idx.b32 %sg1, %rs1, %r19, 31, 0xffffffff;
    shfl.sync.idx.b32 %sh0, %rs0, %r21, 31, 0xffffffff;
    shfl.sync.idx.b32 %sh1, %rs1, %r21, 31, 0xffffffff;
"#,
    );
    emit_reg_substeps_moe(&mut s, "{%fg0, %fg1, %fg2, %fg3}");
    s.push_str(
        r#"
    add.u64 %rd20, %rd30, %rd32;
    ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];
    add.u64 %rd20, %rd20, %rd16;
    ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];
    mov.u32 %rs0, 0; mov.u32 %rs1, 0;
    add.u64 %rd19, %rd31, %rd33;
    @%p11 ld.global.nc.v2.u32 {%rs0, %rs1}, [%rd19];
    shfl.sync.idx.b32 %sg0, %rs0, %r19, 31, 0xffffffff;
    shfl.sync.idx.b32 %sg1, %rs1, %r19, 31, 0xffffffff;
    shfl.sync.idx.b32 %sh0, %rs0, %r21, 31, 0xffffffff;
    shfl.sync.idx.b32 %sh1, %rs1, %r21, 31, 0xffffffff;
"#,
    );
    emit_reg_substeps_moe(&mut s, "{%fu0, %fu1, %fu2, %fu3}");
    s.push_str(
        r#"
    add.u32 %r25, %r25, 4;
    bra L_MTGU_KB;

L_MTGU_RED:
    mov.u64 %rd8, s_red;
    shl.b32 %r26, %r1, 9;
    shl.b32 %r27, %r2, 4;
    add.u32 %r26, %r26, %r27;
    cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;
    st.shared.v4.f32 [%rd9 +    0], {%fg0, %fg1, %fg2, %fg3};
    st.shared.v4.f32 [%rd9 + 2048], {%fu0, %fu1, %fu2, %fu3};
    bar.sync 0;

    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra L_MTGU_EXIT;

    cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;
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

    shl.b32 %r28, %r4, 1;
    setp.lt.u32 %p3, %r28, %r10;
    @!%p3 bra L_MTGU_EXIT;
    add.u32 %r29, %r6, %r28;
    mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd2, %rd11;
    st.global.f32 [%rd11 +  0], %fg0;
    st.global.f32 [%rd11 + 32], %fg2;

    add.u32 %r28, %r28, 1;
    setp.lt.u32 %p4, %r28, %r10;
    @!%p4 bra L_MTGU_EXIT;
    add.u32 %r29, %r6, %r28;
    mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd2, %rd11;
    st.global.f32 [%rd11 +  0], %fg1;
    st.global.f32 [%rd11 + 32], %fg3;

L_MTGU_EXIT:
    ret;
}

// ============================================================================
// 4. q4_nvfp4_moe_tasks_reg_down
//    Zero-SMEM register-only 3-Tier Qwen4ExpertTask Down+Weight+Scatter (n_toks <= 8).
//    Grid: (H/16, num_tasks, 1), Block: (128, 1, 1). SMEM: 2 KB (epilogue only!).
//    0-ULP bit-identical to q4_nvfp4_moe_tasks_tc_down!
// ============================================================================
.visible .entry q4_nvfp4_moe_tasks_reg_down(
    .param .u64 p_act_in,
    .param .u64 p_descs,
    .param .u64 p_y_out,
    .param .u32 p_H,
    .param .u32 p_I
)
{
    .shared .align 16 .b8 s_red[2048];
    .reg .pred %p<14>, %pr0;
    .reg .b16  %he0;
    .reg .b32  %ma<4>, %sc<3>, %xb<16>;
    .reg .u32  %r<42>, %rw<8>, %rs<2>, %sg<2>, %sh<2>;
    .reg .u64  %rd<28>;
    .reg .f32  %fa<4>, %fx<8>, %fsc2, %fw;

    ld.param.u64 %rd0, [p_act_in];
    ld.param.u64 %rd1, [p_descs];
    ld.param.u64 %rd2, [p_y_out];
    ld.param.u32 %r11, [p_H];       // N = H
    ld.param.u32 %r12, [p_I];       // K = I

    // +32: d_down_w, +40: d_down_s, +56: scale2_down, +60: n_toks, +64: row_off, +68: out_stride_k
    // +72: tok_idx[8] (u32), +104: weight[8] (f32), +136: rank_k[8] (u8)
    mov.u32 %r28, %ctaid.y;
    mul.wide.u32 %rd3, %r28, 144; add.u64 %rd3, %rd1, %rd3;
    ld.global.nc.u32 %r10, [%rd3 + 60];
    setp.eq.u32 %p0, %r10, 0;
    @%p0 bra L_MTDN_EXIT;
    ld.global.nc.u32 %r6,  [%rd3 + 64];     // row_off
    ld.global.nc.u32 %r24, [%rd3 + 68];     // out_stride_k
    ld.global.nc.u64 %rd5, [%rd3 + 32];     // d_down_w
    ld.global.nc.u64 %rd6, [%rd3 + 40];     // d_down_s
    ld.global.nc.f32 %fsc2, [%rd3 + 56];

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
    setp.lt.u32 %pr0, %r3, %r10;

    add.u32 %r7, %r5, %r3;
    add.u32 %r8, %r7, 8;
    shr.u32 %r14, %r12, 1;
    shl.b32 %r9, %r4, 4;
    mul.wide.u32 %rd4, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd4, %rd4, %rd8;
    add.u64 %rd5, %rd5, %rd4;
    shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;

    shr.u32 %r13, %r12, 4;
    setp.eq.u32 %p6, %r4, 0;
    setp.lt.u32 %p11, %r4, 2;
    selp.u32 %r16, %r7, %r8, %p6;
    mul.wide.u32 %rd4, %r16, %r13;
    add.u64 %rd6, %rd6, %rd4;

    // Act pointer: &act_in[(row_off + min(g, n_toks-1)) * I + t*2]
    sub.u32 %r17, %r10, 1; min.u32 %r17, %r3, %r17; add.u32 %r17, %r6, %r17;
    shl.b32 %r18, %r4, 1;
    mul.wide.u32 %rd7, %r17, %r12; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;
    shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;

    shr.u32 %r15, %r12, 7;
    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;

    mov.u32 %r25, %r1;
L_MTDN_KB:
    setp.ge.u32 %p1, %r25, %r15;
    @%p1 bra L_MTDN_RED;

    cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;
    mov.b32 %xb0,  0; mov.b32 %xb1,  0; mov.b32 %xb2,  0; mov.b32 %xb3,  0;
    mov.b32 %xb4,  0; mov.b32 %xb5,  0; mov.b32 %xb6,  0; mov.b32 %xb7,  0;
    mov.b32 %xb8,  0; mov.b32 %xb9,  0; mov.b32 %xb10, 0; mov.b32 %xb11, 0;
    mov.b32 %xb12, 0; mov.b32 %xb13, 0; mov.b32 %xb14, 0; mov.b32 %xb15, 0;
    @!%pr0 bra L_MTDN_XD;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 +   0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 +  32]; cvt.rn.f16x2.f32 %xb0,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb1,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 +  64]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 +  96]; cvt.rn.f16x2.f32 %xb2,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb3,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 128]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 160]; cvt.rn.f16x2.f32 %xb4,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb5,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 192]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 224]; cvt.rn.f16x2.f32 %xb6,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb7,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 256]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 288]; cvt.rn.f16x2.f32 %xb8,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb9,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 320]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 352]; cvt.rn.f16x2.f32 %xb10, %fx1, %fx0; cvt.rn.f16x2.f32 %xb11, %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 384]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 416]; cvt.rn.f16x2.f32 %xb12, %fx1, %fx0; cvt.rn.f16x2.f32 %xb13, %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 448]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 480]; cvt.rn.f16x2.f32 %xb14, %fx1, %fx0; cvt.rn.f16x2.f32 %xb15, %fx3, %fx2;
L_MTDN_XD:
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
    emit_reg_substeps_moe(&mut s, "{%fa0, %fa1, %fa2, %fa3}");
    s.push_str(
        r#"
    add.u32 %r25, %r25, 4;
    bra L_MTDN_KB;

L_MTDN_RED:
    mov.u64 %rd8, s_red;
    shl.b32 %r26, %r1, 9;
    shl.b32 %r27, %r2, 4;
    add.u32 %r26, %r26, %r27;
    cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;
    st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};
    bar.sync 0;

    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra L_MTDN_EXIT;

    cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;
    ld.shared.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd10 +    0];
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd10 +  512];
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1; add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd10 + 1024];
    ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd10 + 1536];
    add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5; add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1; add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;
    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2; mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;

    // Weighted scatter into disjoint (tok_idx * out_stride_k + rank_k) * H + col
    shl.b32 %r28, %r4, 1;
    setp.lt.u32 %p3, %r28, %r10;
    @!%p3 bra L_MTDN_EXIT;
    shl.b32 %r29, %r28, 2;
    add.u32 %r30, %r29, 72;  cvt.u64.u32 %rd11, %r30; add.u64 %rd11, %rd3, %rd11; ld.global.nc.u32 %r32, [%rd11]; // tok_idx
    add.u32 %r30, %r29, 104; cvt.u64.u32 %rd11, %r30; add.u64 %rd11, %rd3, %rd11; ld.global.nc.f32 %fw,  [%rd11]; // weight
    add.u32 %r30, %r28, 136; cvt.u64.u32 %rd11, %r30; add.u64 %rd11, %rd3, %rd11; ld.global.nc.u8  %r33, [%rd11]; // rank_k
    mul.lo.u32 %r34, %r32, %r24; add.u32 %r34, %r34, %r33;
    mul.wide.u32 %rd11, %r34, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd2, %rd11;
    mul.rn.f32 %fa0, %fa0, %fw; mul.rn.f32 %fa2, %fa2, %fw;
    st.global.f32 [%rd11 +  0], %fa0;
    st.global.f32 [%rd11 + 32], %fa2;

    add.u32 %r28, %r28, 1;
    setp.lt.u32 %p4, %r28, %r10;
    @!%p4 bra L_MTDN_EXIT;
    shl.b32 %r29, %r28, 2;
    add.u32 %r30, %r29, 72;  cvt.u64.u32 %rd11, %r30; add.u64 %rd11, %rd3, %rd11; ld.global.nc.u32 %r32, [%rd11];
    add.u32 %r30, %r29, 104; cvt.u64.u32 %rd11, %r30; add.u64 %rd11, %rd3, %rd11; ld.global.nc.f32 %fw,  [%rd11];
    add.u32 %r30, %r28, 136; cvt.u64.u32 %rd11, %r30; add.u64 %rd11, %rd3, %rd11; ld.global.nc.u8  %r33, [%rd11];
    mul.lo.u32 %r34, %r32, %r24; add.u32 %r34, %r34, %r33;
    mul.wide.u32 %rd11, %r34, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd2, %rd11;
    mul.rn.f32 %fa1, %fa1, %fw; mul.rn.f32 %fa3, %fa3, %fw;
    st.global.f32 [%rd11 +  0], %fa1;
    st.global.f32 [%rd11 + 32], %fa3;

L_MTDN_EXIT:
    ret;
}

// ============================================================================
// 5. q4_nvfp4_moe_compact_reg_gu
//    Zero-SMEM register-only Full-VRAM Compact Active-Expert NVFP4 Gate+Up+SwiGLU (B=1..64!).
//    Grid: (I/16, min(m*8, 256), 1), Block: (128, 1, 1). SMEM: 4 KB (epilogue only!).
//    0-ULP bit-identical to q4_nvfp4_moe_compact_tc_gu & grouped_tc_gu!
// ============================================================================
.visible .entry q4_nvfp4_moe_compact_reg_gu(
    .param .u64 p_x,
    .param .u64 p_slab,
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
    .reg .u64  %rd<36>;
    .reg .f32  %fg<4>, %fu<4>, %fx<8>, %fgsc2, %fusc2, %ft<4>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_scale2];
    ld.param.u64 %rd3, [p_bucket_pairs];
    ld.param.u64 %rd4, [p_bucket_cnt];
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
    cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd4, %rd8;
    ld.global.nc.u32 %r35, [%rd8];          // eid
    setp.eq.u32 %p0, %r35, 0xffffffff;
    @%p0 bra L_MCGU_EXIT;

    cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd4, %rd8;
    ld.global.nc.u32 %r10, [%rd8];          // cnt
    setp.eq.u32 %p0, %r10, 0;
    @%p0 bra L_MCGU_EXIT;

    mul.lo.u32 %r37, %r35, 3; cvt.u64.u32 %rd8, %r37; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;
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

    cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd18; add.u64 %rd8, %rd1, %rd8; // slab_e
    shr.u32 %r14, %r12, 1;
    shl.b32 %r9, %r4, 4;
    mul.wide.u32 %rd9, %r7, %r14; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;
    cvt.u64.u32 %rd5,  %r26; add.u64 %rd5,  %rd8, %rd5;  add.u64 %rd5,  %rd5,  %rd9; // gw
    cvt.u64.u32 %rd30, %r32; add.u64 %rd30, %rd8, %rd30; add.u64 %rd30, %rd30, %rd9; // uw
    shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;

    shr.u32 %r13, %r12, 4;
    setp.eq.u32 %p6, %r4, 0;
    setp.lt.u32 %p11, %r4, 2;
    selp.u32 %r16, %r7, %r8, %p6;
    mul.wide.u32 %rd9, %r16, %r13;
    cvt.u64.u32 %rd6,  %r27; add.u64 %rd6,  %rd8, %rd6;  add.u64 %rd6,  %rd6,  %rd9; // gs
    cvt.u64.u32 %rd31, %r33; add.u64 %rd31, %rd8, %rd31; add.u64 %rd31, %rd31, %rd9; // us

    mul.wide.u32 %rd14, %r35, %r34; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd3, %rd14; // &bucket_pairs[eid*max_m]
    shr.u32 %r15, %r12, 7;

    mov.u32 %r6, 0;                         // t0 = 0, step +8
L_MCGU_T0:
    setp.ge.u32 %p0, %r6, %r10;
    @%p0 bra L_MCGU_EXIT;

    add.u32 %r17, %r6, %r3;
    setp.lt.u32 %pr0, %r17, %r10;
    mov.u64 %rd7, %rd0;
    @!%pr0 bra L_MCGU_XP_OK;
    cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd14, %rd9;
    ld.global.nc.u32 %r17, [%rd9];
    shr.u32 %r17, %r17, 3;                  // tok_idx = pair >> 3
    shl.b32 %r18, %r4, 1;
    mul.wide.u32 %rd7, %r17, %r12; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;
    shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;
L_MCGU_XP_OK:

    mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;
    mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;

    mov.u32 %r25, %r1;
L_MCGU_KB:
    setp.ge.u32 %p1, %r25, %r15;
    @%p1 bra L_MCGU_RED;

    cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;
    mov.b32 %xb0,  0; mov.b32 %xb1,  0; mov.b32 %xb2,  0; mov.b32 %xb3,  0;
    mov.b32 %xb4,  0; mov.b32 %xb5,  0; mov.b32 %xb6,  0; mov.b32 %xb7,  0;
    mov.b32 %xb8,  0; mov.b32 %xb9,  0; mov.b32 %xb10, 0; mov.b32 %xb11, 0;
    mov.b32 %xb12, 0; mov.b32 %xb13, 0; mov.b32 %xb14, 0; mov.b32 %xb15, 0;
    @!%pr0 bra L_MCGU_XD;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 +   0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 +  32]; cvt.rn.f16x2.f32 %xb0,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb1,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 +  64]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 +  96]; cvt.rn.f16x2.f32 %xb2,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb3,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 128]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 160]; cvt.rn.f16x2.f32 %xb4,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb5,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 192]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 224]; cvt.rn.f16x2.f32 %xb6,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb7,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 256]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 288]; cvt.rn.f16x2.f32 %xb8,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb9,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 320]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 352]; cvt.rn.f16x2.f32 %xb10, %fx1, %fx0; cvt.rn.f16x2.f32 %xb11, %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 384]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 416]; cvt.rn.f16x2.f32 %xb12, %fx1, %fx0; cvt.rn.f16x2.f32 %xb13, %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 448]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 480]; cvt.rn.f16x2.f32 %xb14, %fx1, %fx0; cvt.rn.f16x2.f32 %xb15, %fx3, %fx2;
L_MCGU_XD:
    shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd32, %r28;
    shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd33, %r28;

    add.u64 %rd20, %rd5, %rd32;
    ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];
    add.u64 %rd20, %rd20, %rd16;
    ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];
    mov.u32 %rs0, 0; mov.u32 %rs1, 0;
    add.u64 %rd19, %rd6, %rd33;
    @%p11 ld.global.nc.v2.u32 {%rs0, %rs1}, [%rd19];
    shfl.sync.idx.b32 %sg0, %rs0, %r19, 31, 0xffffffff;
    shfl.sync.idx.b32 %sg1, %rs1, %r19, 31, 0xffffffff;
    shfl.sync.idx.b32 %sh0, %rs0, %r21, 31, 0xffffffff;
    shfl.sync.idx.b32 %sh1, %rs1, %r21, 31, 0xffffffff;
"#,
    );
    emit_reg_substeps_moe(&mut s, "{%fg0, %fg1, %fg2, %fg3}");
    s.push_str(
        r#"
    add.u64 %rd20, %rd30, %rd32;
    ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];
    add.u64 %rd20, %rd20, %rd16;
    ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];
    mov.u32 %rs0, 0; mov.u32 %rs1, 0;
    add.u64 %rd19, %rd31, %rd33;
    @%p11 ld.global.nc.v2.u32 {%rs0, %rs1}, [%rd19];
    shfl.sync.idx.b32 %sg0, %rs0, %r19, 31, 0xffffffff;
    shfl.sync.idx.b32 %sg1, %rs1, %r19, 31, 0xffffffff;
    shfl.sync.idx.b32 %sh0, %rs0, %r21, 31, 0xffffffff;
    shfl.sync.idx.b32 %sh1, %rs1, %r21, 31, 0xffffffff;
"#,
    );
    emit_reg_substeps_moe(&mut s, "{%fu0, %fu1, %fu2, %fu3}");
    s.push_str(
        r#"
    add.u32 %r25, %r25, 4;
    bra L_MCGU_KB;

L_MCGU_RED:
    mov.u64 %rd8, s_red;
    shl.b32 %r28, %r1, 9;
    shl.b32 %r29, %r2, 4;
    add.u32 %r28, %r28, %r29;
    cvt.u64.u32 %rd9, %r28; add.u64 %rd9, %rd8, %rd9;
    st.shared.v4.f32 [%rd9 +    0], {%fg0, %fg1, %fg2, %fg3};
    st.shared.v4.f32 [%rd9 + 2048], {%fu0, %fu1, %fu2, %fu3};
    bar.sync 0;

    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra L_MCGU_NEXT_T0;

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
    @!%p3 bra L_MCGU_NEXT_T0;
    cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;
    ld.global.nc.u32 %r29, [%rd11];         // pair
    mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;
    st.global.f32 [%rd11 +  0], %fg0;
    st.global.f32 [%rd11 + 32], %fg2;

    add.u32 %r28, %r28, 1;
    setp.lt.u32 %p4, %r28, %r10;
    @!%p4 bra L_MCGU_NEXT_T0;
    cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;
    ld.global.nc.u32 %r29, [%rd11];
    mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;
    st.global.f32 [%rd11 +  0], %fg1;
    st.global.f32 [%rd11 + 32], %fg3;

L_MCGU_NEXT_T0:
    add.u32 %r6, %r6, 8;
    setp.ge.u32 %p7, %r6, %r10;
    @%p7 bra L_MCGU_EXIT;
    bar.sync 0;
    bra L_MCGU_T0;

L_MCGU_EXIT:
    ret;
}

// ============================================================================
// 6. q4_nvfp4_moe_compact_reg_down
//    Zero-SMEM register-only Full-VRAM Compact Active-Expert NVFP4 Down+Weight+Scatter (B=1..64!).
//    Grid: (H/16, min(m*8, 256), 1), Block: (128, 1, 1). SMEM: 2 KB (epilogue only!).
//    0-ULP bit-identical to q4_nvfp4_moe_compact_tc_down & grouped_tc_down!
// ============================================================================
.visible .entry q4_nvfp4_moe_compact_reg_down(
    .param .u64 p_act_in,
    .param .u64 p_slab,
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
    .reg .u64  %rd<32>;
    .reg .f32  %fa<4>, %fx<8>, %fsc2, %fw;

    ld.param.u64 %rd0, [p_act_in];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_scale2];
    ld.param.u64 %rd3, [p_bucket_pairs];
    ld.param.u64 %rd4, [p_bucket_wts];
    ld.param.u64 %rd13, [p_bucket_cnt];
    ld.param.u64 %rd17, [p_tmp_out];
    ld.param.u64 %rd18, [p_stride];
    ld.param.u32 %r26, [p_off_dw];
    ld.param.u32 %r27, [p_off_ds];
    ld.param.u32 %r11, [p_H];       // N = H
    ld.param.u32 %r12, [p_I];       // K = I
    ld.param.u32 %r34, [p_max_m];

    mov.u32 %r35, %ctaid.y;
    add.u32 %r35, %r35, 256;
    cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;
    ld.global.nc.u32 %r35, [%rd8];
    setp.eq.u32 %p0, %r35, 0xffffffff;
    @%p0 bra L_MCDN_EXIT;

    cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;
    ld.global.nc.u32 %r10, [%rd8];
    setp.eq.u32 %p0, %r10, 0;
    @%p0 bra L_MCDN_EXIT;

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

    cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd18; add.u64 %rd8, %rd1, %rd8;
    shr.u32 %r14, %r12, 1;
    shl.b32 %r9, %r4, 4;
    mul.wide.u32 %rd9, %r7, %r14; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;
    cvt.u64.u32 %rd5, %r26; add.u64 %rd5, %rd8, %rd5; add.u64 %rd5, %rd5, %rd9; // dw
    shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;

    shr.u32 %r13, %r12, 4;
    setp.eq.u32 %p6, %r4, 0;
    setp.lt.u32 %p11, %r4, 2;
    selp.u32 %r16, %r7, %r8, %p6;
    mul.wide.u32 %rd9, %r16, %r13;
    cvt.u64.u32 %rd6, %r27; add.u64 %rd6, %rd8, %rd6; add.u64 %rd6, %rd6, %rd9; // ds

    mul.wide.u32 %rd9, %r35, %r34; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd14, %rd3, %rd9;              // &bucket_pairs[eid*max_m]
    add.u64 %rd15, %rd4, %rd9;              // &bucket_wts[eid*max_m]
    shr.u32 %r15, %r12, 7;

    mov.u32 %r6, 0;
L_MCDN_T0:
    setp.ge.u32 %p0, %r6, %r10;
    @%p0 bra L_MCDN_EXIT;

    add.u32 %r17, %r6, %r3;
    setp.lt.u32 %pr0, %r17, %r10;
    mov.u64 %rd7, %rd0;
    @!%pr0 bra L_MCDN_XP_OK;
    cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd14, %rd9;
    ld.global.nc.u32 %r17, [%rd9];          // pair
    shl.b32 %r18, %r4, 1;
    mul.wide.u32 %rd7, %r17, %r12; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;
    shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;
L_MCDN_XP_OK:

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;

    mov.u32 %r25, %r1;
L_MCDN_KB:
    setp.ge.u32 %p1, %r25, %r15;
    @%p1 bra L_MCDN_RED;

    cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;
    mov.b32 %xb0,  0; mov.b32 %xb1,  0; mov.b32 %xb2,  0; mov.b32 %xb3,  0;
    mov.b32 %xb4,  0; mov.b32 %xb5,  0; mov.b32 %xb6,  0; mov.b32 %xb7,  0;
    mov.b32 %xb8,  0; mov.b32 %xb9,  0; mov.b32 %xb10, 0; mov.b32 %xb11, 0;
    mov.b32 %xb12, 0; mov.b32 %xb13, 0; mov.b32 %xb14, 0; mov.b32 %xb15, 0;
    @!%pr0 bra L_MCDN_XD;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 +   0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 +  32]; cvt.rn.f16x2.f32 %xb0,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb1,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 +  64]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 +  96]; cvt.rn.f16x2.f32 %xb2,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb3,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 128]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 160]; cvt.rn.f16x2.f32 %xb4,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb5,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 192]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 224]; cvt.rn.f16x2.f32 %xb6,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb7,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 256]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 288]; cvt.rn.f16x2.f32 %xb8,  %fx1, %fx0; cvt.rn.f16x2.f32 %xb9,  %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 320]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 352]; cvt.rn.f16x2.f32 %xb10, %fx1, %fx0; cvt.rn.f16x2.f32 %xb11, %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 384]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 416]; cvt.rn.f16x2.f32 %xb12, %fx1, %fx0; cvt.rn.f16x2.f32 %xb13, %fx3, %fx2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd24 + 448]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd24 + 480]; cvt.rn.f16x2.f32 %xb14, %fx1, %fx0; cvt.rn.f16x2.f32 %xb15, %fx3, %fx2;
L_MCDN_XD:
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
    emit_reg_substeps_moe(&mut s, "{%fa0, %fa1, %fa2, %fa3}");
    s.push_str(
        r#"
    add.u32 %r25, %r25, 4;
    bra L_MCDN_KB;

L_MCDN_RED:
    mov.u64 %rd8, s_red;
    shl.b32 %r28, %r1, 9;
    shl.b32 %r29, %r2, 4;
    add.u32 %r28, %r28, %r29;
    cvt.u64.u32 %rd9, %r28; add.u64 %rd9, %rd8, %rd9;
    st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};
    bar.sync 0;

    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra L_MCDN_NEXT_T0;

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
    @!%p3 bra L_MCDN_NEXT_T0;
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
    @!%p4 bra L_MCDN_NEXT_T0;
    cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd14, %rd11; ld.global.nc.u32 %r29, [%rd12];
    add.u64 %rd12, %rd15, %rd11; ld.global.nc.f32 %fw,  [%rd12];
    mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;
    mul.rn.f32 %fa1, %fa1, %fw; mul.rn.f32 %fa3, %fa3, %fw;
    st.global.f32 [%rd11 +  0], %fa1;
    st.global.f32 [%rd11 + 32], %fa3;

L_MCDN_NEXT_T0:
    add.u32 %r6, %r6, 8;
    setp.ge.u32 %p7, %r6, %r10;
    @%p7 bra L_MCDN_EXIT;
    bar.sync 0;
    bra L_MCDN_T0;

L_MCDN_EXIT:
    ret;
}
"#,
    );
    s
}

/// Native Blackwell (`sm_120a` / `sm_121a`) `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` kernel.
/// Computes `C[M, N] = scale2 * (A_nvfp4[N, K] * B_nvfp4[M, K]^T)^T` for `K % 64 == 0` using zero-dequant hardware FP4 TC!
const SM120_MXF4_EXTRA_PTX: &str = r#"
// ============================================================================
// 5. q4_sm120_mxf4_gemm_bm8_bn16_sk4_f32 (Native Blackwell mxf4nvf4 m16n8k64!)
//    A = W_nvfp4 [N, K/2] + SFA [N, K/16] (ue4m3),
//    B = X_nvfp4 [M, K/2] + SFB [M, K/16] (ue4m3),
//    out[M, N] f32 = scale2 * (X @ W^T). Grid: (ceil(N/16), ceil(M/8), 1), Block: (128,1,1).
// ============================================================================
.visible .entry q4_sm120_mxf4_gemm_bm8_bn16_sk4_f32(
    .param .u64 p_xb,
    .param .u64 p_xs,
    .param .u64 p_w,
    .param .u64 p_ws,
    .param .f32 p_scale2,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K
)
{
    .shared .align 16 .b8 s_red[2048];
    .reg .pred %p<12>, %pr0;
    .reg .b32  %a<4>, %b<2>, %sfa, %sfb;
    .reg .u32  %r<26>;
    .reg .u64  %rd<20>;
    .reg .f32  %c<4>, %fx<8>, %fsc2;

    ld.param.u64 %rd0, [p_xb];
    ld.param.u64 %rd1, [p_xs];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_ws];
    ld.param.f32 %fsc2, [p_scale2];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_N];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;            // warp 0..3
    and.b32 %r2, %r0, 31;           // lane 0..31
    shr.u32 %r3, %r2, 2;            // g 0..7
    and.b32 %r4, %r2, 3;            // t 0..3

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4; // cta_n
    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3; // cta_m
    sub.u32 %r19, %r10, %r6; min.u32 %r19, %r19, 8;
    setp.lt.u32 %pr0, %r3, %r19;

    add.u32 %r7, %r5, %r3;          // w_row0
    add.u32 %r8, %r7, 8;            // w_row1
    setp.lt.u32 %p9, %r7, %r11;
    setp.lt.u32 %p10, %r8, %r11;

    shr.u32 %r14, %r12, 1;          // K / 2
    shl.b32 %r9, %r4, 2;            // t * 4
    mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd2, %rd5;
    shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;

    // SFA: t==0 -> row g, t==1 -> row g+8 (4 bytes = 1 u32 per K=64 block!)
    shr.u32 %r13, %r12, 4;          // K / 16
    setp.eq.u32 %p6, %r4, 0;
    setp.eq.u32 %p7, %r4, 1;
    and.pred %p4, %p6, %p9;
    and.pred %p5, %p7, %p10;
    or.pred %p11, %p4, %p5;
    selp.u32 %r16, %r7, %r8, %p6;
    mul.wide.u32 %rd6, %r16, %r13; add.u64 %rd6, %rd3, %rd6;

    // B = X[cta_m + g, K/2] and SFB (t==0 -> row g)
    add.u32 %r17, %r6, %r3;
    mul.wide.u32 %rd7, %r17, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd0, %rd7;
    mul.wide.u32 %rd9, %r17, %r13; add.u64 %rd9, %rd1, %rd9;
    and.pred %p8, %p6, %pr0;

    shr.u32 %r15, %r12, 6;          // n_kb = K / 64
    mov.f32 %c0, 0.0; mov.f32 %c1, 0.0; mov.f32 %c2, 0.0; mov.f32 %c3, 0.0;

    mov.u32 %r18, %r1;              // kb = warp, step +4
L_MX4_KB:
    setp.ge.u32 %p1, %r18, %r15;
    @%p1 bra L_MX4_RED;

    shl.b32 %r20, %r18, 5; cvt.u64.u32 %rd10, %r20; // kb * 32
    shl.b32 %r21, %r18, 2; cvt.u64.u32 %rd11, %r21; // kb * 4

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

    add.u32 %r18, %r18, 4;
    bra L_MX4_KB;

L_MX4_RED:
    mov.u64 %rd17, s_red;
    shl.b32 %r22, %r1, 9; shl.b32 %r23, %r2, 4; add.u32 %r22, %r22, %r23;
    cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;
    st.shared.v4.f32 [%rd18], {%c0, %c1, %c2, %c3};
    bar.sync 0;

    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra L_MX4_EXIT;

    cvt.u64.u32 %rd18, %r23; add.u64 %rd18, %rd17, %rd18;
    ld.shared.v4.f32 {%c0,  %c1,  %c2,  %c3},  [%rd18 +    0];
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 +  512];
    add.rn.f32 %c0, %c0, %fx0; add.rn.f32 %c1, %c1, %fx1; add.rn.f32 %c2, %c2, %fx2; add.rn.f32 %c3, %c3, %fx3;
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 1024];
    ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 1536];
    add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5; add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;
    add.rn.f32 %c0, %c0, %fx0; add.rn.f32 %c1, %c1, %fx1; add.rn.f32 %c2, %c2, %fx2; add.rn.f32 %c3, %c3, %fx3;
    mul.rn.f32 %c0, %c0, %fsc2; mul.rn.f32 %c1, %c1, %fsc2; mul.rn.f32 %c2, %c2, %fsc2; mul.rn.f32 %c3, %c3, %fsc2;

    shl.b32 %r24, %r4, 1;
    setp.lt.u32 %p3, %r24, %r19;
    @!%p3 bra L_MX4_EXIT;
    add.u32 %r25, %r6, %r24;
    mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd18, %r7; add.u64 %rd19, %rd19, %rd18;
    shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;
    @%p9  st.global.f32 [%rd19 +  0], %c0;
    @%p10 st.global.f32 [%rd19 + 32], %c2;

    add.u32 %r24, %r24, 1;
    setp.lt.u32 %p4, %r24, %r19;
    @!%p4 bra L_MX4_EXIT;
    add.u32 %r25, %r6, %r24;
    mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd18, %r7; add.u64 %rd19, %rd19, %rd18;
    shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;
    @%p9  st.global.f32 [%rd19 +  0], %c1;
    @%p10 st.global.f32 [%rd19 + 32], %c3;

L_MX4_EXIT:
    ret;
}
"#;

/// LF-normalized source bytes for deterministic cross-platform `ptx_module_hashes["ptx_sm120_fp4"]`.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_fp4.rs").replace("\r\n", "\n").into_bytes()
}

/// Build native Blackwell PTX 8.7 (`sm_120a` or `sm_121a`) with hardware `cvt.rn.f16x2.e2m1x2` + `mxf4nvf4`.
pub fn build_native_blackwell_ptx(target_arch: &str) -> String {
    let raw = canonical_template_ptx();
    let mut out = String::with_capacity(raw.len() + SM120_MXF4_EXTRA_PTX.len() + 4096);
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
    out.push_str(SM120_MXF4_EXTRA_PTX);
    out
}

/// Build portable SM80/SM86/SM89 fallback PTX (reuses `build_sm80_safe_fp8_fp4_ptx` for bit-exact PRMT decode).
pub fn build_portable_reg_fp4_ptx(cc_major: u32, cc_minor: u32) -> String {
    let raw = canonical_template_ptx();
    let mut pre = String::with_capacity(raw.len() + 4096);
    for line in raw.lines() {
        let trim = line.trim();
        if let Some(rest) = trim.strip_prefix("// @SM120_E2M1X4_F16X2 ") {
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 3);
            let _ = writeln!(pre, "    // @E2M1X4_F16X2 {} {} {} %r38 %r39 %r40", t[0], t[1], t[2]);
            continue;
        }
        pre.push_str(line);
        pre.push('\n');
    }
    crate::build_sm80_safe_fp8_fp4_ptx(&pre, cc_major, cc_minor)
}
