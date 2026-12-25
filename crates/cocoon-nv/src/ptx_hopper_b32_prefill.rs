//! Hopper (SM90a) block-32 (`b32`) FP8 WGMMA MoE prefill + fused F32 quantizer kernels:
//! 1. `q4_wgmma_fp8_moe_gu_swiglu_quant_b32_128_3s_tiled` (m64n128k32 unrolled + v4 scales, 0-ULP)
//! 2. `q4_wgmma_fp8_moe_down_b32_128_3s_tiled` (m64n128k32 unrolled, 168 regs 3 CTAs/SM, SMEM-coalesced F32, 0-ULP)
//! 3. `q4_wgmma_bf16_router_shared_gu_sk_4s_b32` (BF16 decode router+shared_gu + fused F32->FP8 b32 quant, 0-ULP)
//!
//! Pure ASCII PTX 8.4 / `sm_90a`, explicit `.rn`, 0-ULP bit-identical to baseline `b32`.

pub const COCOON_NV_HOPPER_B32_PREFILL_PTX: &str = r#"
.version 8.4
.target sm_90a
.address_size 64

.extern .shared .align 1024 .b8 s_dyn[];

// ============================================================================
// 3. q4_wgmma_fp8_moe_gu_swiglu_quant_b32_128_3s_tiled
//    3-stage dynamic-SMEM (65,536 B) tiled active-tile Hopper WGMMA prefill MoE
//    fused Gate + Up + SwiGLU + block-32 FP8 quantization.
//    Eliminates separate gate/up F32 global round-trip and swiglu_quant launch.
//    0-ULP bit-identical to q4_wgmma_fp8_moe_gu_split_fine + q4_swiglu_quant_f32_to_fp8_fine.
//    Grid: (I/128, max_tiles, 1), Block: 128, DynSMEM: 65,536 B.
// ============================================================================
.visible .entry q4_wgmma_fp8_moe_gu_swiglu_quant_b32_128_3s_tiled(
    .param .u64 p_xq,
    .param .u64 p_xs,
    .param .u64 p_slab,
    .param .u64 p_pairs,
    .param .u64 p_cnt,
    .param .u64 p_act_q,
    .param .u64 p_act_s,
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
    .reg .pred %p<14>, %px<4>;
    .reg .b16  %he<2>;
    .reg .u32  %r<38>, %r_xc, %r_wg, %r_wu, %r_wf, %r_tmp, %r_sb;
    .reg .u64  %rd<18>, %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_wg, %rd_wu, %rd_ws16;
    .reg .u64  %rd_dsg, %rd_dsu, %rd_xs0, %rd_xs1, %rd_da0, %rd_db0, %rd_sx0, %rd_kbb;
    .reg .f32  %fg<64>, %fu<64>, %ft<64>, %fx<8>, %fxs0, %fxs1, %fws, %fsc0, %fsc1;
    ld.param.u64 %rd4, [p_cnt];
    mov.u32 %r30, %ctaid.y;
    griddepcontrol.wait;
    ld.global.u32 %r31, [%rd4 + 3072];
    setp.ge.u32 %p0, %r30, %r31;
    @%p0 bra L_MG3SB_EXIT;
    cvt.u64.u32 %rd7, %r30; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd7, 4096; add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r31, [%rd7];
    shr.u32 %r32, %r31, 16;
    and.b32 %r33, %r31, 0xFFFF; shl.b32 %r33, %r33, 6;
    cvt.u64.u32 %rd7, %r32; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r34, [%rd7];
    ld.global.u32 %r35, [%rd7 + 2048];
    add.u32 %r35, %r35, %r33;
    sub.u32 %r14, %r34, %r33; min.u32 %r14, %r14, 64;
    sub.u32 %r13, %r14, 1;
    ld.param.u64 %rd0, [p_xq];
    ld.param.u64 %rd1, [p_xs];
    ld.param.u64 %rd2, [p_slab];
    ld.param.u64 %rd3, [p_pairs];
    ld.param.u64 %rd6, [p_stride];
    ld.param.u32 %r12, [p_H];
    ld.param.u32 %r11, [p_max_m];
    mov.u32 %r0, %tid.x;
    shr.u32 %r15, %r12, 7;              // bk = H / 128
    shl.b32 %r36, %r15, 2;              // b32 scales/tok = 4 * bk
    and.b32 %r16, %r0, 7;
    shr.u32 %r17, %r0, 3;
    and.b32 %r18, %r17, 7; xor.b32 %r18, %r16, %r18;
    shl.b32 %r19, %r17, 7; shl.b32 %r18, %r18, 4; add.u32 %r19, %r19, %r18;
    shl.b32 %r20, %r16, 4; cvt.u64.u32 %rd9, %r20;
    mov.u32 %r25, %ctaid.x; shl.b32 %r6, %r25, 7;
    cvt.u64.u32 %rd7, %r32; mul.lo.u64 %rd7, %rd7, %rd6; add.u64 %rd7, %rd2, %rd7;
    ld.param.u32 %r21, [p_off_gw]; cvt.u64.u32 %rd8, %r21; add.u64 %rd_wg, %rd7, %rd8;
    ld.param.u32 %r21, [p_off_gs]; cvt.u64.u32 %rd8, %r21; add.u64 %rd_dsg, %rd7, %rd8;
    ld.param.u32 %r21, [p_off_uw]; cvt.u64.u32 %rd8, %r21; add.u64 %rd_wu, %rd7, %rd8;
    ld.param.u32 %r21, [p_off_us]; cvt.u64.u32 %rd8, %r21; add.u64 %rd_dsu, %rd7, %rd8;
    add.u32 %r22, %r6, %r17; mul.wide.u32 %rd8, %r22, %r12; add.u64 %rd8, %rd8, %rd9;
    add.u64 %rd_wg, %rd_wg, %rd8; add.u64 %rd_wu, %rd_wu, %rd8;
    cvt.u64.u32 %rd_ws16, %r12; shl.b64 %rd_ws16, %rd_ws16, 4;
    mul.wide.u32 %rd8, %r25, %r15; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd_dsg, %rd_dsg, %rd8; add.u64 %rd_dsu, %rd_dsu, %rd8;
    mov.u64 %rd10, s_dyn;
    mul.wide.u32 %rd8, %r32, %r11; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd3, %rd8;
    setp.lt.u32 %p1, %r0, 64;
    @!%p1 bra L_MG3SB_PT_OK;
    min.u32 %r27, %r0, %r13; add.u32 %r27, %r33, %r27;
    cvt.u64.u32 %rd12, %r27; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd8, %rd12; ld.global.u32 %r27, [%rd12];
    cvt.u64.u32 %rd12, %r0; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd10, %rd12; st.shared.u32 [%rd12], %r27;
L_MG3SB_PT_OK:
    bar.sync 0;
    setp.lt.u32 %px0, %r17, %r14;
    add.u32 %r21, %r17, 16; setp.lt.u32 %px1, %r21, %r14;
    add.u32 %r21, %r17, 32; setp.lt.u32 %px2, %r21, %r14;
    add.u32 %r21, %r17, 48; setp.lt.u32 %px3, %r21, %r14;
    cvt.u64.u32 %rd12, %r17; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd10, %rd12;
    ld.shared.u32 %r21, [%rd12 +   0]; shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_x0, %r21, %r12; add.u64 %rd_x0, %rd_x0, %rd9; add.u64 %rd_x0, %rd0, %rd_x0;
    ld.shared.u32 %r21, [%rd12 +  64]; shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_x1, %r21, %r12; add.u64 %rd_x1, %rd_x1, %rd9; add.u64 %rd_x1, %rd0, %rd_x1;
    ld.shared.u32 %r21, [%rd12 + 128]; shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_x2, %r21, %r12; add.u64 %rd_x2, %rd_x2, %rd9; add.u64 %rd_x2, %rd0, %rd_x2;
    ld.shared.u32 %r21, [%rd12 + 192]; shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_x3, %r21, %r12; add.u64 %rd_x3, %rd_x3, %rd9; add.u64 %rd_x3, %rd0, %rd_x3;
    shr.u32 %r2, %r0, 5; and.b32 %r3, %r0, 31; shr.u32 %r4, %r3, 2; and.b32 %r5, %r3, 3;
    shl.b32 %r23, %r2, 4; add.u32 %r23, %r23, %r4; add.u32 %r24, %r23, 8;
    setp.lt.u32 %p0, %r23, %r14; setp.lt.u32 %p1, %r24, %r14;
    cvt.u64.u32 %rd12, %r23; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd10, %rd12; ld.shared.u32 %r21, [%rd12];
    shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_xs0, %r21, %r36; shl.b64 %rd_xs0, %rd_xs0, 2; add.u64 %rd_xs0, %rd1, %rd_xs0;
    cvt.u64.u32 %rd12, %r24; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd10, %rd12; ld.shared.u32 %r21, [%rd12];
    shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_xs1, %r21, %r36; shl.b64 %rd_xs1, %rd_xs1, 2; add.u64 %rd_xs1, %rd1, %rd_xs1;
    bar.sync 0;
    cvt.u64.u32 %rd11, %r19; add.u64 %rd_sx0, %rd10, %rd11;
    and.b64 %rd_da0, %rd10, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;
    add.u64 %rd_db0, %rd_da0, 1024;
    mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0; mov.f32 %fg4, 0.0; mov.f32 %fg5, 0.0; mov.f32 %fg6, 0.0; mov.f32 %fg7, 0.0;
    mov.f32 %fg8, 0.0; mov.f32 %fg9, 0.0; mov.f32 %fg10, 0.0; mov.f32 %fg11, 0.0; mov.f32 %fg12, 0.0; mov.f32 %fg13, 0.0; mov.f32 %fg14, 0.0; mov.f32 %fg15, 0.0;
    mov.f32 %fg16, 0.0; mov.f32 %fg17, 0.0; mov.f32 %fg18, 0.0; mov.f32 %fg19, 0.0; mov.f32 %fg20, 0.0; mov.f32 %fg21, 0.0; mov.f32 %fg22, 0.0; mov.f32 %fg23, 0.0;
    mov.f32 %fg24, 0.0; mov.f32 %fg25, 0.0; mov.f32 %fg26, 0.0; mov.f32 %fg27, 0.0; mov.f32 %fg28, 0.0; mov.f32 %fg29, 0.0; mov.f32 %fg30, 0.0; mov.f32 %fg31, 0.0;
    mov.f32 %fg32, 0.0; mov.f32 %fg33, 0.0; mov.f32 %fg34, 0.0; mov.f32 %fg35, 0.0; mov.f32 %fg36, 0.0; mov.f32 %fg37, 0.0; mov.f32 %fg38, 0.0; mov.f32 %fg39, 0.0;
    mov.f32 %fg40, 0.0; mov.f32 %fg41, 0.0; mov.f32 %fg42, 0.0; mov.f32 %fg43, 0.0; mov.f32 %fg44, 0.0; mov.f32 %fg45, 0.0; mov.f32 %fg46, 0.0; mov.f32 %fg47, 0.0;
    mov.f32 %fg48, 0.0; mov.f32 %fg49, 0.0; mov.f32 %fg50, 0.0; mov.f32 %fg51, 0.0; mov.f32 %fg52, 0.0; mov.f32 %fg53, 0.0; mov.f32 %fg54, 0.0; mov.f32 %fg55, 0.0;
    mov.f32 %fg56, 0.0; mov.f32 %fg57, 0.0; mov.f32 %fg58, 0.0; mov.f32 %fg59, 0.0; mov.f32 %fg60, 0.0; mov.f32 %fg61, 0.0; mov.f32 %fg62, 0.0; mov.f32 %fg63, 0.0;
    mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0; mov.f32 %fu4, 0.0; mov.f32 %fu5, 0.0; mov.f32 %fu6, 0.0; mov.f32 %fu7, 0.0;
    mov.f32 %fu8, 0.0; mov.f32 %fu9, 0.0; mov.f32 %fu10, 0.0; mov.f32 %fu11, 0.0; mov.f32 %fu12, 0.0; mov.f32 %fu13, 0.0; mov.f32 %fu14, 0.0; mov.f32 %fu15, 0.0;
    mov.f32 %fu16, 0.0; mov.f32 %fu17, 0.0; mov.f32 %fu18, 0.0; mov.f32 %fu19, 0.0; mov.f32 %fu20, 0.0; mov.f32 %fu21, 0.0; mov.f32 %fu22, 0.0; mov.f32 %fu23, 0.0;
    mov.f32 %fu24, 0.0; mov.f32 %fu25, 0.0; mov.f32 %fu26, 0.0; mov.f32 %fu27, 0.0; mov.f32 %fu28, 0.0; mov.f32 %fu29, 0.0; mov.f32 %fu30, 0.0; mov.f32 %fu31, 0.0;
    mov.f32 %fu32, 0.0; mov.f32 %fu33, 0.0; mov.f32 %fu34, 0.0; mov.f32 %fu35, 0.0; mov.f32 %fu36, 0.0; mov.f32 %fu37, 0.0; mov.f32 %fu38, 0.0; mov.f32 %fu39, 0.0;
    mov.f32 %fu40, 0.0; mov.f32 %fu41, 0.0; mov.f32 %fu42, 0.0; mov.f32 %fu43, 0.0; mov.f32 %fu44, 0.0; mov.f32 %fu45, 0.0; mov.f32 %fu46, 0.0; mov.f32 %fu47, 0.0;
    mov.f32 %fu48, 0.0; mov.f32 %fu49, 0.0; mov.f32 %fu50, 0.0; mov.f32 %fu51, 0.0; mov.f32 %fu52, 0.0; mov.f32 %fu53, 0.0; mov.f32 %fu54, 0.0; mov.f32 %fu55, 0.0;
    mov.f32 %fu56, 0.0; mov.f32 %fu57, 0.0; mov.f32 %fu58, 0.0; mov.f32 %fu59, 0.0; mov.f32 %fu60, 0.0; mov.f32 %fu61, 0.0; mov.f32 %fu62, 0.0; mov.f32 %fu63, 0.0;
    mov.u64 %rd_kbb, 0;
    setp.eq.u32 %p12, %r14, 64;
    @!%p12 bra L_MG3SB_P_G;
    cp.async.cg.shared.global [%rd_sx0 +     0], [%rd_x0], 16;
    cp.async.cg.shared.global [%rd_sx0 +  2048], [%rd_x1], 16;
    cp.async.cg.shared.global [%rd_sx0 +  4096], [%rd_x2], 16;
    cp.async.cg.shared.global [%rd_sx0 +  6144], [%rd_x3], 16;
    bra L_MG3SB_P_W;
L_MG3SB_P_G:
    @%px0 cp.async.cg.shared.global [%rd_sx0 +     0], [%rd_x0], 16;
    @%px1 cp.async.cg.shared.global [%rd_sx0 +  2048], [%rd_x1], 16;
    @%px2 cp.async.cg.shared.global [%rd_sx0 +  4096], [%rd_x2], 16;
    @%px3 cp.async.cg.shared.global [%rd_sx0 +  6144], [%rd_x3], 16;
L_MG3SB_P_W:
    add.u64 %rd12, %rd_sx0, 16384;
    mov.u64 %rd13, %rd_wg;
    cp.async.cg.shared.global [%rd12 +     0], [%rd13], 16;
    add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 +  2048], [%rd13], 16;
    add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 +  4096], [%rd13], 16;
    add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 +  6144], [%rd13], 16;
    add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 +  8192], [%rd13], 16;
    add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 + 10240], [%rd13], 16;
    add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 + 12288], [%rd13], 16;
    add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 + 14336], [%rd13], 16;
    cp.async.commit_group;
    add.u64 %rd12, %rd_sx0, 32768;
    mov.u64 %rd13, %rd_wu;
    cp.async.cg.shared.global [%rd12 +     0], [%rd13], 16;
    add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 +  2048], [%rd13], 16;
    add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 +  4096], [%rd13], 16;
    add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 +  6144], [%rd13], 16;
    add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 +  8192], [%rd13], 16;
    add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 + 10240], [%rd13], 16;
    add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 + 12288], [%rd13], 16;
    add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 + 14336], [%rd13], 16;
    cp.async.commit_group;
    mov.u32 %r28, 0; mov.u32 %r_xc, 0; mov.u32 %r_wg, 0; mov.u32 %r_wu, 1; mov.u32 %r_wf, 2;
L_MG3SB_KB:
    cp.async.wait_group 1;
    bar.sync 0;
    fence.proxy.async.shared::cta;
    add.u32 %r29, %r28, 1; setp.lt.u32 %p7, %r29, %r15;
    @!%p7 bra L_MG3SB_GATE;
    add.u64 %rd_kbb, %rd_kbb, 128;
    xor.b32 %r_tmp, %r_xc, 1; shl.b32 %r_tmp, %r_tmp, 13; cvt.u64.u32 %rd12, %r_tmp; add.u64 %rd12, %rd_sx0, %rd12;
    @!%p12 bra L_MG3SB_NG;
    add.u64 %rd13, %rd_x0, %rd_kbb; cp.async.cg.shared.global [%rd12 +     0], [%rd13], 16;
    add.u64 %rd13, %rd_x1, %rd_kbb; cp.async.cg.shared.global [%rd12 +  2048], [%rd13], 16;
    add.u64 %rd13, %rd_x2, %rd_kbb; cp.async.cg.shared.global [%rd12 +  4096], [%rd13], 16;
    add.u64 %rd13, %rd_x3, %rd_kbb; cp.async.cg.shared.global [%rd12 +  6144], [%rd13], 16;
    bra L_MG3SB_NW;
L_MG3SB_NG:
    add.u64 %rd13, %rd_x0, %rd_kbb; @%px0 cp.async.cg.shared.global [%rd12 +     0], [%rd13], 16;
    add.u64 %rd13, %rd_x1, %rd_kbb; @%px1 cp.async.cg.shared.global [%rd12 +  2048], [%rd13], 16;
    add.u64 %rd13, %rd_x2, %rd_kbb; @%px2 cp.async.cg.shared.global [%rd12 +  4096], [%rd13], 16;
    add.u64 %rd13, %rd_x3, %rd_kbb; @%px3 cp.async.cg.shared.global [%rd12 +  6144], [%rd13], 16;
L_MG3SB_NW:
    add.u32 %r_tmp, %r_wf, 1; shl.b32 %r_tmp, %r_tmp, 14; cvt.u64.u32 %rd12, %r_tmp; add.u64 %rd12, %rd_sx0, %rd12;
    add.u64 %rd13, %rd_wg, %rd_kbb;
    cp.async.cg.shared.global [%rd12 +     0], [%rd13], 16;
    add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 +  2048], [%rd13], 16;
    add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 +  4096], [%rd13], 16;
    add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 +  6144], [%rd13], 16;
    add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 +  8192], [%rd13], 16;
    add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 + 10240], [%rd13], 16;
    add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 + 12288], [%rd13], 16;
    add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 + 14336], [%rd13], 16;
    cp.async.commit_group;
L_MG3SB_GATE:
    shl.b32 %r_tmp, %r_xc, 9; cvt.u64.u32 %rd12, %r_tmp; add.u64 %rd12, %rd_da0, %rd12;
    shl.b32 %r_tmp, %r_wg, 10; cvt.u64.u32 %rd13, %r_tmp; add.u64 %rd13, %rd_db0, %rd13;
    ld.global.nc.f32 %fws, [%rd_dsg]; add.u64 %rd_dsg, %rd_dsg, 4;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd12, %rd13, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_xs0];
    ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd_xs1];
    mul.rn.f32 %fsc0, %fx0, %fws; mul.rn.f32 %fsc1, %fx4, %fws;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fg0, %ft0, %fsc0, %fg0; fma.rn.f32 %fg1, %ft1, %fsc0, %fg1; fma.rn.f32 %fg2, %ft2, %fsc1, %fg2; fma.rn.f32 %fg3, %ft3, %fsc1, %fg3; fma.rn.f32 %fg4, %ft4, %fsc0, %fg4; fma.rn.f32 %fg5, %ft5, %fsc0, %fg5; fma.rn.f32 %fg6, %ft6, %fsc1, %fg6; fma.rn.f32 %fg7, %ft7, %fsc1, %fg7;
    fma.rn.f32 %fg8, %ft8, %fsc0, %fg8; fma.rn.f32 %fg9, %ft9, %fsc0, %fg9; fma.rn.f32 %fg10, %ft10, %fsc1, %fg10; fma.rn.f32 %fg11, %ft11, %fsc1, %fg11; fma.rn.f32 %fg12, %ft12, %fsc0, %fg12; fma.rn.f32 %fg13, %ft13, %fsc0, %fg13; fma.rn.f32 %fg14, %ft14, %fsc1, %fg14; fma.rn.f32 %fg15, %ft15, %fsc1, %fg15;
    fma.rn.f32 %fg16, %ft16, %fsc0, %fg16; fma.rn.f32 %fg17, %ft17, %fsc0, %fg17; fma.rn.f32 %fg18, %ft18, %fsc1, %fg18; fma.rn.f32 %fg19, %ft19, %fsc1, %fg19; fma.rn.f32 %fg20, %ft20, %fsc0, %fg20; fma.rn.f32 %fg21, %ft21, %fsc0, %fg21; fma.rn.f32 %fg22, %ft22, %fsc1, %fg22; fma.rn.f32 %fg23, %ft23, %fsc1, %fg23;
    fma.rn.f32 %fg24, %ft24, %fsc0, %fg24; fma.rn.f32 %fg25, %ft25, %fsc0, %fg25; fma.rn.f32 %fg26, %ft26, %fsc1, %fg26; fma.rn.f32 %fg27, %ft27, %fsc1, %fg27; fma.rn.f32 %fg28, %ft28, %fsc0, %fg28; fma.rn.f32 %fg29, %ft29, %fsc0, %fg29; fma.rn.f32 %fg30, %ft30, %fsc1, %fg30; fma.rn.f32 %fg31, %ft31, %fsc1, %fg31;
    fma.rn.f32 %fg32, %ft32, %fsc0, %fg32; fma.rn.f32 %fg33, %ft33, %fsc0, %fg33; fma.rn.f32 %fg34, %ft34, %fsc1, %fg34; fma.rn.f32 %fg35, %ft35, %fsc1, %fg35; fma.rn.f32 %fg36, %ft36, %fsc0, %fg36; fma.rn.f32 %fg37, %ft37, %fsc0, %fg37; fma.rn.f32 %fg38, %ft38, %fsc1, %fg38; fma.rn.f32 %fg39, %ft39, %fsc1, %fg39;
    fma.rn.f32 %fg40, %ft40, %fsc0, %fg40; fma.rn.f32 %fg41, %ft41, %fsc0, %fg41; fma.rn.f32 %fg42, %ft42, %fsc1, %fg42; fma.rn.f32 %fg43, %ft43, %fsc1, %fg43; fma.rn.f32 %fg44, %ft44, %fsc0, %fg44; fma.rn.f32 %fg45, %ft45, %fsc0, %fg45; fma.rn.f32 %fg46, %ft46, %fsc1, %fg46; fma.rn.f32 %fg47, %ft47, %fsc1, %fg47;
    fma.rn.f32 %fg48, %ft48, %fsc0, %fg48; fma.rn.f32 %fg49, %ft49, %fsc0, %fg49; fma.rn.f32 %fg50, %ft50, %fsc1, %fg50; fma.rn.f32 %fg51, %ft51, %fsc1, %fg51; fma.rn.f32 %fg52, %ft52, %fsc0, %fg52; fma.rn.f32 %fg53, %ft53, %fsc0, %fg53; fma.rn.f32 %fg54, %ft54, %fsc1, %fg54; fma.rn.f32 %fg55, %ft55, %fsc1, %fg55;
    fma.rn.f32 %fg56, %ft56, %fsc0, %fg56; fma.rn.f32 %fg57, %ft57, %fsc0, %fg57; fma.rn.f32 %fg58, %ft58, %fsc1, %fg58; fma.rn.f32 %fg59, %ft59, %fsc1, %fg59; fma.rn.f32 %fg60, %ft60, %fsc0, %fg60; fma.rn.f32 %fg61, %ft61, %fsc0, %fg61; fma.rn.f32 %fg62, %ft62, %fsc1, %fg62; fma.rn.f32 %fg63, %ft63, %fsc1, %fg63;
    add.u64 %rd14, %rd12, 2; add.u64 %rd15, %rd13, 2;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd14, %rd15, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    mul.rn.f32 %fsc0, %fx1, %fws; mul.rn.f32 %fsc1, %fx5, %fws;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fg0, %ft0, %fsc0, %fg0; fma.rn.f32 %fg1, %ft1, %fsc0, %fg1; fma.rn.f32 %fg2, %ft2, %fsc1, %fg2; fma.rn.f32 %fg3, %ft3, %fsc1, %fg3; fma.rn.f32 %fg4, %ft4, %fsc0, %fg4; fma.rn.f32 %fg5, %ft5, %fsc0, %fg5; fma.rn.f32 %fg6, %ft6, %fsc1, %fg6; fma.rn.f32 %fg7, %ft7, %fsc1, %fg7;
    fma.rn.f32 %fg8, %ft8, %fsc0, %fg8; fma.rn.f32 %fg9, %ft9, %fsc0, %fg9; fma.rn.f32 %fg10, %ft10, %fsc1, %fg10; fma.rn.f32 %fg11, %ft11, %fsc1, %fg11; fma.rn.f32 %fg12, %ft12, %fsc0, %fg12; fma.rn.f32 %fg13, %ft13, %fsc0, %fg13; fma.rn.f32 %fg14, %ft14, %fsc1, %fg14; fma.rn.f32 %fg15, %ft15, %fsc1, %fg15;
    fma.rn.f32 %fg16, %ft16, %fsc0, %fg16; fma.rn.f32 %fg17, %ft17, %fsc0, %fg17; fma.rn.f32 %fg18, %ft18, %fsc1, %fg18; fma.rn.f32 %fg19, %ft19, %fsc1, %fg19; fma.rn.f32 %fg20, %ft20, %fsc0, %fg20; fma.rn.f32 %fg21, %ft21, %fsc0, %fg21; fma.rn.f32 %fg22, %ft22, %fsc1, %fg22; fma.rn.f32 %fg23, %ft23, %fsc1, %fg23;
    fma.rn.f32 %fg24, %ft24, %fsc0, %fg24; fma.rn.f32 %fg25, %ft25, %fsc0, %fg25; fma.rn.f32 %fg26, %ft26, %fsc1, %fg26; fma.rn.f32 %fg27, %ft27, %fsc1, %fg27; fma.rn.f32 %fg28, %ft28, %fsc0, %fg28; fma.rn.f32 %fg29, %ft29, %fsc0, %fg29; fma.rn.f32 %fg30, %ft30, %fsc1, %fg30; fma.rn.f32 %fg31, %ft31, %fsc1, %fg31;
    fma.rn.f32 %fg32, %ft32, %fsc0, %fg32; fma.rn.f32 %fg33, %ft33, %fsc0, %fg33; fma.rn.f32 %fg34, %ft34, %fsc1, %fg34; fma.rn.f32 %fg35, %ft35, %fsc1, %fg35; fma.rn.f32 %fg36, %ft36, %fsc0, %fg36; fma.rn.f32 %fg37, %ft37, %fsc0, %fg37; fma.rn.f32 %fg38, %ft38, %fsc1, %fg38; fma.rn.f32 %fg39, %ft39, %fsc1, %fg39;
    fma.rn.f32 %fg40, %ft40, %fsc0, %fg40; fma.rn.f32 %fg41, %ft41, %fsc0, %fg41; fma.rn.f32 %fg42, %ft42, %fsc1, %fg42; fma.rn.f32 %fg43, %ft43, %fsc1, %fg43; fma.rn.f32 %fg44, %ft44, %fsc0, %fg44; fma.rn.f32 %fg45, %ft45, %fsc0, %fg45; fma.rn.f32 %fg46, %ft46, %fsc1, %fg46; fma.rn.f32 %fg47, %ft47, %fsc1, %fg47;
    fma.rn.f32 %fg48, %ft48, %fsc0, %fg48; fma.rn.f32 %fg49, %ft49, %fsc0, %fg49; fma.rn.f32 %fg50, %ft50, %fsc1, %fg50; fma.rn.f32 %fg51, %ft51, %fsc1, %fg51; fma.rn.f32 %fg52, %ft52, %fsc0, %fg52; fma.rn.f32 %fg53, %ft53, %fsc0, %fg53; fma.rn.f32 %fg54, %ft54, %fsc1, %fg54; fma.rn.f32 %fg55, %ft55, %fsc1, %fg55;
    fma.rn.f32 %fg56, %ft56, %fsc0, %fg56; fma.rn.f32 %fg57, %ft57, %fsc0, %fg57; fma.rn.f32 %fg58, %ft58, %fsc1, %fg58; fma.rn.f32 %fg59, %ft59, %fsc1, %fg59; fma.rn.f32 %fg60, %ft60, %fsc0, %fg60; fma.rn.f32 %fg61, %ft61, %fsc0, %fg61; fma.rn.f32 %fg62, %ft62, %fsc1, %fg62; fma.rn.f32 %fg63, %ft63, %fsc1, %fg63;
    add.u64 %rd14, %rd12, 4; add.u64 %rd15, %rd13, 4;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd14, %rd15, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    mul.rn.f32 %fsc0, %fx2, %fws; mul.rn.f32 %fsc1, %fx6, %fws;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fg0, %ft0, %fsc0, %fg0; fma.rn.f32 %fg1, %ft1, %fsc0, %fg1; fma.rn.f32 %fg2, %ft2, %fsc1, %fg2; fma.rn.f32 %fg3, %ft3, %fsc1, %fg3; fma.rn.f32 %fg4, %ft4, %fsc0, %fg4; fma.rn.f32 %fg5, %ft5, %fsc0, %fg5; fma.rn.f32 %fg6, %ft6, %fsc1, %fg6; fma.rn.f32 %fg7, %ft7, %fsc1, %fg7;
    fma.rn.f32 %fg8, %ft8, %fsc0, %fg8; fma.rn.f32 %fg9, %ft9, %fsc0, %fg9; fma.rn.f32 %fg10, %ft10, %fsc1, %fg10; fma.rn.f32 %fg11, %ft11, %fsc1, %fg11; fma.rn.f32 %fg12, %ft12, %fsc0, %fg12; fma.rn.f32 %fg13, %ft13, %fsc0, %fg13; fma.rn.f32 %fg14, %ft14, %fsc1, %fg14; fma.rn.f32 %fg15, %ft15, %fsc1, %fg15;
    fma.rn.f32 %fg16, %ft16, %fsc0, %fg16; fma.rn.f32 %fg17, %ft17, %fsc0, %fg17; fma.rn.f32 %fg18, %ft18, %fsc1, %fg18; fma.rn.f32 %fg19, %ft19, %fsc1, %fg19; fma.rn.f32 %fg20, %ft20, %fsc0, %fg20; fma.rn.f32 %fg21, %ft21, %fsc0, %fg21; fma.rn.f32 %fg22, %ft22, %fsc1, %fg22; fma.rn.f32 %fg23, %ft23, %fsc1, %fg23;
    fma.rn.f32 %fg24, %ft24, %fsc0, %fg24; fma.rn.f32 %fg25, %ft25, %fsc0, %fg25; fma.rn.f32 %fg26, %ft26, %fsc1, %fg26; fma.rn.f32 %fg27, %ft27, %fsc1, %fg27; fma.rn.f32 %fg28, %ft28, %fsc0, %fg28; fma.rn.f32 %fg29, %ft29, %fsc0, %fg29; fma.rn.f32 %fg30, %ft30, %fsc1, %fg30; fma.rn.f32 %fg31, %ft31, %fsc1, %fg31;
    fma.rn.f32 %fg32, %ft32, %fsc0, %fg32; fma.rn.f32 %fg33, %ft33, %fsc0, %fg33; fma.rn.f32 %fg34, %ft34, %fsc1, %fg34; fma.rn.f32 %fg35, %ft35, %fsc1, %fg35; fma.rn.f32 %fg36, %ft36, %fsc0, %fg36; fma.rn.f32 %fg37, %ft37, %fsc0, %fg37; fma.rn.f32 %fg38, %ft38, %fsc1, %fg38; fma.rn.f32 %fg39, %ft39, %fsc1, %fg39;
    fma.rn.f32 %fg40, %ft40, %fsc0, %fg40; fma.rn.f32 %fg41, %ft41, %fsc0, %fg41; fma.rn.f32 %fg42, %ft42, %fsc1, %fg42; fma.rn.f32 %fg43, %ft43, %fsc1, %fg43; fma.rn.f32 %fg44, %ft44, %fsc0, %fg44; fma.rn.f32 %fg45, %ft45, %fsc0, %fg45; fma.rn.f32 %fg46, %ft46, %fsc1, %fg46; fma.rn.f32 %fg47, %ft47, %fsc1, %fg47;
    fma.rn.f32 %fg48, %ft48, %fsc0, %fg48; fma.rn.f32 %fg49, %ft49, %fsc0, %fg49; fma.rn.f32 %fg50, %ft50, %fsc1, %fg50; fma.rn.f32 %fg51, %ft51, %fsc1, %fg51; fma.rn.f32 %fg52, %ft52, %fsc0, %fg52; fma.rn.f32 %fg53, %ft53, %fsc0, %fg53; fma.rn.f32 %fg54, %ft54, %fsc1, %fg54; fma.rn.f32 %fg55, %ft55, %fsc1, %fg55;
    fma.rn.f32 %fg56, %ft56, %fsc0, %fg56; fma.rn.f32 %fg57, %ft57, %fsc0, %fg57; fma.rn.f32 %fg58, %ft58, %fsc1, %fg58; fma.rn.f32 %fg59, %ft59, %fsc1, %fg59; fma.rn.f32 %fg60, %ft60, %fsc0, %fg60; fma.rn.f32 %fg61, %ft61, %fsc0, %fg61; fma.rn.f32 %fg62, %ft62, %fsc1, %fg62; fma.rn.f32 %fg63, %ft63, %fsc1, %fg63;
    add.u64 %rd14, %rd12, 6; add.u64 %rd15, %rd13, 6;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd14, %rd15, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    mul.rn.f32 %fsc0, %fx3, %fws; mul.rn.f32 %fsc1, %fx7, %fws;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fg0, %ft0, %fsc0, %fg0; fma.rn.f32 %fg1, %ft1, %fsc0, %fg1; fma.rn.f32 %fg2, %ft2, %fsc1, %fg2; fma.rn.f32 %fg3, %ft3, %fsc1, %fg3; fma.rn.f32 %fg4, %ft4, %fsc0, %fg4; fma.rn.f32 %fg5, %ft5, %fsc0, %fg5; fma.rn.f32 %fg6, %ft6, %fsc1, %fg6; fma.rn.f32 %fg7, %ft7, %fsc1, %fg7;
    fma.rn.f32 %fg8, %ft8, %fsc0, %fg8; fma.rn.f32 %fg9, %ft9, %fsc0, %fg9; fma.rn.f32 %fg10, %ft10, %fsc1, %fg10; fma.rn.f32 %fg11, %ft11, %fsc1, %fg11; fma.rn.f32 %fg12, %ft12, %fsc0, %fg12; fma.rn.f32 %fg13, %ft13, %fsc0, %fg13; fma.rn.f32 %fg14, %ft14, %fsc1, %fg14; fma.rn.f32 %fg15, %ft15, %fsc1, %fg15;
    fma.rn.f32 %fg16, %ft16, %fsc0, %fg16; fma.rn.f32 %fg17, %ft17, %fsc0, %fg17; fma.rn.f32 %fg18, %ft18, %fsc1, %fg18; fma.rn.f32 %fg19, %ft19, %fsc1, %fg19; fma.rn.f32 %fg20, %ft20, %fsc0, %fg20; fma.rn.f32 %fg21, %ft21, %fsc0, %fg21; fma.rn.f32 %fg22, %ft22, %fsc1, %fg22; fma.rn.f32 %fg23, %ft23, %fsc1, %fg23;
    fma.rn.f32 %fg24, %ft24, %fsc0, %fg24; fma.rn.f32 %fg25, %ft25, %fsc0, %fg25; fma.rn.f32 %fg26, %ft26, %fsc1, %fg26; fma.rn.f32 %fg27, %ft27, %fsc1, %fg27; fma.rn.f32 %fg28, %ft28, %fsc0, %fg28; fma.rn.f32 %fg29, %ft29, %fsc0, %fg29; fma.rn.f32 %fg30, %ft30, %fsc1, %fg30; fma.rn.f32 %fg31, %ft31, %fsc1, %fg31;
    fma.rn.f32 %fg32, %ft32, %fsc0, %fg32; fma.rn.f32 %fg33, %ft33, %fsc0, %fg33; fma.rn.f32 %fg34, %ft34, %fsc1, %fg34; fma.rn.f32 %fg35, %ft35, %fsc1, %fg35; fma.rn.f32 %fg36, %ft36, %fsc0, %fg36; fma.rn.f32 %fg37, %ft37, %fsc0, %fg37; fma.rn.f32 %fg38, %ft38, %fsc1, %fg38; fma.rn.f32 %fg39, %ft39, %fsc1, %fg39;
    fma.rn.f32 %fg40, %ft40, %fsc0, %fg40; fma.rn.f32 %fg41, %ft41, %fsc0, %fg41; fma.rn.f32 %fg42, %ft42, %fsc1, %fg42; fma.rn.f32 %fg43, %ft43, %fsc1, %fg43; fma.rn.f32 %fg44, %ft44, %fsc0, %fg44; fma.rn.f32 %fg45, %ft45, %fsc0, %fg45; fma.rn.f32 %fg46, %ft46, %fsc1, %fg46; fma.rn.f32 %fg47, %ft47, %fsc1, %fg47;
    fma.rn.f32 %fg48, %ft48, %fsc0, %fg48; fma.rn.f32 %fg49, %ft49, %fsc0, %fg49; fma.rn.f32 %fg50, %ft50, %fsc1, %fg50; fma.rn.f32 %fg51, %ft51, %fsc1, %fg51; fma.rn.f32 %fg52, %ft52, %fsc0, %fg52; fma.rn.f32 %fg53, %ft53, %fsc0, %fg53; fma.rn.f32 %fg54, %ft54, %fsc1, %fg54; fma.rn.f32 %fg55, %ft55, %fsc1, %fg55;
    fma.rn.f32 %fg56, %ft56, %fsc0, %fg56; fma.rn.f32 %fg57, %ft57, %fsc0, %fg57; fma.rn.f32 %fg58, %ft58, %fsc1, %fg58; fma.rn.f32 %fg59, %ft59, %fsc1, %fg59; fma.rn.f32 %fg60, %ft60, %fsc0, %fg60; fma.rn.f32 %fg61, %ft61, %fsc0, %fg61; fma.rn.f32 %fg62, %ft62, %fsc1, %fg62; fma.rn.f32 %fg63, %ft63, %fsc1, %fg63;
    @%p7 cp.async.wait_group 1;
    @!%p7 cp.async.wait_group 0;
    bar.sync 0;
    fence.proxy.async.shared::cta;
    @!%p7 bra L_MG3SB_UP;
    add.u32 %r_tmp, %r_wg, 1; shl.b32 %r_tmp, %r_tmp, 14; cvt.u64.u32 %rd14, %r_tmp; add.u64 %rd14, %rd_sx0, %rd14;
    add.u64 %rd15, %rd_wu, %rd_kbb;
    cp.async.cg.shared.global [%rd14 +     0], [%rd15], 16;
    add.u64 %rd15, %rd15, %rd_ws16; cp.async.cg.shared.global [%rd14 +  2048], [%rd15], 16;
    add.u64 %rd15, %rd15, %rd_ws16; cp.async.cg.shared.global [%rd14 +  4096], [%rd15], 16;
    add.u64 %rd15, %rd15, %rd_ws16; cp.async.cg.shared.global [%rd14 +  6144], [%rd15], 16;
    add.u64 %rd15, %rd15, %rd_ws16; cp.async.cg.shared.global [%rd14 +  8192], [%rd15], 16;
    add.u64 %rd15, %rd15, %rd_ws16; cp.async.cg.shared.global [%rd14 + 10240], [%rd15], 16;
    add.u64 %rd15, %rd15, %rd_ws16; cp.async.cg.shared.global [%rd14 + 12288], [%rd15], 16;
    add.u64 %rd15, %rd15, %rd_ws16; cp.async.cg.shared.global [%rd14 + 14336], [%rd15], 16;
    cp.async.commit_group;
L_MG3SB_UP:
    shl.b32 %r_tmp, %r_wu, 10; cvt.u64.u32 %rd13, %r_tmp; add.u64 %rd13, %rd_db0, %rd13;
    ld.global.nc.f32 %fws, [%rd_dsu]; add.u64 %rd_dsu, %rd_dsu, 4;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd12, %rd13, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    mul.rn.f32 %fsc0, %fx0, %fws; mul.rn.f32 %fsc1, %fx4, %fws;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fu0, %ft0, %fsc0, %fu0; fma.rn.f32 %fu1, %ft1, %fsc0, %fu1; fma.rn.f32 %fu2, %ft2, %fsc1, %fu2; fma.rn.f32 %fu3, %ft3, %fsc1, %fu3; fma.rn.f32 %fu4, %ft4, %fsc0, %fu4; fma.rn.f32 %fu5, %ft5, %fsc0, %fu5; fma.rn.f32 %fu6, %ft6, %fsc1, %fu6; fma.rn.f32 %fu7, %ft7, %fsc1, %fu7;
    fma.rn.f32 %fu8, %ft8, %fsc0, %fu8; fma.rn.f32 %fu9, %ft9, %fsc0, %fu9; fma.rn.f32 %fu10, %ft10, %fsc1, %fu10; fma.rn.f32 %fu11, %ft11, %fsc1, %fu11; fma.rn.f32 %fu12, %ft12, %fsc0, %fu12; fma.rn.f32 %fu13, %ft13, %fsc0, %fu13; fma.rn.f32 %fu14, %ft14, %fsc1, %fu14; fma.rn.f32 %fu15, %ft15, %fsc1, %fu15;
    fma.rn.f32 %fu16, %ft16, %fsc0, %fu16; fma.rn.f32 %fu17, %ft17, %fsc0, %fu17; fma.rn.f32 %fu18, %ft18, %fsc1, %fu18; fma.rn.f32 %fu19, %ft19, %fsc1, %fu19; fma.rn.f32 %fu20, %ft20, %fsc0, %fu20; fma.rn.f32 %fu21, %ft21, %fsc0, %fu21; fma.rn.f32 %fu22, %ft22, %fsc1, %fu22; fma.rn.f32 %fu23, %ft23, %fsc1, %fu23;
    fma.rn.f32 %fu24, %ft24, %fsc0, %fu24; fma.rn.f32 %fu25, %ft25, %fsc0, %fu25; fma.rn.f32 %fu26, %ft26, %fsc1, %fu26; fma.rn.f32 %fu27, %ft27, %fsc1, %fu27; fma.rn.f32 %fu28, %ft28, %fsc0, %fu28; fma.rn.f32 %fu29, %ft29, %fsc0, %fu29; fma.rn.f32 %fu30, %ft30, %fsc1, %fu30; fma.rn.f32 %fu31, %ft31, %fsc1, %fu31;
    fma.rn.f32 %fu32, %ft32, %fsc0, %fu32; fma.rn.f32 %fu33, %ft33, %fsc0, %fu33; fma.rn.f32 %fu34, %ft34, %fsc1, %fu34; fma.rn.f32 %fu35, %ft35, %fsc1, %fu35; fma.rn.f32 %fu36, %ft36, %fsc0, %fu36; fma.rn.f32 %fu37, %ft37, %fsc0, %fu37; fma.rn.f32 %fu38, %ft38, %fsc1, %fu38; fma.rn.f32 %fu39, %ft39, %fsc1, %fu39;
    fma.rn.f32 %fu40, %ft40, %fsc0, %fu40; fma.rn.f32 %fu41, %ft41, %fsc0, %fu41; fma.rn.f32 %fu42, %ft42, %fsc1, %fu42; fma.rn.f32 %fu43, %ft43, %fsc1, %fu43; fma.rn.f32 %fu44, %ft44, %fsc0, %fu44; fma.rn.f32 %fu45, %ft45, %fsc0, %fu45; fma.rn.f32 %fu46, %ft46, %fsc1, %fu46; fma.rn.f32 %fu47, %ft47, %fsc1, %fu47;
    fma.rn.f32 %fu48, %ft48, %fsc0, %fu48; fma.rn.f32 %fu49, %ft49, %fsc0, %fu49; fma.rn.f32 %fu50, %ft50, %fsc1, %fu50; fma.rn.f32 %fu51, %ft51, %fsc1, %fu51; fma.rn.f32 %fu52, %ft52, %fsc0, %fu52; fma.rn.f32 %fu53, %ft53, %fsc0, %fu53; fma.rn.f32 %fu54, %ft54, %fsc1, %fu54; fma.rn.f32 %fu55, %ft55, %fsc1, %fu55;
    fma.rn.f32 %fu56, %ft56, %fsc0, %fu56; fma.rn.f32 %fu57, %ft57, %fsc0, %fu57; fma.rn.f32 %fu58, %ft58, %fsc1, %fu58; fma.rn.f32 %fu59, %ft59, %fsc1, %fu59; fma.rn.f32 %fu60, %ft60, %fsc0, %fu60; fma.rn.f32 %fu61, %ft61, %fsc0, %fu61; fma.rn.f32 %fu62, %ft62, %fsc1, %fu62; fma.rn.f32 %fu63, %ft63, %fsc1, %fu63;
    add.u64 %rd14, %rd12, 2; add.u64 %rd15, %rd13, 2;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd14, %rd15, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    mul.rn.f32 %fsc0, %fx1, %fws; mul.rn.f32 %fsc1, %fx5, %fws;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fu0, %ft0, %fsc0, %fu0; fma.rn.f32 %fu1, %ft1, %fsc0, %fu1; fma.rn.f32 %fu2, %ft2, %fsc1, %fu2; fma.rn.f32 %fu3, %ft3, %fsc1, %fu3; fma.rn.f32 %fu4, %ft4, %fsc0, %fu4; fma.rn.f32 %fu5, %ft5, %fsc0, %fu5; fma.rn.f32 %fu6, %ft6, %fsc1, %fu6; fma.rn.f32 %fu7, %ft7, %fsc1, %fu7;
    fma.rn.f32 %fu8, %ft8, %fsc0, %fu8; fma.rn.f32 %fu9, %ft9, %fsc0, %fu9; fma.rn.f32 %fu10, %ft10, %fsc1, %fu10; fma.rn.f32 %fu11, %ft11, %fsc1, %fu11; fma.rn.f32 %fu12, %ft12, %fsc0, %fu12; fma.rn.f32 %fu13, %ft13, %fsc0, %fu13; fma.rn.f32 %fu14, %ft14, %fsc1, %fu14; fma.rn.f32 %fu15, %ft15, %fsc1, %fu15;
    fma.rn.f32 %fu16, %ft16, %fsc0, %fu16; fma.rn.f32 %fu17, %ft17, %fsc0, %fu17; fma.rn.f32 %fu18, %ft18, %fsc1, %fu18; fma.rn.f32 %fu19, %ft19, %fsc1, %fu19; fma.rn.f32 %fu20, %ft20, %fsc0, %fu20; fma.rn.f32 %fu21, %ft21, %fsc0, %fu21; fma.rn.f32 %fu22, %ft22, %fsc1, %fu22; fma.rn.f32 %fu23, %ft23, %fsc1, %fu23;
    fma.rn.f32 %fu24, %ft24, %fsc0, %fu24; fma.rn.f32 %fu25, %ft25, %fsc0, %fu25; fma.rn.f32 %fu26, %ft26, %fsc1, %fu26; fma.rn.f32 %fu27, %ft27, %fsc1, %fu27; fma.rn.f32 %fu28, %ft28, %fsc0, %fu28; fma.rn.f32 %fu29, %ft29, %fsc0, %fu29; fma.rn.f32 %fu30, %ft30, %fsc1, %fu30; fma.rn.f32 %fu31, %ft31, %fsc1, %fu31;
    fma.rn.f32 %fu32, %ft32, %fsc0, %fu32; fma.rn.f32 %fu33, %ft33, %fsc0, %fu33; fma.rn.f32 %fu34, %ft34, %fsc1, %fu34; fma.rn.f32 %fu35, %ft35, %fsc1, %fu35; fma.rn.f32 %fu36, %ft36, %fsc0, %fu36; fma.rn.f32 %fu37, %ft37, %fsc0, %fu37; fma.rn.f32 %fu38, %ft38, %fsc1, %fu38; fma.rn.f32 %fu39, %ft39, %fsc1, %fu39;
    fma.rn.f32 %fu40, %ft40, %fsc0, %fu40; fma.rn.f32 %fu41, %ft41, %fsc0, %fu41; fma.rn.f32 %fu42, %ft42, %fsc1, %fu42; fma.rn.f32 %fu43, %ft43, %fsc1, %fu43; fma.rn.f32 %fu44, %ft44, %fsc0, %fu44; fma.rn.f32 %fu45, %ft45, %fsc0, %fu45; fma.rn.f32 %fu46, %ft46, %fsc1, %fu46; fma.rn.f32 %fu47, %ft47, %fsc1, %fu47;
    fma.rn.f32 %fu48, %ft48, %fsc0, %fu48; fma.rn.f32 %fu49, %ft49, %fsc0, %fu49; fma.rn.f32 %fu50, %ft50, %fsc1, %fu50; fma.rn.f32 %fu51, %ft51, %fsc1, %fu51; fma.rn.f32 %fu52, %ft52, %fsc0, %fu52; fma.rn.f32 %fu53, %ft53, %fsc0, %fu53; fma.rn.f32 %fu54, %ft54, %fsc1, %fu54; fma.rn.f32 %fu55, %ft55, %fsc1, %fu55;
    fma.rn.f32 %fu56, %ft56, %fsc0, %fu56; fma.rn.f32 %fu57, %ft57, %fsc0, %fu57; fma.rn.f32 %fu58, %ft58, %fsc1, %fu58; fma.rn.f32 %fu59, %ft59, %fsc1, %fu59; fma.rn.f32 %fu60, %ft60, %fsc0, %fu60; fma.rn.f32 %fu61, %ft61, %fsc0, %fu61; fma.rn.f32 %fu62, %ft62, %fsc1, %fu62; fma.rn.f32 %fu63, %ft63, %fsc1, %fu63;
    add.u64 %rd14, %rd12, 4; add.u64 %rd15, %rd13, 4;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd14, %rd15, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    mul.rn.f32 %fsc0, %fx2, %fws; mul.rn.f32 %fsc1, %fx6, %fws;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fu0, %ft0, %fsc0, %fu0; fma.rn.f32 %fu1, %ft1, %fsc0, %fu1; fma.rn.f32 %fu2, %ft2, %fsc1, %fu2; fma.rn.f32 %fu3, %ft3, %fsc1, %fu3; fma.rn.f32 %fu4, %ft4, %fsc0, %fu4; fma.rn.f32 %fu5, %ft5, %fsc0, %fu5; fma.rn.f32 %fu6, %ft6, %fsc1, %fu6; fma.rn.f32 %fu7, %ft7, %fsc1, %fu7;
    fma.rn.f32 %fu8, %ft8, %fsc0, %fu8; fma.rn.f32 %fu9, %ft9, %fsc0, %fu9; fma.rn.f32 %fu10, %ft10, %fsc1, %fu10; fma.rn.f32 %fu11, %ft11, %fsc1, %fu11; fma.rn.f32 %fu12, %ft12, %fsc0, %fu12; fma.rn.f32 %fu13, %ft13, %fsc0, %fu13; fma.rn.f32 %fu14, %ft14, %fsc1, %fu14; fma.rn.f32 %fu15, %ft15, %fsc1, %fu15;
    fma.rn.f32 %fu16, %ft16, %fsc0, %fu16; fma.rn.f32 %fu17, %ft17, %fsc0, %fu17; fma.rn.f32 %fu18, %ft18, %fsc1, %fu18; fma.rn.f32 %fu19, %ft19, %fsc1, %fu19; fma.rn.f32 %fu20, %ft20, %fsc0, %fu20; fma.rn.f32 %fu21, %ft21, %fsc0, %fu21; fma.rn.f32 %fu22, %ft22, %fsc1, %fu22; fma.rn.f32 %fu23, %ft23, %fsc1, %fu23;
    fma.rn.f32 %fu24, %ft24, %fsc0, %fu24; fma.rn.f32 %fu25, %ft25, %fsc0, %fu25; fma.rn.f32 %fu26, %ft26, %fsc1, %fu26; fma.rn.f32 %fu27, %ft27, %fsc1, %fu27; fma.rn.f32 %fu28, %ft28, %fsc0, %fu28; fma.rn.f32 %fu29, %ft29, %fsc0, %fu29; fma.rn.f32 %fu30, %ft30, %fsc1, %fu30; fma.rn.f32 %fu31, %ft31, %fsc1, %fu31;
    fma.rn.f32 %fu32, %ft32, %fsc0, %fu32; fma.rn.f32 %fu33, %ft33, %fsc0, %fu33; fma.rn.f32 %fu34, %ft34, %fsc1, %fu34; fma.rn.f32 %fu35, %ft35, %fsc1, %fu35; fma.rn.f32 %fu36, %ft36, %fsc0, %fu36; fma.rn.f32 %fu37, %ft37, %fsc0, %fu37; fma.rn.f32 %fu38, %ft38, %fsc1, %fu38; fma.rn.f32 %fu39, %ft39, %fsc1, %fu39;
    fma.rn.f32 %fu40, %ft40, %fsc0, %fu40; fma.rn.f32 %fu41, %ft41, %fsc0, %fu41; fma.rn.f32 %fu42, %ft42, %fsc1, %fu42; fma.rn.f32 %fu43, %ft43, %fsc1, %fu43; fma.rn.f32 %fu44, %ft44, %fsc0, %fu44; fma.rn.f32 %fu45, %ft45, %fsc0, %fu45; fma.rn.f32 %fu46, %ft46, %fsc1, %fu46; fma.rn.f32 %fu47, %ft47, %fsc1, %fu47;
    fma.rn.f32 %fu48, %ft48, %fsc0, %fu48; fma.rn.f32 %fu49, %ft49, %fsc0, %fu49; fma.rn.f32 %fu50, %ft50, %fsc1, %fu50; fma.rn.f32 %fu51, %ft51, %fsc1, %fu51; fma.rn.f32 %fu52, %ft52, %fsc0, %fu52; fma.rn.f32 %fu53, %ft53, %fsc0, %fu53; fma.rn.f32 %fu54, %ft54, %fsc1, %fu54; fma.rn.f32 %fu55, %ft55, %fsc1, %fu55;
    fma.rn.f32 %fu56, %ft56, %fsc0, %fu56; fma.rn.f32 %fu57, %ft57, %fsc0, %fu57; fma.rn.f32 %fu58, %ft58, %fsc1, %fu58; fma.rn.f32 %fu59, %ft59, %fsc1, %fu59; fma.rn.f32 %fu60, %ft60, %fsc0, %fu60; fma.rn.f32 %fu61, %ft61, %fsc0, %fu61; fma.rn.f32 %fu62, %ft62, %fsc1, %fu62; fma.rn.f32 %fu63, %ft63, %fsc1, %fu63;
    add.u64 %rd14, %rd12, 6; add.u64 %rd15, %rd13, 6;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd14, %rd15, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    mul.rn.f32 %fsc0, %fx3, %fws; mul.rn.f32 %fsc1, %fx7, %fws;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fu0, %ft0, %fsc0, %fu0; fma.rn.f32 %fu1, %ft1, %fsc0, %fu1; fma.rn.f32 %fu2, %ft2, %fsc1, %fu2; fma.rn.f32 %fu3, %ft3, %fsc1, %fu3; fma.rn.f32 %fu4, %ft4, %fsc0, %fu4; fma.rn.f32 %fu5, %ft5, %fsc0, %fu5; fma.rn.f32 %fu6, %ft6, %fsc1, %fu6; fma.rn.f32 %fu7, %ft7, %fsc1, %fu7;
    fma.rn.f32 %fu8, %ft8, %fsc0, %fu8; fma.rn.f32 %fu9, %ft9, %fsc0, %fu9; fma.rn.f32 %fu10, %ft10, %fsc1, %fu10; fma.rn.f32 %fu11, %ft11, %fsc1, %fu11; fma.rn.f32 %fu12, %ft12, %fsc0, %fu12; fma.rn.f32 %fu13, %ft13, %fsc0, %fu13; fma.rn.f32 %fu14, %ft14, %fsc1, %fu14; fma.rn.f32 %fu15, %ft15, %fsc1, %fu15;
    fma.rn.f32 %fu16, %ft16, %fsc0, %fu16; fma.rn.f32 %fu17, %ft17, %fsc0, %fu17; fma.rn.f32 %fu18, %ft18, %fsc1, %fu18; fma.rn.f32 %fu19, %ft19, %fsc1, %fu19; fma.rn.f32 %fu20, %ft20, %fsc0, %fu20; fma.rn.f32 %fu21, %ft21, %fsc0, %fu21; fma.rn.f32 %fu22, %ft22, %fsc1, %fu22; fma.rn.f32 %fu23, %ft23, %fsc1, %fu23;
    fma.rn.f32 %fu24, %ft24, %fsc0, %fu24; fma.rn.f32 %fu25, %ft25, %fsc0, %fu25; fma.rn.f32 %fu26, %ft26, %fsc1, %fu26; fma.rn.f32 %fu27, %ft27, %fsc1, %fu27; fma.rn.f32 %fu28, %ft28, %fsc0, %fu28; fma.rn.f32 %fu29, %ft29, %fsc0, %fu29; fma.rn.f32 %fu30, %ft30, %fsc1, %fu30; fma.rn.f32 %fu31, %ft31, %fsc1, %fu31;
    fma.rn.f32 %fu32, %ft32, %fsc0, %fu32; fma.rn.f32 %fu33, %ft33, %fsc0, %fu33; fma.rn.f32 %fu34, %ft34, %fsc1, %fu34; fma.rn.f32 %fu35, %ft35, %fsc1, %fu35; fma.rn.f32 %fu36, %ft36, %fsc0, %fu36; fma.rn.f32 %fu37, %ft37, %fsc0, %fu37; fma.rn.f32 %fu38, %ft38, %fsc1, %fu38; fma.rn.f32 %fu39, %ft39, %fsc1, %fu39;
    fma.rn.f32 %fu40, %ft40, %fsc0, %fu40; fma.rn.f32 %fu41, %ft41, %fsc0, %fu41; fma.rn.f32 %fu42, %ft42, %fsc1, %fu42; fma.rn.f32 %fu43, %ft43, %fsc1, %fu43; fma.rn.f32 %fu44, %ft44, %fsc0, %fu44; fma.rn.f32 %fu45, %ft45, %fsc0, %fu45; fma.rn.f32 %fu46, %ft46, %fsc1, %fu46; fma.rn.f32 %fu47, %ft47, %fsc1, %fu47;
    fma.rn.f32 %fu48, %ft48, %fsc0, %fu48; fma.rn.f32 %fu49, %ft49, %fsc0, %fu49; fma.rn.f32 %fu50, %ft50, %fsc1, %fu50; fma.rn.f32 %fu51, %ft51, %fsc1, %fu51; fma.rn.f32 %fu52, %ft52, %fsc0, %fu52; fma.rn.f32 %fu53, %ft53, %fsc0, %fu53; fma.rn.f32 %fu54, %ft54, %fsc1, %fu54; fma.rn.f32 %fu55, %ft55, %fsc1, %fu55;
    fma.rn.f32 %fu56, %ft56, %fsc0, %fu56; fma.rn.f32 %fu57, %ft57, %fsc0, %fu57; fma.rn.f32 %fu58, %ft58, %fsc1, %fu58; fma.rn.f32 %fu59, %ft59, %fsc1, %fu59; fma.rn.f32 %fu60, %ft60, %fsc0, %fu60; fma.rn.f32 %fu61, %ft61, %fsc0, %fu61; fma.rn.f32 %fu62, %ft62, %fsc1, %fu62; fma.rn.f32 %fu63, %ft63, %fsc1, %fu63;
    add.u64 %rd_xs0, %rd_xs0, 16;
    add.u64 %rd_xs1, %rd_xs1, 16;
    mov.u32 %r28, %r29;
    @!%p7 bra L_MG3SB_EPI;
    xor.b32 %r_xc, %r_xc, 1;
    mov.u32 %r_tmp, %r_wg; mov.u32 %r_wg, %r_wf; mov.u32 %r_wf, %r_wu; mov.u32 %r_wu, %r_tmp;
    bra L_MG3SB_KB;
L_MG3SB_EPI:
    bar.sync 0;
    mov.u64 %rd10, s_dyn;
    shl.b32 %r26, %r5, 1;
    shl.b32 %r21, %r23, 7; add.u32 %r21, %r21, %r26; cvt.u64.u32 %rd12, %r21; add.u64 %rd12, %rd10, %rd12;
    add.u64 %rd13, %rd12, 1024;
    // Sub-block 0 (cols 0..31)
    mov.f32 %fxs0, 0.0; mov.f32 %fxs1, 0.0;
    mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0; abs.f32 %ft1, %fg0; max.f32 %fxs0, %fxs0, %ft1; mul.rn.f32 %ft0, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg1, %fg1, %ft0; mul.rn.f32 %fg1, %fg1, %fu1; abs.f32 %ft1, %fg1; max.f32 %fxs0, %fxs0, %ft1;
    mul.rn.f32 %ft0, %fg2, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg2, %fg2, %ft0; mul.rn.f32 %fg2, %fg2, %fu2; abs.f32 %ft1, %fg2; max.f32 %fxs1, %fxs1, %ft1; mul.rn.f32 %ft0, %fg3, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg3, %fg3, %ft0; mul.rn.f32 %fg3, %fg3, %fu3; abs.f32 %ft1, %fg3; max.f32 %fxs1, %fxs1, %ft1;
    mul.rn.f32 %ft0, %fg4, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg4, %fg4, %ft0; mul.rn.f32 %fg4, %fg4, %fu4; abs.f32 %ft1, %fg4; max.f32 %fxs0, %fxs0, %ft1; mul.rn.f32 %ft0, %fg5, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg5, %fg5, %ft0; mul.rn.f32 %fg5, %fg5, %fu5; abs.f32 %ft1, %fg5; max.f32 %fxs0, %fxs0, %ft1;
    mul.rn.f32 %ft0, %fg6, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg6, %fg6, %ft0; mul.rn.f32 %fg6, %fg6, %fu6; abs.f32 %ft1, %fg6; max.f32 %fxs1, %fxs1, %ft1; mul.rn.f32 %ft0, %fg7, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg7, %fg7, %ft0; mul.rn.f32 %fg7, %fg7, %fu7; abs.f32 %ft1, %fg7; max.f32 %fxs1, %fxs1, %ft1;
    mul.rn.f32 %ft0, %fg8, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg8, %fg8, %ft0; mul.rn.f32 %fg8, %fg8, %fu8; abs.f32 %ft1, %fg8; max.f32 %fxs0, %fxs0, %ft1; mul.rn.f32 %ft0, %fg9, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg9, %fg9, %ft0; mul.rn.f32 %fg9, %fg9, %fu9; abs.f32 %ft1, %fg9; max.f32 %fxs0, %fxs0, %ft1;
    mul.rn.f32 %ft0, %fg10, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg10, %fg10, %ft0; mul.rn.f32 %fg10, %fg10, %fu10; abs.f32 %ft1, %fg10; max.f32 %fxs1, %fxs1, %ft1; mul.rn.f32 %ft0, %fg11, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg11, %fg11, %ft0; mul.rn.f32 %fg11, %fg11, %fu11; abs.f32 %ft1, %fg11; max.f32 %fxs1, %fxs1, %ft1;
    mul.rn.f32 %ft0, %fg12, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg12, %fg12, %ft0; mul.rn.f32 %fg12, %fg12, %fu12; abs.f32 %ft1, %fg12; max.f32 %fxs0, %fxs0, %ft1; mul.rn.f32 %ft0, %fg13, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg13, %fg13, %ft0; mul.rn.f32 %fg13, %fg13, %fu13; abs.f32 %ft1, %fg13; max.f32 %fxs0, %fxs0, %ft1;
    mul.rn.f32 %ft0, %fg14, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg14, %fg14, %ft0; mul.rn.f32 %fg14, %fg14, %fu14; abs.f32 %ft1, %fg14; max.f32 %fxs1, %fxs1, %ft1; mul.rn.f32 %ft0, %fg15, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg15, %fg15, %ft0; mul.rn.f32 %fg15, %fg15, %fu15; abs.f32 %ft1, %fg15; max.f32 %fxs1, %fxs1, %ft1;
    shfl.sync.bfly.b32 %ft0, %fxs0, 2, 0x1f, 0xffffffff; max.f32 %fxs0, %fxs0, %ft0;
    shfl.sync.bfly.b32 %ft0, %fxs0, 1, 0x1f, 0xffffffff; max.f32 %fxs0, %fxs0, %ft0;
    shfl.sync.bfly.b32 %ft0, %fxs1, 2, 0x1f, 0xffffffff; max.f32 %fxs1, %fxs1, %ft0;
    shfl.sync.bfly.b32 %ft0, %fxs1, 1, 0x1f, 0xffffffff; max.f32 %fxs1, %fxs1, %ft0;
    mul.rn.f32 %ft2, %fxs0, 0f3B124925; setp.gt.f32 %p4, %fxs0, 0f00000000; div.rn.f32 %fsc0, 0f43E00000, %fxs0; selp.f32 %fsc0, %fsc0, 0.0, %p4;
    mul.rn.f32 %ft6, %fxs1, 0f3B124925; setp.gt.f32 %p5, %fxs1, 0f00000000; div.rn.f32 %fsc1, 0f43E00000, %fxs1; selp.f32 %fsc1, %fsc1, 0.0, %p5;
    mul.rn.f32 %fg0, %fg0, %fsc0; mul.rn.f32 %fg1, %fg1, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg1, %fg0; st.shared.b16 [%rd12 +   0], %he0;
    mul.rn.f32 %fg2, %fg2, %fsc1; mul.rn.f32 %fg3, %fg3, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg3, %fg2; st.shared.b16 [%rd13 +   0], %he1;
    mul.rn.f32 %fg4, %fg4, %fsc0; mul.rn.f32 %fg5, %fg5, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg5, %fg4; st.shared.b16 [%rd12 +   8], %he0;
    mul.rn.f32 %fg6, %fg6, %fsc1; mul.rn.f32 %fg7, %fg7, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg7, %fg6; st.shared.b16 [%rd13 +   8], %he1;
    mul.rn.f32 %fg8, %fg8, %fsc0; mul.rn.f32 %fg9, %fg9, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg9, %fg8; st.shared.b16 [%rd12 +  16], %he0;
    mul.rn.f32 %fg10, %fg10, %fsc1; mul.rn.f32 %fg11, %fg11, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg11, %fg10; st.shared.b16 [%rd13 +  16], %he1;
    mul.rn.f32 %fg12, %fg12, %fsc0; mul.rn.f32 %fg13, %fg13, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg13, %fg12; st.shared.b16 [%rd12 +  24], %he0;
    mul.rn.f32 %fg14, %fg14, %fsc1; mul.rn.f32 %fg15, %fg15, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg15, %fg14; st.shared.b16 [%rd13 +  24], %he1;
    // Sub-block 1 (cols 32..63)
    mov.f32 %fxs0, 0.0; mov.f32 %fxs1, 0.0;
    mul.rn.f32 %ft0, %fg16, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg16, %fg16, %ft0; mul.rn.f32 %fg16, %fg16, %fu16; abs.f32 %ft1, %fg16; max.f32 %fxs0, %fxs0, %ft1; mul.rn.f32 %ft0, %fg17, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg17, %fg17, %ft0; mul.rn.f32 %fg17, %fg17, %fu17; abs.f32 %ft1, %fg17; max.f32 %fxs0, %fxs0, %ft1;
    mul.rn.f32 %ft0, %fg18, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg18, %fg18, %ft0; mul.rn.f32 %fg18, %fg18, %fu18; abs.f32 %ft1, %fg18; max.f32 %fxs1, %fxs1, %ft1; mul.rn.f32 %ft0, %fg19, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg19, %fg19, %ft0; mul.rn.f32 %fg19, %fg19, %fu19; abs.f32 %ft1, %fg19; max.f32 %fxs1, %fxs1, %ft1;
    mul.rn.f32 %ft0, %fg20, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg20, %fg20, %ft0; mul.rn.f32 %fg20, %fg20, %fu20; abs.f32 %ft1, %fg20; max.f32 %fxs0, %fxs0, %ft1; mul.rn.f32 %ft0, %fg21, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg21, %fg21, %ft0; mul.rn.f32 %fg21, %fg21, %fu21; abs.f32 %ft1, %fg21; max.f32 %fxs0, %fxs0, %ft1;
    mul.rn.f32 %ft0, %fg22, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg22, %fg22, %ft0; mul.rn.f32 %fg22, %fg22, %fu22; abs.f32 %ft1, %fg22; max.f32 %fxs1, %fxs1, %ft1; mul.rn.f32 %ft0, %fg23, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg23, %fg23, %ft0; mul.rn.f32 %fg23, %fg23, %fu23; abs.f32 %ft1, %fg23; max.f32 %fxs1, %fxs1, %ft1;
    mul.rn.f32 %ft0, %fg24, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg24, %fg24, %ft0; mul.rn.f32 %fg24, %fg24, %fu24; abs.f32 %ft1, %fg24; max.f32 %fxs0, %fxs0, %ft1; mul.rn.f32 %ft0, %fg25, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg25, %fg25, %ft0; mul.rn.f32 %fg25, %fg25, %fu25; abs.f32 %ft1, %fg25; max.f32 %fxs0, %fxs0, %ft1;
    mul.rn.f32 %ft0, %fg26, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg26, %fg26, %ft0; mul.rn.f32 %fg26, %fg26, %fu26; abs.f32 %ft1, %fg26; max.f32 %fxs1, %fxs1, %ft1; mul.rn.f32 %ft0, %fg27, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg27, %fg27, %ft0; mul.rn.f32 %fg27, %fg27, %fu27; abs.f32 %ft1, %fg27; max.f32 %fxs1, %fxs1, %ft1;
    mul.rn.f32 %ft0, %fg28, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg28, %fg28, %ft0; mul.rn.f32 %fg28, %fg28, %fu28; abs.f32 %ft1, %fg28; max.f32 %fxs0, %fxs0, %ft1; mul.rn.f32 %ft0, %fg29, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg29, %fg29, %ft0; mul.rn.f32 %fg29, %fg29, %fu29; abs.f32 %ft1, %fg29; max.f32 %fxs0, %fxs0, %ft1;
    mul.rn.f32 %ft0, %fg30, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg30, %fg30, %ft0; mul.rn.f32 %fg30, %fg30, %fu30; abs.f32 %ft1, %fg30; max.f32 %fxs1, %fxs1, %ft1; mul.rn.f32 %ft0, %fg31, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg31, %fg31, %ft0; mul.rn.f32 %fg31, %fg31, %fu31; abs.f32 %ft1, %fg31; max.f32 %fxs1, %fxs1, %ft1;
    shfl.sync.bfly.b32 %ft0, %fxs0, 2, 0x1f, 0xffffffff; max.f32 %fxs0, %fxs0, %ft0;
    shfl.sync.bfly.b32 %ft0, %fxs0, 1, 0x1f, 0xffffffff; max.f32 %fxs0, %fxs0, %ft0;
    shfl.sync.bfly.b32 %ft0, %fxs1, 2, 0x1f, 0xffffffff; max.f32 %fxs1, %fxs1, %ft0;
    shfl.sync.bfly.b32 %ft0, %fxs1, 1, 0x1f, 0xffffffff; max.f32 %fxs1, %fxs1, %ft0;
    mul.rn.f32 %ft3, %fxs0, 0f3B124925; setp.gt.f32 %p4, %fxs0, 0f00000000; div.rn.f32 %fsc0, 0f43E00000, %fxs0; selp.f32 %fsc0, %fsc0, 0.0, %p4;
    mul.rn.f32 %ft7, %fxs1, 0f3B124925; setp.gt.f32 %p5, %fxs1, 0f00000000; div.rn.f32 %fsc1, 0f43E00000, %fxs1; selp.f32 %fsc1, %fsc1, 0.0, %p5;
    mul.rn.f32 %fg16, %fg16, %fsc0; mul.rn.f32 %fg17, %fg17, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg17, %fg16; st.shared.b16 [%rd12 +  32], %he0;
    mul.rn.f32 %fg18, %fg18, %fsc1; mul.rn.f32 %fg19, %fg19, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg19, %fg18; st.shared.b16 [%rd13 +  32], %he1;
    mul.rn.f32 %fg20, %fg20, %fsc0; mul.rn.f32 %fg21, %fg21, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg21, %fg20; st.shared.b16 [%rd12 +  40], %he0;
    mul.rn.f32 %fg22, %fg22, %fsc1; mul.rn.f32 %fg23, %fg23, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg23, %fg22; st.shared.b16 [%rd13 +  40], %he1;
    mul.rn.f32 %fg24, %fg24, %fsc0; mul.rn.f32 %fg25, %fg25, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg25, %fg24; st.shared.b16 [%rd12 +  48], %he0;
    mul.rn.f32 %fg26, %fg26, %fsc1; mul.rn.f32 %fg27, %fg27, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg27, %fg26; st.shared.b16 [%rd13 +  48], %he1;
    mul.rn.f32 %fg28, %fg28, %fsc0; mul.rn.f32 %fg29, %fg29, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg29, %fg28; st.shared.b16 [%rd12 +  56], %he0;
    mul.rn.f32 %fg30, %fg30, %fsc1; mul.rn.f32 %fg31, %fg31, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg31, %fg30; st.shared.b16 [%rd13 +  56], %he1;
    // Sub-block 2 (cols 64..95)
    mov.f32 %fxs0, 0.0; mov.f32 %fxs1, 0.0;
    mul.rn.f32 %ft0, %fg32, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg32, %fg32, %ft0; mul.rn.f32 %fg32, %fg32, %fu32; abs.f32 %ft1, %fg32; max.f32 %fxs0, %fxs0, %ft1; mul.rn.f32 %ft0, %fg33, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg33, %fg33, %ft0; mul.rn.f32 %fg33, %fg33, %fu33; abs.f32 %ft1, %fg33; max.f32 %fxs0, %fxs0, %ft1;
    mul.rn.f32 %ft0, %fg34, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg34, %fg34, %ft0; mul.rn.f32 %fg34, %fg34, %fu34; abs.f32 %ft1, %fg34; max.f32 %fxs1, %fxs1, %ft1; mul.rn.f32 %ft0, %fg35, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg35, %fg35, %ft0; mul.rn.f32 %fg35, %fg35, %fu35; abs.f32 %ft1, %fg35; max.f32 %fxs1, %fxs1, %ft1;
    mul.rn.f32 %ft0, %fg36, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg36, %fg36, %ft0; mul.rn.f32 %fg36, %fg36, %fu36; abs.f32 %ft1, %fg36; max.f32 %fxs0, %fxs0, %ft1; mul.rn.f32 %ft0, %fg37, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg37, %fg37, %ft0; mul.rn.f32 %fg37, %fg37, %fu37; abs.f32 %ft1, %fg37; max.f32 %fxs0, %fxs0, %ft1;
    mul.rn.f32 %ft0, %fg38, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg38, %fg38, %ft0; mul.rn.f32 %fg38, %fg38, %fu38; abs.f32 %ft1, %fg38; max.f32 %fxs1, %fxs1, %ft1; mul.rn.f32 %ft0, %fg39, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg39, %fg39, %ft0; mul.rn.f32 %fg39, %fg39, %fu39; abs.f32 %ft1, %fg39; max.f32 %fxs1, %fxs1, %ft1;
    mul.rn.f32 %ft0, %fg40, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg40, %fg40, %ft0; mul.rn.f32 %fg40, %fg40, %fu40; abs.f32 %ft1, %fg40; max.f32 %fxs0, %fxs0, %ft1; mul.rn.f32 %ft0, %fg41, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg41, %fg41, %ft0; mul.rn.f32 %fg41, %fg41, %fu41; abs.f32 %ft1, %fg41; max.f32 %fxs0, %fxs0, %ft1;
    mul.rn.f32 %ft0, %fg42, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg42, %fg42, %ft0; mul.rn.f32 %fg42, %fg42, %fu42; abs.f32 %ft1, %fg42; max.f32 %fxs1, %fxs1, %ft1; mul.rn.f32 %ft0, %fg43, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg43, %fg43, %ft0; mul.rn.f32 %fg43, %fg43, %fu43; abs.f32 %ft1, %fg43; max.f32 %fxs1, %fxs1, %ft1;
    mul.rn.f32 %ft0, %fg44, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg44, %fg44, %ft0; mul.rn.f32 %fg44, %fg44, %fu44; abs.f32 %ft1, %fg44; max.f32 %fxs0, %fxs0, %ft1; mul.rn.f32 %ft0, %fg45, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg45, %fg45, %ft0; mul.rn.f32 %fg45, %fg45, %fu45; abs.f32 %ft1, %fg45; max.f32 %fxs0, %fxs0, %ft1;
    mul.rn.f32 %ft0, %fg46, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg46, %fg46, %ft0; mul.rn.f32 %fg46, %fg46, %fu46; abs.f32 %ft1, %fg46; max.f32 %fxs1, %fxs1, %ft1; mul.rn.f32 %ft0, %fg47, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg47, %fg47, %ft0; mul.rn.f32 %fg47, %fg47, %fu47; abs.f32 %ft1, %fg47; max.f32 %fxs1, %fxs1, %ft1;
    shfl.sync.bfly.b32 %ft0, %fxs0, 2, 0x1f, 0xffffffff; max.f32 %fxs0, %fxs0, %ft0;
    shfl.sync.bfly.b32 %ft0, %fxs0, 1, 0x1f, 0xffffffff; max.f32 %fxs0, %fxs0, %ft0;
    shfl.sync.bfly.b32 %ft0, %fxs1, 2, 0x1f, 0xffffffff; max.f32 %fxs1, %fxs1, %ft0;
    shfl.sync.bfly.b32 %ft0, %fxs1, 1, 0x1f, 0xffffffff; max.f32 %fxs1, %fxs1, %ft0;
    mul.rn.f32 %ft4, %fxs0, 0f3B124925; setp.gt.f32 %p4, %fxs0, 0f00000000; div.rn.f32 %fsc0, 0f43E00000, %fxs0; selp.f32 %fsc0, %fsc0, 0.0, %p4;
    mul.rn.f32 %ft8, %fxs1, 0f3B124925; setp.gt.f32 %p5, %fxs1, 0f00000000; div.rn.f32 %fsc1, 0f43E00000, %fxs1; selp.f32 %fsc1, %fsc1, 0.0, %p5;
    mul.rn.f32 %fg32, %fg32, %fsc0; mul.rn.f32 %fg33, %fg33, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg33, %fg32; st.shared.b16 [%rd12 +  64], %he0;
    mul.rn.f32 %fg34, %fg34, %fsc1; mul.rn.f32 %fg35, %fg35, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg35, %fg34; st.shared.b16 [%rd13 +  64], %he1;
    mul.rn.f32 %fg36, %fg36, %fsc0; mul.rn.f32 %fg37, %fg37, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg37, %fg36; st.shared.b16 [%rd12 +  72], %he0;
    mul.rn.f32 %fg38, %fg38, %fsc1; mul.rn.f32 %fg39, %fg39, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg39, %fg38; st.shared.b16 [%rd13 +  72], %he1;
    mul.rn.f32 %fg40, %fg40, %fsc0; mul.rn.f32 %fg41, %fg41, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg41, %fg40; st.shared.b16 [%rd12 +  80], %he0;
    mul.rn.f32 %fg42, %fg42, %fsc1; mul.rn.f32 %fg43, %fg43, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg43, %fg42; st.shared.b16 [%rd13 +  80], %he1;
    mul.rn.f32 %fg44, %fg44, %fsc0; mul.rn.f32 %fg45, %fg45, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg45, %fg44; st.shared.b16 [%rd12 +  88], %he0;
    mul.rn.f32 %fg46, %fg46, %fsc1; mul.rn.f32 %fg47, %fg47, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg47, %fg46; st.shared.b16 [%rd13 +  88], %he1;
    // Sub-block 3 (cols 96..127)
    mov.f32 %fxs0, 0.0; mov.f32 %fxs1, 0.0;
    mul.rn.f32 %ft0, %fg48, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg48, %fg48, %ft0; mul.rn.f32 %fg48, %fg48, %fu48; abs.f32 %ft1, %fg48; max.f32 %fxs0, %fxs0, %ft1; mul.rn.f32 %ft0, %fg49, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg49, %fg49, %ft0; mul.rn.f32 %fg49, %fg49, %fu49; abs.f32 %ft1, %fg49; max.f32 %fxs0, %fxs0, %ft1;
    mul.rn.f32 %ft0, %fg50, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg50, %fg50, %ft0; mul.rn.f32 %fg50, %fg50, %fu50; abs.f32 %ft1, %fg50; max.f32 %fxs1, %fxs1, %ft1; mul.rn.f32 %ft0, %fg51, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg51, %fg51, %ft0; mul.rn.f32 %fg51, %fg51, %fu51; abs.f32 %ft1, %fg51; max.f32 %fxs1, %fxs1, %ft1;
    mul.rn.f32 %ft0, %fg52, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg52, %fg52, %ft0; mul.rn.f32 %fg52, %fg52, %fu52; abs.f32 %ft1, %fg52; max.f32 %fxs0, %fxs0, %ft1; mul.rn.f32 %ft0, %fg53, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg53, %fg53, %ft0; mul.rn.f32 %fg53, %fg53, %fu53; abs.f32 %ft1, %fg53; max.f32 %fxs0, %fxs0, %ft1;
    mul.rn.f32 %ft0, %fg54, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg54, %fg54, %ft0; mul.rn.f32 %fg54, %fg54, %fu54; abs.f32 %ft1, %fg54; max.f32 %fxs1, %fxs1, %ft1; mul.rn.f32 %ft0, %fg55, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg55, %fg55, %ft0; mul.rn.f32 %fg55, %fg55, %fu55; abs.f32 %ft1, %fg55; max.f32 %fxs1, %fxs1, %ft1;
    mul.rn.f32 %ft0, %fg56, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg56, %fg56, %ft0; mul.rn.f32 %fg56, %fg56, %fu56; abs.f32 %ft1, %fg56; max.f32 %fxs0, %fxs0, %ft1; mul.rn.f32 %ft0, %fg57, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg57, %fg57, %ft0; mul.rn.f32 %fg57, %fg57, %fu57; abs.f32 %ft1, %fg57; max.f32 %fxs0, %fxs0, %ft1;
    mul.rn.f32 %ft0, %fg58, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg58, %fg58, %ft0; mul.rn.f32 %fg58, %fg58, %fu58; abs.f32 %ft1, %fg58; max.f32 %fxs1, %fxs1, %ft1; mul.rn.f32 %ft0, %fg59, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg59, %fg59, %ft0; mul.rn.f32 %fg59, %fg59, %fu59; abs.f32 %ft1, %fg59; max.f32 %fxs1, %fxs1, %ft1;
    mul.rn.f32 %ft0, %fg60, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg60, %fg60, %ft0; mul.rn.f32 %fg60, %fg60, %fu60; abs.f32 %ft1, %fg60; max.f32 %fxs0, %fxs0, %ft1; mul.rn.f32 %ft0, %fg61, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg61, %fg61, %ft0; mul.rn.f32 %fg61, %fg61, %fu61; abs.f32 %ft1, %fg61; max.f32 %fxs0, %fxs0, %ft1;
    mul.rn.f32 %ft0, %fg62, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg62, %fg62, %ft0; mul.rn.f32 %fg62, %fg62, %fu62; abs.f32 %ft1, %fg62; max.f32 %fxs1, %fxs1, %ft1; mul.rn.f32 %ft0, %fg63, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg63, %fg63, %ft0; mul.rn.f32 %fg63, %fg63, %fu63; abs.f32 %ft1, %fg63; max.f32 %fxs1, %fxs1, %ft1;
    shfl.sync.bfly.b32 %ft0, %fxs0, 2, 0x1f, 0xffffffff; max.f32 %fxs0, %fxs0, %ft0;
    shfl.sync.bfly.b32 %ft0, %fxs0, 1, 0x1f, 0xffffffff; max.f32 %fxs0, %fxs0, %ft0;
    shfl.sync.bfly.b32 %ft0, %fxs1, 2, 0x1f, 0xffffffff; max.f32 %fxs1, %fxs1, %ft0;
    shfl.sync.bfly.b32 %ft0, %fxs1, 1, 0x1f, 0xffffffff; max.f32 %fxs1, %fxs1, %ft0;
    mul.rn.f32 %ft5, %fxs0, 0f3B124925; setp.gt.f32 %p4, %fxs0, 0f00000000; div.rn.f32 %fsc0, 0f43E00000, %fxs0; selp.f32 %fsc0, %fsc0, 0.0, %p4;
    mul.rn.f32 %ft9, %fxs1, 0f3B124925; setp.gt.f32 %p5, %fxs1, 0f00000000; div.rn.f32 %fsc1, 0f43E00000, %fxs1; selp.f32 %fsc1, %fsc1, 0.0, %p5;
    mul.rn.f32 %fg48, %fg48, %fsc0; mul.rn.f32 %fg49, %fg49, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg49, %fg48; st.shared.b16 [%rd12 +  96], %he0;
    mul.rn.f32 %fg50, %fg50, %fsc1; mul.rn.f32 %fg51, %fg51, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg51, %fg50; st.shared.b16 [%rd13 +  96], %he1;
    mul.rn.f32 %fg52, %fg52, %fsc0; mul.rn.f32 %fg53, %fg53, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg53, %fg52; st.shared.b16 [%rd12 + 104], %he0;
    mul.rn.f32 %fg54, %fg54, %fsc1; mul.rn.f32 %fg55, %fg55, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg55, %fg54; st.shared.b16 [%rd13 + 104], %he1;
    mul.rn.f32 %fg56, %fg56, %fsc0; mul.rn.f32 %fg57, %fg57, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg57, %fg56; st.shared.b16 [%rd12 + 112], %he0;
    mul.rn.f32 %fg58, %fg58, %fsc1; mul.rn.f32 %fg59, %fg59, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg59, %fg58; st.shared.b16 [%rd13 + 112], %he1;
    mul.rn.f32 %fg60, %fg60, %fsc0; mul.rn.f32 %fg61, %fg61, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg61, %fg60; st.shared.b16 [%rd12 + 120], %he0;
    mul.rn.f32 %fg62, %fg62, %fsc1; mul.rn.f32 %fg63, %fg63, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg63, %fg62; st.shared.b16 [%rd13 + 120], %he1;
    griddepcontrol.launch_dependents;
    ld.param.u64 %rd14, [p_act_s];
    ld.param.u32 %r11, [p_I]; shr.u32 %r31, %r11, 5; // I / 32
    shl.b32 %r37, %r25, 2;                           // bx * 4
    setp.eq.u32 %p8, %r5, 0;
    and.pred %p4, %p0, %p8; @!%p4 bra L_MG3SB_SC1;
    add.u32 %r21, %r35, %r23; mul.wide.u32 %rd12, %r21, %r31; cvt.u64.u32 %rd13, %r37;
    add.u64 %rd12, %rd12, %rd13; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;
    st.global.v4.f32 [%rd12], {%ft2, %ft3, %ft4, %ft5};
L_MG3SB_SC1:
    and.pred %p5, %p1, %p8; @!%p5 bra L_MG3SB_FLS;
    add.u32 %r21, %r35, %r24; mul.wide.u32 %rd12, %r21, %r31; cvt.u64.u32 %rd13, %r37;
    add.u64 %rd12, %rd12, %rd13; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;
    st.global.v4.f32 [%rd12], {%ft6, %ft7, %ft8, %ft9};
L_MG3SB_FLS:
    bar.sync 0;
    ld.param.u64 %rd14, [p_act_q];
    add.u32 %r21, %r6, %r20; cvt.u64.u32 %rd15, %r21;
    mov.u32 %r28, 0;
L_MG3SB_FL:
    setp.ge.u32 %p2, %r28, 4; @%p2 bra L_MG3SB_EXIT;
    shl.b32 %r29, %r28, 4; add.u32 %r29, %r29, %r17;
    setp.ge.u32 %p3, %r29, %r14; @%p3 bra L_MG3SB_FLN;
    shl.b32 %r31, %r29, 7; add.u32 %r31, %r31, %r20; cvt.u64.u32 %rd12, %r31; add.u64 %rd12, %rd10, %rd12;
    ld.shared.v4.u32 {%r32, %r33, %r34, %r31}, [%rd12];
    add.u32 %r30, %r35, %r29;
    mul.wide.u32 %rd13, %r30, %r11; add.u64 %rd13, %rd13, %rd15; add.u64 %rd13, %rd14, %rd13;
    st.global.v4.u32 [%rd13], {%r32, %r33, %r34, %r31};
L_MG3SB_FLN:
    add.u32 %r28, %r28, 1; bra L_MG3SB_FL;
L_MG3SB_EXIT:
    ret;
}

// ============================================================================
// 4. q4_wgmma_fp8_moe_down_b32_128_3s_tiled
//    3-stage dynamic-SMEM (74,752 B) tiled active-tile Hopper WGMMA prefill MoE
//    Down projection with block-32 activation scaling (F32 tmp_out, explicit .rn).
//    0-ULP bit-identical to q4_wgmma_fp8_moe_down_fine.
//    Grid: (H/128, max_tiles, 1), Block: 128, DynSMEM: 74,752 B.
// ============================================================================
.visible .entry q4_wgmma_fp8_moe_down_b32_128_3s_tiled(
    .param .u64 p_act_q,
    .param .u64 p_act_s,
    .param .u64 p_slab,
    .param .u64 p_pairs,
    .param .u64 p_wts,
    .param .u64 p_cnt,
    .param .u64 p_tmp_out,
    .param .u64 p_stride,
    .param .u32 p_off_dw,
    .param .u32 p_off_ds,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .u32 p_max_m
)
{
    .reg .pred %p<15>, %px<4>;
    .reg .u32  %r<50>;
    .reg .u64  %rd<28>, %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_w0, %rd_ws16, %rd_ds0;
    .reg .u64  %rd_da0, %rd_da1, %rd_da2, %rd_db0, %rd_db1, %rd_db2, %rd_da, %rd_db, %rd_ta, %rd_tb;
    .reg .u64  %rd_sx0, %rd_sx1, %rd_sx2, %rd_sw0, %rd_sw1, %rd_sw2;
    .reg .u64  %rd_xs0, %rd_xs1, %rd_kbb;
    .reg .u64  %rd_stok, %rd_swt, %rd_pb, %rd_wb;
    .reg .f32  %fa<64>, %ft<64>, %fx<4>, %fxs0, %fxs1, %fws, %fsc0, %fsc1, %fwt0, %fwt1;
    ld.param.u64 %rd0, [p_act_q];
    ld.param.u64 %rd1, [p_act_s];
    ld.param.u64 %rd2, [p_slab];
    ld.param.u64 %rd3, [p_pairs];
    ld.param.u64 %rd4, [p_cnt];
    ld.param.u64 %rd6, [p_stride];
    ld.param.u32 %r14, [p_max_m];
    mov.u32 %r30, %ctaid.y;
    griddepcontrol.wait;
    ld.global.u32 %r31, [%rd4 + 3072];
    setp.ge.u32 %p0, %r30, %r31;
    @%p0 bra L_MD3F3_EXIT;
    cvt.u64.u32 %rd7, %r30; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd7, 4096; add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r31, [%rd7];
    shr.u32 %r32, %r31, 16;
    and.b32 %r36, %r31, 0xFFFF; shl.b32 %r36, %r36, 6;
    cvt.u64.u32 %rd7, %r32; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r33, [%rd7];
    ld.global.u32 %r42, [%rd7 + 2048];
    add.u32 %r43, %r42, %r36;
    sub.u32 %r37, %r33, %r36; min.u32 %r37, %r37, 64;
    sub.u32 %r38, %r37, 1;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 7;
    ld.param.u64 %rd5, [p_tmp_out];
    ld.param.u32 %r11, [p_H];
    ld.param.u32 %r12, [p_I];
    ld.param.u32 %r34, [p_off_dw];
    ld.param.u32 %r35, [p_off_ds];
    ld.param.u64 %rd_wb, [p_wts];
    mul.wide.u32 %rd8, %r32, %r14; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd_wb, %rd_wb, %rd8;
    add.u64 %rd_pb, %rd3, %rd8;
    mov.u32 %r0, %tid.x;
    shr.u32 %r2, %r0, 5;
    and.b32 %r3, %r0, 31;
    shr.u32 %r4, %r3, 2;
    and.b32 %r5, %r3, 3;
    shr.u32 %r15, %r12, 7;              // bk = I / 128
    shl.b32 %r45, %r15, 2;              // b32 scales/row = 4 * bk
    and.b32 %r16, %r0, 7;
    shr.u32 %r17, %r0, 3;
    and.b32 %r18, %r17, 7; xor.b32 %r18, %r16, %r18;
    shl.b32 %r19, %r17, 7; shl.b32 %r18, %r18, 4; add.u32 %r19, %r19, %r18;
    shl.b32 %r20, %r16, 4; cvt.u64.u32 %rd9, %r20;
    cvt.u64.u32 %rd7, %r32; mul.lo.u64 %rd7, %rd7, %rd6; add.u64 %rd7, %rd2, %rd7;
    cvt.u64.u32 %rd8, %r34; add.u64 %rd_w0, %rd7, %rd8;
    cvt.u64.u32 %rd8, %r35; add.u64 %rd_ds0, %rd7, %rd8;
    add.u32 %r22, %r6, %r17;
    mul.wide.u32 %rd8, %r22, %r12; add.u64 %rd8, %rd8, %rd9; add.u64 %rd_w0, %rd_w0, %rd8;
    cvt.u64.u32 %rd_ws16, %r12; shl.b64 %rd_ws16, %rd_ws16, 4;
    shr.u32 %r25, %r6, 7; mul.wide.u32 %rd8, %r25, %r15; shl.b64 %rd8, %rd8, 2; add.u64 %rd_ds0, %rd_ds0, %rd8;
    mov.u64 %rd10, s_dyn; cvt.u64.u32 %rd11, %r19;
    add.u64 %rd_sx0, %rd10, %rd11; add.u64 %rd_sx1, %rd_sx0, 8192; add.u64 %rd_sx2, %rd_sx1, 8192;
    and.b64 %rd_da0, %rd10, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;
    add.u64 %rd_da1, %rd_da0, 512; add.u64 %rd_da2, %rd_da0, 1024;
    add.u64 %rd12, %rd10, 24576;
    add.u64 %rd_sw0, %rd12, %rd11; add.u64 %rd_sw1, %rd_sw0, 16384; add.u64 %rd_sw2, %rd_sw1, 16384;
    and.b64 %rd_db0, %rd12, 0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000;
    add.u64 %rd_db1, %rd_db0, 1024; add.u64 %rd_db2, %rd_db0, 2048;
    add.u64 %rd_stok, %rd10, 73728;
    add.u64 %rd_swt, %rd_stok, 256;
    setp.lt.u32 %px0, %r17, %r37;
    add.u32 %r21, %r17, 16; setp.lt.u32 %px1, %r21, %r37;
    add.u32 %r21, %r17, 32; setp.lt.u32 %px2, %r21, %r37;
    add.u32 %r21, %r17, 48; setp.lt.u32 %px3, %r21, %r37;
    min.u32 %r21, %r17, %r38; add.u32 %r21, %r43, %r21; mul.wide.u32 %rd_x0, %r21, %r12; add.u64 %rd_x0, %rd_x0, %rd9; add.u64 %rd_x0, %rd0, %rd_x0;
    add.u32 %r21, %r17, 16; min.u32 %r21, %r21, %r38; add.u32 %r21, %r43, %r21; mul.wide.u32 %rd_x1, %r21, %r12; add.u64 %rd_x1, %rd_x1, %rd9; add.u64 %rd_x1, %rd0, %rd_x1;
    add.u32 %r21, %r17, 32; min.u32 %r21, %r21, %r38; add.u32 %r21, %r43, %r21; mul.wide.u32 %rd_x2, %r21, %r12; add.u64 %rd_x2, %rd_x2, %rd9; add.u64 %rd_x2, %rd0, %rd_x2;
    add.u32 %r21, %r17, 48; min.u32 %r21, %r21, %r38; add.u32 %r21, %r43, %r21; mul.wide.u32 %rd_x3, %r21, %r12; add.u64 %rd_x3, %rd_x3, %rd9; add.u64 %rd_x3, %rd0, %rd_x3;
    // Issue Stage 0 (kb=0)
    add.u64 %rd18, %rd_w0, 0; cp.async.cg.shared.global [%rd_sw0 +     0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 +  2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 +  4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 +  6144], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 +  8192], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 10240], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 12288], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 14336], [%rd18], 16;
    setp.eq.u32 %p12, %r37, 64;
    @!%p12 bra L_MD3F3_P0_G;
    cp.async.cg.shared.global [%rd_sx0 +     0], [%rd_x0], 16;
    cp.async.cg.shared.global [%rd_sx0 +  2048], [%rd_x1], 16;
    cp.async.cg.shared.global [%rd_sx0 +  4096], [%rd_x2], 16;
    cp.async.cg.shared.global [%rd_sx0 +  6144], [%rd_x3], 16;
    bra L_MD3F3_P0_E;
L_MD3F3_P0_G:
    @%px0 cp.async.cg.shared.global [%rd_sx0 +     0], [%rd_x0], 16;
    setp.le.u32 %p12, %r37, 16; @%p12 bra L_MD3F3_P0_E;
    @%px1 cp.async.cg.shared.global [%rd_sx0 +  2048], [%rd_x1], 16;
    setp.le.u32 %p12, %r37, 32; @%p12 bra L_MD3F3_P0_E;
    @%px2 cp.async.cg.shared.global [%rd_sx0 +  4096], [%rd_x2], 16;
    setp.le.u32 %p12, %r37, 48; @%p12 bra L_MD3F3_P0_E;
    @%px3 cp.async.cg.shared.global [%rd_sx0 +  6144], [%rd_x3], 16;
L_MD3F3_P0_E:
    cp.async.commit_group;
    setp.gt.u32 %p13, %r15, 1;
    @!%p13 bra L_MD3F3_META;
    add.u64 %rd18, %rd_w0, 128; cp.async.cg.shared.global [%rd_sw1 +     0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw1 +  2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw1 +  4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw1 +  6144], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw1 +  8192], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw1 + 10240], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw1 + 12288], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw1 + 14336], [%rd18], 16;
    setp.eq.u32 %p12, %r37, 64;
    @!%p12 bra L_MD3F3_P1_G;
    add.u64 %rd20, %rd_x0, 128; cp.async.cg.shared.global [%rd_sx1 +     0], [%rd20], 16;
    add.u64 %rd20, %rd_x1, 128; cp.async.cg.shared.global [%rd_sx1 +  2048], [%rd20], 16;
    add.u64 %rd20, %rd_x2, 128; cp.async.cg.shared.global [%rd_sx1 +  4096], [%rd20], 16;
    add.u64 %rd20, %rd_x3, 128; cp.async.cg.shared.global [%rd_sx1 +  6144], [%rd20], 16;
    bra L_MD3F3_P1_E;
L_MD3F3_P1_G:
    add.u64 %rd20, %rd_x0, 128; @%px0 cp.async.cg.shared.global [%rd_sx1 +     0], [%rd20], 16;
    setp.le.u32 %p12, %r37, 16; @%p12 bra L_MD3F3_P1_E;
    add.u64 %rd20, %rd_x1, 128; @%px1 cp.async.cg.shared.global [%rd_sx1 +  2048], [%rd20], 16;
    setp.le.u32 %p12, %r37, 32; @%p12 bra L_MD3F3_P1_E;
    add.u64 %rd20, %rd_x2, 128; @%px2 cp.async.cg.shared.global [%rd_sx1 +  4096], [%rd20], 16;
    setp.le.u32 %p12, %r37, 48; @%p12 bra L_MD3F3_P1_E;
    add.u64 %rd20, %rd_x3, 128; @%px3 cp.async.cg.shared.global [%rd_sx1 +  6144], [%rd20], 16;
L_MD3F3_P1_E:
    cp.async.commit_group;
L_MD3F3_META:
    shl.b32 %r23, %r2, 4; add.u32 %r23, %r23, %r4;
    add.u32 %r24, %r23, 8;
    shl.b32 %r26, %r5, 1; add.u32 %r26, %r6, %r26;
    setp.lt.u32 %p1, %r0, 64;
    @!%p1 bra L_MD3F3_PT_DONE;
    min.u32 %r25, %r0, %r38; add.u32 %r25, %r36, %r25;
    cvt.u64.u32 %rd15, %r25; shl.b64 %rd15, %rd15, 2;
    add.u64 %rd16, %rd_pb, %rd15; ld.global.u32 %r27, [%rd16];
    cvt.u64.u32 %rd14, %r0; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd16, %rd_stok, %rd14; st.shared.u32 [%rd16], %r27;
    add.u64 %rd16, %rd_wb, %rd15; ld.global.f32 %fx0, [%rd16];
    add.u64 %rd16, %rd_swt, %rd14; st.shared.f32 [%rd16], %fx0;
L_MD3F3_PT_DONE:
    bar.sync 0;
    setp.lt.u32 %p0, %r23, %r37;
    setp.lt.u32 %p1, %r24, %r37;
    min.u32 %r21, %r23, %r38; add.u32 %r21, %r43, %r21; mul.wide.u32 %rd_xs0, %r21, %r45; shl.b64 %rd_xs0, %rd_xs0, 2; add.u64 %rd_xs0, %rd1, %rd_xs0;
    min.u32 %r21, %r24, %r38; add.u32 %r21, %r43, %r21; mul.wide.u32 %rd_xs1, %r21, %r45; shl.b64 %rd_xs1, %rd_xs1, 2; add.u64 %rd_xs1, %rd1, %rd_xs1;
    cvt.u64.u32 %rd14, %r23; shl.b64 %rd14, %rd14, 2; add.u64 %rd16, %rd_swt, %rd14; ld.shared.f32 %fwt0, [%rd16];
    cvt.u64.u32 %rd14, %r24; shl.b64 %rd14, %rd14, 2; add.u64 %rd16, %rd_swt, %rd14; ld.shared.f32 %fwt1, [%rd16];
    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0; mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    mov.f32 %fa8, 0.0; mov.f32 %fa9, 0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0; mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;
    mov.f32 %fa16, 0.0; mov.f32 %fa17, 0.0; mov.f32 %fa18, 0.0; mov.f32 %fa19, 0.0; mov.f32 %fa20, 0.0; mov.f32 %fa21, 0.0; mov.f32 %fa22, 0.0; mov.f32 %fa23, 0.0;
    mov.f32 %fa24, 0.0; mov.f32 %fa25, 0.0; mov.f32 %fa26, 0.0; mov.f32 %fa27, 0.0; mov.f32 %fa28, 0.0; mov.f32 %fa29, 0.0; mov.f32 %fa30, 0.0; mov.f32 %fa31, 0.0;
    mov.f32 %fa32, 0.0; mov.f32 %fa33, 0.0; mov.f32 %fa34, 0.0; mov.f32 %fa35, 0.0; mov.f32 %fa36, 0.0; mov.f32 %fa37, 0.0; mov.f32 %fa38, 0.0; mov.f32 %fa39, 0.0;
    mov.f32 %fa40, 0.0; mov.f32 %fa41, 0.0; mov.f32 %fa42, 0.0; mov.f32 %fa43, 0.0; mov.f32 %fa44, 0.0; mov.f32 %fa45, 0.0; mov.f32 %fa46, 0.0; mov.f32 %fa47, 0.0;
    mov.f32 %fa48, 0.0; mov.f32 %fa49, 0.0; mov.f32 %fa50, 0.0; mov.f32 %fa51, 0.0; mov.f32 %fa52, 0.0; mov.f32 %fa53, 0.0; mov.f32 %fa54, 0.0; mov.f32 %fa55, 0.0;
    mov.f32 %fa56, 0.0; mov.f32 %fa57, 0.0; mov.f32 %fa58, 0.0; mov.f32 %fa59, 0.0; mov.f32 %fa60, 0.0; mov.f32 %fa61, 0.0; mov.f32 %fa62, 0.0; mov.f32 %fa63, 0.0;
    mov.u64 %rd8, %rd_ds0;
    mov.u32 %r28, 0;
    mov.u32 %r39, 0;
    mov.u32 %r44, 2;
    mov.u64 %rd_kbb, 256;
L_MD3F3_KB:
    add.u32 %r30, %r28, 1;
    setp.lt.u32 %p7, %r30, %r15;
    @%p7 cp.async.wait_group 1;
    @!%p7 cp.async.wait_group 0;
    bar.sync 0;
    fence.proxy.async.shared::cta;
    setp.eq.u32 %p6, %r39, 0;
    setp.eq.u32 %p8, %r39, 1;
    selp.u64 %rd_da, %rd_da0, %rd_da2, %p6;
    selp.u64 %rd_da, %rd_da1, %rd_da, %p8;
    selp.u64 %rd_db, %rd_db0, %rd_db2, %p6;
    selp.u64 %rd_db, %rd_db1, %rd_db, %p8;
    ld.global.nc.f32 %fws, [%rd8]; add.u64 %rd8, %rd8, 4;
    // Full-width m64n128k32 unrolled sb=0..3 (<=168 regs = 3 CTAs/SM, 4 fences/K=128)
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_da, %rd_db, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    add.u32 %r30, %r28, 2;
    setp.lt.u32 %p9, %r30, %r15;
    @!%p9 bra L_MD3F3_PF_DONE;
    setp.eq.u32 %p10, %r44, 0;
    setp.eq.u32 %p11, %r44, 1;
    selp.u64 %rd21, %rd_sx0, %rd_sx2, %p10;
    selp.u64 %rd21, %rd_sx1, %rd21, %p11;
    selp.u64 %rd22, %rd_sw0, %rd_sw2, %p10;
    selp.u64 %rd22, %rd_sw1, %rd22, %p11;
    add.u64 %rd18, %rd_w0, %rd_kbb; cp.async.cg.shared.global [%rd22 +     0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  6144], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  8192], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 10240], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 12288], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 14336], [%rd18], 16;
    setp.eq.u32 %p12, %r37, 64;
    @!%p12 bra L_MD3F3_N_G;
    add.u64 %rd20, %rd_x0, %rd_kbb; cp.async.cg.shared.global [%rd21 +     0], [%rd20], 16;
    add.u64 %rd20, %rd_x1, %rd_kbb; cp.async.cg.shared.global [%rd21 +  2048], [%rd20], 16;
    add.u64 %rd20, %rd_x2, %rd_kbb; cp.async.cg.shared.global [%rd21 +  4096], [%rd20], 16;
    add.u64 %rd20, %rd_x3, %rd_kbb; cp.async.cg.shared.global [%rd21 +  6144], [%rd20], 16;
    bra L_MD3F3_N_E;
L_MD3F3_N_G:
    add.u64 %rd20, %rd_x0, %rd_kbb; @%px0 cp.async.cg.shared.global [%rd21 +     0], [%rd20], 16;
    setp.le.u32 %p12, %r37, 16; @%p12 bra L_MD3F3_N_E;
    add.u64 %rd20, %rd_x1, %rd_kbb; @%px1 cp.async.cg.shared.global [%rd21 +  2048], [%rd20], 16;
    setp.le.u32 %p12, %r37, 32; @%p12 bra L_MD3F3_N_E;
    add.u64 %rd20, %rd_x2, %rd_kbb; @%px2 cp.async.cg.shared.global [%rd21 +  4096], [%rd20], 16;
    setp.le.u32 %p12, %r37, 48; @%p12 bra L_MD3F3_N_E;
    add.u64 %rd20, %rd_x3, %rd_kbb; @%px3 cp.async.cg.shared.global [%rd21 +  6144], [%rd20], 16;
L_MD3F3_N_E:
    cp.async.commit_group;
    add.u64 %rd_kbb, %rd_kbb, 128;
    add.u32 %r44, %r44, 1;
    setp.eq.u32 %p10, %r44, 3;
    selp.u32 %r44, 0, %r44, %p10;
L_MD3F3_PF_DONE:
    ld.global.nc.f32 %fxs0, [%rd_xs0 +  0]; ld.global.nc.f32 %fxs1, [%rd_xs1 +  0];
    mul.rn.f32 %fsc0, %fxs0, %fws; mul.rn.f32 %fsc1, %fxs1, %fws;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fa0, %ft0, %fsc0, %fa0; fma.rn.f32 %fa1, %ft1, %fsc0, %fa1; fma.rn.f32 %fa2, %ft2, %fsc1, %fa2; fma.rn.f32 %fa3, %ft3, %fsc1, %fa3; fma.rn.f32 %fa4, %ft4, %fsc0, %fa4; fma.rn.f32 %fa5, %ft5, %fsc0, %fa5; fma.rn.f32 %fa6, %ft6, %fsc1, %fa6; fma.rn.f32 %fa7, %ft7, %fsc1, %fa7;
    fma.rn.f32 %fa8, %ft8, %fsc0, %fa8; fma.rn.f32 %fa9, %ft9, %fsc0, %fa9; fma.rn.f32 %fa10, %ft10, %fsc1, %fa10; fma.rn.f32 %fa11, %ft11, %fsc1, %fa11; fma.rn.f32 %fa12, %ft12, %fsc0, %fa12; fma.rn.f32 %fa13, %ft13, %fsc0, %fa13; fma.rn.f32 %fa14, %ft14, %fsc1, %fa14; fma.rn.f32 %fa15, %ft15, %fsc1, %fa15;
    fma.rn.f32 %fa16, %ft16, %fsc0, %fa16; fma.rn.f32 %fa17, %ft17, %fsc0, %fa17; fma.rn.f32 %fa18, %ft18, %fsc1, %fa18; fma.rn.f32 %fa19, %ft19, %fsc1, %fa19; fma.rn.f32 %fa20, %ft20, %fsc0, %fa20; fma.rn.f32 %fa21, %ft21, %fsc0, %fa21; fma.rn.f32 %fa22, %ft22, %fsc1, %fa22; fma.rn.f32 %fa23, %ft23, %fsc1, %fa23;
    fma.rn.f32 %fa24, %ft24, %fsc0, %fa24; fma.rn.f32 %fa25, %ft25, %fsc0, %fa25; fma.rn.f32 %fa26, %ft26, %fsc1, %fa26; fma.rn.f32 %fa27, %ft27, %fsc1, %fa27; fma.rn.f32 %fa28, %ft28, %fsc0, %fa28; fma.rn.f32 %fa29, %ft29, %fsc0, %fa29; fma.rn.f32 %fa30, %ft30, %fsc1, %fa30; fma.rn.f32 %fa31, %ft31, %fsc1, %fa31;
    fma.rn.f32 %fa32, %ft32, %fsc0, %fa32; fma.rn.f32 %fa33, %ft33, %fsc0, %fa33; fma.rn.f32 %fa34, %ft34, %fsc1, %fa34; fma.rn.f32 %fa35, %ft35, %fsc1, %fa35; fma.rn.f32 %fa36, %ft36, %fsc0, %fa36; fma.rn.f32 %fa37, %ft37, %fsc0, %fa37; fma.rn.f32 %fa38, %ft38, %fsc1, %fa38; fma.rn.f32 %fa39, %ft39, %fsc1, %fa39;
    fma.rn.f32 %fa40, %ft40, %fsc0, %fa40; fma.rn.f32 %fa41, %ft41, %fsc0, %fa41; fma.rn.f32 %fa42, %ft42, %fsc1, %fa42; fma.rn.f32 %fa43, %ft43, %fsc1, %fa43; fma.rn.f32 %fa44, %ft44, %fsc0, %fa44; fma.rn.f32 %fa45, %ft45, %fsc0, %fa45; fma.rn.f32 %fa46, %ft46, %fsc1, %fa46; fma.rn.f32 %fa47, %ft47, %fsc1, %fa47;
    fma.rn.f32 %fa48, %ft48, %fsc0, %fa48; fma.rn.f32 %fa49, %ft49, %fsc0, %fa49; fma.rn.f32 %fa50, %ft50, %fsc1, %fa50; fma.rn.f32 %fa51, %ft51, %fsc1, %fa51; fma.rn.f32 %fa52, %ft52, %fsc0, %fa52; fma.rn.f32 %fa53, %ft53, %fsc0, %fa53; fma.rn.f32 %fa54, %ft54, %fsc1, %fa54; fma.rn.f32 %fa55, %ft55, %fsc1, %fa55;
    fma.rn.f32 %fa56, %ft56, %fsc0, %fa56; fma.rn.f32 %fa57, %ft57, %fsc0, %fa57; fma.rn.f32 %fa58, %ft58, %fsc1, %fa58; fma.rn.f32 %fa59, %ft59, %fsc1, %fa59; fma.rn.f32 %fa60, %ft60, %fsc0, %fa60; fma.rn.f32 %fa61, %ft61, %fsc0, %fa61; fma.rn.f32 %fa62, %ft62, %fsc1, %fa62; fma.rn.f32 %fa63, %ft63, %fsc1, %fa63;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    ld.global.nc.f32 %fxs0, [%rd_xs0 +  4]; ld.global.nc.f32 %fxs1, [%rd_xs1 +  4];
    mul.rn.f32 %fsc0, %fxs0, %fws; mul.rn.f32 %fsc1, %fxs1, %fws;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fa0, %ft0, %fsc0, %fa0; fma.rn.f32 %fa1, %ft1, %fsc0, %fa1; fma.rn.f32 %fa2, %ft2, %fsc1, %fa2; fma.rn.f32 %fa3, %ft3, %fsc1, %fa3; fma.rn.f32 %fa4, %ft4, %fsc0, %fa4; fma.rn.f32 %fa5, %ft5, %fsc0, %fa5; fma.rn.f32 %fa6, %ft6, %fsc1, %fa6; fma.rn.f32 %fa7, %ft7, %fsc1, %fa7;
    fma.rn.f32 %fa8, %ft8, %fsc0, %fa8; fma.rn.f32 %fa9, %ft9, %fsc0, %fa9; fma.rn.f32 %fa10, %ft10, %fsc1, %fa10; fma.rn.f32 %fa11, %ft11, %fsc1, %fa11; fma.rn.f32 %fa12, %ft12, %fsc0, %fa12; fma.rn.f32 %fa13, %ft13, %fsc0, %fa13; fma.rn.f32 %fa14, %ft14, %fsc1, %fa14; fma.rn.f32 %fa15, %ft15, %fsc1, %fa15;
    fma.rn.f32 %fa16, %ft16, %fsc0, %fa16; fma.rn.f32 %fa17, %ft17, %fsc0, %fa17; fma.rn.f32 %fa18, %ft18, %fsc1, %fa18; fma.rn.f32 %fa19, %ft19, %fsc1, %fa19; fma.rn.f32 %fa20, %ft20, %fsc0, %fa20; fma.rn.f32 %fa21, %ft21, %fsc0, %fa21; fma.rn.f32 %fa22, %ft22, %fsc1, %fa22; fma.rn.f32 %fa23, %ft23, %fsc1, %fa23;
    fma.rn.f32 %fa24, %ft24, %fsc0, %fa24; fma.rn.f32 %fa25, %ft25, %fsc0, %fa25; fma.rn.f32 %fa26, %ft26, %fsc1, %fa26; fma.rn.f32 %fa27, %ft27, %fsc1, %fa27; fma.rn.f32 %fa28, %ft28, %fsc0, %fa28; fma.rn.f32 %fa29, %ft29, %fsc0, %fa29; fma.rn.f32 %fa30, %ft30, %fsc1, %fa30; fma.rn.f32 %fa31, %ft31, %fsc1, %fa31;
    fma.rn.f32 %fa32, %ft32, %fsc0, %fa32; fma.rn.f32 %fa33, %ft33, %fsc0, %fa33; fma.rn.f32 %fa34, %ft34, %fsc1, %fa34; fma.rn.f32 %fa35, %ft35, %fsc1, %fa35; fma.rn.f32 %fa36, %ft36, %fsc0, %fa36; fma.rn.f32 %fa37, %ft37, %fsc0, %fa37; fma.rn.f32 %fa38, %ft38, %fsc1, %fa38; fma.rn.f32 %fa39, %ft39, %fsc1, %fa39;
    fma.rn.f32 %fa40, %ft40, %fsc0, %fa40; fma.rn.f32 %fa41, %ft41, %fsc0, %fa41; fma.rn.f32 %fa42, %ft42, %fsc1, %fa42; fma.rn.f32 %fa43, %ft43, %fsc1, %fa43; fma.rn.f32 %fa44, %ft44, %fsc0, %fa44; fma.rn.f32 %fa45, %ft45, %fsc0, %fa45; fma.rn.f32 %fa46, %ft46, %fsc1, %fa46; fma.rn.f32 %fa47, %ft47, %fsc1, %fa47;
    fma.rn.f32 %fa48, %ft48, %fsc0, %fa48; fma.rn.f32 %fa49, %ft49, %fsc0, %fa49; fma.rn.f32 %fa50, %ft50, %fsc1, %fa50; fma.rn.f32 %fa51, %ft51, %fsc1, %fa51; fma.rn.f32 %fa52, %ft52, %fsc0, %fa52; fma.rn.f32 %fa53, %ft53, %fsc0, %fa53; fma.rn.f32 %fa54, %ft54, %fsc1, %fa54; fma.rn.f32 %fa55, %ft55, %fsc1, %fa55;
    fma.rn.f32 %fa56, %ft56, %fsc0, %fa56; fma.rn.f32 %fa57, %ft57, %fsc0, %fa57; fma.rn.f32 %fa58, %ft58, %fsc1, %fa58; fma.rn.f32 %fa59, %ft59, %fsc1, %fa59; fma.rn.f32 %fa60, %ft60, %fsc0, %fa60; fma.rn.f32 %fa61, %ft61, %fsc0, %fa61; fma.rn.f32 %fa62, %ft62, %fsc1, %fa62; fma.rn.f32 %fa63, %ft63, %fsc1, %fa63;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    ld.global.nc.f32 %fxs0, [%rd_xs0 +  8]; ld.global.nc.f32 %fxs1, [%rd_xs1 +  8];
    mul.rn.f32 %fsc0, %fxs0, %fws; mul.rn.f32 %fsc1, %fxs1, %fws;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fa0, %ft0, %fsc0, %fa0; fma.rn.f32 %fa1, %ft1, %fsc0, %fa1; fma.rn.f32 %fa2, %ft2, %fsc1, %fa2; fma.rn.f32 %fa3, %ft3, %fsc1, %fa3; fma.rn.f32 %fa4, %ft4, %fsc0, %fa4; fma.rn.f32 %fa5, %ft5, %fsc0, %fa5; fma.rn.f32 %fa6, %ft6, %fsc1, %fa6; fma.rn.f32 %fa7, %ft7, %fsc1, %fa7;
    fma.rn.f32 %fa8, %ft8, %fsc0, %fa8; fma.rn.f32 %fa9, %ft9, %fsc0, %fa9; fma.rn.f32 %fa10, %ft10, %fsc1, %fa10; fma.rn.f32 %fa11, %ft11, %fsc1, %fa11; fma.rn.f32 %fa12, %ft12, %fsc0, %fa12; fma.rn.f32 %fa13, %ft13, %fsc0, %fa13; fma.rn.f32 %fa14, %ft14, %fsc1, %fa14; fma.rn.f32 %fa15, %ft15, %fsc1, %fa15;
    fma.rn.f32 %fa16, %ft16, %fsc0, %fa16; fma.rn.f32 %fa17, %ft17, %fsc0, %fa17; fma.rn.f32 %fa18, %ft18, %fsc1, %fa18; fma.rn.f32 %fa19, %ft19, %fsc1, %fa19; fma.rn.f32 %fa20, %ft20, %fsc0, %fa20; fma.rn.f32 %fa21, %ft21, %fsc0, %fa21; fma.rn.f32 %fa22, %ft22, %fsc1, %fa22; fma.rn.f32 %fa23, %ft23, %fsc1, %fa23;
    fma.rn.f32 %fa24, %ft24, %fsc0, %fa24; fma.rn.f32 %fa25, %ft25, %fsc0, %fa25; fma.rn.f32 %fa26, %ft26, %fsc1, %fa26; fma.rn.f32 %fa27, %ft27, %fsc1, %fa27; fma.rn.f32 %fa28, %ft28, %fsc0, %fa28; fma.rn.f32 %fa29, %ft29, %fsc0, %fa29; fma.rn.f32 %fa30, %ft30, %fsc1, %fa30; fma.rn.f32 %fa31, %ft31, %fsc1, %fa31;
    fma.rn.f32 %fa32, %ft32, %fsc0, %fa32; fma.rn.f32 %fa33, %ft33, %fsc0, %fa33; fma.rn.f32 %fa34, %ft34, %fsc1, %fa34; fma.rn.f32 %fa35, %ft35, %fsc1, %fa35; fma.rn.f32 %fa36, %ft36, %fsc0, %fa36; fma.rn.f32 %fa37, %ft37, %fsc0, %fa37; fma.rn.f32 %fa38, %ft38, %fsc1, %fa38; fma.rn.f32 %fa39, %ft39, %fsc1, %fa39;
    fma.rn.f32 %fa40, %ft40, %fsc0, %fa40; fma.rn.f32 %fa41, %ft41, %fsc0, %fa41; fma.rn.f32 %fa42, %ft42, %fsc1, %fa42; fma.rn.f32 %fa43, %ft43, %fsc1, %fa43; fma.rn.f32 %fa44, %ft44, %fsc0, %fa44; fma.rn.f32 %fa45, %ft45, %fsc0, %fa45; fma.rn.f32 %fa46, %ft46, %fsc1, %fa46; fma.rn.f32 %fa47, %ft47, %fsc1, %fa47;
    fma.rn.f32 %fa48, %ft48, %fsc0, %fa48; fma.rn.f32 %fa49, %ft49, %fsc0, %fa49; fma.rn.f32 %fa50, %ft50, %fsc1, %fa50; fma.rn.f32 %fa51, %ft51, %fsc1, %fa51; fma.rn.f32 %fa52, %ft52, %fsc0, %fa52; fma.rn.f32 %fa53, %ft53, %fsc0, %fa53; fma.rn.f32 %fa54, %ft54, %fsc1, %fa54; fma.rn.f32 %fa55, %ft55, %fsc1, %fa55;
    fma.rn.f32 %fa56, %ft56, %fsc0, %fa56; fma.rn.f32 %fa57, %ft57, %fsc0, %fa57; fma.rn.f32 %fa58, %ft58, %fsc1, %fa58; fma.rn.f32 %fa59, %ft59, %fsc1, %fa59; fma.rn.f32 %fa60, %ft60, %fsc0, %fa60; fma.rn.f32 %fa61, %ft61, %fsc0, %fa61; fma.rn.f32 %fa62, %ft62, %fsc1, %fa62; fma.rn.f32 %fa63, %ft63, %fsc1, %fa63;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    ld.global.nc.f32 %fxs0, [%rd_xs0 + 12]; ld.global.nc.f32 %fxs1, [%rd_xs1 + 12];
    mul.rn.f32 %fsc0, %fxs0, %fws; mul.rn.f32 %fsc1, %fxs1, %fws;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fa0, %ft0, %fsc0, %fa0; fma.rn.f32 %fa1, %ft1, %fsc0, %fa1; fma.rn.f32 %fa2, %ft2, %fsc1, %fa2; fma.rn.f32 %fa3, %ft3, %fsc1, %fa3; fma.rn.f32 %fa4, %ft4, %fsc0, %fa4; fma.rn.f32 %fa5, %ft5, %fsc0, %fa5; fma.rn.f32 %fa6, %ft6, %fsc1, %fa6; fma.rn.f32 %fa7, %ft7, %fsc1, %fa7;
    fma.rn.f32 %fa8, %ft8, %fsc0, %fa8; fma.rn.f32 %fa9, %ft9, %fsc0, %fa9; fma.rn.f32 %fa10, %ft10, %fsc1, %fa10; fma.rn.f32 %fa11, %ft11, %fsc1, %fa11; fma.rn.f32 %fa12, %ft12, %fsc0, %fa12; fma.rn.f32 %fa13, %ft13, %fsc0, %fa13; fma.rn.f32 %fa14, %ft14, %fsc1, %fa14; fma.rn.f32 %fa15, %ft15, %fsc1, %fa15;
    fma.rn.f32 %fa16, %ft16, %fsc0, %fa16; fma.rn.f32 %fa17, %ft17, %fsc0, %fa17; fma.rn.f32 %fa18, %ft18, %fsc1, %fa18; fma.rn.f32 %fa19, %ft19, %fsc1, %fa19; fma.rn.f32 %fa20, %ft20, %fsc0, %fa20; fma.rn.f32 %fa21, %ft21, %fsc0, %fa21; fma.rn.f32 %fa22, %ft22, %fsc1, %fa22; fma.rn.f32 %fa23, %ft23, %fsc1, %fa23;
    fma.rn.f32 %fa24, %ft24, %fsc0, %fa24; fma.rn.f32 %fa25, %ft25, %fsc0, %fa25; fma.rn.f32 %fa26, %ft26, %fsc1, %fa26; fma.rn.f32 %fa27, %ft27, %fsc1, %fa27; fma.rn.f32 %fa28, %ft28, %fsc0, %fa28; fma.rn.f32 %fa29, %ft29, %fsc0, %fa29; fma.rn.f32 %fa30, %ft30, %fsc1, %fa30; fma.rn.f32 %fa31, %ft31, %fsc1, %fa31;
    fma.rn.f32 %fa32, %ft32, %fsc0, %fa32; fma.rn.f32 %fa33, %ft33, %fsc0, %fa33; fma.rn.f32 %fa34, %ft34, %fsc1, %fa34; fma.rn.f32 %fa35, %ft35, %fsc1, %fa35; fma.rn.f32 %fa36, %ft36, %fsc0, %fa36; fma.rn.f32 %fa37, %ft37, %fsc0, %fa37; fma.rn.f32 %fa38, %ft38, %fsc1, %fa38; fma.rn.f32 %fa39, %ft39, %fsc1, %fa39;
    fma.rn.f32 %fa40, %ft40, %fsc0, %fa40; fma.rn.f32 %fa41, %ft41, %fsc0, %fa41; fma.rn.f32 %fa42, %ft42, %fsc1, %fa42; fma.rn.f32 %fa43, %ft43, %fsc1, %fa43; fma.rn.f32 %fa44, %ft44, %fsc0, %fa44; fma.rn.f32 %fa45, %ft45, %fsc0, %fa45; fma.rn.f32 %fa46, %ft46, %fsc1, %fa46; fma.rn.f32 %fa47, %ft47, %fsc1, %fa47;
    fma.rn.f32 %fa48, %ft48, %fsc0, %fa48; fma.rn.f32 %fa49, %ft49, %fsc0, %fa49; fma.rn.f32 %fa50, %ft50, %fsc1, %fa50; fma.rn.f32 %fa51, %ft51, %fsc1, %fa51; fma.rn.f32 %fa52, %ft52, %fsc0, %fa52; fma.rn.f32 %fa53, %ft53, %fsc0, %fa53; fma.rn.f32 %fa54, %ft54, %fsc1, %fa54; fma.rn.f32 %fa55, %ft55, %fsc1, %fa55;
    fma.rn.f32 %fa56, %ft56, %fsc0, %fa56; fma.rn.f32 %fa57, %ft57, %fsc0, %fa57; fma.rn.f32 %fa58, %ft58, %fsc1, %fa58; fma.rn.f32 %fa59, %ft59, %fsc1, %fa59; fma.rn.f32 %fa60, %ft60, %fsc0, %fa60; fma.rn.f32 %fa61, %ft61, %fsc0, %fa61; fma.rn.f32 %fa62, %ft62, %fsc1, %fa62; fma.rn.f32 %fa63, %ft63, %fsc1, %fa63;
    add.u64 %rd_xs0, %rd_xs0, 16; add.u64 %rd_xs1, %rd_xs1, 16;
    add.u32 %r28, %r28, 1;
    add.u32 %r39, %r39, 1;
    setp.eq.u32 %p10, %r39, 3;
    selp.u32 %r39, 0, %r39, %p10;
    setp.lt.u32 %p2, %r28, %r15;
    @%p2 bra L_MD3F3_KB;
    // SMEM-coalesced 512B/row cache-streaming F32 epilogue (0-ULP vs direct F32 store)
    bar.sync 0;
    mov.u64 %rd10, s_dyn;
    mul.lo.u32 %r28, %r23, 528; shl.b32 %r29, %r5, 3; add.u32 %r28, %r28, %r29;
    cvt.u64.u32 %rd14, %r28; add.u64 %rd14, %rd10, %rd14;
    add.u64 %rd15, %rd14, 4224;
    @%p0 mul.rn.f32 %fx0, %fa0, %fwt0; @%p0 mul.rn.f32 %fx1, %fa1, %fwt0; @%p0 st.shared.v2.f32 [%rd14 +   0], {%fx0, %fx1};
    @%p1 mul.rn.f32 %fx2, %fa2, %fwt1; @%p1 mul.rn.f32 %fx3, %fa3, %fwt1; @%p1 st.shared.v2.f32 [%rd15 +   0], {%fx2, %fx3};
    @%p0 mul.rn.f32 %fx0, %fa4, %fwt0; @%p0 mul.rn.f32 %fx1, %fa5, %fwt0; @%p0 st.shared.v2.f32 [%rd14 +  32], {%fx0, %fx1};
    @%p1 mul.rn.f32 %fx2, %fa6, %fwt1; @%p1 mul.rn.f32 %fx3, %fa7, %fwt1; @%p1 st.shared.v2.f32 [%rd15 +  32], {%fx2, %fx3};
    @%p0 mul.rn.f32 %fx0, %fa8, %fwt0; @%p0 mul.rn.f32 %fx1, %fa9, %fwt0; @%p0 st.shared.v2.f32 [%rd14 +  64], {%fx0, %fx1};
    @%p1 mul.rn.f32 %fx2, %fa10, %fwt1; @%p1 mul.rn.f32 %fx3, %fa11, %fwt1; @%p1 st.shared.v2.f32 [%rd15 +  64], {%fx2, %fx3};
    @%p0 mul.rn.f32 %fx0, %fa12, %fwt0; @%p0 mul.rn.f32 %fx1, %fa13, %fwt0; @%p0 st.shared.v2.f32 [%rd14 +  96], {%fx0, %fx1};
    @%p1 mul.rn.f32 %fx2, %fa14, %fwt1; @%p1 mul.rn.f32 %fx3, %fa15, %fwt1; @%p1 st.shared.v2.f32 [%rd15 +  96], {%fx2, %fx3};
    @%p0 mul.rn.f32 %fx0, %fa16, %fwt0; @%p0 mul.rn.f32 %fx1, %fa17, %fwt0; @%p0 st.shared.v2.f32 [%rd14 + 128], {%fx0, %fx1};
    @%p1 mul.rn.f32 %fx2, %fa18, %fwt1; @%p1 mul.rn.f32 %fx3, %fa19, %fwt1; @%p1 st.shared.v2.f32 [%rd15 + 128], {%fx2, %fx3};
    @%p0 mul.rn.f32 %fx0, %fa20, %fwt0; @%p0 mul.rn.f32 %fx1, %fa21, %fwt0; @%p0 st.shared.v2.f32 [%rd14 + 160], {%fx0, %fx1};
    @%p1 mul.rn.f32 %fx2, %fa22, %fwt1; @%p1 mul.rn.f32 %fx3, %fa23, %fwt1; @%p1 st.shared.v2.f32 [%rd15 + 160], {%fx2, %fx3};
    @%p0 mul.rn.f32 %fx0, %fa24, %fwt0; @%p0 mul.rn.f32 %fx1, %fa25, %fwt0; @%p0 st.shared.v2.f32 [%rd14 + 192], {%fx0, %fx1};
    @%p1 mul.rn.f32 %fx2, %fa26, %fwt1; @%p1 mul.rn.f32 %fx3, %fa27, %fwt1; @%p1 st.shared.v2.f32 [%rd15 + 192], {%fx2, %fx3};
    @%p0 mul.rn.f32 %fx0, %fa28, %fwt0; @%p0 mul.rn.f32 %fx1, %fa29, %fwt0; @%p0 st.shared.v2.f32 [%rd14 + 224], {%fx0, %fx1};
    @%p1 mul.rn.f32 %fx2, %fa30, %fwt1; @%p1 mul.rn.f32 %fx3, %fa31, %fwt1; @%p1 st.shared.v2.f32 [%rd15 + 224], {%fx2, %fx3};
    @%p0 mul.rn.f32 %fx0, %fa32, %fwt0; @%p0 mul.rn.f32 %fx1, %fa33, %fwt0; @%p0 st.shared.v2.f32 [%rd14 + 256], {%fx0, %fx1};
    @%p1 mul.rn.f32 %fx2, %fa34, %fwt1; @%p1 mul.rn.f32 %fx3, %fa35, %fwt1; @%p1 st.shared.v2.f32 [%rd15 + 256], {%fx2, %fx3};
    @%p0 mul.rn.f32 %fx0, %fa36, %fwt0; @%p0 mul.rn.f32 %fx1, %fa37, %fwt0; @%p0 st.shared.v2.f32 [%rd14 + 288], {%fx0, %fx1};
    @%p1 mul.rn.f32 %fx2, %fa38, %fwt1; @%p1 mul.rn.f32 %fx3, %fa39, %fwt1; @%p1 st.shared.v2.f32 [%rd15 + 288], {%fx2, %fx3};
    @%p0 mul.rn.f32 %fx0, %fa40, %fwt0; @%p0 mul.rn.f32 %fx1, %fa41, %fwt0; @%p0 st.shared.v2.f32 [%rd14 + 320], {%fx0, %fx1};
    @%p1 mul.rn.f32 %fx2, %fa42, %fwt1; @%p1 mul.rn.f32 %fx3, %fa43, %fwt1; @%p1 st.shared.v2.f32 [%rd15 + 320], {%fx2, %fx3};
    @%p0 mul.rn.f32 %fx0, %fa44, %fwt0; @%p0 mul.rn.f32 %fx1, %fa45, %fwt0; @%p0 st.shared.v2.f32 [%rd14 + 352], {%fx0, %fx1};
    @%p1 mul.rn.f32 %fx2, %fa46, %fwt1; @%p1 mul.rn.f32 %fx3, %fa47, %fwt1; @%p1 st.shared.v2.f32 [%rd15 + 352], {%fx2, %fx3};
    @%p0 mul.rn.f32 %fx0, %fa48, %fwt0; @%p0 mul.rn.f32 %fx1, %fa49, %fwt0; @%p0 st.shared.v2.f32 [%rd14 + 384], {%fx0, %fx1};
    @%p1 mul.rn.f32 %fx2, %fa50, %fwt1; @%p1 mul.rn.f32 %fx3, %fa51, %fwt1; @%p1 st.shared.v2.f32 [%rd15 + 384], {%fx2, %fx3};
    @%p0 mul.rn.f32 %fx0, %fa52, %fwt0; @%p0 mul.rn.f32 %fx1, %fa53, %fwt0; @%p0 st.shared.v2.f32 [%rd14 + 416], {%fx0, %fx1};
    @%p1 mul.rn.f32 %fx2, %fa54, %fwt1; @%p1 mul.rn.f32 %fx3, %fa55, %fwt1; @%p1 st.shared.v2.f32 [%rd15 + 416], {%fx2, %fx3};
    @%p0 mul.rn.f32 %fx0, %fa56, %fwt0; @%p0 mul.rn.f32 %fx1, %fa57, %fwt0; @%p0 st.shared.v2.f32 [%rd14 + 448], {%fx0, %fx1};
    @%p1 mul.rn.f32 %fx2, %fa58, %fwt1; @%p1 mul.rn.f32 %fx3, %fa59, %fwt1; @%p1 st.shared.v2.f32 [%rd15 + 448], {%fx2, %fx3};
    @%p0 mul.rn.f32 %fx0, %fa60, %fwt0; @%p0 mul.rn.f32 %fx1, %fa61, %fwt0; @%p0 st.shared.v2.f32 [%rd14 + 480], {%fx0, %fx1};
    @%p1 mul.rn.f32 %fx2, %fa62, %fwt1; @%p1 mul.rn.f32 %fx3, %fa63, %fwt1; @%p1 st.shared.v2.f32 [%rd15 + 480], {%fx2, %fx3};
    bar.sync 0;
    griddepcontrol.launch_dependents;
    shr.u32 %r28, %r0, 5;
    and.b32 %r29, %r0, 31; shl.b32 %r30, %r29, 4;
    shl.b32 %r31, %r6, 2; add.u32 %r31, %r31, %r30; cvt.u64.u32 %rd16, %r31; add.u64 %rd16, %rd5, %rd16;
    mul.lo.u32 %r32, %r28, 528; add.u32 %r32, %r32, %r30; cvt.u64.u32 %rd17, %r32; add.u64 %rd17, %rd10, %rd17;
    mov.u32 %r33, %r28;
L_MD3F3_FLUSH:
    setp.ge.u32 %p2, %r33, %r37;
    @%p2 bra L_MD3F3_EXIT;
    cvt.u64.u32 %rd18, %r33; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd_stok, %rd18; ld.shared.u32 %r34, [%rd18];
    ld.shared.v4.u32 {%r35, %r36, %r38, %r39}, [%rd17];
    mul.wide.u32 %rd19, %r34, %r11; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd16, %rd19;
    st.global.cs.v4.u32 [%rd19], {%r35, %r36, %r38, %r39};
    add.u32 %r33, %r33, 4; add.u64 %rd17, %rd17, 2112;
    bra L_MD3F3_FLUSH;
L_MD3F3_EXIT:
    ret;
}

// ============================================================================
// 5. q4_wgmma_bf16_router_shared_gu_sk_4s_b32
//    Decode BF16 router + shared GU + fused b32 FP8 quantizer in idle CTAs.
//    0-ULP identical to q4_quant_f32_to_fp8_fine(sub=4); deletes 40 launches/step.
// ============================================================================
.visible .entry q4_wgmma_bf16_router_shared_gu_sk_4s_b32(
    .param .u64 p_x_bf16,
    .param .u64 p_x_f32,
    .param .u64 p_wg,
    .param .u64 p_wu,
    .param .u64 p_wr,
    .param .u64 p_ws,
    .param .u64 p_og,
    .param .u64 p_ou,
    .param .u64 p_or,
    .param .u64 p_os,
    .param .u64 p_xq,
    .param .u64 p_xs,
    .param .u32 p_M,
    .param .u32 p_sh_id,
    .param .u32 p_n_r,
    .param .u32 p_K,
    .param .u32 p_sk
)
{
    .reg .pred %p<10>, %px<4>;
    .reg .b16  %he<2>;
    .reg .b32  %pk0;
    .reg .u32  %r<48>;
    .reg .u64  %rd<24>, %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_w0, %rd_ws16;
    .reg .u64  %rd_da0, %rd_da1, %rd_da2, %rd_da3, %rd_db0, %rd_db1, %rd_db2, %rd_db3;
    .reg .u64  %rd_da, %rd_db, %rd_ta, %rd_tb;
    .reg .u64  %rd_sx0, %rd_sx1, %rd_sx2, %rd_sx3, %rd_sw0, %rd_sw1, %rd_sw2, %rd_sw3;
    .reg .u64  %rd_o0, %rd_o1, %rd_kbb, %rd_kbb0;
    .reg .f32  %fa<32>, %fx<8>;
    ld.param.u64 %rd0, [p_x_bf16];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r44, [p_sh_id];
    ld.param.u32 %r45, [p_n_r];
    ld.param.u32 %r12, [p_K];
    ld.param.u32 %r38, [p_sk];
    and.b32 %r35, %r38, 0xFFFF;    // sh_sk
    shr.u32 %r38, %r38, 16;        // router_sk (0 -> sh_sk)
    setp.eq.u32 %p0, %r38, 0;
    selp.u32 %r38, %r35, %r38, %p0;
    mov.u32 %r0, %tid.x;
    shr.u32 %r2, %r0, 5;
    and.b32 %r3, %r0, 31;
    shr.u32 %r4, %r3, 2;
    and.b32 %r5, %r3, 3;
    mov.u32 %r34, %ctaid.z;
    shr.u32 %r46, %r44, 6;         // sh_tiles = sh_id / 64 (8)
    shl.b32 %r47, %r46, 1;         // 2 * sh_tiles (16)
    shr.u32 %r22, %r45, 6;         // r_tiles = n_r / 64 (4)
    add.u32 %r23, %r47, %r22;      // total_wgmma_tiles (20)
    mov.u32 %r21, %ctaid.x;
    setp.gt.u32 %p0, %r21, %r23;
    @%p0 bra L_BR32_QUANT;
    setp.eq.u32 %p0, %r21, %r23;
    @%p0 bra L_BR32_SCALAR;
    setp.ge.u32 %p0, %r21, %r47;
    @%p0 bra L_BR32_RGO;
    setp.lt.u32 %p1, %r21, %r46;
    @%p1 bra L_BR32_SG;
    sub.u32 %r21, %r21, %r46;
    ld.param.u64 %rd2, [p_wu]; ld.param.u64 %rd4, [p_ou]; mov.u32 %r11, %r44;
    bra L_BR32_GO;
L_BR32_SG:
    ld.param.u64 %rd2, [p_wg]; ld.param.u64 %rd4, [p_og]; mov.u32 %r11, %r44;
    bra L_BR32_GO;
L_BR32_RGO:
    setp.ge.u32 %p0, %r34, %r38;
    @%p0 bra L_BR32_Q_EXIT;
    mov.u32 %r35, %r38;
    sub.u32 %r21, %r21, %r47;
    ld.param.u64 %rd2, [p_wr]; ld.param.u64 %rd4, [p_or]; mov.u32 %r11, %r45;
L_BR32_GO:
    shl.b32 %r6, %r21, 6;
    shr.u32 %r15, %r12, 6;
    div.u32 %r36, %r15, %r35;      // k_iters = (K/64) / sk (4 for K=2048, sk=8)
    mul.lo.u32 %r37, %r34, %r36;
    sub.u32 %r31, %r10, 1;
    min.u32 %r43, %r10, 64;
    and.b32 %r16, %r0, 7;
    shr.u32 %r17, %r0, 3;
    and.b32 %r18, %r17, 7; xor.b32 %r18, %r16, %r18;
    shl.b32 %r19, %r17, 7; shl.b32 %r18, %r18, 4; add.u32 %r19, %r19, %r18;
    shl.b32 %r20, %r16, 4; cvt.u64.u32 %rd6, %r20;
    setp.lt.u32 %px0, %r17, %r43;
    add.u32 %r21, %r17, 16; setp.lt.u32 %px1, %r21, %r43;
    add.u32 %r21, %r17, 32; setp.lt.u32 %px2, %r21, %r43;
    add.u32 %r21, %r17, 48; setp.lt.u32 %px3, %r21, %r43;
    mov.u32 %r21, %r17;     min.u32 %r21, %r21, %r31; mul.wide.u32 %rd_x0, %r21, %r12; shl.b64 %rd_x0, %rd_x0, 1; add.u64 %rd_x0, %rd_x0, %rd6; add.u64 %rd_x0, %rd0, %rd_x0;
    add.u32 %r21, %r17, 16; min.u32 %r21, %r21, %r31; mul.wide.u32 %rd_x1, %r21, %r12; shl.b64 %rd_x1, %rd_x1, 1; add.u64 %rd_x1, %rd_x1, %rd6; add.u64 %rd_x1, %rd0, %rd_x1;
    add.u32 %r21, %r17, 32; min.u32 %r21, %r21, %r31; mul.wide.u32 %rd_x2, %r21, %r12; shl.b64 %rd_x2, %rd_x2, 1; add.u64 %rd_x2, %rd_x2, %rd6; add.u64 %rd_x2, %rd0, %rd_x2;
    add.u32 %r21, %r17, 48; min.u32 %r21, %r21, %r31; mul.wide.u32 %rd_x3, %r21, %r12; shl.b64 %rd_x3, %rd_x3, 1; add.u64 %rd_x3, %rd_x3, %rd6; add.u64 %rd_x3, %rd0, %rd_x3;
    add.u32 %r22, %r6, %r17; mul.wide.u32 %rd_w0, %r22, %r12; shl.b64 %rd_w0, %rd_w0, 1; add.u64 %rd_w0, %rd_w0, %rd6; add.u64 %rd_w0, %rd2, %rd_w0;
    cvt.u64.u32 %rd_ws16, %r12; shl.b64 %rd_ws16, %rd_ws16, 5;
    shl.b32 %r23, %r2, 4; add.u32 %r23, %r23, %r4;
    add.u32 %r24, %r23, 8;
    setp.lt.u32 %p0, %r23, %r10;
    setp.lt.u32 %p1, %r24, %r10;
    min.u32 %r32, %r23, %r31;
    min.u32 %r33, %r24, %r31;
    mul.lo.u32 %r38, %r34, %r10;
    add.u32 %r39, %r38, %r32;
    add.u32 %r40, %r38, %r33;
    shl.b32 %r26, %r5, 1; add.u32 %r26, %r6, %r26;
    mul.wide.u32 %rd_o0, %r39, %r11; cvt.u64.u32 %rd9, %r26; add.u64 %rd_o0, %rd_o0, %rd9; shl.b64 %rd_o0, %rd_o0, 2; add.u64 %rd_o0, %rd4, %rd_o0;
    mul.wide.u32 %rd_o1, %r40, %r11; add.u64 %rd_o1, %rd_o1, %rd9; shl.b64 %rd_o1, %rd_o1, 2; add.u64 %rd_o1, %rd4, %rd_o1;
    cvt.u64.u32 %rd_kbb0, %r37; shl.b64 %rd_kbb0, %rd_kbb0, 7;
    // Dynamic SMEM: s_x[0..32768] (4 stages x 8KB), s_w[32768..65536] (4 stages x 8KB)
    mov.u64 %rd9, s_dyn; cvt.u64.u32 %rd10, %r19;
    add.u64 %rd_sx0, %rd9, %rd10; add.u64 %rd_sx1, %rd_sx0, 8192;
    add.u64 %rd_sx2, %rd_sx1, 8192; add.u64 %rd_sx3, %rd_sx2, 8192;
    and.b64 %rd_da0, %rd9, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;
    add.u64 %rd_da1, %rd_da0, 512; add.u64 %rd_da2, %rd_da0, 1024; add.u64 %rd_da3, %rd_da0, 1536;
    add.u64 %rd11, %rd9, 32768;
    add.u64 %rd_sw0, %rd11, %rd10; add.u64 %rd_sw1, %rd_sw0, 8192;
    add.u64 %rd_sw2, %rd_sw1, 8192; add.u64 %rd_sw3, %rd_sw2, 8192;
    and.b64 %rd_db0, %rd11, 0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000;
    add.u64 %rd_db1, %rd_db0, 512; add.u64 %rd_db2, %rd_db0, 1024; add.u64 %rd_db3, %rd_db0, 1536;
    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    mov.f32 %fa8, 0.0; mov.f32 %fa9, 0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0;
    mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;
    mov.f32 %fa16, 0.0; mov.f32 %fa17, 0.0; mov.f32 %fa18, 0.0; mov.f32 %fa19, 0.0;
    mov.f32 %fa20, 0.0; mov.f32 %fa21, 0.0; mov.f32 %fa22, 0.0; mov.f32 %fa23, 0.0;
    mov.f32 %fa24, 0.0; mov.f32 %fa25, 0.0; mov.f32 %fa26, 0.0; mov.f32 %fa27, 0.0;
    mov.f32 %fa28, 0.0; mov.f32 %fa29, 0.0; mov.f32 %fa30, 0.0; mov.f32 %fa31, 0.0;
    // Prologue Phase 1: prefetch up to 3 read-only W_bf16 K-blocks BEFORE griddepcontrol.wait
    mov.u64 %rd_kbb, %rd_kbb0;
    add.u64 %rd18, %rd_w0, %rd_kbb; cp.async.cg.shared.global [%rd_sw0 +    0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;   cp.async.cg.shared.global [%rd_sw0 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;   cp.async.cg.shared.global [%rd_sw0 + 4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;   cp.async.cg.shared.global [%rd_sw0 + 6144], [%rd18], 16;
    setp.gt.u32 %p6, %r36, 1;
    @!%p6 bra L_BR32_PRO_WCOMMIT;
    add.u64 %rd_kbb, %rd_kbb, 128;
    add.u64 %rd18, %rd_w0, %rd_kbb; cp.async.cg.shared.global [%rd_sw1 +    0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;   cp.async.cg.shared.global [%rd_sw1 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;   cp.async.cg.shared.global [%rd_sw1 + 4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;   cp.async.cg.shared.global [%rd_sw1 + 6144], [%rd18], 16;
    setp.gt.u32 %p6, %r36, 2;
    @!%p6 bra L_BR32_PRO_WCOMMIT;
    add.u64 %rd_kbb, %rd_kbb, 128;
    add.u64 %rd18, %rd_w0, %rd_kbb; cp.async.cg.shared.global [%rd_sw2 +    0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;   cp.async.cg.shared.global [%rd_sw2 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;   cp.async.cg.shared.global [%rd_sw2 + 4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;   cp.async.cg.shared.global [%rd_sw2 + 6144], [%rd18], 16;
L_BR32_PRO_WCOMMIT:
    cp.async.commit_group;
    // Prologue Phase 2: wait on predecessor, then prefetch up to 3 X_bf16 K-blocks
    griddepcontrol.wait;
    mov.u64 %rd_kbb, %rd_kbb0;
    @%px0 add.u64 %rd18, %rd_x0, %rd_kbb; @%px0 cp.async.cg.shared.global [%rd_sx0 +    0], [%rd18], 16;
    @%px1 add.u64 %rd18, %rd_x1, %rd_kbb; @%px1 cp.async.cg.shared.global [%rd_sx0 + 2048], [%rd18], 16;
    @%px2 add.u64 %rd18, %rd_x2, %rd_kbb; @%px2 cp.async.cg.shared.global [%rd_sx0 + 4096], [%rd18], 16;
    @%px3 add.u64 %rd18, %rd_x3, %rd_kbb; @%px3 cp.async.cg.shared.global [%rd_sx0 + 6144], [%rd18], 16;
    cp.async.commit_group;
    setp.gt.u32 %p6, %r36, 1;
    @!%p6 bra L_BR32_PW0;
    add.u64 %rd_kbb, %rd_kbb, 128;
    @%px0 add.u64 %rd18, %rd_x0, %rd_kbb; @%px0 cp.async.cg.shared.global [%rd_sx1 +    0], [%rd18], 16;
    @%px1 add.u64 %rd18, %rd_x1, %rd_kbb; @%px1 cp.async.cg.shared.global [%rd_sx1 + 2048], [%rd18], 16;
    @%px2 add.u64 %rd18, %rd_x2, %rd_kbb; @%px2 cp.async.cg.shared.global [%rd_sx1 + 4096], [%rd18], 16;
    @%px3 add.u64 %rd18, %rd_x3, %rd_kbb; @%px3 cp.async.cg.shared.global [%rd_sx1 + 6144], [%rd18], 16;
    cp.async.commit_group;
    setp.gt.u32 %p6, %r36, 2;
    @!%p6 bra L_BR32_PW1;
    add.u64 %rd_kbb, %rd_kbb, 128;
    @%px0 add.u64 %rd18, %rd_x0, %rd_kbb; @%px0 cp.async.cg.shared.global [%rd_sx2 +    0], [%rd18], 16;
    @%px1 add.u64 %rd18, %rd_x1, %rd_kbb; @%px1 cp.async.cg.shared.global [%rd_sx2 + 2048], [%rd18], 16;
    @%px2 add.u64 %rd18, %rd_x2, %rd_kbb; @%px2 cp.async.cg.shared.global [%rd_sx2 + 4096], [%rd18], 16;
    @%px3 add.u64 %rd18, %rd_x3, %rd_kbb; @%px3 cp.async.cg.shared.global [%rd_sx2 + 6144], [%rd18], 16;
    cp.async.commit_group;
    cp.async.wait_group 2; bra L_BR32_PWSYNC;
L_BR32_PW1:
    cp.async.wait_group 1; bra L_BR32_PWSYNC;
L_BR32_PW0:
    cp.async.wait_group 0;
L_BR32_PWSYNC:
    bar.sync 0;
    fence.proxy.async.shared::cta;
    mov.u32 %r28, 0;
L_BR32_KB:
    and.b32 %r30, %r28, 3;
    setp.eq.u32 %p7, %r30, 0; selp.u64 %rd_da, %rd_da0, %rd_da1, %p7; selp.u64 %rd_db, %rd_db0, %rd_db1, %p7;
    setp.eq.u32 %p7, %r30, 2; selp.u64 %rd_da, %rd_da2, %rd_da,  %p7; selp.u64 %rd_db, %rd_db2, %rd_db,  %p7;
    setp.eq.u32 %p7, %r30, 3; selp.u64 %rd_da, %rd_da3, %rd_da,  %p7; selp.u64 %rd_db, %rd_db3, %rd_db,  %p7;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7,%fa8,%fa9,%fa10,%fa11,%fa12,%fa13,%fa14,%fa15,%fa16,%fa17,%fa18,%fa19,%fa20,%fa21,%fa22,%fa23,%fa24,%fa25,%fa26,%fa27,%fa28,%fa29,%fa30,%fa31}, %rd_da, %rd_db, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7,%fa8,%fa9,%fa10,%fa11,%fa12,%fa13,%fa14,%fa15,%fa16,%fa17,%fa18,%fa19,%fa20,%fa21,%fa22,%fa23,%fa24,%fa25,%fa26,%fa27,%fa28,%fa29,%fa30,%fa31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7,%fa8,%fa9,%fa10,%fa11,%fa12,%fa13,%fa14,%fa15,%fa16,%fa17,%fa18,%fa19,%fa20,%fa21,%fa22,%fa23,%fa24,%fa25,%fa26,%fa27,%fa28,%fa29,%fa30,%fa31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7,%fa8,%fa9,%fa10,%fa11,%fa12,%fa13,%fa14,%fa15,%fa16,%fa17,%fa18,%fa19,%fa20,%fa21,%fa22,%fa23,%fa24,%fa25,%fa26,%fa27,%fa28,%fa29,%fa30,%fa31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    wgmma.commit_group.sync.aligned;
    add.u32 %r41, %r28, 3;
    setp.lt.u32 %p7, %r41, %r36;
    @!%p7 bra L_BR32_WAIT;
    and.b32 %r42, %r41, 3;
    setp.eq.u32 %p8, %r42, 0; selp.u64 %rd21, %rd_sx0, %rd_sx1, %p8; selp.u64 %rd22, %rd_sw0, %rd_sw1, %p8;
    setp.eq.u32 %p8, %r42, 2; selp.u64 %rd21, %rd_sx2, %rd21,   %p8; selp.u64 %rd22, %rd_sw2, %rd22,   %p8;
    setp.eq.u32 %p8, %r42, 3; selp.u64 %rd21, %rd_sx3, %rd21,   %p8; selp.u64 %rd22, %rd_sw3, %rd22,   %p8;
    add.u64 %rd_kbb, %rd_kbb, 128;
    add.u64 %rd18, %rd_w0, %rd_kbb; cp.async.cg.shared.global [%rd22 +    0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;   cp.async.cg.shared.global [%rd22 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;   cp.async.cg.shared.global [%rd22 + 4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;   cp.async.cg.shared.global [%rd22 + 6144], [%rd18], 16;
    @%px0 add.u64 %rd18, %rd_x0, %rd_kbb; @%px0 cp.async.cg.shared.global [%rd21 +    0], [%rd18], 16;
    @%px1 add.u64 %rd18, %rd_x1, %rd_kbb; @%px1 cp.async.cg.shared.global [%rd21 + 2048], [%rd18], 16;
    @%px2 add.u64 %rd18, %rd_x2, %rd_kbb; @%px2 cp.async.cg.shared.global [%rd21 + 4096], [%rd18], 16;
    @%px3 add.u64 %rd18, %rd_x3, %rd_kbb; @%px3 cp.async.cg.shared.global [%rd21 + 6144], [%rd18], 16;
    cp.async.commit_group;
L_BR32_WAIT:
    wgmma.wait_group.sync.aligned 0;
    add.u32 %r28, %r28, 1;
    setp.lt.u32 %p2, %r28, %r36;
    @!%p2 bra L_BR32_ST;
    sub.u32 %r41, %r36, %r28;
    setp.ge.u32 %p7, %r41, 3;
    @%p7 bra L_BR32_LW2;
    setp.eq.u32 %p7, %r41, 2;
    @%p7 bra L_BR32_LW1;
    cp.async.wait_group 0; bra L_BR32_LWSYNC;
L_BR32_LW1:
    cp.async.wait_group 1; bra L_BR32_LWSYNC;
L_BR32_LW2:
    cp.async.wait_group 2;
L_BR32_LWSYNC:
    bar.sync 0;
    fence.proxy.async.shared::cta;
    bra L_BR32_KB;
L_BR32_ST:
    griddepcontrol.launch_dependents;
    @%p0 st.global.v2.f32 [%rd_o0 +   0], {%fa0, %fa1}; @%p1 st.global.v2.f32 [%rd_o1 +   0], {%fa2, %fa3};
    @%p0 st.global.v2.f32 [%rd_o0 +  32], {%fa4, %fa5}; @%p1 st.global.v2.f32 [%rd_o1 +  32], {%fa6, %fa7};
    @%p0 st.global.v2.f32 [%rd_o0 +  64], {%fa8, %fa9}; @%p1 st.global.v2.f32 [%rd_o1 +  64], {%fa10, %fa11};
    @%p0 st.global.v2.f32 [%rd_o0 +  96], {%fa12, %fa13}; @%p1 st.global.v2.f32 [%rd_o1 +  96], {%fa14, %fa15};
    @%p0 st.global.v2.f32 [%rd_o0 + 128], {%fa16, %fa17}; @%p1 st.global.v2.f32 [%rd_o1 + 128], {%fa18, %fa19};
    @%p0 st.global.v2.f32 [%rd_o0 + 160], {%fa20, %fa21}; @%p1 st.global.v2.f32 [%rd_o1 + 160], {%fa22, %fa23};
    @%p0 st.global.v2.f32 [%rd_o0 + 192], {%fa24, %fa25}; @%p1 st.global.v2.f32 [%rd_o1 + 192], {%fa26, %fa27};
    @%p0 st.global.v2.f32 [%rd_o0 + 224], {%fa28, %fa29}; @%p1 st.global.v2.f32 [%rd_o1 + 224], {%fa30, %fa31};
    ret;
L_BR32_SCALAR:
    // 8 CTAs x 4 warps = 32 parallel warps (stride = sk*4), 1 warp per token, zero bar.sync
    ld.param.u64 %rd1, [p_x_f32];
    ld.param.u64 %rd2, [p_ws];
    ld.param.u64 %rd4, [p_os];
    griddepcontrol.wait;
    setp.eq.u64 %p0, %rd2, 0;
    @%p0 bra L_BR32_SC_EXIT;
    shl.b32 %r22, %r34, 2; add.u32 %r22, %r22, %r2; // m = ctaid.z*4 + warp
    shl.b32 %r27, %r35, 2;                          // m_stride = sk * 4
L_BR32_SC_M:
    setp.ge.u32 %p0, %r22, %r10;
    @%p0 bra L_BR32_SC_EXIT;
    mul.wide.u32 %rd6, %r22, %r12; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd1, %rd6;
    mov.f32 %fa0, 0.0;
    shl.b32 %r23, %r3, 2;          // k = lane * 4, step 128 (16 iters for K=2048)
L_BR32_SC_K:
    setp.ge.u32 %p1, %r23, %r12;
    @%p1 bra L_BR32_SC_RED;
    cvt.u64.u32 %rd7, %r23;
    shl.b64 %rd8, %rd7, 2; add.u64 %rd8, %rd6, %rd8;
    shl.b64 %rd9, %rd7, 1; add.u64 %rd9, %rd2, %rd9;
    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd8];
    ld.global.v2.u32 {%r24, %r25}, [%rd9];
    shl.b32 %r26, %r24, 16;         mov.b32 %fx4, %r26; fma.rn.f32 %fa0, %fx0, %fx4, %fa0;
    and.b32 %r26, %r24, 0xFFFF0000; mov.b32 %fx5, %r26; fma.rn.f32 %fa0, %fx1, %fx5, %fa0;
    shl.b32 %r26, %r25, 16;         mov.b32 %fx6, %r26; fma.rn.f32 %fa0, %fx2, %fx6, %fa0;
    and.b32 %r26, %r25, 0xFFFF0000; mov.b32 %fx7, %r26; fma.rn.f32 %fa0, %fx3, %fx7, %fa0;
    add.u32 %r23, %r23, 128;
    bra L_BR32_SC_K;
L_BR32_SC_RED:
    shfl.sync.bfly.b32 %fx0, %fa0, 16, 0x1f, 0xffffffff; add.rn.f32 %fa0, %fa0, %fx0;
    shfl.sync.bfly.b32 %fx0, %fa0,  8, 0x1f, 0xffffffff; add.rn.f32 %fa0, %fa0, %fx0;
    shfl.sync.bfly.b32 %fx0, %fa0,  4, 0x1f, 0xffffffff; add.rn.f32 %fa0, %fa0, %fx0;
    shfl.sync.bfly.b32 %fx0, %fa0,  2, 0x1f, 0xffffffff; add.rn.f32 %fa0, %fa0, %fx0;
    shfl.sync.bfly.b32 %fx0, %fa0,  1, 0x1f, 0xffffffff; add.rn.f32 %fa0, %fa0, %fx0;
    and.b32 %r29, %r3, 7; setp.eq.u32 %p2, %r29, 0;
    cvt.u64.u32 %rd10, %r22; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd4, %rd10;
    @%p2 st.global.f32 [%rd10], %fa0;
    add.u32 %r22, %r22, %r27;
    bra L_BR32_SC_M;
L_BR32_SC_EXIT:
    griddepcontrol.launch_dependents;
    ret;
L_BR32_QUANT:
    // Piggyback exact q4_quant_f32_to_fp8_b128 across 16 CTAs (ctaid.x in {21,22}, ctaid.z in 0..7)
    ld.param.u64 %rd1, [p_x_f32];
    ld.param.u64 %rd2, [p_xq];
    ld.param.u64 %rd4, [p_xs];
    griddepcontrol.wait;
    setp.eq.u64 %p0, %rd2, 0;
    @%p0 bra L_BR32_Q_EXIT;
    sub.u32 %r24, %r21, %r23; sub.u32 %r24, %r24, 1; // 0 or 1
    mul.lo.u32 %r25, %r24, %r35; add.u32 %r25, %r25, %r34; // kb = blk_hi * sk + ctaid.z (0..15)
    shr.u32 %r26, %r12, 7;                           // bk = K / 128
    setp.ge.u32 %p0, %r25, %r26;
    @%p0 bra L_BR32_Q_EXIT;
    shl.b32 %r27, %r25, 7; shl.b32 %r28, %r3, 2; add.u32 %r27, %r27, %r28; // kb*128 + lane*4
    and.b32 %r29, %r3, 7; setp.eq.u32 %p2, %r29, 0;
    mov.u32 %r22, %r2;                               // row = warp (0..3), step 4
L_BR32_Q_ROW:
    setp.ge.u32 %p1, %r22, %r10;
    @%p1 bra L_BR32_Q_EXIT;
    mul.wide.u32 %rd6, %r22, %r12; cvt.u64.u32 %rd7, %r27; add.u64 %rd6, %rd6, %rd7;
    shl.b64 %rd8, %rd6, 2; add.u64 %rd8, %rd1, %rd8;
    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd8];
    abs.f32 %fx4, %fx0; abs.f32 %fx5, %fx1; max.f32 %fx4, %fx4, %fx5;
    abs.f32 %fx5, %fx2; abs.f32 %fx6, %fx3; max.f32 %fx5, %fx5, %fx6;
    max.f32 %fx4, %fx4, %fx5;
    // Block-32 sub-warp max-abs (8 lanes x 4 elems = 32 elems, 0-ULP vs f_qf)
    shfl.sync.bfly.b32 %fx5, %fx4,  4, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4,  2, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4,  1, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    mul.rn.f32 %fx5, %fx4, 0f3B124925;
    setp.gt.f32 %p3, %fx4, 0f00000000;
    div.rn.f32 %fx6, 0f43E00000, %fx4;
    selp.f32 %fx6, %fx6, 0.0, %p3;
    mul.rn.f32 %fx0, %fx0, %fx6; mul.rn.f32 %fx1, %fx1, %fx6;
    mul.rn.f32 %fx2, %fx2, %fx6; mul.rn.f32 %fx3, %fx3, %fx6;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fx1, %fx0;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fx3, %fx2;
    mov.b32 %pk0, {%he0, %he1};
    add.u64 %rd9, %rd2, %rd6;
    st.global.b32 [%rd9], %pk0;
    shl.b32 %r30, %r26, 2;
    shl.b32 %r31, %r25, 2; shr.u32 %r29, %r3, 3; add.u32 %r31, %r31, %r29;
    mul.lo.u32 %r29, %r22, %r30; add.u32 %r29, %r29, %r31;
    cvt.u64.u32 %rd10, %r29; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd4, %rd10;
    @%p2 st.global.f32 [%rd10], %fx5;
    add.u32 %r22, %r22, 4;
    bra L_BR32_Q_ROW;
L_BR32_Q_EXIT:
    griddepcontrol.launch_dependents;
    ret;
}
"#;
