//! Hopper (`sm_90a`) 1-Warpgroup 3-Stage Decode SwiGLU-GU Kernel (`BN=64`, zero wave quantization).
//!
//! Separate PTX module so existing committed v3 PTX module hashes (`ptx_hopper_q38_tma.rs`,
//! `ptx_hopper_q38_fast.rs`, `ptx_hopper_wgmma.rs`, `ptx_v115_fast.rs`) remain byte-identical.
//!
//! Why this kernel exists:
//! - On Qwen3.8-27B (`I = 17,408`), `2wg_64x128` launches `17,408 / 128 = 136` CTAs on H200's
//!   `132` SMs: `128` SMs execute 1 CTA and `4` SMs execute 2 CTAs (a full second tail wave).
//! - `q_blocks_fp8_swiglu_gu_dec_1wg_64x64_3s` uses `1` warpgroup (`128` threads), `BN=64`, and a
//!   `3`-stage async `cp.async` pipeline (`72 KiB` dynamic SMEM -> `3` CTAs/SM = `396` resident
//!   slots on H200), launching `272` CTAs in a single wave and writing fused `F32` `SiLU(gate)*up`
//!   via coalesced `st.global.v2.f32` (followed by `q4_quant_f32_to_fp8_b128`).
//! - Uses the exact same `wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3` K-loop and exact
//!   same `.rn` SiLU arithmetic as `q_blocks_fp8_swiglu_gu_dec_2wg_64x128` -> 0-ULP batch-invariant
//!   across `B = 1..=64`.

pub const PTX_HOPPER_Q38_DEC: &str = r#"
.version 8.4
.target sm_90a
.address_size 64

.extern .shared .align 1024 .b8 s_dyn[];

.visible .entry q_blocks_fp8_swiglu_gu_dec_1wg_64x64_3s(
    .param .u64 p_xq, .param .u64 p_xs,
    .param .u64 p_wg, .param .u64 p_gs,
    .param .u64 p_wu, .param .u64 p_us,
    .param .u64 p_out,
    .param .u32 p_M, .param .u32 p_I, .param .u32 p_K
)
.maxntid 128, 1, 1
.minnctapersm 3
{
    .reg .pred %p<12>, %px<4>;
    .reg .u32 %r<44>;
    .reg .u64 %rd<32>, %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_wg0, %rd_wu0, %rd_ws16;
    .reg .u64 %rd_da0, %rd_dg0, %rd_du0, %rd_da, %rd_db, %rd_ta, %rd_tb;
    .reg .u64 %rd_sx0, %rd_swg0, %rd_swu0;
    .reg .u64 %rd_xs0, %rd_xs1, %rd_gs, %rd_us, %rd_kbb, %rd_cdesc, %rd_pfbo;
    .reg .f32 %fg<32>, %fu<32>, %ft<32>, %fxs0, %fxs1, %fgs, %fus, %fsc0, %fsc1, %f0;

    ld.param.u64 %rd0, [p_xq]; ld.param.u64 %rd1, [p_xs];
    ld.param.u64 %rd2, [p_wg]; ld.param.u64 %rd3, [p_gs];
    ld.param.u64 %rd4, [p_wu]; ld.param.u64 %rd5, [p_us];
    ld.param.u64 %rd6, [p_out];
    ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r2, %r0, 5; and.b32 %r3, %r0, 31; shr.u32 %r4, %r3, 2; and.b32 %r5, %r3, 3;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 6;
    mov.u32 %r7, %ctaid.y; shl.b32 %r7, %r7, 6;
    shr.u32 %r15, %r12, 7; sub.u32 %r31, %r10, 1;

    and.b32 %r16, %r0, 7; shr.u32 %r17, %r0, 3;
    and.b32 %r18, %r17, 7; xor.b32 %r18, %r16, %r18;
    shl.b32 %r19, %r17, 7; shl.b32 %r18, %r18, 4; add.u32 %r19, %r19, %r18;
    shl.b32 %r20, %r16, 4; cvt.u64.u32 %rd8, %r20;

    // 4 x 16-row X pointers (rows 0..63)
    add.u32 %r21, %r7, %r17; setp.lt.u32 %px0, %r21, %r10; min.u32 %r21, %r21, %r31; mul.wide.u32 %rd_x0, %r21, %r12; add.u64 %rd_x0, %rd_x0, %rd8; add.u64 %rd_x0, %rd0, %rd_x0;
    add.u32 %r21, %r7, %r17; add.u32 %r21, %r21, 16; setp.lt.u32 %px1, %r21, %r10; min.u32 %r21, %r21, %r31; mul.wide.u32 %rd_x1, %r21, %r12; add.u64 %rd_x1, %rd_x1, %rd8; add.u64 %rd_x1, %rd0, %rd_x1;
    add.u32 %r21, %r7, %r17; add.u32 %r21, %r21, 32; setp.lt.u32 %px2, %r21, %r10; min.u32 %r21, %r21, %r31; mul.wide.u32 %rd_x2, %r21, %r12; add.u64 %rd_x2, %rd_x2, %rd8; add.u64 %rd_x2, %rd0, %rd_x2;
    add.u32 %r21, %r7, %r17; add.u32 %r21, %r21, 48; setp.lt.u32 %px3, %r21, %r10; min.u32 %r21, %r21, %r31; mul.wide.u32 %rd_x3, %r21, %r12; add.u64 %rd_x3, %rd_x3, %rd8; add.u64 %rd_x3, %rd0, %rd_x3;

    // Wg and Wu pointers (64 columns per CTA)
    add.u32 %r22, %r6, %r17; mul.wide.u32 %rd9, %r22, %r12; add.u64 %rd9, %rd9, %rd8;
    add.u64 %rd_wg0, %rd2, %rd9; add.u64 %rd_wu0, %rd4, %rd9;
    cvt.u64.u32 %rd_ws16, %r12; shl.b64 %rd_ws16, %rd_ws16, 4;

    // Scale pointers (X scales per row, W scales per 128-col block -> %r6 >> 7)
    shl.b32 %r23, %r2, 4; add.u32 %r23, %r23, %r4; add.u32 %r23, %r7, %r23; add.u32 %r24, %r23, 8;
    setp.lt.u32 %p0, %r23, %r10; setp.lt.u32 %p1, %r24, %r10;
    min.u32 %r32, %r23, %r31; min.u32 %r33, %r24, %r31;
    mul.wide.u32 %rd_xs0, %r32, %r15; shl.b64 %rd_xs0, %rd_xs0, 2; add.u64 %rd_xs0, %rd1, %rd_xs0;
    mul.wide.u32 %rd_xs1, %r33, %r15; shl.b64 %rd_xs1, %rd_xs1, 2; add.u64 %rd_xs1, %rd1, %rd_xs1;
    shr.u32 %r25, %r6, 7; mul.wide.u32 %rd9, %r25, %r15; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd_gs, %rd3, %rd9; add.u64 %rd_us, %rd5, %rd9;

    // SMEM stage 0 pointers and base WGMMA descriptors (stage stride = 24576 B, desc stride = 1536)
    mov.u64 %rd10, s_dyn; cvt.u64.u32 %rd11, %r19;
    add.u64 %rd_sx0, %rd10, %rd11;
    and.b64 %rd_da0, %rd10, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;
    add.u64 %rd14, %rd10, 8192; add.u64 %rd_swg0, %rd14, %rd11;
    and.b64 %rd_dg0, %rd14, 0x3FFFF; shr.b64 %rd_dg0, %rd_dg0, 4; or.b64 %rd_dg0, %rd_dg0, 0x4000004000010000;
    add.u64 %rd15, %rd10, 16384; add.u64 %rd_swu0, %rd15, %rd11;
    and.b64 %rd_du0, %rd15, 0x3FFFF; shr.b64 %rd_du0, %rd_du0, 4; or.b64 %rd_du0, %rd_du0, 0x4000004000010000;

    mov.f32 %fg0, 0.0; mov.f32 %fu0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fg3, 0.0; mov.f32 %fu3, 0.0;
    mov.f32 %fg4, 0.0; mov.f32 %fu4, 0.0; mov.f32 %fg5, 0.0; mov.f32 %fu5, 0.0; mov.f32 %fg6, 0.0; mov.f32 %fu6, 0.0; mov.f32 %fg7, 0.0; mov.f32 %fu7, 0.0;
    mov.f32 %fg8, 0.0; mov.f32 %fu8, 0.0; mov.f32 %fg9, 0.0; mov.f32 %fu9, 0.0; mov.f32 %fg10, 0.0; mov.f32 %fu10, 0.0; mov.f32 %fg11, 0.0; mov.f32 %fu11, 0.0;
    mov.f32 %fg12, 0.0; mov.f32 %fu12, 0.0; mov.f32 %fg13, 0.0; mov.f32 %fu13, 0.0; mov.f32 %fg14, 0.0; mov.f32 %fu14, 0.0; mov.f32 %fg15, 0.0; mov.f32 %fu15, 0.0;
    mov.f32 %fg16, 0.0; mov.f32 %fu16, 0.0; mov.f32 %fg17, 0.0; mov.f32 %fu17, 0.0; mov.f32 %fg18, 0.0; mov.f32 %fu18, 0.0; mov.f32 %fg19, 0.0; mov.f32 %fu19, 0.0;
    mov.f32 %fg20, 0.0; mov.f32 %fu20, 0.0; mov.f32 %fg21, 0.0; mov.f32 %fu21, 0.0; mov.f32 %fg22, 0.0; mov.f32 %fu22, 0.0; mov.f32 %fg23, 0.0; mov.f32 %fu23, 0.0;
    mov.f32 %fg24, 0.0; mov.f32 %fu24, 0.0; mov.f32 %fg25, 0.0; mov.f32 %fu25, 0.0; mov.f32 %fg26, 0.0; mov.f32 %fu26, 0.0; mov.f32 %fg27, 0.0; mov.f32 %fu27, 0.0;
    mov.f32 %fg28, 0.0; mov.f32 %fu28, 0.0; mov.f32 %fg29, 0.0; mov.f32 %fu29, 0.0; mov.f32 %fg30, 0.0; mov.f32 %fu30, 0.0; mov.f32 %fg31, 0.0; mov.f32 %fu31, 0.0;

    // Prologue stage 0 (kb=0)
    @%px0 cp.async.cg.shared.global [%rd_sx0 +    0], [%rd_x0], 16;
    @%px1 cp.async.cg.shared.global [%rd_sx0 + 2048], [%rd_x1], 16;
    @%px2 cp.async.cg.shared.global [%rd_sx0 + 4096], [%rd_x2], 16;
    @%px3 cp.async.cg.shared.global [%rd_sx0 + 6144], [%rd_x3], 16;
    mov.u64 %rd18, %rd_wg0;         cp.async.cg.shared.global [%rd_swg0 +    0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_swg0 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_swg0 + 4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_swg0 + 6144], [%rd18], 16;
    mov.u64 %rd18, %rd_wu0;         cp.async.cg.shared.global [%rd_swu0 +    0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_swu0 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_swu0 + 4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_swu0 + 6144], [%rd18], 16;
    cp.async.commit_group;

    // Prologue stage 1 (kb=1, if num_kb > 1)
    setp.gt.u32 %p4, %r15, 1;
    @!%p4 bra L_SW1_LOOP_INIT;
    add.u64 %rd20, %rd_sx0, 24576; add.u64 %rd21, %rd_swg0, 24576; add.u64 %rd22, %rd_swu0, 24576;
    @%px0 add.u64 %rd18, %rd_x0, 128; @%px0 cp.async.cg.shared.global [%rd20 +    0], [%rd18], 16;
    @%px1 add.u64 %rd18, %rd_x1, 128; @%px1 cp.async.cg.shared.global [%rd20 + 2048], [%rd18], 16;
    @%px2 add.u64 %rd18, %rd_x2, 128; @%px2 cp.async.cg.shared.global [%rd20 + 4096], [%rd18], 16;
    @%px3 add.u64 %rd18, %rd_x3, 128; @%px3 cp.async.cg.shared.global [%rd20 + 6144], [%rd18], 16;
    add.u64 %rd18, %rd_wg0, 128;    cp.async.cg.shared.global [%rd21 +    0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd21 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd21 + 4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd21 + 6144], [%rd18], 16;
    add.u64 %rd18, %rd_wu0, 128;    cp.async.cg.shared.global [%rd22 +    0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 6144], [%rd18], 16;
    cp.async.commit_group;

L_SW1_LOOP_INIT:
    mov.u32 %r28, 0;
    mov.u64 %rd_cdesc, 0;
    mov.u64 %rd_pfbo, 49152;
    mov.u64 %rd_kbb, 256;

L_SW1_KB:
    add.u32 %r29, %r28, 1; setp.lt.u32 %p5, %r29, %r15;
    @%p5 cp.async.wait_group 1;
    @!%p5 cp.async.wait_group 0;
    bar.sync 0; fence.proxy.async.shared::cta;

    // Gate WGMMA on stage cur_s
    add.u64 %rd_da, %rd_da0, %rd_cdesc;
    add.u64 %rd_db, %rd_dg0, %rd_cdesc;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_da, %rd_db, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 1, 1, 1;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 1, 1, 1;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 1, 1, 1;
    wgmma.commit_group.sync.aligned;

    // Issue prefetch for kb + 2 into stage pf_s while Gate WGMMA executes
    add.u32 %r30, %r28, 2; setp.lt.u32 %p6, %r30, %r15;
    @!%p6 bra L_SW1_NOPF;
    add.u64 %rd20, %rd_sx0, %rd_pfbo; add.u64 %rd21, %rd_swg0, %rd_pfbo; add.u64 %rd22, %rd_swu0, %rd_pfbo;
    @%px0 add.u64 %rd18, %rd_x0, %rd_kbb; @%px0 cp.async.cg.shared.global [%rd20 +    0], [%rd18], 16;
    @%px1 add.u64 %rd18, %rd_x1, %rd_kbb; @%px1 cp.async.cg.shared.global [%rd20 + 2048], [%rd18], 16;
    @%px2 add.u64 %rd18, %rd_x2, %rd_kbb; @%px2 cp.async.cg.shared.global [%rd20 + 4096], [%rd18], 16;
    @%px3 add.u64 %rd18, %rd_x3, %rd_kbb; @%px3 cp.async.cg.shared.global [%rd20 + 6144], [%rd18], 16;
    add.u64 %rd18, %rd_wg0, %rd_kbb; cp.async.cg.shared.global [%rd21 +    0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;  cp.async.cg.shared.global [%rd21 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;  cp.async.cg.shared.global [%rd21 + 4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;  cp.async.cg.shared.global [%rd21 + 6144], [%rd18], 16;
    add.u64 %rd18, %rd_wu0, %rd_kbb; cp.async.cg.shared.global [%rd22 +    0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;  cp.async.cg.shared.global [%rd22 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;  cp.async.cg.shared.global [%rd22 + 4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;  cp.async.cg.shared.global [%rd22 + 6144], [%rd18], 16;
    cp.async.commit_group;
    add.u64 %rd_kbb, %rd_kbb, 128;
    add.u64 %rd_pfbo, %rd_pfbo, 24576;
    setp.eq.u64 %p7, %rd_pfbo, 73728;
    selp.u64 %rd_pfbo, 0, %rd_pfbo, %p7;
L_SW1_NOPF:
    ld.global.nc.f32 %fgs, [%rd_gs]; add.u64 %rd_gs, %rd_gs, 4;
    ld.global.nc.f32 %fus, [%rd_us]; add.u64 %rd_us, %rd_us, 4;
    mov.f32 %fxs0, 0.0; mov.f32 %fxs1, 0.0;
    @%p0 ld.global.nc.f32 %fxs0, [%rd_xs0]; add.u64 %rd_xs0, %rd_xs0, 4;
    @%p1 ld.global.nc.f32 %fxs1, [%rd_xs1]; add.u64 %rd_xs1, %rd_xs1, 4;
    mul.rn.f32 %fsc0, %fxs0, %fgs; mul.rn.f32 %fsc1, %fxs1, %fgs;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fg0, %ft0, %fsc0, %fg0; fma.rn.f32 %fg1, %ft1, %fsc0, %fg1; fma.rn.f32 %fg2, %ft2, %fsc1, %fg2; fma.rn.f32 %fg3, %ft3, %fsc1, %fg3;
    fma.rn.f32 %fg4, %ft4, %fsc0, %fg4; fma.rn.f32 %fg5, %ft5, %fsc0, %fg5; fma.rn.f32 %fg6, %ft6, %fsc1, %fg6; fma.rn.f32 %fg7, %ft7, %fsc1, %fg7;
    fma.rn.f32 %fg8, %ft8, %fsc0, %fg8; fma.rn.f32 %fg9, %ft9, %fsc0, %fg9; fma.rn.f32 %fg10, %ft10, %fsc1, %fg10; fma.rn.f32 %fg11, %ft11, %fsc1, %fg11;
    fma.rn.f32 %fg12, %ft12, %fsc0, %fg12; fma.rn.f32 %fg13, %ft13, %fsc0, %fg13; fma.rn.f32 %fg14, %ft14, %fsc1, %fg14; fma.rn.f32 %fg15, %ft15, %fsc1, %fg15;
    fma.rn.f32 %fg16, %ft16, %fsc0, %fg16; fma.rn.f32 %fg17, %ft17, %fsc0, %fg17; fma.rn.f32 %fg18, %ft18, %fsc1, %fg18; fma.rn.f32 %fg19, %ft19, %fsc1, %fg19;
    fma.rn.f32 %fg20, %ft20, %fsc0, %fg20; fma.rn.f32 %fg21, %ft21, %fsc0, %fg21; fma.rn.f32 %fg22, %ft22, %fsc1, %fg22; fma.rn.f32 %fg23, %ft23, %fsc1, %fg23;
    fma.rn.f32 %fg24, %ft24, %fsc0, %fg24; fma.rn.f32 %fg25, %ft25, %fsc0, %fg25; fma.rn.f32 %fg26, %ft26, %fsc1, %fg26; fma.rn.f32 %fg27, %ft27, %fsc1, %fg27;
    fma.rn.f32 %fg28, %ft28, %fsc0, %fg28; fma.rn.f32 %fg29, %ft29, %fsc0, %fg29; fma.rn.f32 %fg30, %ft30, %fsc1, %fg30; fma.rn.f32 %fg31, %ft31, %fsc1, %fg31;

    // Up WGMMA on stage cur_s
    add.u64 %rd_db, %rd_du0, %rd_cdesc;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_da, %rd_db, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 1, 1, 1;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 1, 1, 1;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 1, 1, 1;
    wgmma.commit_group.sync.aligned;
    mul.rn.f32 %fsc0, %fxs0, %fus; mul.rn.f32 %fsc1, %fxs1, %fus;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fu0, %ft0, %fsc0, %fu0; fma.rn.f32 %fu1, %ft1, %fsc0, %fu1; fma.rn.f32 %fu2, %ft2, %fsc1, %fu2; fma.rn.f32 %fu3, %ft3, %fsc1, %fu3;
    fma.rn.f32 %fu4, %ft4, %fsc0, %fu4; fma.rn.f32 %fu5, %ft5, %fsc0, %fu5; fma.rn.f32 %fu6, %ft6, %fsc1, %fu6; fma.rn.f32 %fu7, %ft7, %fsc1, %fu7;
    fma.rn.f32 %fu8, %ft8, %fsc0, %fu8; fma.rn.f32 %fu9, %ft9, %fsc0, %fu9; fma.rn.f32 %fu10, %ft10, %fsc1, %fu10; fma.rn.f32 %fu11, %ft11, %fsc1, %fu11;
    fma.rn.f32 %fu12, %ft12, %fsc0, %fu12; fma.rn.f32 %fu13, %ft13, %fsc0, %fu13; fma.rn.f32 %fu14, %ft14, %fsc1, %fu14; fma.rn.f32 %fu15, %ft15, %fsc1, %fu15;
    fma.rn.f32 %fu16, %ft16, %fsc0, %fu16; fma.rn.f32 %fu17, %ft17, %fsc0, %fu17; fma.rn.f32 %fu18, %ft18, %fsc1, %fu18; fma.rn.f32 %fu19, %ft19, %fsc1, %fu19;
    fma.rn.f32 %fu20, %ft20, %fsc0, %fu20; fma.rn.f32 %fu21, %ft21, %fsc0, %fu21; fma.rn.f32 %fu22, %ft22, %fsc1, %fu22; fma.rn.f32 %fu23, %ft23, %fsc1, %fu23;
    fma.rn.f32 %fu24, %ft24, %fsc0, %fu24; fma.rn.f32 %fu25, %ft25, %fsc0, %fu25; fma.rn.f32 %fu26, %ft26, %fsc1, %fu26; fma.rn.f32 %fu27, %ft27, %fsc1, %fu27;
    fma.rn.f32 %fu28, %ft28, %fsc0, %fu28; fma.rn.f32 %fu29, %ft29, %fsc0, %fu29; fma.rn.f32 %fu30, %ft30, %fsc1, %fu30; fma.rn.f32 %fu31, %ft31, %fsc1, %fu31;

    add.u32 %r28, %r28, 1;
    add.u64 %rd_cdesc, %rd_cdesc, 1536;
    setp.eq.u64 %p8, %rd_cdesc, 4608;
    selp.u64 %rd_cdesc, 0, %rd_cdesc, %p8;
    setp.lt.u32 %p2, %r28, %r15;
    @%p2 bra L_SW1_KB;

    // Fused SiLU(gate) * up epilogue (identical FP32 .rn ops to 2wg_64x128)
    mul.rn.f32 %f0, %fg0,  0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg0,  %fg0,  %f0; mul.rn.f32 %fg0,  %fg0,  %fu0;
    mul.rn.f32 %f0, %fg1,  0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg1,  %fg1,  %f0; mul.rn.f32 %fg1,  %fg1,  %fu1;
    mul.rn.f32 %f0, %fg2,  0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg2,  %fg2,  %f0; mul.rn.f32 %fg2,  %fg2,  %fu2;
    mul.rn.f32 %f0, %fg3,  0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg3,  %fg3,  %f0; mul.rn.f32 %fg3,  %fg3,  %fu3;
    mul.rn.f32 %f0, %fg4,  0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg4,  %fg4,  %f0; mul.rn.f32 %fg4,  %fg4,  %fu4;
    mul.rn.f32 %f0, %fg5,  0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg5,  %fg5,  %f0; mul.rn.f32 %fg5,  %fg5,  %fu5;
    mul.rn.f32 %f0, %fg6,  0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg6,  %fg6,  %f0; mul.rn.f32 %fg6,  %fg6,  %fu6;
    mul.rn.f32 %f0, %fg7,  0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg7,  %fg7,  %f0; mul.rn.f32 %fg7,  %fg7,  %fu7;
    mul.rn.f32 %f0, %fg8,  0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg8,  %fg8,  %f0; mul.rn.f32 %fg8,  %fg8,  %fu8;
    mul.rn.f32 %f0, %fg9,  0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg9,  %fg9,  %f0; mul.rn.f32 %fg9,  %fg9,  %fu9;
    mul.rn.f32 %f0, %fg10, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg10, %fg10, %f0; mul.rn.f32 %fg10, %fg10, %fu10;
    mul.rn.f32 %f0, %fg11, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg11, %fg11, %f0; mul.rn.f32 %fg11, %fg11, %fu11;
    mul.rn.f32 %f0, %fg12, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg12, %fg12, %f0; mul.rn.f32 %fg12, %fg12, %fu12;
    mul.rn.f32 %f0, %fg13, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg13, %fg13, %f0; mul.rn.f32 %fg13, %fg13, %fu13;
    mul.rn.f32 %f0, %fg14, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg14, %fg14, %f0; mul.rn.f32 %fg14, %fg14, %fu14;
    mul.rn.f32 %f0, %fg15, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg15, %fg15, %f0; mul.rn.f32 %fg15, %fg15, %fu15;
    mul.rn.f32 %f0, %fg16, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg16, %fg16, %f0; mul.rn.f32 %fg16, %fg16, %fu16;
    mul.rn.f32 %f0, %fg17, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg17, %fg17, %f0; mul.rn.f32 %fg17, %fg17, %fu17;
    mul.rn.f32 %f0, %fg18, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg18, %fg18, %f0; mul.rn.f32 %fg18, %fg18, %fu18;
    mul.rn.f32 %f0, %fg19, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg19, %fg19, %f0; mul.rn.f32 %fg19, %fg19, %fu19;
    mul.rn.f32 %f0, %fg20, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg20, %fg20, %f0; mul.rn.f32 %fg20, %fg20, %fu20;
    mul.rn.f32 %f0, %fg21, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg21, %fg21, %f0; mul.rn.f32 %fg21, %fg21, %fu21;
    mul.rn.f32 %f0, %fg22, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg22, %fg22, %f0; mul.rn.f32 %fg22, %fg22, %fu22;
    mul.rn.f32 %f0, %fg23, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg23, %fg23, %f0; mul.rn.f32 %fg23, %fg23, %fu23;
    mul.rn.f32 %f0, %fg24, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg24, %fg24, %f0; mul.rn.f32 %fg24, %fg24, %fu24;
    mul.rn.f32 %f0, %fg25, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg25, %fg25, %f0; mul.rn.f32 %fg25, %fg25, %fu25;
    mul.rn.f32 %f0, %fg26, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg26, %fg26, %f0; mul.rn.f32 %fg26, %fg26, %fu26;
    mul.rn.f32 %f0, %fg27, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg27, %fg27, %f0; mul.rn.f32 %fg27, %fg27, %fu27;
    mul.rn.f32 %f0, %fg28, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg28, %fg28, %f0; mul.rn.f32 %fg28, %fg28, %fu28;
    mul.rn.f32 %f0, %fg29, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg29, %fg29, %f0; mul.rn.f32 %fg29, %fg29, %fu29;
    mul.rn.f32 %f0, %fg30, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg30, %fg30, %f0; mul.rn.f32 %fg30, %fg30, %fu30;
    mul.rn.f32 %f0, %fg31, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg31, %fg31, %f0; mul.rn.f32 %fg31, %fg31, %fu31;

    // Coalesced v2.f32 global writes (zero epilogue SMEM, zero sync)
    shl.b32 %r26, %r5, 1; add.u32 %r26, %r6, %r26; cvt.u64.u32 %rd17, %r26;
    @!%p0 bra L_SW1_ROW1;
    mul.wide.u32 %rd18, %r23, %r11; add.u64 %rd18, %rd18, %rd17; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd6, %rd18;
    st.global.v2.f32 [%rd18 +   0], {%fg0,  %fg1};
    st.global.v2.f32 [%rd18 +  32], {%fg4,  %fg5};
    st.global.v2.f32 [%rd18 +  64], {%fg8,  %fg9};
    st.global.v2.f32 [%rd18 +  96], {%fg12, %fg13};
    st.global.v2.f32 [%rd18 + 128], {%fg16, %fg17};
    st.global.v2.f32 [%rd18 + 160], {%fg20, %fg21};
    st.global.v2.f32 [%rd18 + 192], {%fg24, %fg25};
    st.global.v2.f32 [%rd18 + 224], {%fg28, %fg29};
L_SW1_ROW1:
    @!%p1 bra L_SW1_END;
    mul.wide.u32 %rd19, %r24, %r11; add.u64 %rd19, %rd19, %rd17; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd6, %rd19;
    st.global.v2.f32 [%rd19 +   0], {%fg2,  %fg3};
    st.global.v2.f32 [%rd19 +  32], {%fg6,  %fg7};
    st.global.v2.f32 [%rd19 +  64], {%fg10, %fg11};
    st.global.v2.f32 [%rd19 +  96], {%fg14, %fg15};
    st.global.v2.f32 [%rd19 + 128], {%fg18, %fg19};
    st.global.v2.f32 [%rd19 + 160], {%fg22, %fg23};
    st.global.v2.f32 [%rd19 + 192], {%fg26, %fg27};
    st.global.v2.f32 [%rd19 + 224], {%fg30, %fg31};
L_SW1_END:
    ret;
}

// 2. q_blocks_fp8_gemm_decode_2wg_64x128_sk_3s
//    2-WG (256t) 3-stage 72KiB Split-K Decode FP8 GEMM (X as A=m64, W as B=n64 per WG -> BN=128).
//    Halves X L2 traffic at B=64 (fits 44.5 MB <= 50 MB H200 L2) and replaces scalar transposed
//    writes with coalesced st.global.v2.f32 into p_part[sk, M, N]. 0-ULP BI across B=1..=64.
.visible .entry q_blocks_fp8_gemm_decode_2wg_64x128_sk_3s(
    .param .u64 p_xq, .param .u64 p_xs,
    .param .u64 p_w,  .param .u64 p_ws,
    .param .u64 p_part,
    .param .u32 p_M, .param .u32 p_N, .param .u32 p_K, .param .u32 p_sk
)
.maxntid 256, 1, 1
.minnctapersm 2
{
    .reg .pred %p<12>, %px0, %px1;
    .reg .u32 %r<46>;
    .reg .u64 %rd<32>, %rd_x0, %rd_x1, %rd_w0, %rd_ws16;
    .reg .u64 %rd_da0, %rd_db0, %rd_da, %rd_db, %rd_ta, %rd_tb;
    .reg .u64 %rd_sx0, %rd_sw0, %rd_xs0, %rd_xs1, %rd_ws, %rd_kbb, %rd_cdesc, %rd_pfbo;
    .reg .f32 %fa<32>, %ft<32>, %fxs0, %fxs1, %fws, %fsc0, %fsc1;

    ld.param.u64 %rd0, [p_xq]; ld.param.u64 %rd1, [p_xs];
    ld.param.u64 %rd2, [p_w];  ld.param.u64 %rd3, [p_ws];
    ld.param.u64 %rd4, [p_part];
    ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K]; ld.param.u32 %r36, [p_sk];

    mov.u32 %r35, %tid.x; shr.u32 %r37, %r35, 7; and.b32 %r0, %r35, 127;
    shr.u32 %r2, %r0, 5; and.b32 %r3, %r0, 31; shr.u32 %r4, %r3, 2; and.b32 %r5, %r3, 3;

    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 7;
    shl.b32 %r41, %r37, 6; add.u32 %r8, %r6, %r41;
    mov.u32 %r7, %ctaid.y; shl.b32 %r7, %r7, 6;
    mov.u32 %r33, %ctaid.z;

    shr.u32 %r15, %r12, 7;
    div.u32 %r38, %r15, %r36;
    rem.u32 %r44, %r15, %r36;
    mul.lo.u32 %r39, %r33, %r38;
    min.u32 %r45, %r33, %r44;
    add.u32 %r39, %r39, %r45;
    setp.lt.u32 %p9, %r33, %r44;
    @%p9 add.u32 %r38, %r38, 1;
    sub.u32 %r31, %r10, 1;

    and.b32 %r16, %r0, 7; shr.u32 %r17, %r0, 3;
    and.b32 %r18, %r17, 7; xor.b32 %r18, %r16, %r18;
    shl.b32 %r19, %r17, 7; shl.b32 %r18, %r18, 4; add.u32 %r19, %r19, %r18;
    shl.b32 %r20, %r16, 4; cvt.u64.u32 %rd8, %r20;

    // Initial K byte offset for kb_start
    cvt.u64.u32 %rd5, %r39; shl.b64 %rd5, %rd5, 7;
    add.u64 %rd8, %rd8, %rd5;

    // 2 WGs cooperatively load 64 rows of X (WG0: 0..31, WG1: 32..63)
    shl.b32 %r40, %r37, 5;
    add.u32 %r21, %r7, %r40; add.u32 %r21, %r21, %r17; setp.lt.u32 %px0, %r21, %r10; min.u32 %r21, %r21, %r31; mul.wide.u32 %rd_x0, %r21, %r12; add.u64 %rd_x0, %rd_x0, %rd8; add.u64 %rd_x0, %rd0, %rd_x0;
    add.u32 %r21, %r7, %r40; add.u32 %r21, %r21, %r17; add.u32 %r21, %r21, 16; setp.lt.u32 %px1, %r21, %r10; min.u32 %r21, %r21, %r31; mul.wide.u32 %rd_x1, %r21, %r12; add.u64 %rd_x1, %rd_x1, %rd8; add.u64 %rd_x1, %rd0, %rd_x1;

    // Each WG loads its own 64 rows of W (4 x 16 rows)
    add.u32 %r22, %r8, %r17; mul.wide.u32 %rd9, %r22, %r12; add.u64 %rd9, %rd9, %rd8;
    add.u64 %rd_w0, %rd2, %rd9;
    cvt.u64.u32 %rd_ws16, %r12; shl.b64 %rd_ws16, %rd_ws16, 4;

    // Scale pointers starting at kb_start
    shl.b32 %r23, %r2, 4; add.u32 %r23, %r23, %r4; add.u32 %r23, %r7, %r23; add.u32 %r24, %r23, 8;
    setp.lt.u32 %p0, %r23, %r10; setp.lt.u32 %p1, %r24, %r10;
    min.u32 %r32, %r23, %r31; min.u32 %r34, %r24, %r31;
    cvt.u64.u32 %rd6, %r39;
    mul.wide.u32 %rd_xs0, %r32, %r15; add.u64 %rd_xs0, %rd_xs0, %rd6; shl.b64 %rd_xs0, %rd_xs0, 2; add.u64 %rd_xs0, %rd1, %rd_xs0;
    mul.wide.u32 %rd_xs1, %r34, %r15; add.u64 %rd_xs1, %rd_xs1, %rd6; shl.b64 %rd_xs1, %rd_xs1, 2; add.u64 %rd_xs1, %rd1, %rd_xs1;
    shr.u32 %r25, %r6, 7; mul.wide.u32 %rd_ws, %r25, %r15; add.u64 %rd_ws, %rd_ws, %rd6; shl.b64 %rd_ws, %rd_ws, 2; add.u64 %rd_ws, %rd3, %rd_ws;

    // SMEM stage 0 pointers and base descriptors (stage stride = 24576 B, desc stride = 1536)
    mov.u64 %rd10, s_dyn; cvt.u64.u32 %rd11, %r19;
    shl.b32 %r42, %r37, 12; cvt.u64.u32 %rd12, %r42;
    shl.b32 %r43, %r37, 13; cvt.u64.u32 %rd13, %r43;
    add.u64 %rd_sx0, %rd10, %rd12; add.u64 %rd_sx0, %rd_sx0, %rd11;
    and.b64 %rd_da0, %rd10, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;
    add.u64 %rd14, %rd10, 8192; add.u64 %rd14, %rd14, %rd13; add.u64 %rd_sw0, %rd14, %rd11;
    and.b64 %rd_db0, %rd14, 0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000;

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    mov.f32 %fa8, 0.0; mov.f32 %fa9, 0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0;
    mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;
    mov.f32 %fa16, 0.0; mov.f32 %fa17, 0.0; mov.f32 %fa18, 0.0; mov.f32 %fa19, 0.0;
    mov.f32 %fa20, 0.0; mov.f32 %fa21, 0.0; mov.f32 %fa22, 0.0; mov.f32 %fa23, 0.0;
    mov.f32 %fa24, 0.0; mov.f32 %fa25, 0.0; mov.f32 %fa26, 0.0; mov.f32 %fa27, 0.0;
    mov.f32 %fa28, 0.0; mov.f32 %fa29, 0.0; mov.f32 %fa30, 0.0; mov.f32 %fa31, 0.0;

    // Prologue stage 0 (local kb = 0)
    @%px0 cp.async.cg.shared.global [%rd_sx0 +    0], [%rd_x0], 16;
    @%px1 cp.async.cg.shared.global [%rd_sx0 + 2048], [%rd_x1], 16;
    mov.u64 %rd18, %rd_w0;          cp.async.cg.shared.global [%rd_sw0 +    0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 6144], [%rd18], 16;
    cp.async.commit_group;

    // Prologue stage 1 (local kb = 1, if bk_per_sk > 1)
    setp.gt.u32 %p4, %r38, 1;
    @!%p4 bra L_SK2_INIT;
    add.u64 %rd20, %rd_sx0, 24576; add.u64 %rd21, %rd_sw0, 24576;
    @%px0 add.u64 %rd18, %rd_x0, 128; @%px0 cp.async.cg.shared.global [%rd20 +    0], [%rd18], 16;
    @%px1 add.u64 %rd18, %rd_x1, 128; @%px1 cp.async.cg.shared.global [%rd20 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd_w0, 128;     cp.async.cg.shared.global [%rd21 +    0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd21 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd21 + 4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd21 + 6144], [%rd18], 16;
    cp.async.commit_group;

L_SK2_INIT:
    mov.u32 %r28, 0;
    mov.u64 %rd_cdesc, 0;
    mov.u64 %rd_pfbo, 49152;
    mov.u64 %rd_kbb, 256;

L_SK2_KB:
    add.u32 %r29, %r28, 1; setp.lt.u32 %p5, %r29, %r38;
    @%p5 cp.async.wait_group 1;
    @!%p5 cp.async.wait_group 0;
    bar.sync 0; fence.proxy.async.shared::cta;

    add.u64 %rd_da, %rd_da0, %rd_cdesc;
    add.u64 %rd_db, %rd_db0, %rd_cdesc;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_da, %rd_db, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 1, 1, 1;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 1, 1, 1;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 1, 1, 1;
    wgmma.commit_group.sync.aligned;

    add.u32 %r30, %r28, 2; setp.lt.u32 %p6, %r30, %r38;
    @!%p6 bra L_SK2_NOPF;
    add.u64 %rd20, %rd_sx0, %rd_pfbo; add.u64 %rd21, %rd_sw0, %rd_pfbo;
    @%px0 add.u64 %rd18, %rd_x0, %rd_kbb; @%px0 cp.async.cg.shared.global [%rd20 +    0], [%rd18], 16;
    @%px1 add.u64 %rd18, %rd_x1, %rd_kbb; @%px1 cp.async.cg.shared.global [%rd20 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd_w0, %rd_kbb; cp.async.cg.shared.global [%rd21 +    0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd21 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd21 + 4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd21 + 6144], [%rd18], 16;
    cp.async.commit_group;
    add.u64 %rd_kbb, %rd_kbb, 128;
    add.u64 %rd_pfbo, %rd_pfbo, 24576;
    setp.eq.u64 %p7, %rd_pfbo, 73728;
    selp.u64 %rd_pfbo, 0, %rd_pfbo, %p7;
L_SK2_NOPF:
    ld.global.nc.f32 %fws, [%rd_ws]; add.u64 %rd_ws, %rd_ws, 4;
    mov.f32 %fxs0, 0.0; mov.f32 %fxs1, 0.0;
    @%p0 ld.global.nc.f32 %fxs0, [%rd_xs0]; add.u64 %rd_xs0, %rd_xs0, 4;
    @%p1 ld.global.nc.f32 %fxs1, [%rd_xs1]; add.u64 %rd_xs1, %rd_xs1, 4;
    mul.rn.f32 %fsc0, %fxs0, %fws; mul.rn.f32 %fsc1, %fxs1, %fws;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fa0,  %ft0,  %fsc0, %fa0;  fma.rn.f32 %fa1,  %ft1,  %fsc0, %fa1;  fma.rn.f32 %fa2,  %ft2,  %fsc1, %fa2;  fma.rn.f32 %fa3,  %ft3,  %fsc1, %fa3;
    fma.rn.f32 %fa4,  %ft4,  %fsc0, %fa4;  fma.rn.f32 %fa5,  %ft5,  %fsc0, %fa5;  fma.rn.f32 %fa6,  %ft6,  %fsc1, %fa6;  fma.rn.f32 %fa7,  %ft7,  %fsc1, %fa7;
    fma.rn.f32 %fa8,  %ft8,  %fsc0, %fa8;  fma.rn.f32 %fa9,  %ft9,  %fsc0, %fa9;  fma.rn.f32 %fa10, %ft10, %fsc1, %fa10; fma.rn.f32 %fa11, %ft11, %fsc1, %fa11;
    fma.rn.f32 %fa12, %ft12, %fsc0, %fa12; fma.rn.f32 %fa13, %ft13, %fsc0, %fa13; fma.rn.f32 %fa14, %ft14, %fsc1, %fa14; fma.rn.f32 %fa15, %ft15, %fsc1, %fa15;
    fma.rn.f32 %fa16, %ft16, %fsc0, %fa16; fma.rn.f32 %fa17, %ft17, %fsc0, %fa17; fma.rn.f32 %fa18, %ft18, %fsc1, %fa18; fma.rn.f32 %fa19, %ft19, %fsc1, %fa19;
    fma.rn.f32 %fa20, %ft20, %fsc0, %fa20; fma.rn.f32 %fa21, %ft21, %fsc0, %fa21; fma.rn.f32 %fa22, %ft22, %fsc1, %fa22; fma.rn.f32 %fa23, %ft23, %fsc1, %fa23;
    fma.rn.f32 %fa24, %ft24, %fsc0, %fa24; fma.rn.f32 %fa25, %ft25, %fsc0, %fa25; fma.rn.f32 %fa26, %ft26, %fsc1, %fa26; fma.rn.f32 %fa27, %ft27, %fsc1, %fa27;
    fma.rn.f32 %fa28, %ft28, %fsc0, %fa28; fma.rn.f32 %fa29, %ft29, %fsc0, %fa29; fma.rn.f32 %fa30, %ft30, %fsc1, %fa30; fma.rn.f32 %fa31, %ft31, %fsc1, %fa31;

    add.u32 %r28, %r28, 1;
    add.u64 %rd_cdesc, %rd_cdesc, 1536;
    setp.eq.u64 %p8, %rd_cdesc, 4608;
    selp.u64 %rd_cdesc, 0, %rd_cdesc, %p8;
    setp.lt.u32 %p2, %r28, %r38;
    @%p2 bra L_SK2_KB;

    // Coalesced v2.f32 writes into p_part[sk_id, row, col]
    mul.lo.u32 %r44, %r33, %r10;
    shl.b32 %r26, %r5, 1; add.u32 %r26, %r8, %r26; cvt.u64.u32 %rd17, %r26;
    @!%p0 bra L_SK2_ROW1;
    add.u32 %r45, %r44, %r23;
    mul.wide.u32 %rd18, %r45, %r11; add.u64 %rd18, %rd18, %rd17; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd4, %rd18;
    st.global.v2.f32 [%rd18 +   0], {%fa0,  %fa1};
    st.global.v2.f32 [%rd18 +  32], {%fa4,  %fa5};
    st.global.v2.f32 [%rd18 +  64], {%fa8,  %fa9};
    st.global.v2.f32 [%rd18 +  96], {%fa12, %fa13};
    st.global.v2.f32 [%rd18 + 128], {%fa16, %fa17};
    st.global.v2.f32 [%rd18 + 160], {%fa20, %fa21};
    st.global.v2.f32 [%rd18 + 192], {%fa24, %fa25};
    st.global.v2.f32 [%rd18 + 224], {%fa28, %fa29};
L_SK2_ROW1:
    @!%p1 bra L_SK2_END;
    add.u32 %r45, %r44, %r24;
    mul.wide.u32 %rd19, %r45, %r11; add.u64 %rd19, %rd19, %rd17; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;
    st.global.v2.f32 [%rd19 +   0], {%fa2,  %fa3};
    st.global.v2.f32 [%rd19 +  32], {%fa6,  %fa7};
    st.global.v2.f32 [%rd19 +  64], {%fa10, %fa11};
    st.global.v2.f32 [%rd19 +  96], {%fa14, %fa15};
    st.global.v2.f32 [%rd19 + 128], {%fa18, %fa19};
    st.global.v2.f32 [%rd19 + 160], {%fa22, %fa23};
    st.global.v2.f32 [%rd19 + 192], {%fa26, %fa27};
    st.global.v2.f32 [%rd19 + 224], {%fa30, %fa31};
L_SK2_END:
    ret;
}

// 3. q_blocks_fp8_multi_decode_2wg_64x128_3s
//    2-WG (256t) 3-stage 72KiB Fused 2/3-Matrix Decode FP8 GEMM (X as A=m64, W as B=n64 per WG -> BN=128).
//    Maps Qwen3.8 GDN in_proj_qkv+z (16384/128=128 CTAs) and Full QKV (14336/128=112 CTAs) into
//    ONE SINGLE WAVE on H200's 132 SMs with coalesced st.global.v2.f32 writes. 0-ULP BI across B=1..=64.
.visible .entry q_blocks_fp8_multi_decode_2wg_64x128_3s(
    .param .u64 p_xq, .param .u64 p_xs,
    .param .u64 p_w0, .param .u64 p_s0, .param .u64 p_o0, .param .u32 p_n0,
    .param .u64 p_w1, .param .u64 p_s1, .param .u64 p_o1, .param .u32 p_n1,
    .param .u64 p_w2, .param .u64 p_s2, .param .u64 p_o2, .param .u32 p_n2,
    .param .u32 p_M, .param .u32 p_K
)
.maxntid 256, 1, 1
.minnctapersm 2
{
    .reg .pred %p<14>, %px0, %px1;
    .reg .u32 %r<48>;
    .reg .u64 %rd<32>, %rd_x0, %rd_x1, %rd_w0, %rd_ws16;
    .reg .u64 %rd_da0, %rd_db0, %rd_da, %rd_db, %rd_ta, %rd_tb;
    .reg .u64 %rd_sx0, %rd_sw0, %rd_xs0, %rd_xs1, %rd_ws, %rd_kbb, %rd_cdesc, %rd_pfbo;
    .reg .f32 %fa<32>, %ft<32>, %fxs0, %fxs1, %fws, %fsc0, %fsc1;

    ld.param.u64 %rd0, [p_xq]; ld.param.u64 %rd1, [p_xs];
    ld.param.u32 %r10, [p_M];  ld.param.u32 %r12, [p_K];
    ld.param.u32 %r44, [p_n0]; ld.param.u32 %r45, [p_n1];

    mov.u32 %r46, %ctaid.x; shl.b32 %r46, %r46, 7;
    setp.lt.u32 %p12, %r46, %r44;
    @%p12 bra L_M2_SEL0;
    add.u32 %r47, %r44, %r45;
    setp.lt.u32 %p13, %r46, %r47;
    @%p13 bra L_M2_SEL1;
    // Matrix 2
    ld.param.u64 %rd2, [p_w2]; ld.param.u64 %rd3, [p_s2]; ld.param.u64 %rd4, [p_o2]; ld.param.u32 %r11, [p_n2];
    sub.u32 %r6, %r46, %r47;
    bra L_M2_SELDONE;
L_M2_SEL0:
    ld.param.u64 %rd2, [p_w0]; ld.param.u64 %rd3, [p_s0]; ld.param.u64 %rd4, [p_o0]; mov.u32 %r11, %r44;
    mov.u32 %r6, %r46;
    bra L_M2_SELDONE;
L_M2_SEL1:
    ld.param.u64 %rd2, [p_w1]; ld.param.u64 %rd3, [p_s1]; ld.param.u64 %rd4, [p_o1]; mov.u32 %r11, %r45;
    sub.u32 %r6, %r46, %r44;
L_M2_SELDONE:

    mov.u32 %r35, %tid.x; shr.u32 %r37, %r35, 7; and.b32 %r0, %r35, 127;
    shr.u32 %r2, %r0, 5; and.b32 %r3, %r0, 31; shr.u32 %r4, %r3, 2; and.b32 %r5, %r3, 3;

    shl.b32 %r41, %r37, 6; add.u32 %r8, %r6, %r41;
    mov.u32 %r7, %ctaid.y; shl.b32 %r7, %r7, 6;
    shr.u32 %r15, %r12, 7;
    sub.u32 %r31, %r10, 1;

    and.b32 %r16, %r0, 7; shr.u32 %r17, %r0, 3;
    and.b32 %r18, %r17, 7; xor.b32 %r18, %r16, %r18;
    shl.b32 %r19, %r17, 7; shl.b32 %r18, %r18, 4; add.u32 %r19, %r19, %r18;
    shl.b32 %r20, %r16, 4; cvt.u64.u32 %rd8, %r20;

    shl.b32 %r40, %r37, 5;
    add.u32 %r21, %r7, %r40; add.u32 %r21, %r21, %r17; setp.lt.u32 %px0, %r21, %r10; min.u32 %r21, %r21, %r31; mul.wide.u32 %rd_x0, %r21, %r12; add.u64 %rd_x0, %rd_x0, %rd8; add.u64 %rd_x0, %rd0, %rd_x0;
    add.u32 %r21, %r7, %r40; add.u32 %r21, %r21, %r17; add.u32 %r21, %r21, 16; setp.lt.u32 %px1, %r21, %r10; min.u32 %r21, %r21, %r31; mul.wide.u32 %rd_x1, %r21, %r12; add.u64 %rd_x1, %rd_x1, %rd8; add.u64 %rd_x1, %rd0, %rd_x1;

    add.u32 %r22, %r8, %r17; mul.wide.u32 %rd9, %r22, %r12; add.u64 %rd9, %rd9, %rd8;
    add.u64 %rd_w0, %rd2, %rd9;
    cvt.u64.u32 %rd_ws16, %r12; shl.b64 %rd_ws16, %rd_ws16, 4;

    shl.b32 %r23, %r2, 4; add.u32 %r23, %r23, %r4; add.u32 %r23, %r7, %r23; add.u32 %r24, %r23, 8;
    setp.lt.u32 %p0, %r23, %r10; setp.lt.u32 %p1, %r24, %r10;
    min.u32 %r32, %r23, %r31; min.u32 %r34, %r24, %r31;
    mul.wide.u32 %rd_xs0, %r32, %r15; shl.b64 %rd_xs0, %rd_xs0, 2; add.u64 %rd_xs0, %rd1, %rd_xs0;
    mul.wide.u32 %rd_xs1, %r34, %r15; shl.b64 %rd_xs1, %rd_xs1, 2; add.u64 %rd_xs1, %rd1, %rd_xs1;
    shr.u32 %r25, %r6, 7; mul.wide.u32 %rd_ws, %r25, %r15; shl.b64 %rd_ws, %rd_ws, 2; add.u64 %rd_ws, %rd3, %rd_ws;

    mov.u64 %rd10, s_dyn; cvt.u64.u32 %rd11, %r19;
    shl.b32 %r42, %r37, 12; cvt.u64.u32 %rd12, %r42;
    shl.b32 %r43, %r37, 13; cvt.u64.u32 %rd13, %r43;
    add.u64 %rd_sx0, %rd10, %rd12; add.u64 %rd_sx0, %rd_sx0, %rd11;
    and.b64 %rd_da0, %rd10, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;
    add.u64 %rd14, %rd10, 8192; add.u64 %rd14, %rd14, %rd13; add.u64 %rd_sw0, %rd14, %rd11;
    and.b64 %rd_db0, %rd14, 0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000;

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    mov.f32 %fa8, 0.0; mov.f32 %fa9, 0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0;
    mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;
    mov.f32 %fa16, 0.0; mov.f32 %fa17, 0.0; mov.f32 %fa18, 0.0; mov.f32 %fa19, 0.0;
    mov.f32 %fa20, 0.0; mov.f32 %fa21, 0.0; mov.f32 %fa22, 0.0; mov.f32 %fa23, 0.0;
    mov.f32 %fa24, 0.0; mov.f32 %fa25, 0.0; mov.f32 %fa26, 0.0; mov.f32 %fa27, 0.0;
    mov.f32 %fa28, 0.0; mov.f32 %fa29, 0.0; mov.f32 %fa30, 0.0; mov.f32 %fa31, 0.0;

    @%px0 cp.async.cg.shared.global [%rd_sx0 +    0], [%rd_x0], 16;
    @%px1 cp.async.cg.shared.global [%rd_sx0 + 2048], [%rd_x1], 16;
    mov.u64 %rd18, %rd_w0;          cp.async.cg.shared.global [%rd_sw0 +    0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 6144], [%rd18], 16;
    cp.async.commit_group;

    setp.gt.u32 %p4, %r15, 1;
    @!%p4 bra L_M2_INIT;
    add.u64 %rd20, %rd_sx0, 24576; add.u64 %rd21, %rd_sw0, 24576;
    @%px0 add.u64 %rd18, %rd_x0, 128; @%px0 cp.async.cg.shared.global [%rd20 +    0], [%rd18], 16;
    @%px1 add.u64 %rd18, %rd_x1, 128; @%px1 cp.async.cg.shared.global [%rd20 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd_w0, 128;     cp.async.cg.shared.global [%rd21 +    0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd21 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd21 + 4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd21 + 6144], [%rd18], 16;
    cp.async.commit_group;

L_M2_INIT:
    mov.u32 %r28, 0;
    mov.u64 %rd_cdesc, 0;
    mov.u64 %rd_pfbo, 49152;
    mov.u64 %rd_kbb, 256;

L_M2_KB:
    add.u32 %r29, %r28, 1; setp.lt.u32 %p5, %r29, %r15;
    @%p5 cp.async.wait_group 1;
    @!%p5 cp.async.wait_group 0;
    bar.sync 0; fence.proxy.async.shared::cta;

    add.u64 %rd_da, %rd_da0, %rd_cdesc;
    add.u64 %rd_db, %rd_db0, %rd_cdesc;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_da, %rd_db, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 1, 1, 1;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 1, 1, 1;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 1, 1, 1;
    wgmma.commit_group.sync.aligned;

    add.u32 %r30, %r28, 2; setp.lt.u32 %p6, %r30, %r15;
    @!%p6 bra L_M2_NOPF;
    add.u64 %rd20, %rd_sx0, %rd_pfbo; add.u64 %rd21, %rd_sw0, %rd_pfbo;
    @%px0 add.u64 %rd18, %rd_x0, %rd_kbb; @%px0 cp.async.cg.shared.global [%rd20 +    0], [%rd18], 16;
    @%px1 add.u64 %rd18, %rd_x1, %rd_kbb; @%px1 cp.async.cg.shared.global [%rd20 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd_w0, %rd_kbb; cp.async.cg.shared.global [%rd21 +    0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd21 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd21 + 4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd21 + 6144], [%rd18], 16;
    cp.async.commit_group;
    add.u64 %rd_kbb, %rd_kbb, 128;
    add.u64 %rd_pfbo, %rd_pfbo, 24576;
    setp.eq.u64 %p7, %rd_pfbo, 73728;
    selp.u64 %rd_pfbo, 0, %rd_pfbo, %p7;
L_M2_NOPF:
    ld.global.nc.f32 %fws, [%rd_ws]; add.u64 %rd_ws, %rd_ws, 4;
    mov.f32 %fxs0, 0.0; mov.f32 %fxs1, 0.0;
    @%p0 ld.global.nc.f32 %fxs0, [%rd_xs0]; add.u64 %rd_xs0, %rd_xs0, 4;
    @%p1 ld.global.nc.f32 %fxs1, [%rd_xs1]; add.u64 %rd_xs1, %rd_xs1, 4;
    mul.rn.f32 %fsc0, %fxs0, %fws; mul.rn.f32 %fsc1, %fxs1, %fws;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fa0,  %ft0,  %fsc0, %fa0;  fma.rn.f32 %fa1,  %ft1,  %fsc0, %fa1;  fma.rn.f32 %fa2,  %ft2,  %fsc1, %fa2;  fma.rn.f32 %fa3,  %ft3,  %fsc1, %fa3;
    fma.rn.f32 %fa4,  %ft4,  %fsc0, %fa4;  fma.rn.f32 %fa5,  %ft5,  %fsc0, %fa5;  fma.rn.f32 %fa6,  %ft6,  %fsc1, %fa6;  fma.rn.f32 %fa7,  %ft7,  %fsc1, %fa7;
    fma.rn.f32 %fa8,  %ft8,  %fsc0, %fa8;  fma.rn.f32 %fa9,  %ft9,  %fsc0, %fa9;  fma.rn.f32 %fa10, %ft10, %fsc1, %fa10; fma.rn.f32 %fa11, %ft11, %fsc1, %fa11;
    fma.rn.f32 %fa12, %ft12, %fsc0, %fa12; fma.rn.f32 %fa13, %ft13, %fsc0, %fa13; fma.rn.f32 %fa14, %ft14, %fsc1, %fa14; fma.rn.f32 %fa15, %ft15, %fsc1, %fa15;
    fma.rn.f32 %fa16, %ft16, %fsc0, %fa16; fma.rn.f32 %fa17, %ft17, %fsc0, %fa17; fma.rn.f32 %fa18, %ft18, %fsc1, %fa18; fma.rn.f32 %fa19, %ft19, %fsc1, %fa19;
    fma.rn.f32 %fa20, %ft20, %fsc0, %fa20; fma.rn.f32 %fa21, %ft21, %fsc0, %fa21; fma.rn.f32 %fa22, %ft22, %fsc1, %fa22; fma.rn.f32 %fa23, %ft23, %fsc1, %fa23;
    fma.rn.f32 %fa24, %ft24, %fsc0, %fa24; fma.rn.f32 %fa25, %ft25, %fsc0, %fa25; fma.rn.f32 %fa26, %ft26, %fsc1, %fa26; fma.rn.f32 %fa27, %ft27, %fsc1, %fa27;
    fma.rn.f32 %fa28, %ft28, %fsc0, %fa28; fma.rn.f32 %fa29, %ft29, %fsc0, %fa29; fma.rn.f32 %fa30, %ft30, %fsc1, %fa30; fma.rn.f32 %fa31, %ft31, %fsc1, %fa31;

    add.u32 %r28, %r28, 1;
    add.u64 %rd_cdesc, %rd_cdesc, 1536;
    setp.eq.u64 %p8, %rd_cdesc, 4608;
    selp.u64 %rd_cdesc, 0, %rd_cdesc, %p8;
    setp.lt.u32 %p2, %r28, %r15;
    @%p2 bra L_M2_KB;

    shl.b32 %r26, %r5, 1; add.u32 %r26, %r8, %r26; cvt.u64.u32 %rd17, %r26;
    @!%p0 bra L_M2_ROW1;
    mul.wide.u32 %rd18, %r23, %r11; add.u64 %rd18, %rd18, %rd17; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd4, %rd18;
    st.global.v2.f32 [%rd18 +   0], {%fa0,  %fa1};
    st.global.v2.f32 [%rd18 +  32], {%fa4,  %fa5};
    st.global.v2.f32 [%rd18 +  64], {%fa8,  %fa9};
    st.global.v2.f32 [%rd18 +  96], {%fa12, %fa13};
    st.global.v2.f32 [%rd18 + 128], {%fa16, %fa17};
    st.global.v2.f32 [%rd18 + 160], {%fa20, %fa21};
    st.global.v2.f32 [%rd18 + 192], {%fa24, %fa25};
    st.global.v2.f32 [%rd18 + 224], {%fa28, %fa29};
L_M2_ROW1:
    @!%p1 bra L_M2_END;
    mul.wide.u32 %rd19, %r24, %r11; add.u64 %rd19, %rd19, %rd17; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;
    st.global.v2.f32 [%rd19 +   0], {%fa2,  %fa3};
    st.global.v2.f32 [%rd19 +  32], {%fa6,  %fa7};
    st.global.v2.f32 [%rd19 +  64], {%fa10, %fa11};
    st.global.v2.f32 [%rd19 +  96], {%fa14, %fa15};
    st.global.v2.f32 [%rd19 + 128], {%fa18, %fa19};
    st.global.v2.f32 [%rd19 + 160], {%fa22, %fa23};
    st.global.v2.f32 [%rd19 + 192], {%fa26, %fa27};
    st.global.v2.f32 [%rd19 + 224], {%fa30, %fa31};
L_M2_END:
    ret;
}

// 4. q_blocks_fp8_multi_decode_1wg_64x64_3s
//    1-WG (128t) 3-stage 48KiB Fused 2/3-Matrix Decode FP8 GEMM (BN=64, 4 CTAs/SM = 528 slots).
//    Maps Qwen3.8 GDN in_proj_qkv+z (16384/64=256 CTAs = 1.94 CTAs/SM) and Full QKV
//    (14336/64=224 CTAs = 1.70 CTAs/SM) with 2x HBM3e latency hiding and zero 3-CTA stragglers.
//    0-ULP bit-exact match vs 2wg_64x128_3s and 0-ULP BI across B=1..=64.
.visible .entry q_blocks_fp8_multi_decode_1wg_64x64_3s(
    .param .u64 p_xq, .param .u64 p_xs,
    .param .u64 p_w0, .param .u64 p_s0, .param .u64 p_o0, .param .u32 p_n0,
    .param .u64 p_w1, .param .u64 p_s1, .param .u64 p_o1, .param .u32 p_n1,
    .param .u64 p_w2, .param .u64 p_s2, .param .u64 p_o2, .param .u32 p_n2,
    .param .u32 p_M, .param .u32 p_K
)
.maxntid 128, 1, 1
.minnctapersm 4
{
    .reg .pred %p<14>, %px<4>;
    .reg .u32 %r<48>;
    .reg .u64 %rd<32>, %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_w0, %rd_ws16;
    .reg .u64 %rd_da0, %rd_db0, %rd_da, %rd_db, %rd_ta, %rd_tb;
    .reg .u64 %rd_sx0, %rd_sw0, %rd_xs0, %rd_xs1, %rd_ws, %rd_kbb, %rd_cdesc, %rd_pfbo;
    .reg .f32 %fa<32>, %ft<32>, %fxs0, %fxs1, %fws, %fsc0, %fsc1;

    ld.param.u64 %rd0, [p_xq]; ld.param.u64 %rd1, [p_xs];
    ld.param.u32 %r10, [p_M];  ld.param.u32 %r12, [p_K];
    ld.param.u32 %r44, [p_n0]; ld.param.u32 %r45, [p_n1];

    mov.u32 %r46, %ctaid.x; shl.b32 %r46, %r46, 6;
    setp.lt.u32 %p12, %r46, %r44;
    @%p12 bra L_M1_SEL0;
    add.u32 %r47, %r44, %r45;
    setp.lt.u32 %p13, %r46, %r47;
    @%p13 bra L_M1_SEL1;
    ld.param.u64 %rd2, [p_w2]; ld.param.u64 %rd3, [p_s2]; ld.param.u64 %rd4, [p_o2]; ld.param.u32 %r11, [p_n2];
    sub.u32 %r6, %r46, %r47;
    bra L_M1_SELDONE;
L_M1_SEL0:
    ld.param.u64 %rd2, [p_w0]; ld.param.u64 %rd3, [p_s0]; ld.param.u64 %rd4, [p_o0]; mov.u32 %r11, %r44;
    mov.u32 %r6, %r46;
    bra L_M1_SELDONE;
L_M1_SEL1:
    ld.param.u64 %rd2, [p_w1]; ld.param.u64 %rd3, [p_s1]; ld.param.u64 %rd4, [p_o1]; mov.u32 %r11, %r45;
    sub.u32 %r6, %r46, %r44;
L_M1_SELDONE:

    mov.u32 %r0, %tid.x;
    shr.u32 %r2, %r0, 5; and.b32 %r3, %r0, 31; shr.u32 %r4, %r3, 2; and.b32 %r5, %r3, 3;
    mov.u32 %r7, %ctaid.y; shl.b32 %r7, %r7, 6;
    shr.u32 %r15, %r12, 7; sub.u32 %r31, %r10, 1;

    and.b32 %r16, %r0, 7; shr.u32 %r17, %r0, 3;
    and.b32 %r18, %r17, 7; xor.b32 %r18, %r16, %r18;
    shl.b32 %r19, %r17, 7; shl.b32 %r18, %r18, 4; add.u32 %r19, %r19, %r18;
    shl.b32 %r20, %r16, 4; cvt.u64.u32 %rd8, %r20;

    add.u32 %r21, %r7, %r17; setp.lt.u32 %px0, %r21, %r10; min.u32 %r21, %r21, %r31; mul.wide.u32 %rd_x0, %r21, %r12; add.u64 %rd_x0, %rd_x0, %rd8; add.u64 %rd_x0, %rd0, %rd_x0;
    add.u32 %r21, %r7, %r17; add.u32 %r21, %r21, 16; setp.lt.u32 %px1, %r21, %r10; min.u32 %r21, %r21, %r31; mul.wide.u32 %rd_x1, %r21, %r12; add.u64 %rd_x1, %rd_x1, %rd8; add.u64 %rd_x1, %rd0, %rd_x1;
    add.u32 %r21, %r7, %r17; add.u32 %r21, %r21, 32; setp.lt.u32 %px2, %r21, %r10; min.u32 %r21, %r21, %r31; mul.wide.u32 %rd_x2, %r21, %r12; add.u64 %rd_x2, %rd_x2, %rd8; add.u64 %rd_x2, %rd0, %rd_x2;
    add.u32 %r21, %r7, %r17; add.u32 %r21, %r21, 48; setp.lt.u32 %px3, %r21, %r10; min.u32 %r21, %r21, %r31; mul.wide.u32 %rd_x3, %r21, %r12; add.u64 %rd_x3, %rd_x3, %rd8; add.u64 %rd_x3, %rd0, %rd_x3;

    add.u32 %r22, %r6, %r17; mul.wide.u32 %rd9, %r22, %r12; add.u64 %rd9, %rd9, %rd8;
    add.u64 %rd_w0, %rd2, %rd9;
    cvt.u64.u32 %rd_ws16, %r12; shl.b64 %rd_ws16, %rd_ws16, 4;

    shl.b32 %r23, %r2, 4; add.u32 %r23, %r23, %r4; add.u32 %r23, %r7, %r23; add.u32 %r24, %r23, 8;
    setp.lt.u32 %p0, %r23, %r10; setp.lt.u32 %p1, %r24, %r10;
    min.u32 %r32, %r23, %r31; min.u32 %r34, %r24, %r31;
    mul.wide.u32 %rd_xs0, %r32, %r15; shl.b64 %rd_xs0, %rd_xs0, 2; add.u64 %rd_xs0, %rd1, %rd_xs0;
    mul.wide.u32 %rd_xs1, %r34, %r15; shl.b64 %rd_xs1, %rd_xs1, 2; add.u64 %rd_xs1, %rd1, %rd_xs1;
    shr.u32 %r25, %r6, 7; mul.wide.u32 %rd_ws, %r25, %r15; shl.b64 %rd_ws, %rd_ws, 2; add.u64 %rd_ws, %rd3, %rd_ws;

    // SMEM stage 0 pointers and descriptors (stage stride = 16384 B, desc stride = 1024)
    mov.u64 %rd10, s_dyn; cvt.u64.u32 %rd11, %r19;
    add.u64 %rd_sx0, %rd10, %rd11;
    and.b64 %rd_da0, %rd10, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;
    add.u64 %rd14, %rd10, 8192; add.u64 %rd_sw0, %rd14, %rd11;
    and.b64 %rd_db0, %rd14, 0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000;

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    mov.f32 %fa8, 0.0; mov.f32 %fa9, 0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0;
    mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;
    mov.f32 %fa16, 0.0; mov.f32 %fa17, 0.0; mov.f32 %fa18, 0.0; mov.f32 %fa19, 0.0;
    mov.f32 %fa20, 0.0; mov.f32 %fa21, 0.0; mov.f32 %fa22, 0.0; mov.f32 %fa23, 0.0;
    mov.f32 %fa24, 0.0; mov.f32 %fa25, 0.0; mov.f32 %fa26, 0.0; mov.f32 %fa27, 0.0;
    mov.f32 %fa28, 0.0; mov.f32 %fa29, 0.0; mov.f32 %fa30, 0.0; mov.f32 %fa31, 0.0;

    // Prologue stage 0 (kb=0)
    @%px0 cp.async.cg.shared.global [%rd_sx0 +    0], [%rd_x0], 16;
    @%px1 cp.async.cg.shared.global [%rd_sx0 + 2048], [%rd_x1], 16;
    @%px2 cp.async.cg.shared.global [%rd_sx0 + 4096], [%rd_x2], 16;
    @%px3 cp.async.cg.shared.global [%rd_sx0 + 6144], [%rd_x3], 16;
    mov.u64 %rd18, %rd_w0;          cp.async.cg.shared.global [%rd_sw0 +    0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 6144], [%rd18], 16;
    cp.async.commit_group;

    // Prologue stage 1 (kb=1, if num_kb > 1)
    setp.gt.u32 %p4, %r15, 1;
    @!%p4 bra L_M1_INIT;
    add.u64 %rd20, %rd_sx0, 16384; add.u64 %rd21, %rd_sw0, 16384;
    @%px0 add.u64 %rd18, %rd_x0, 128; @%px0 cp.async.cg.shared.global [%rd20 +    0], [%rd18], 16;
    @%px1 add.u64 %rd18, %rd_x1, 128; @%px1 cp.async.cg.shared.global [%rd20 + 2048], [%rd18], 16;
    @%px2 add.u64 %rd18, %rd_x2, 128; @%px2 cp.async.cg.shared.global [%rd20 + 4096], [%rd18], 16;
    @%px3 add.u64 %rd18, %rd_x3, 128; @%px3 cp.async.cg.shared.global [%rd20 + 6144], [%rd18], 16;
    add.u64 %rd18, %rd_w0, 128;     cp.async.cg.shared.global [%rd21 +    0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd21 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd21 + 4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd21 + 6144], [%rd18], 16;
    cp.async.commit_group;

L_M1_INIT:
    mov.u32 %r28, 0;
    mov.u64 %rd_cdesc, 0;
    mov.u64 %rd_pfbo, 32768;
    mov.u64 %rd_kbb, 256;

L_M1_KB:
    add.u32 %r29, %r28, 1; setp.lt.u32 %p5, %r29, %r15;
    @%p5 cp.async.wait_group 1;
    @!%p5 cp.async.wait_group 0;
    bar.sync 0; fence.proxy.async.shared::cta;

    add.u64 %rd_da, %rd_da0, %rd_cdesc;
    add.u64 %rd_db, %rd_db0, %rd_cdesc;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_da, %rd_db, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 1, 1, 1;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 1, 1, 1;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 1, 1, 1;
    wgmma.commit_group.sync.aligned;

    add.u32 %r30, %r28, 2; setp.lt.u32 %p6, %r30, %r15;
    @!%p6 bra L_M1_NOPF;
    add.u64 %rd20, %rd_sx0, %rd_pfbo; add.u64 %rd21, %rd_sw0, %rd_pfbo;
    @%px0 add.u64 %rd18, %rd_x0, %rd_kbb; @%px0 cp.async.cg.shared.global [%rd20 +    0], [%rd18], 16;
    @%px1 add.u64 %rd18, %rd_x1, %rd_kbb; @%px1 cp.async.cg.shared.global [%rd20 + 2048], [%rd18], 16;
    @%px2 add.u64 %rd18, %rd_x2, %rd_kbb; @%px2 cp.async.cg.shared.global [%rd20 + 4096], [%rd18], 16;
    @%px3 add.u64 %rd18, %rd_x3, %rd_kbb; @%px3 cp.async.cg.shared.global [%rd20 + 6144], [%rd18], 16;
    add.u64 %rd18, %rd_w0, %rd_kbb; cp.async.cg.shared.global [%rd21 +    0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd21 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd21 + 4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd21 + 6144], [%rd18], 16;
    cp.async.commit_group;
    add.u64 %rd_kbb, %rd_kbb, 128;
    add.u64 %rd_pfbo, %rd_pfbo, 16384;
    setp.eq.u64 %p7, %rd_pfbo, 49152;
    selp.u64 %rd_pfbo, 0, %rd_pfbo, %p7;
L_M1_NOPF:
    ld.global.nc.f32 %fws, [%rd_ws]; add.u64 %rd_ws, %rd_ws, 4;
    mov.f32 %fxs0, 0.0; mov.f32 %fxs1, 0.0;
    @%p0 ld.global.nc.f32 %fxs0, [%rd_xs0]; add.u64 %rd_xs0, %rd_xs0, 4;
    @%p1 ld.global.nc.f32 %fxs1, [%rd_xs1]; add.u64 %rd_xs1, %rd_xs1, 4;
    mul.rn.f32 %fsc0, %fxs0, %fws; mul.rn.f32 %fsc1, %fxs1, %fws;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fa0,  %ft0,  %fsc0, %fa0;  fma.rn.f32 %fa1,  %ft1,  %fsc0, %fa1;  fma.rn.f32 %fa2,  %ft2,  %fsc1, %fa2;  fma.rn.f32 %fa3,  %ft3,  %fsc1, %fa3;
    fma.rn.f32 %fa4,  %ft4,  %fsc0, %fa4;  fma.rn.f32 %fa5,  %ft5,  %fsc0, %fa5;  fma.rn.f32 %fa6,  %ft6,  %fsc1, %fa6;  fma.rn.f32 %fa7,  %ft7,  %fsc1, %fa7;
    fma.rn.f32 %fa8,  %ft8,  %fsc0, %fa8;  fma.rn.f32 %fa9,  %ft9,  %fsc0, %fa9;  fma.rn.f32 %fa10, %ft10, %fsc1, %fa10; fma.rn.f32 %fa11, %ft11, %fsc1, %fa11;
    fma.rn.f32 %fa12, %ft12, %fsc0, %fa12; fma.rn.f32 %fa13, %ft13, %fsc0, %fa13; fma.rn.f32 %fa14, %ft14, %fsc1, %fa14; fma.rn.f32 %fa15, %ft15, %fsc1, %fa15;
    fma.rn.f32 %fa16, %ft16, %fsc0, %fa16; fma.rn.f32 %fa17, %ft17, %fsc0, %fa17; fma.rn.f32 %fa18, %ft18, %fsc1, %fa18; fma.rn.f32 %fa19, %ft19, %fsc1, %fa19;
    fma.rn.f32 %fa20, %ft20, %fsc0, %fa20; fma.rn.f32 %fa21, %ft21, %fsc0, %fa21; fma.rn.f32 %fa22, %ft22, %fsc1, %fa22; fma.rn.f32 %fa23, %ft23, %fsc1, %fa23;
    fma.rn.f32 %fa24, %ft24, %fsc0, %fa24; fma.rn.f32 %fa25, %ft25, %fsc0, %fa25; fma.rn.f32 %fa26, %ft26, %fsc1, %fa26; fma.rn.f32 %fa27, %ft27, %fsc1, %fa27;
    fma.rn.f32 %fa28, %ft28, %fsc0, %fa28; fma.rn.f32 %fa29, %ft29, %fsc0, %fa29; fma.rn.f32 %fa30, %ft30, %fsc1, %fa30; fma.rn.f32 %fa31, %ft31, %fsc1, %fa31;

    add.u32 %r28, %r28, 1;
    add.u64 %rd_cdesc, %rd_cdesc, 1024;
    setp.eq.u64 %p8, %rd_cdesc, 3072;
    selp.u64 %rd_cdesc, 0, %rd_cdesc, %p8;
    setp.lt.u32 %p2, %r28, %r15;
    @%p2 bra L_M1_KB;

    shl.b32 %r26, %r5, 1; add.u32 %r26, %r6, %r26; cvt.u64.u32 %rd17, %r26;
    @!%p0 bra L_M1_ROW1;
    mul.wide.u32 %rd18, %r23, %r11; add.u64 %rd18, %rd18, %rd17; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd4, %rd18;
    st.global.v2.f32 [%rd18 +   0], {%fa0,  %fa1};
    st.global.v2.f32 [%rd18 +  32], {%fa4,  %fa5};
    st.global.v2.f32 [%rd18 +  64], {%fa8,  %fa9};
    st.global.v2.f32 [%rd18 +  96], {%fa12, %fa13};
    st.global.v2.f32 [%rd18 + 128], {%fa16, %fa17};
    st.global.v2.f32 [%rd18 + 160], {%fa20, %fa21};
    st.global.v2.f32 [%rd18 + 192], {%fa24, %fa25};
    st.global.v2.f32 [%rd18 + 224], {%fa28, %fa29};
L_M1_ROW1:
    @!%p1 bra L_M1_END;
    mul.wide.u32 %rd19, %r24, %r11; add.u64 %rd19, %rd19, %rd17; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;
    st.global.v2.f32 [%rd19 +   0], {%fa2,  %fa3};
    st.global.v2.f32 [%rd19 +  32], {%fa6,  %fa7};
    st.global.v2.f32 [%rd19 +  64], {%fa10, %fa11};
    st.global.v2.f32 [%rd19 +  96], {%fa14, %fa15};
    st.global.v2.f32 [%rd19 + 128], {%fa18, %fa19};
    st.global.v2.f32 [%rd19 + 160], {%fa22, %fa23};
    st.global.v2.f32 [%rd19 + 192], {%fa26, %fa27};
    st.global.v2.f32 [%rd19 + 224], {%fa30, %fa31};
L_M1_END:
    ret;
}
"#;
