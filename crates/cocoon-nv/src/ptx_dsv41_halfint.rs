//! Unified Integer + Half-Integer (`1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0 bpw`)
//! NVIDIA PTX 8.0 Tensor Core (`mma.sync.aligned.m16n8k16`) EXL3 `mul1` Kernels (`ptx_dsv41_halfint.rs`).
//!
//! Kept in a dedicated E1 module so `ptx_exl3.rs` remains untouched. Unlocks full Tensor Core
//! `8nb` grouped MoE and canonical placement-invariant `use_slot_reduce` on half-integer layers
//! (`2.5 bpw`, `packed_u16 = 40`) in `DeepSeek-V4.1-Flash-1214` packs (8 layers in Mia-AiLab 2.9 bpw,
//! 16 layers in joaosump 2.25 bpw) on Ampere (`sm_80`), Ada (`sm_89` RTX 4090), Hopper (`sm_90`),
//! and Blackwell (`sm_120` RTX 5090 / RTX PRO 6000) with ZERO shared-memory `s_lut` and ZERO
//! inner-loop branches.
//!
//! Bit-shift invariant:
//! - For integer bitrate `K` (`packed_u16 = 16*K`), consecutive codewords `q = 0..7` advance by
//!   `(K, K, K, K, K, K, K)`.
//! - For half-integer bitrate `K + 0.5` (`packed_u16 = 16*K + 8`, `words = 8*K + 4` divisible by 4
//!   for coalesced `v4.u32` loads), `end_bit(q) = 128*(2K+1) + (lane*4 + q/2)*(2K+1) + (q%2 ? 2K+1 : K)`,
//!   so consecutive codewords advance strictly alternating by `(K+1, K, K+1, K, K+1, K, K+1)`.
//! - Setting `%r8 = K` and `%r9 = is_half ? K+1 : K` makes the 8-weight inner decode loop 100%
//!   branchless and instruction-identical for integer and half-integer tiles alike, including
//!   mixed-bitrate grouped MoE launches.

const HALFINT_BIT_SETUP_PTX: &str = r#"
    shr.u32 %r7, %r2, 1;          // words = packed_u16 / 2 (12..48, always % 4 == 0)
    shr.u32 %r36, %r7, 2;         // words_v4 = words / 4 (3..12)
    shr.u32 %r8, %r2, 4;          // bits = floor(bpw) in 1..=6
    and.b32 %r15, %r2, 8;
    setp.ne.u32 %p4, %r15, 0;     // %p4 = half-integer bitrate
    add.u32 %r9, %r8, 1;
    selp.u32 %r9, %r9, %r8, %p4;  // %r9 = (is_half ? bits + 1 : bits)

    mov.u64 %rd3, s_tile;
    shl.b32 %r10, %r5, 8;
    cvt.u64.u32 %rd4, %r10;
    add.u64 %rd3, %rd3, %rd4;     // warp_s_tile_base (256 B/warp)

    // Integer start_bit(q=0) = (lane*8 + 257) * bits - 16
    shl.b32 %r19, %r6, 3;
    add.u32 %r19, %r19, 257;
    mul.lo.u32 %r20, %r19, %r8;
    sub.u32 %r20, %r20, 16;

    // Half-integer start_bit(q=0) = (128 + lane*4) * (2*bits + 1) + bits - 16
    shl.b32 %r16, %r8, 1;
    add.u32 %r16, %r16, 1;
    shl.b32 %r19, %r6, 2;
    add.u32 %r19, %r19, 128;
    mul.lo.u32 %r16, %r19, %r16;
    add.u32 %r16, %r16, %r8;
    sub.u32 %r16, %r16, 16;
    selp.u32 %r20, %r16, %r20, %p4;

    and.b32 %r21, %r20, 31;       // bit_off = start_bit & 31
    shr.u32 %r22, %r20, 5;        // word_idx = start_bit >> 5
    setp.ge.u32 %p1, %r22, %r7;
    sub.u32 %r23, %r22, %r7;
    selp.u32 %r22, %r23, %r22, %p1;
    add.u32 %r23, %r22, 1;
    setp.ge.u32 %p1, %r23, %r7;
    selp.u32 %r23, 0, %r23, %p1;
    add.u32 %r24, %r23, 1;
    setp.ge.u32 %p1, %r24, %r7;
    selp.u32 %r24, 0, %r24, %p1;

    cvt.u64.u32 %rd10, %r22; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd3, %rd10;
    cvt.u64.u32 %rd11, %r23; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    cvt.u64.u32 %rd12, %r24; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;
"#;

const HALFINT_DECODE8_PTX: &str = r#"
    ld.shared.u32 %r25, [%rd10];
    ld.shared.u32 %r26, [%rd11];
    ld.shared.u32 %r27, [%rd12];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;
    shf.l.clamp.b32 %r29, %r27, %r26, %r21;

    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r9; shl.b32 %r29, %r29, %r9;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma0, %tp0, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r9; shl.b32 %r29, %r29, %r9;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma2, %tp1, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r9; shl.b32 %r29, %r29, %r9;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma1, %tp0, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r9;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma3, %tp1, %hc0, %hc1;
"#;

const S_RED_STORE_TAIL_PTX: &str = r#"
    shl.b32 %r39, %r5, 7;
    shl.b32 %r35, %r11, 4;
    add.u32 %r39, %r39, %r35;
    add.u32 %r39, %r39, %r18;
    mov.u64 %rd14, s_red;
    cvt.u64.u32 %rd18, %r39; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd14, %rd14, %rd18;

    st.shared.f32 [%rd14 +  0], %d0;
    st.shared.f32 [%rd14 + 32], %d2;
    st.shared.f32 [%rd14 + 64], %d1;
    st.shared.f32 [%rd14 + 96], %d3;

    bar.sync 0;
    setp.ge.u32 %p1, %r4, 128;
    @%p1 bra L_EX;
    shr.u32 %r35, %r4, 4;
    and.b32 %r38, %r4, 15;
    setp.ge.u32 %p1, %r35, %r40;
    @%p1 bra L_EX;

    shl.b32 %r39, %r35, 4;
    add.u32 %r39, %r39, %r38;
    mov.u64 %rd14, s_red;
    cvt.u64.u32 %rd18, %r39; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd14, %rd14, %rd18;
    ld.shared.f32 %f10, [%rd14 +    0];
    ld.shared.f32 %f11, [%rd14 +  512];
    ld.shared.f32 %f12, [%rd14 + 1024];
    ld.shared.f32 %f13, [%rd14 + 1536];
    add.f32 %f10, %f10, %f11;
    add.f32 %f12, %f12, %f13;
    add.f32 %f10, %f10, %f12;
    ld.shared.f32 %f11, [%rd14 + 2048];
    ld.shared.f32 %f12, [%rd14 + 2560];
    ld.shared.f32 %f13, [%rd14 + 3072];
    ld.shared.f32 %f14, [%rd14 + 3584];
    add.f32 %f11, %f11, %f12;
    add.f32 %f13, %f13, %f14;
    add.f32 %f11, %f11, %f13;
    add.f32 %f10, %f10, %f11;

    cvt.u64.u32 %rd20, %r35;
    mul.lo.u64 %rd20, %rd20, %rd17;
    shl.b32 %r39, %r3, 4;
    add.u32 %r39, %r39, %r38;
    cvt.u64.u32 %rd21, %r39; shl.b64 %rd21, %rd21, 2;
    add.u64 %rd20, %rd20, %rd21;
    add.u64 %rd20, %rd2, %rd20;
    st.global.f32 [%rd20], %f10;
"#;

/// Build the complete PTX 8.0 module containing all 9 unified integer+half-integer TC EXL3 kernels.
pub fn build_dsv41_halfint_ptx() -> String {
    let mut s = String::with_capacity(48 * 1024);
    s.push_str(".version 8.0\n.target sm_80\n.address_size 64\n\n");

    // 1. dsv41_exl3_tc_f32 (single linear, M<=8)
    s.push_str(&format!(
r#".visible .entry dsv41_exl3_tc_f32(
    .param .u64 p_trellis,
    .param .u64 p_x_rot,
    .param .u64 p_y_rot,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks,
    .param .u32 p_packed_u16,
    .param .u32 p_batch_m
)
{{
    .shared .align 16 .u32 s_tile[512];
    .shared .align 16 .f32 s_red[1024];
    .reg .pred %p<6>;
    .reg .u32 %r<44>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<16>;
    .reg .f32 %d<4>;

    ld.param.u64 %rd0, [p_trellis];
    ld.param.u64 %rd1, [p_x_rot];
    ld.param.u64 %rd2, [p_y_rot];
    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.param.u32 %r2, [p_packed_u16];
    ld.param.u32 %r40, [p_batch_m];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
{setup}
    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    setp.lt.u32 %p1, %r6, %r36;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    mad.lo.u32 %r14, %r5, %r1, %r3;
    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    mul.wide.u32 %rd19, %r1, %r2;
    shl.b64 %rd19, %rd19, 4;

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    shl.b32 %r17, %r5, 4;
    add.u32 %r17, %r17, %r11;
    cvt.u64.u32 %rd9, %r17;
    shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd13, %r18;
    mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;

    mov.u32 %r13, %r5;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_HI1_DONE;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI1_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 8;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_HI1_COMP;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI1_COMP:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + 32];
{dec}
    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d0, %d1, %d2, %d3}},
        {{%ma0, %ma1, %ma2, %ma3}},
        {{%mb0, %mb1}},
        {{%d0, %d1, %d2, %d3}};

    add.u64 %rd9, %rd9, 512;
    @%p0 bra L_HI1_LOOP;

L_HI1_DONE:
{tail}
L_EX:
    ret;
}}

"#,
        setup = HALFINT_BIT_SETUP_PTX,
        dec = HALFINT_DECODE8_PTX,
        tail = S_RED_STORE_TAIL_PTX.replace("L_EX", "L_HI1_EX"),
    ).replace("L_EX:", "L_HI1_EX:"));

    // 2. dsv41_exl3_dual_tc_f32 (dual w1/w3 or wq_a/wkv, M<=8)
    s.push_str(&format!(
r#".visible .entry dsv41_exl3_dual_tc_f32(
    .param .u64 p_tr0,
    .param .u64 p_tr1,
    .param .u64 p_x0,
    .param .u64 p_x1,
    .param .u64 p_y0,
    .param .u64 p_y1,
    .param .u32 p_k_blocks,
    .param .u32 p_n0,
    .param .u32 p_n1,
    .param .u32 p_packed0,
    .param .u32 p_packed1,
    .param .u32 p_batch_m
)
{{
    .shared .align 16 .u32 s_tile[512];
    .shared .align 16 .f32 s_red[1024];
    .reg .pred %p<6>;
    .reg .u32 %r<48>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<28>;
    .reg .f32 %f<16>;
    .reg .f32 %d<4>;

    mov.u32 %r41, %ctaid.y;
    setp.eq.u32 %p0, %r41, 0;
    ld.param.u64 %rd22, [p_tr0]; ld.param.u64 %rd23, [p_tr1]; selp.u64 %rd0, %rd22, %rd23, %p0;
    ld.param.u64 %rd22, [p_x0];  ld.param.u64 %rd23, [p_x1];  selp.u64 %rd1, %rd22, %rd23, %p0;
    ld.param.u64 %rd22, [p_y0];  ld.param.u64 %rd23, [p_y1];  selp.u64 %rd2, %rd22, %rd23, %p0;
    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r42, [p_n0];      ld.param.u32 %r43, [p_n1];      selp.u32 %r1, %r42, %r43, %p0;
    ld.param.u32 %r42, [p_packed0]; ld.param.u32 %r43, [p_packed1]; selp.u32 %r2, %r42, %r43, %p0;
    ld.param.u32 %r40, [p_batch_m];

    mov.u32 %r3, %ctaid.x;
    setp.ge.u32 %p0, %r3, %r1;
    @%p0 bra L_HI2_EX;

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
{setup}
    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    setp.lt.u32 %p1, %r6, %r36;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    mov.u32 %r44, %ctaid.z;
    mov.u32 %r45, %nctaid.z;
    shl.b32 %r46, %r45, 3;
    shl.b32 %r47, %r44, 3;
    add.u32 %r47, %r47, %r5;

    mad.lo.u32 %r14, %r47, %r1, %r3;
    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    mul.wide.u32 %rd19, %r1, %r2;
    shl.b64 %rd19, %rd19, 4;
    cvt.u64.u32 %rd26, %r45;
    mul.lo.u64 %rd19, %rd19, %rd26;

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;
    mul.wide.u32 %rd26, %r44, %r40;
    mul.lo.u64 %rd26, %rd26, %rd17;
    add.u64 %rd2, %rd2, %rd26;
    cvt.u64.u32 %rd27, %r45; shl.b64 %rd27, %rd27, 9;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    shl.b32 %r17, %r47, 4;
    add.u32 %r17, %r17, %r11;
    cvt.u64.u32 %rd9, %r17;
    shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd13, %r18;
    mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;

    mov.u32 %r13, %r47;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_HI2_DONE;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI2_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, %r46;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_HI2_COMP;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI2_COMP:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + 32];
{dec}
    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d0, %d1, %d2, %d3}},
        {{%ma0, %ma1, %ma2, %ma3}},
        {{%mb0, %mb1}},
        {{%d0, %d1, %d2, %d3}};

    add.u64 %rd9, %rd9, %rd27;
    @%p0 bra L_HI2_LOOP;

L_HI2_DONE:
{tail}
L_HI2_EX:
    ret;
}}

"#,
        setup = HALFINT_BIT_SETUP_PTX,
        dec = HALFINT_DECODE8_PTX,
        tail = S_RED_STORE_TAIL_PTX.replace("L_EX", "L_HI2_EX"),
    ));

    // 3. dsv41_exl3_grouped_tc_f32 (wo_a slices, M<=8)
    s.push_str(&format!(
r#".visible .entry dsv41_exl3_grouped_tc_f32(
    .param .u64 p_tr_base,
    .param .u64 p_slice_meta,
    .param .u64 p_x_all,
    .param .u64 p_y_all,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks,
    .param .u32 p_batch_m
)
{{
    .shared .align 16 .u32 s_tile[512];
    .shared .align 16 .f32 s_red[1024];
    .reg .pred %p<6>;
    .reg .u32 %r<48>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<28>;
    .reg .f32 %f<16>;
    .reg .f32 %d<4>;

    ld.param.u64 %rd0, [p_tr_base];
    ld.param.u64 %rd22, [p_slice_meta];
    ld.param.u64 %rd1, [p_x_all];
    ld.param.u64 %rd2, [p_y_all];
    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.param.u32 %r40, [p_batch_m];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r41, %ctaid.y;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;

    cvt.u64.u32 %rd23, %r41; shl.b64 %rd23, %rd23, 4;
    add.u64 %rd23, %rd22, %rd23;
    ld.global.nc.u64 %rd24, [%rd23 + 0];
    ld.global.nc.u64 %rd25, [%rd23 + 8];
    add.u64 %rd0, %rd0, %rd24;
    cvt.u32.u64 %r2, %rd25;

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;

    mul.wide.u32 %rd24, %r41, %r40;
    mul.lo.u64 %rd25, %rd24, %rd16; add.u64 %rd1, %rd1, %rd25;
    mul.lo.u64 %rd25, %rd24, %rd17; add.u64 %rd2, %rd2, %rd25;
{setup}
    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    setp.lt.u32 %p1, %r6, %r36;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    mov.u32 %r44, %ctaid.z;
    mov.u32 %r45, %nctaid.z;
    shl.b32 %r46, %r45, 3;
    shl.b32 %r47, %r44, 3;
    add.u32 %r47, %r47, %r5;
    mov.u32 %r42, %nctaid.y;
    mul.lo.u32 %r43, %r42, %r40;
    mul.wide.u32 %rd26, %r44, %r43;
    mul.lo.u64 %rd26, %rd26, %rd17;
    add.u64 %rd2, %rd2, %rd26;
    cvt.u64.u32 %rd27, %r45; shl.b64 %rd27, %rd27, 9;

    mad.lo.u32 %r14, %r47, %r1, %r3;
    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    mul.wide.u32 %rd19, %r1, %r2;
    shl.b64 %rd19, %rd19, 4;
    cvt.u64.u32 %rd26, %r45;
    mul.lo.u64 %rd19, %rd19, %rd26;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    shl.b32 %r17, %r47, 4;
    add.u32 %r17, %r17, %r11;
    cvt.u64.u32 %rd9, %r17;
    shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd13, %r18;
    mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;

    mov.u32 %r13, %r47;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_HI3_DONE;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI3_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, %r46;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_HI3_COMP;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI3_COMP:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + 32];
{dec}
    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d0, %d1, %d2, %d3}},
        {{%ma0, %ma1, %ma2, %ma3}},
        {{%mb0, %mb1}},
        {{%d0, %d1, %d2, %d3}};

    add.u64 %rd9, %rd9, %rd27;
    @%p0 bra L_HI3_LOOP;

L_HI3_DONE:
{tail}
L_HI3_EX:
    ret;
}}

"#,
        setup = HALFINT_BIT_SETUP_PTX,
        dec = HALFINT_DECODE8_PTX,
        tail = S_RED_STORE_TAIL_PTX.replace("L_EX", "L_HI3_EX"),
    ));

    // 4. dsv41_exl3_w2_had128_scatter_tc_f32 (fused GEMM + post-Hadamard + svh + store/scatter)
    s.push_str(&format!(
r#".visible .entry dsv41_exl3_w2_had128_scatter_tc_f32(
    .param .u64 p_trellis,
    .param .u64 p_x_rot,
    .param .u64 p_svh_f16,
    .param .u64 p_out,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks,
    .param .u32 p_packed_u16,
    .param .u32 p_batch_m,
    .param .u32 p_mode,
    .param .u32 p_slots,
    .param .f32 p_w0,
    .param .f32 p_w1,
    .param .f32 p_w2,
    .param .f32 p_w3,
    .param .f32 p_w4,
    .param .f32 p_w5,
    .param .f32 p_w6,
    .param .f32 p_w7
)
{{
    .shared .align 16 .u32 s_tile[512];
    .shared .align 16 .f32 s_had[1024];
    .reg .pred %p<6>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<44>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<20>;
    .reg .f32 %d<4>;
    .reg .f32 %y<4>;
    .reg .f32 %rw, %wt;

    ld.param.u64 %rd0, [p_trellis];
    ld.param.u64 %rd1, [p_x_rot];
    ld.param.u64 %rd2, [p_svh_f16];
    ld.param.u64 %rd20, [p_out];
    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.param.u32 %r2, [p_packed_u16];
    ld.param.u32 %r40, [p_batch_m];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
{setup}
    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    setp.lt.u32 %p1, %r6, %r36;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    shl.b32 %r14, %r3, 3;
    add.u32 %r14, %r14, %r5;
    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    mul.wide.u32 %rd19, %r1, %r2;
    shl.b64 %rd19, %rd19, 1;

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    cvt.u64.u32 %rd9, %r11;
    shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd13, %r18;
    mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;

    mov.u32 %r13, 0;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_HI4_DONE;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI4_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_HI4_COMP;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI4_COMP:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + 32];
{dec}
    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d0, %d1, %d2, %d3}},
        {{%ma0, %ma1, %ma2, %ma3}},
        {{%mb0, %mb1}},
        {{%d0, %d1, %d2, %d3}};

    add.u64 %rd9, %rd9, 64;
    @%p0 bra L_HI4_LOOP;

L_HI4_DONE:
    shl.b32 %r35, %r11, 7;
    shl.b32 %r39, %r5, 4;
    add.u32 %r39, %r39, %r35;
    add.u32 %r39, %r39, %r18;
    mov.u64 %rd14, s_had;
    cvt.u64.u32 %rd18, %r39; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd14, %rd14, %rd18;

    st.shared.f32 [%rd14 +   0], %d0;
    st.shared.f32 [%rd14 +  32], %d2;
    st.shared.f32 [%rd14 + 512], %d1;
    st.shared.f32 [%rd14 + 544], %d3;

    bar.sync 0;

    setp.ge.u32 %p1, %r5, %r40;
    @%p1 bra L_HI4_EX;

    shl.b32 %r35, %r5, 7;
    shl.b32 %r38, %r6, 2;
    add.u32 %r39, %r35, %r38;
    mov.u64 %rd14, s_had;
    cvt.u64.u32 %rd18, %r39; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd14, %rd14, %rd18;
    ld.shared.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd14];

    shl.b32 %r37, %r3, 7;
    add.u32 %r37, %r37, %r38;
    cvt.u64.u32 %rd6, %r37; shl.b64 %rd6, %rd6, 1;
    add.u64 %rd7, %rd2, %rd6;
    ld.global.nc.v2.u32 {{%r10, %r11}}, [%rd7];

    add.f32 %f8, %f0, %f1; sub.f32 %f9, %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;

    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r14, %r6, 1; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r14, %r6, 2; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r14, %r6, 4; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r14, %r6, 8; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r14, %r6, 16; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;

    ld.param.u32 %r41, [p_mode];
    setp.ne.u32 %p2, %r41, 0;
    @%p2 bra L_HI4_SCATTER;

    mov.f32 %f16, 0f3DB504F3;
    mul.f32 %f4, %f4, %f16; mul.f32 %f5, %f5, %f16;
    mul.f32 %f6, %f6, %f16; mul.f32 %f7, %f7, %f16;
    mul.f32 %f0, %f0, %f4;  mul.f32 %f1, %f1, %f5;
    mul.f32 %f2, %f2, %f6;  mul.f32 %f3, %f3, %f7;

    cvt.u64.u32 %rd21, %r5;
    mul.lo.u64 %rd21, %rd21, %rd17;
    cvt.u64.u32 %rd18, %r37; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd21, %rd21, %rd18;
    add.u64 %rd21, %rd20, %rd21;
    st.global.v4.f32 [%rd21], {{%f0, %f1, %f2, %f3}};
    ret;

L_HI4_SCATTER:
    ld.param.u32 %r42, [p_slots];
    shl.b32 %r43, %r5, 2;
    shr.u32 %r42, %r42, %r43;
    and.b32 %r42, %r42, 15;

    ld.param.f32 %rw, [p_w0];
    ld.param.f32 %wt, [p_w1]; setp.eq.u32 %p3, %r5, 1; selp.f32 %rw, %wt, %rw, %p3;
    ld.param.f32 %wt, [p_w2]; setp.eq.u32 %p3, %r5, 2; selp.f32 %rw, %wt, %rw, %p3;
    ld.param.f32 %wt, [p_w3]; setp.eq.u32 %p3, %r5, 3; selp.f32 %rw, %wt, %rw, %p3;
    ld.param.f32 %wt, [p_w4]; setp.eq.u32 %p3, %r5, 4; selp.f32 %rw, %wt, %rw, %p3;
    ld.param.f32 %wt, [p_w5]; setp.eq.u32 %p3, %r5, 5; selp.f32 %rw, %wt, %rw, %p3;
    ld.param.f32 %wt, [p_w6]; setp.eq.u32 %p3, %r5, 6; selp.f32 %rw, %wt, %rw, %p3;
    ld.param.f32 %wt, [p_w7]; setp.eq.u32 %p3, %r5, 7; selp.f32 %rw, %wt, %rw, %p3;

    mul.f32 %f16, %rw, 0f3DB504F3;
    mul.f32 %f4, %f4, %f16; mul.f32 %f5, %f5, %f16;
    mul.f32 %f6, %f6, %f16; mul.f32 %f7, %f7, %f16;

    cvt.u64.u32 %rd21, %r42;
    mul.lo.u64 %rd21, %rd21, %rd17;
    cvt.u64.u32 %rd18, %r37; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd21, %rd21, %rd18;
    add.u64 %rd21, %rd20, %rd21;

    ld.global.v4.f32 {{%y0, %y1, %y2, %y3}}, [%rd21];
    fma.rn.f32 %y0, %f0, %f4, %y0;
    fma.rn.f32 %y1, %f1, %f5, %y1;
    fma.rn.f32 %y2, %f2, %f6, %y2;
    fma.rn.f32 %y3, %f3, %f7, %y3;
    st.global.v4.f32 [%rd21], {{%y0, %y1, %y2, %y3}};

L_HI4_EX:
    ret;
}}

"#,
        setup = HALFINT_BIT_SETUP_PTX,
        dec = HALFINT_DECODE8_PTX,
    ));

    // 5. dsv41_exl3_dual_tc_grouped_f32 (1nb grouped dual w1/w3)
    s.push_str(&format!(
r#".visible .entry dsv41_exl3_dual_tc_grouped_f32(
    .param .u64 p_desc,
    .param .u64 p_x0_base,
    .param .u64 p_x1_base,
    .param .u64 p_y0_base,
    .param .u64 p_y1_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks
)
{{
    .shared .align 16 .u32 s_tile[512];
    .shared .align 16 .f32 s_red[1024];
    .reg .pred %p<6>;
    .reg .u32 %r<48>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<28>;
    .reg .f32 %f<16>;
    .reg .f32 %d<4>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;
    cvt.u64.u32 %rd25, %r44;
    shl.b64 %rd25, %rd25, 7;
    add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.global.nc.u32 %r45, [%rd25 + 84];
    ld.global.nc.u32 %r40, [%rd25 + 88];

    mov.u32 %r41, %ctaid.y;
    setp.eq.u32 %p0, %r41, 0;
    ld.global.nc.u64 %rd22, [%rd25 +  0]; ld.global.nc.u64 %rd23, [%rd25 + 24]; selp.u64 %rd0, %rd22, %rd23, %p0;
    ld.global.nc.u32 %r42,  [%rd25 + 72]; ld.global.nc.u32 %r43,  [%rd25 + 76]; selp.u32 %r2,  %r42,  %r43,  %p0;
    ld.param.u64 %rd22, [p_x0_base]; ld.param.u64 %rd23, [p_x1_base]; selp.u64 %rd1, %rd22, %rd23, %p0;
    ld.param.u64 %rd22, [p_y0_base]; ld.param.u64 %rd23, [p_y1_base]; selp.u64 %rd2, %rd22, %rd23, %p0;

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;

    mov.u32 %r3, %ctaid.x;
    setp.ge.u32 %p0, %r3, %r1;
    @%p0 bra L_HI5_EX;

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
{setup}
    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    setp.lt.u32 %p1, %r6, %r36;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    mad.lo.u32 %r14, %r5, %r1, %r3;
    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    mul.wide.u32 %rd19, %r1, %r2;
    shl.b64 %rd19, %rd19, 4;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    shl.b32 %r17, %r5, 4;
    add.u32 %r17, %r17, %r11;
    cvt.u64.u32 %rd9, %r17;
    shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd13, %r18;
    mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;

    mov.u32 %r13, %r5;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_HI5_DONE;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI5_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 8;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_HI5_COMP;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI5_COMP:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + 32];
{dec}
    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d0, %d1, %d2, %d3}},
        {{%ma0, %ma1, %ma2, %ma3}},
        {{%mb0, %mb1}},
        {{%d0, %d1, %d2, %d3}};

    add.u64 %rd9, %rd9, 512;
    @%p0 bra L_HI5_LOOP;

L_HI5_DONE:
{tail}
L_HI5_EX:
    ret;
}}

"#,
        setup = HALFINT_BIT_SETUP_PTX,
        dec = HALFINT_DECODE8_PTX,
        tail = S_RED_STORE_TAIL_PTX.replace("L_EX", "L_HI5_EX"),
    ));

    // 6. dsv41_exl3_tc_grouped_f32 (1nb grouped w2)
    s.push_str(&format!(
r#".visible .entry dsv41_exl3_tc_grouped_f32(
    .param .u64 p_desc,
    .param .u64 p_x_base,
    .param .u64 p_y_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks
)
{{
    .shared .align 16 .u32 s_tile[512];
    .shared .align 16 .f32 s_red[1024];
    .reg .pred %p<6>;
    .reg .u32 %r<48>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<28>;
    .reg .f32 %f<16>;
    .reg .f32 %d<4>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;
    cvt.u64.u32 %rd25, %r44;
    shl.b64 %rd25, %rd25, 7;
    add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.global.nc.u64 %rd0, [%rd25 + 48];
    ld.global.nc.u32 %r2,  [%rd25 + 80];
    ld.global.nc.u32 %r45, [%rd25 + 84];
    ld.global.nc.u32 %r40, [%rd25 + 88];

    ld.param.u64 %rd1, [p_x_base];
    ld.param.u64 %rd2, [p_y_base];
    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;

    mov.u32 %r3, %ctaid.x;
    setp.ge.u32 %p0, %r3, %r1;
    @%p0 bra L_HI6_EX;

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
{setup}
    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    setp.lt.u32 %p1, %r6, %r36;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    mad.lo.u32 %r14, %r5, %r1, %r3;
    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    mul.wide.u32 %rd19, %r1, %r2;
    shl.b64 %rd19, %rd19, 4;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    shl.b32 %r17, %r5, 4;
    add.u32 %r17, %r17, %r11;
    cvt.u64.u32 %rd9, %r17;
    shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd13, %r18;
    mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;

    mov.u32 %r13, %r5;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_HI6_DONE;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI6_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 8;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_HI6_COMP;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI6_COMP:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + 32];
{dec}
    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d0, %d1, %d2, %d3}},
        {{%ma0, %ma1, %ma2, %ma3}},
        {{%mb0, %mb1}},
        {{%d0, %d1, %d2, %d3}};

    add.u64 %rd9, %rd9, 512;
    @%p0 bra L_HI6_LOOP;

L_HI6_DONE:
{tail}
L_HI6_EX:
    ret;
}}

"#,
        setup = HALFINT_BIT_SETUP_PTX,
        dec = HALFINT_DECODE8_PTX,
        tail = S_RED_STORE_TAIL_PTX.replace("L_EX", "L_HI6_EX"),
    ));

    // 7. dsv41_exl3_dual_tc_8nb_grouped_f32 (zero-cache-line-waste 8nb grouped dual w1/w3!)
    s.push_str(&format!(
r#".visible .entry dsv41_exl3_dual_tc_8nb_grouped_f32(
    .param .u64 p_desc,
    .param .u64 p_x0_base,
    .param .u64 p_x1_base,
    .param .u64 p_y0_base,
    .param .u64 p_y1_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks
)
{{
    .shared .align 16 .u32 s_tile[512];
    .reg .pred %p<6>;
    .reg .u32 %r<48>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<28>;
    .reg .f32 %f<8>;
    .reg .f32 %d<4>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;
    cvt.u64.u32 %rd25, %r44;
    shl.b64 %rd25, %rd25, 7;
    add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.global.nc.u32 %r45, [%rd25 + 84];
    ld.global.nc.u32 %r40, [%rd25 + 88];

    mov.u32 %r41, %ctaid.y;
    setp.eq.u32 %p0, %r41, 0;
    ld.global.nc.u64 %rd22, [%rd25 +  0]; ld.global.nc.u64 %rd23, [%rd25 + 24]; selp.u64 %rd0, %rd22, %rd23, %p0;
    ld.global.nc.u32 %r42,  [%rd25 + 72]; ld.global.nc.u32 %r43,  [%rd25 + 76]; selp.u32 %r2,  %r42,  %r43,  %p0;
    ld.param.u64 %rd22, [p_x0_base]; ld.param.u64 %rd23, [p_x1_base]; selp.u64 %rd1, %rd22, %rd23, %p0;
    ld.param.u64 %rd22, [p_y0_base]; ld.param.u64 %rd23, [p_y1_base]; selp.u64 %rd2, %rd22, %rd23, %p0;

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;

    shl.b32 %r14, %r3, 3;
    add.u32 %r14, %r14, %r5;
    setp.ge.u32 %p0, %r14, %r1;
    @%p0 bra L_HI7_EX;
{setup}
    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    setp.lt.u32 %p1, %r6, %r36;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    mul.wide.u32 %rd19, %r1, %r2;
    shl.b64 %rd19, %rd19, 1;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    cvt.u64.u32 %rd9, %r11;
    shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd13, %r18;
    mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;

    mov.u32 %r13, 0;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_HI7_DONE;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI7_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_HI7_COMP;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI7_COMP:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + 32];
{dec}
    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d0, %d1, %d2, %d3}},
        {{%ma0, %ma1, %ma2, %ma3}},
        {{%mb0, %mb1}},
        {{%d0, %d1, %d2, %d3}};

    add.u64 %rd9, %rd9, 64;
    @%p0 bra L_HI7_LOOP;

L_HI7_DONE:
    shl.b32 %r35, %r14, 4;
    add.u32 %r35, %r35, %r18;
    cvt.u64.u32 %rd20, %r35; shl.b64 %rd20, %rd20, 2;
    cvt.u64.u32 %rd21, %r11; mul.lo.u64 %rd21, %rd21, %rd17;
    add.u64 %rd20, %rd20, %rd21;
    add.u64 %rd20, %rd2, %rd20;

    setp.lt.u32 %p1, %r11, %r40;
    @%p1 st.global.f32 [%rd20 +  0], %d0;
    @%p1 st.global.f32 [%rd20 + 32], %d2;

    add.u32 %r38, %r11, 1;
    setp.lt.u32 %p2, %r38, %r40;
    add.u64 %rd20, %rd20, %rd17;
    @%p2 st.global.f32 [%rd20 +  0], %d1;
    @%p2 st.global.f32 [%rd20 + 32], %d3;

L_HI7_EX:
    ret;
}}

"#,
        setup = HALFINT_BIT_SETUP_PTX,
        dec = HALFINT_DECODE8_PTX,
    ));

    // 8. dsv41_exl3_tc_8nb_grouped_f32 (zero-cache-line-waste 8nb grouped w2!)
    s.push_str(&format!(
r#".visible .entry dsv41_exl3_tc_8nb_grouped_f32(
    .param .u64 p_desc,
    .param .u64 p_x_base,
    .param .u64 p_y_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks
)
{{
    .shared .align 16 .u32 s_tile[512];
    .reg .pred %p<6>;
    .reg .u32 %r<48>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<28>;
    .reg .f32 %f<8>;
    .reg .f32 %d<4>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;
    cvt.u64.u32 %rd25, %r44;
    shl.b64 %rd25, %rd25, 7;
    add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.global.nc.u64 %rd0, [%rd25 + 48];
    ld.global.nc.u32 %r2,  [%rd25 + 80];
    ld.global.nc.u32 %r45, [%rd25 + 84];
    ld.global.nc.u32 %r40, [%rd25 + 88];

    ld.param.u64 %rd1, [p_x_base];
    ld.param.u64 %rd2, [p_y_base];
    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;

    shl.b32 %r14, %r3, 3;
    add.u32 %r14, %r14, %r5;
    setp.ge.u32 %p0, %r14, %r1;
    @%p0 bra L_HI8_EX;
{setup}
    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    setp.lt.u32 %p1, %r6, %r36;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    mul.wide.u32 %rd19, %r1, %r2;
    shl.b64 %rd19, %rd19, 1;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    cvt.u64.u32 %rd9, %r11;
    shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd13, %r18;
    mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;

    mov.u32 %r13, 0;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_HI8_DONE;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI8_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_HI8_COMP;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI8_COMP:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + 32];
{dec}
    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d0, %d1, %d2, %d3}},
        {{%ma0, %ma1, %ma2, %ma3}},
        {{%mb0, %mb1}},
        {{%d0, %d1, %d2, %d3}};

    add.u64 %rd9, %rd9, 64;
    @%p0 bra L_HI8_LOOP;

L_HI8_DONE:
    shl.b32 %r35, %r14, 4;
    add.u32 %r35, %r35, %r18;
    cvt.u64.u32 %rd20, %r35; shl.b64 %rd20, %rd20, 2;
    cvt.u64.u32 %rd21, %r11; mul.lo.u64 %rd21, %rd21, %rd17;
    add.u64 %rd20, %rd20, %rd21;
    add.u64 %rd20, %rd2, %rd20;

    setp.lt.u32 %p1, %r11, %r40;
    @%p1 st.global.f32 [%rd20 +  0], %d0;
    @%p1 st.global.f32 [%rd20 + 32], %d2;

    add.u32 %r38, %r11, 1;
    setp.lt.u32 %p2, %r38, %r40;
    add.u64 %rd20, %rd20, %rd17;
    @%p2 st.global.f32 [%rd20 +  0], %d1;
    @%p2 st.global.f32 [%rd20 + 32], %d3;

L_HI8_EX:
    ret;
}}

"#,
        setup = HALFINT_BIT_SETUP_PTX,
        dec = HALFINT_DECODE8_PTX,
    ));

    // 9. dsv41_exl3_tc_4nb_f32 (4nb split-K TC GEMM)
    s.push_str(&format!(
r#".visible .entry dsv41_exl3_tc_4nb_f32(
    .param .u64 p_trellis,
    .param .u64 p_x_rot,
    .param .u64 p_y_rot,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks,
    .param .u32 p_packed_u16,
    .param .u32 p_batch_m
)
{{
    .shared .align 16 .u32 s_tile[256];
    .reg .pred %p<6>;
    .reg .u32 %r<48>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<24>;
    .reg .f32 %f<8>;
    .reg .f32 %d<4>;

    ld.param.u64 %rd0, [p_trellis];
    ld.param.u64 %rd1, [p_x_rot];
    ld.param.u64 %rd2, [p_y_rot];
    ld.param.u32 %r0,  [p_k_blocks];
    ld.param.u32 %r1,  [p_n_blocks];
    ld.param.u32 %r2,  [p_packed_u16];
    ld.param.u32 %r40, [p_batch_m];

    mov.u32 %r3,  %ctaid.x;
    mov.u32 %r41, %ctaid.y;
    mov.u32 %r42, %nctaid.y;
    mov.u32 %r4,  %tid.x;
    shr.u32 %r5,  %r4, 5;
    and.b32 %r6,  %r4, 31;

    shl.b32 %r14, %r3, 2;
    add.u32 %r14, %r14, %r5;
    setp.ge.u32 %p0, %r14, %r1;
    @%p0 bra L_HI9_EX;

    div.u32 %r43, %r0, %r42;
    mul.lo.u32 %r44, %r41, %r43;
    add.u32 %r46, %r41, 1;
    setp.eq.u32 %p0, %r46, %r42;
    add.u32 %r45, %r44, %r43;
    selp.u32 %r45, %r0, %r45, %p0;

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;
{setup}
    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    setp.lt.u32 %p1, %r6, %r36;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    mul.wide.u32 %rd19, %r1, %r2;
    shl.b64 %rd19, %rd19, 1;

    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    cvt.u64.u32 %rd22, %r44;
    mul.lo.u64 %rd22, %rd22, %rd19;
    add.u64 %rd5, %rd5, %rd22;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    cvt.u64.u32 %rd9, %r11;
    shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd22, %r44;
    shl.b64 %rd22, %rd22, 6;
    add.u64 %rd9, %rd9, %rd22;
    cvt.u64.u32 %rd13, %r18;
    mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;

    mov.u32 %r13, %r44;
    setp.lt.u32 %p0, %r13, %r45;
    @!%p0 bra L_HI9_DONE;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI9_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p0, %r13, %r45;
    @!%p0 bra L_HI9_COMP;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI9_COMP:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + 32];
{dec}
    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d0, %d1, %d2, %d3}},
        {{%ma0, %ma1, %ma2, %ma3}},
        {{%mb0, %mb1}},
        {{%d0, %d1, %d2, %d3}};

    add.u64 %rd9, %rd9, 64;
    @%p0 bra L_HI9_LOOP;

L_HI9_DONE:
    shl.b32 %r35, %r14, 4;
    add.u32 %r35, %r35, %r18;
    cvt.u64.u32 %rd20, %r35; shl.b64 %rd20, %rd20, 2;
    cvt.u64.u32 %rd21, %r11; mul.lo.u64 %rd21, %rd21, %rd17;
    add.u64 %rd20, %rd20, %rd21;
    mul.wide.u32 %rd22, %r41, %r40;
    mul.lo.u64 %rd22, %rd22, %rd17;
    add.u64 %rd20, %rd20, %rd22;
    add.u64 %rd20, %rd2, %rd20;

    setp.lt.u32 %p1, %r11, %r40;
    @%p1 st.global.f32 [%rd20 +  0], %d0;
    @%p1 st.global.f32 [%rd20 + 32], %d2;

    add.u32 %r38, %r11, 1;
    setp.lt.u32 %p2, %r38, %r40;
    add.u64 %rd20, %rd20, %rd17;
    @%p2 st.global.f32 [%rd20 +  0], %d1;
    @%p2 st.global.f32 [%rd20 + 32], %d3;

L_HI9_EX:
    ret;
}}
"#,
        setup = HALFINT_BIT_SETUP_PTX,
        dec = HALFINT_DECODE8_PTX,
    ));

    // 9b. dsv41_exl3_grouped_tc_4nb_f32 (4-contiguous-nb Split-K TC for wo_a, 0% 5bpw cache-line waste!)
    //     grid = (n_blocks / 4, o_groups, split_k), block = (128, 1, 1).
    s.push_str(&format!(
r#".visible .entry dsv41_exl3_grouped_tc_4nb_f32(
    .param .u64 p_tr_base,
    .param .u64 p_slice_meta,
    .param .u64 p_x_all,
    .param .u64 p_y_all,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks,
    .param .u32 p_batch_m
)
{{
    .shared .align 16 .u32 s_tile[256];
    .reg .pred %p<6>;
    .reg .u32 %r<48>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<28>;
    .reg .f32 %f<8>;
    .reg .f32 %d<4>;

    ld.param.u64 %rd0, [p_tr_base];
    ld.param.u64 %rd22, [p_slice_meta];
    ld.param.u64 %rd1, [p_x_all];
    ld.param.u64 %rd2, [p_y_all];
    ld.param.u32 %r0,  [p_k_blocks];
    ld.param.u32 %r1,  [p_n_blocks];
    ld.param.u32 %r40, [p_batch_m];

    mov.u32 %r3,  %ctaid.x;
    mov.u32 %r47, %ctaid.y;
    mov.u32 %r41, %ctaid.z;
    mov.u32 %r42, %nctaid.z;
    mov.u32 %r4,  %tid.x;
    shr.u32 %r5,  %r4, 5;
    and.b32 %r6,  %r4, 31;

    shl.b32 %r14, %r3, 2;
    add.u32 %r14, %r14, %r5;
    setp.ge.u32 %p0, %r14, %r1;
    @%p0 bra L_HI9G_EX;

    cvt.u64.u32 %rd23, %r47; shl.b64 %rd23, %rd23, 4;
    add.u64 %rd23, %rd22, %rd23;
    ld.global.nc.u64 %rd24, [%rd23 + 0];
    ld.global.nc.u64 %rd25, [%rd23 + 8];
    add.u64 %rd0, %rd0, %rd24;
    cvt.u32.u64 %r2, %rd25;

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;

    mul.wide.u32 %rd24, %r47, %r40;
    mul.lo.u64 %rd25, %rd24, %rd16; add.u64 %rd1, %rd1, %rd25;
    mul.lo.u64 %rd25, %rd24, %rd17; add.u64 %rd2, %rd2, %rd25;
    mov.u32 %r43, %nctaid.y;
    mul.lo.u32 %r44, %r43, %r40;
    mul.wide.u32 %rd26, %r41, %r44;
    mul.lo.u64 %rd26, %rd26, %rd17;
    add.u64 %rd2, %rd2, %rd26;

    div.u32 %r43, %r0, %r42;
    mul.lo.u32 %r44, %r41, %r43;
    add.u32 %r46, %r41, 1;
    setp.eq.u32 %p0, %r46, %r42;
    add.u32 %r45, %r44, %r43;
    selp.u32 %r45, %r0, %r45, %p0;
{setup}
    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    setp.lt.u32 %p1, %r6, %r36;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    mul.wide.u32 %rd19, %r1, %r2;
    shl.b64 %rd19, %rd19, 1;

    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    cvt.u64.u32 %rd22, %r44;
    mul.lo.u64 %rd22, %rd22, %rd19;
    add.u64 %rd5, %rd5, %rd22;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    cvt.u64.u32 %rd9, %r11;
    shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd22, %r44;
    shl.b64 %rd22, %rd22, 6;
    add.u64 %rd9, %rd9, %rd22;
    cvt.u64.u32 %rd13, %r18;
    mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;

    mov.u32 %r13, %r44;
    setp.lt.u32 %p0, %r13, %r45;
    @!%p0 bra L_HI9G_DONE;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI9G_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p0, %r13, %r45;
    @!%p0 bra L_HI9G_COMP;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI9G_COMP:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + 32];
{dec}
    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d0, %d1, %d2, %d3}},
        {{%ma0, %ma1, %ma2, %ma3}},
        {{%mb0, %mb1}},
        {{%d0, %d1, %d2, %d3}};

    add.u64 %rd9, %rd9, 64;
    @%p0 bra L_HI9G_LOOP;

L_HI9G_DONE:
    shl.b32 %r35, %r14, 4;
    add.u32 %r35, %r35, %r18;
    cvt.u64.u32 %rd20, %r35; shl.b64 %rd20, %rd20, 2;
    cvt.u64.u32 %rd21, %r11; mul.lo.u64 %rd21, %rd21, %rd17;
    add.u64 %rd20, %rd20, %rd21;
    add.u64 %rd20, %rd2, %rd20;

    setp.lt.u32 %p1, %r11, %r40;
    @%p1 st.global.f32 [%rd20 +  0], %d0;
    @%p1 st.global.f32 [%rd20 + 32], %d2;

    add.u32 %r38, %r11, 1;
    setp.lt.u32 %p2, %r38, %r40;
    add.u64 %rd20, %rd20, %rd17;
    @%p2 st.global.f32 [%rd20 +  0], %d1;
    @%p2 st.global.f32 [%rd20 + 32], %d3;

L_HI9G_EX:
    ret;
}}
"#,
        setup = HALFINT_BIT_SETUP_PTX,
        dec = HALFINT_DECODE8_PTX,
    ));

    // 9c. dsv41_exl3_dual_tc_4nb_f32 (4-contiguous-nb Split-K Dual TC for wq_a+wkv & shared w1+w3!)
    //     grid = (max(n0, n1) / 4, 2, split_k), block = (128, 1, 1).
    s.push_str(&format!(
r#".visible .entry dsv41_exl3_dual_tc_4nb_f32(
    .param .u64 p_tr0,
    .param .u64 p_tr1,
    .param .u64 p_x0,
    .param .u64 p_x1,
    .param .u64 p_y0,
    .param .u64 p_y1,
    .param .u32 p_k_blocks,
    .param .u32 p_n0,
    .param .u32 p_n1,
    .param .u32 p_packed0,
    .param .u32 p_packed1,
    .param .u32 p_batch_m
)
{{
    .shared .align 16 .u32 s_tile[256];
    .reg .pred %p<6>;
    .reg .u32 %r<48>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<28>;
    .reg .f32 %f<8>;
    .reg .f32 %d<4>;

    mov.u32 %r47, %ctaid.y;
    setp.eq.u32 %p0, %r47, 0;
    ld.param.u64 %rd22, [p_tr0]; ld.param.u64 %rd23, [p_tr1]; selp.u64 %rd0, %rd22, %rd23, %p0;
    ld.param.u64 %rd22, [p_x0];  ld.param.u64 %rd23, [p_x1];  selp.u64 %rd1, %rd22, %rd23, %p0;
    ld.param.u64 %rd22, [p_y0];  ld.param.u64 %rd23, [p_y1];  selp.u64 %rd2, %rd22, %rd23, %p0;
    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r42, [p_n0];      ld.param.u32 %r43, [p_n1];      selp.u32 %r1, %r42, %r43, %p0;
    ld.param.u32 %r42, [p_packed0]; ld.param.u32 %r43, [p_packed1]; selp.u32 %r2, %r42, %r43, %p0;
    ld.param.u32 %r40, [p_batch_m];

    mov.u32 %r3,  %ctaid.x;
    mov.u32 %r41, %ctaid.z;
    mov.u32 %r42, %nctaid.z;
    mov.u32 %r4,  %tid.x;
    shr.u32 %r5,  %r4, 5;
    and.b32 %r6,  %r4, 31;

    shl.b32 %r14, %r3, 2;
    add.u32 %r14, %r14, %r5;
    setp.ge.u32 %p0, %r14, %r1;
    @%p0 bra L_HI9D_EX;

    div.u32 %r43, %r0, %r42;
    mul.lo.u32 %r44, %r41, %r43;
    add.u32 %r46, %r41, 1;
    setp.eq.u32 %p0, %r46, %r42;
    add.u32 %r45, %r44, %r43;
    selp.u32 %r45, %r0, %r45, %p0;

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;
{setup}
    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    setp.lt.u32 %p1, %r6, %r36;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    mul.wide.u32 %rd19, %r1, %r2;
    shl.b64 %rd19, %rd19, 1;

    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    cvt.u64.u32 %rd22, %r44;
    mul.lo.u64 %rd22, %rd22, %rd19;
    add.u64 %rd5, %rd5, %rd22;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    cvt.u64.u32 %rd9, %r11;
    shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd22, %r44;
    shl.b64 %rd22, %rd22, 6;
    add.u64 %rd9, %rd9, %rd22;
    cvt.u64.u32 %rd13, %r18;
    mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;

    mov.u32 %r13, %r44;
    setp.lt.u32 %p0, %r13, %r45;
    @!%p0 bra L_HI9D_DONE;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI9D_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p0, %r13, %r45;
    @!%p0 bra L_HI9D_COMP;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI9D_COMP:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + 32];
{dec}
    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d0, %d1, %d2, %d3}},
        {{%ma0, %ma1, %ma2, %ma3}},
        {{%mb0, %mb1}},
        {{%d0, %d1, %d2, %d3}};

    add.u64 %rd9, %rd9, 64;
    @%p0 bra L_HI9D_LOOP;

L_HI9D_DONE:
    shl.b32 %r35, %r14, 4;
    add.u32 %r35, %r35, %r18;
    cvt.u64.u32 %rd20, %r35; shl.b64 %rd20, %rd20, 2;
    cvt.u64.u32 %rd21, %r11; mul.lo.u64 %rd21, %rd21, %rd17;
    add.u64 %rd20, %rd20, %rd21;
    mul.wide.u32 %rd22, %r41, %r40;
    mul.lo.u64 %rd22, %rd22, %rd17;
    add.u64 %rd20, %rd20, %rd22;
    add.u64 %rd20, %rd2, %rd20;

    setp.lt.u32 %p1, %r11, %r40;
    @%p1 st.global.f32 [%rd20 +  0], %d0;
    @%p1 st.global.f32 [%rd20 + 32], %d2;

    add.u32 %r38, %r11, 1;
    setp.lt.u32 %p2, %r38, %r40;
    add.u64 %rd20, %rd20, %rd17;
    @%p2 st.global.f32 [%rd20 +  0], %d1;
    @%p2 st.global.f32 [%rd20 + 32], %d3;

L_HI9D_EX:
    ret;
}}
"#,
        setup = HALFINT_BIT_SETUP_PTX,
        dec = HALFINT_DECODE8_PTX,
    ));

    // =========================================================================
    // 10. dsv41_prefill_had128_gather_pre2_f32: Arbitrary-Index Grouped Prefill Gather + Dual H_128!
    //     Identical math to `exl3_had128_gather_pre2_grouped_f32`, reading `tok_m = p_tok_idx[row_off + ai]`
    //     so prefill chunks (`c <= 2048`) execute in 5 grouped launches with ZERO `copy_dtod_async`!
    //     grid = (dim_chunks, 8, num_sub), block = (32, 1, 1).
    // =========================================================================
    s.push_str(
        r#"
.visible .entry dsv41_prefill_had128_gather_pre2_f32(
    .param .u64 p_desc,
    .param .u64 p_in,
    .param .u64 p_tok_idx,
    .param .u64 p_out1,
    .param .u64 p_out2,
    .param .u32 p_chunks_per_row
)
{
    .reg .pred %p<3>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<22>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<18>;
    .reg .f32 %x<4>;

    ld.param.u64 %rd13, [p_desc];
    mov.u32 %r18, %ctaid.z;       // sub idx e
    cvt.u64.u32 %rd14, %r18;
    shl.b64 %rd14, %rd14, 7;      // e * 128
    add.u64 %rd14, %rd13, %rd14;

    mov.u32 %r4, %ctaid.y;        // ai = 0..7
    ld.global.nc.u32 %r19, [%rd14 + 88]; // run_m
    setp.ge.u32 %p0, %r4, %r19;
    @%p0 bra L_PFG_EX;

    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd15, [p_tok_idx];
    ld.param.u64 %rd1, [p_out1];
    ld.param.u64 %rd2, [p_out2];
    ld.param.u32 %r0, [p_chunks_per_row];
    ld.global.nc.u64 %rd11, [%rd14 + 8];  // w1_suh
    ld.global.nc.u64 %rd12, [%rd14 + 32]; // w3_suh
    ld.global.nc.u32 %r1,   [%rd14 + 84]; // row_off

    add.u32 %r2, %r1, %r4;        // dst_row = row_off + ai
    cvt.u64.u32 %rd16, %r2; shl.b64 %rd16, %rd16, 2;
    add.u64 %rd16, %rd15, %rd16;
    ld.global.nc.u32 %r17, [%rd16]; // tok_m = p_tok_idx[dst_row]

    mov.u32 %r5, %ctaid.x;        // chunk
    mov.u32 %r3, %tid.x;          // lane 0..31
    shl.b32 %r6, %r5, 7;
    shl.b32 %r7, %r3, 2;
    add.u32 %r8, %r6, %r7;

    mul.lo.u32 %r9, %r17, %r0; shl.b32 %r9, %r9, 7; add.u32 %r9, %r9, %r8;
    cvt.u64.u32 %rd3, %r9; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;

    mul.lo.u32 %r1, %r2, %r0; shl.b32 %r1, %r1, 7; add.u32 %r1, %r1, %r8;
    cvt.u64.u32 %rd8, %r1; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd5, %rd1, %rd8;
    add.u64 %rd9, %rd2, %rd8;

    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 1;
    add.u64 %rd7, %rd11, %rd6;
    add.u64 %rd10, %rd12, %rd6;

    ld.global.nc.v4.f32 {%x0, %x1, %x2, %x3}, [%rd4];

    // Pass 1: H_128(x * w1_suh) / sqrt(128) -> out1
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd7];
    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %x0, %f4; mul.f32 %f1, %x1, %f5;
    mul.f32 %f2, %x2, %f6; mul.f32 %f3, %x3, %f7;

    add.f32 %f8, %f0, %f1; sub.f32 %f9, %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;
    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 1; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 2; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 4; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 8; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 16; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    mul.f32 %f0, %f0, 0f3DB504F3; mul.f32 %f1, %f1, 0f3DB504F3;
    mul.f32 %f2, %f2, 0f3DB504F3; mul.f32 %f3, %f3, 0f3DB504F3;
    st.global.v4.f32 [%rd5], {%f0, %f1, %f2, %f3};

    // Pass 2: H_128(x * w3_suh) / sqrt(128) -> out2
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd10];
    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %x0, %f4; mul.f32 %f1, %x1, %f5;
    mul.f32 %f2, %x2, %f6; mul.f32 %f3, %x3, %f7;

    add.f32 %f8, %f0, %f1; sub.f32 %f9, %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;
    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 1; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 2; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 4; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 8; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 16; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    mul.f32 %f0, %f0, 0f3DB504F3; mul.f32 %f1, %f1, 0f3DB504F3;
    mul.f32 %f2, %f2, 0f3DB504F3; mul.f32 %f3, %f3, 0f3DB504F3;
    st.global.v4.f32 [%rd9], {%f0, %f1, %f2, %f3};

L_PFG_EX:
    ret;
}

// =========================================================================
// 11. dsv41_prefill_had128_scatter_slot_f32: Arbitrary-Index Disjoint Slot Scatter!
//     Writes `H_128(y_rot[row_off + ai]) * svh * rw` directly into
//     `p_moe_slots[(tok_m * 8 + rk) * dim + col]`. 0-ULP identical to `exl3_had128_scatter_slot_grouped_f32`.
//     grid = (dim_chunks, 8, num_sub), block = (32, 1, 1).
// =========================================================================
.visible .entry dsv41_prefill_had128_scatter_slot_f32(
    .param .u64 p_desc,
    .param .u64 p_in_rot,
    .param .u64 p_tok_idx,
    .param .u64 p_rk,
    .param .u64 p_moe_slots,
    .param .u32 p_chunks_per_row,
    .param .u64 p_rw
)
{
    .reg .pred %p<3>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<26>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<20>;
    .reg .f32 %rw;

    ld.param.u64 %rd10, [p_desc];
    mov.u32 %r19, %ctaid.z;       // sub idx e
    cvt.u64.u32 %rd11, %r19;
    shl.b64 %rd11, %rd11, 7;
    add.u64 %rd11, %rd10, %rd11;

    mov.u32 %r4, %ctaid.y;        // ai = 0..7
    ld.global.nc.u32 %r20, [%rd11 + 88]; // run_m
    setp.ge.u32 %p0, %r4, %r20;
    @%p0 bra L_PFS_RET;

    ld.param.u64 %rd0,  [p_in_rot];
    ld.param.u64 %rd14, [p_tok_idx];
    ld.param.u64 %rd15, [p_rk];
    ld.param.u64 %rd1,  [p_moe_slots];
    ld.param.u32 %r0,   [p_chunks_per_row];

    ld.global.nc.u32 %r21, [%rd11 + 84]; // row_off
    add.u32 %r22, %r21, %r4;             // src_row = row_off + ai
    cvt.u64.u32 %rd16, %r22; shl.b64 %rd16, %rd16, 2;
    add.u64 %rd17, %rd14, %rd16;
    ld.global.nc.u32 %r17, [%rd17];      // tok_m
    add.u64 %rd17, %rd15, %rd16;
    ld.global.nc.u32 %r24, [%rd17];      // rk (0..7)

    mov.u32 %r5, %ctaid.x;        // chunk
    mov.u32 %r3, %tid.x;          // lane 0..31
    shl.b32 %r6, %r5, 7;
    shl.b32 %r7, %r3, 2;
    add.u32 %r8, %r6, %r7;
    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 1;

    shl.b32 %r25, %r17, 3;
    add.u32 %r25, %r25, %r24;            // slot_row = tok_m * 8 + rk
    mul.lo.u32 %r1, %r25, %r0; shl.b32 %r1, %r1, 7; add.u32 %r1, %r1, %r8;
    cvt.u64.u32 %rd8, %r1; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd5, %rd1, %rd8;            // &moe_slots[tok_m, rk, col_base]

    ld.global.nc.u64 %rd2, [%rd11 + 64]; // w2_svh
    ld.param.u64 %rd12, [p_rw];
    setp.ne.u64 %p2, %rd12, 0;
    @%p2 bra L_PFS_RW_ARR;
    cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd12, %rd11, %rd12;
    ld.global.nc.f32 %rw, [%rd12 + 96];  // desc[e].w[ai]
    bra L_PFS_RW_DONE;
L_PFS_RW_ARR:
    add.u64 %rd12, %rd12, %rd16;
    ld.global.nc.f32 %rw, [%rd12];       // p_rw[src_row]
L_PFS_RW_DONE:

    mul.lo.u32 %r9, %r22, %r0; shl.b32 %r9, %r9, 7; add.u32 %r9, %r9, %r8;
    cvt.u64.u32 %rd3, %r9; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd7, %rd2, %rd6;

    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd7];

    add.rn.f32 %f8, %f0, %f1; sub.rn.f32 %f9, %f0, %f1;
    add.rn.f32 %f10, %f2, %f3; sub.rn.f32 %f11, %f2, %f3;
    add.rn.f32 %f0, %f8, %f10; add.rn.f32 %f1, %f9, %f11;
    sub.rn.f32 %f2, %f8, %f10; sub.rn.f32 %f3, %f9, %f11;
    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 1; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.rn.f32 %f0, %f0, %f12; add.rn.f32 %f1, %f1, %f13; add.rn.f32 %f2, %f2, %f14; add.rn.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 2; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.rn.f32 %f0, %f0, %f12; add.rn.f32 %f1, %f1, %f13; add.rn.f32 %f2, %f2, %f14; add.rn.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 4; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.rn.f32 %f0, %f0, %f12; add.rn.f32 %f1, %f1, %f13; add.rn.f32 %f2, %f2, %f14; add.rn.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 8; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.rn.f32 %f0, %f0, %f12; add.rn.f32 %f1, %f1, %f13; add.rn.f32 %f2, %f2, %f14; add.rn.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 16; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.rn.f32 %f0, %f0, %f12; add.rn.f32 %f1, %f1, %f13; add.rn.f32 %f2, %f2, %f14; add.rn.f32 %f3, %f3, %f15;

    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;

    mul.rn.f32 %f16, %rw, 0f3DB504F3;
    mul.rn.f32 %f4, %f4, %f16; mul.rn.f32 %f5, %f5, %f16;
    mul.rn.f32 %f6, %f6, %f16; mul.rn.f32 %f7, %f7, %f16;

    mul.rn.f32 %f0, %f0, %f4;
    mul.rn.f32 %f1, %f1, %f5;
    mul.rn.f32 %f2, %f2, %f6;
    mul.rn.f32 %f3, %f3, %f7;

    st.global.v4.f32 [%rd5], {%f0, %f1, %f2, %f3};

L_PFS_RET:
    ret;
}

// =========================================================================
// 12. dsv41_prefill_scatter_raw_slots_f32: Scatter CPU-computed rows into `d_moe_slots_chunk`.
//     grid = ((dim/4 + 255) / 256, n_rows, 1), block = (256, 1, 1).
// =========================================================================
.visible .entry dsv41_prefill_scatter_raw_slots_f32(
    .param .u64 p_src_rows,
    .param .u64 p_tok_idx,
    .param .u64 p_rk,
    .param .u64 p_moe_slots,
    .param .u32 p_dim_v4
)
{
    .reg .pred %p0;
    .reg .u32 %r<10>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<4>;

    ld.param.u32 %r0, [p_dim_v4];
    mov.u32 %r1, %ctaid.x;
    shl.b32 %r1, %r1, 8;
    mov.u32 %r2, %tid.x;
    add.u32 %r1, %r1, %r2;        // col_v4
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_PSR_RET;

    mov.u32 %r3, %ctaid.y;        // row
    ld.param.u64 %rd0, [p_src_rows];
    ld.param.u64 %rd1, [p_tok_idx];
    ld.param.u64 %rd2, [p_rk];
    ld.param.u64 %rd3, [p_moe_slots];

    cvt.u64.u32 %rd4, %r3; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd1, %rd4; ld.global.nc.u32 %r4, [%rd5]; // tok_m
    add.u64 %rd5, %rd2, %rd4; ld.global.nc.u32 %r5, [%rd5]; // rk

    mul.lo.u32 %r6, %r3, %r0; add.u32 %r6, %r6, %r1;
    cvt.u64.u32 %rd6, %r6; shl.b64 %rd6, %rd6, 4;
    add.u64 %rd6, %rd0, %rd6;

    shl.b32 %r7, %r4, 3; add.u32 %r7, %r7, %r5; // slot_row = tok_m * 8 + rk
    mul.lo.u32 %r8, %r7, %r0; add.u32 %r8, %r8, %r1;
    cvt.u64.u32 %rd7, %r8; shl.b64 %rd7, %rd7, 4;
    add.u64 %rd7, %rd3, %rd7;

    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd6];
    st.global.v4.f32 [%rd7], {%f0, %f1, %f2, %f3};

L_PSR_RET:
    ret;
}
"#,
    );

    // 13. dsv41_exl3_dequant_f16: Dequantize strip `[nb_off .. nb_off+nb_cnt, 0..k_blocks]`
    //     of ANY integer or half-integer EXL3 `mul1` trellis into row-major `f16[nb_cnt*16, K]`.
    //     Uses `nb` outer / `kb` inner warp assignment + `s_out[1024]` staging + coalesced
    //     16-byte `st.global.v4.u32` stores (256B contiguous L2 lines across 8 warps, 0-ULP identical!).
    //     grid = ((nb_cnt * k_blocks + 7) / 8, 1, 1), block = (256, 1, 1) [8 warps = 8 tiles].
    s.push_str(&format!(
r#".visible .entry dsv41_exl3_dequant_f16(
    .param .u64 p_trellis,
    .param .u64 p_w_f16,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks,
    .param .u32 p_nb_off,
    .param .u32 p_nb_cnt,
    .param .u32 p_packed_u16
)
{{
    .shared .align 16 .u32 s_tile[512];
    .shared .align 16 .u32 s_out[1024];
    .reg .pred %p<6>;
    .reg .u32 %r<44>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<16>;

    ld.param.u64 %rd0, [p_trellis];
    ld.param.u64 %rd1, [p_w_f16];
    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.param.u32 %r40, [p_nb_off];
    ld.param.u32 %r41, [p_nb_cnt];
    ld.param.u32 %r2, [p_packed_u16];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;

    shl.b32 %r11, %r3, 3;
    add.u32 %r11, %r11, %r5;
    mul.lo.u32 %r12, %r41, %r0;
    setp.ge.u32 %p0, %r11, %r12;
    @%p0 bra L_DEQ_RET;

{setup}
    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    div.u32 %r14, %r11, %r0;
    rem.u32 %r13, %r11, %r0;
    add.u32 %r17, %r40, %r14;
    mad.lo.u32 %r18, %r13, %r1, %r17;

    setp.lt.u32 %p1, %r6, %r36;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    mul.wide.u32 %rd5, %r18, %r2;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];
    @%p1 st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;

{dec}
    mov.u64 %rd8, s_out;
    shl.b32 %r38, %r5, 9;
    cvt.u64.u32 %rd9, %r38;
    add.u64 %rd8, %rd8, %rd9;

    shr.u32 %r34, %r6, 2;
    shl.b32 %r34, %r34, 5;
    and.b32 %r35, %r6, 3;
    shl.b32 %r35, %r35, 2;
    add.u32 %r39, %r34, %r35;
    cvt.u64.u32 %rd7, %r39;
    add.u64 %rd7, %rd8, %rd7;

    st.shared.u32 [%rd7 +   0], %ma0;
    st.shared.u32 [%rd7 +  16], %ma2;
    st.shared.u32 [%rd7 + 256], %ma1;
    st.shared.u32 [%rd7 + 272], %ma3;
    bar.warp.sync 0xffffffff;

    add.u64 %rd8, %rd8, %rd15;
    ld.shared.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd8];

    shl.b32 %r34, %r14, 4;
    shr.u32 %r38, %r6, 1;
    add.u32 %r34, %r34, %r38;
    shl.b32 %r35, %r13, 5;
    and.b32 %r39, %r6, 1;
    shl.b32 %r39, %r39, 4;
    add.u32 %r35, %r35, %r39;
    shl.b32 %r37, %r0, 5;

    mul.wide.u32 %rd6, %r34, %r37;
    cvt.u64.u32 %rd7, %r35;
    add.u64 %rd6, %rd1, %rd6;
    add.u64 %rd6, %rd6, %rd7;

    st.global.v4.u32 [%rd6], {{%pf0, %pf1, %pf2, %pf3}};

L_DEQ_RET:
    ret;
}}

"#,
        setup = HALFINT_BIT_SETUP_PTX,
        dec = HALFINT_DECODE8_PTX,
    ));

    // 14. dsv41_f16_gemm_tc_64x32_f32: Zero-spill BM=64 BN=32 BK=32 FP16 Tensor Core GEMM.
    //     Computes Y[m, n] = sum_k f16(X[m, k]) * W_f16[n, k] (arbitrary M>=1, N%2==0, K%32==0).
    //     4 warps (128 threads), 16 f32 accumulators/thread, 7.5 KiB shared mem (sm_80..sm_120).
    //     grid = ((N + 31) / 32, (M + 63) / 64, 1), block = (128, 1, 1).
    let mut kk_body = String::new();
    for kk_b in [0u32, 32u32] {
        kk_body.push_str(&format!(
r#"    ld.shared.u32 %am0, [%rd11 + {o0}];
    ld.shared.u32 %am1, [%rd11 + {o1}];
    ld.shared.u32 %am2, [%rd11 + {o2}];
    ld.shared.u32 %am3, [%rd11 + {o3}];
    ld.shared.u32 %am4, [%rd12 + {o0}];
    ld.shared.u32 %am5, [%rd12 + {o1}];
    ld.shared.u32 %am6, [%rd12 + {o2}];
    ld.shared.u32 %am7, [%rd12 + {o3}];
    ld.shared.u32 %bn0, [%rd13 + {o0}];
    ld.shared.u32 %bn1, [%rd13 + {o2}];
    ld.shared.u32 %bn2, [%rd14 + {o0}];
    ld.shared.u32 %bn3, [%rd14 + {o2}];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%c0, %c1, %c2, %c3}}, {{%am0, %am1, %am2, %am3}}, {{%bn0, %bn1}}, {{%c0, %c1, %c2, %c3}};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%c4, %c5, %c6, %c7}}, {{%am0, %am1, %am2, %am3}}, {{%bn2, %bn3}}, {{%c4, %c5, %c6, %c7}};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%c8, %c9, %c10, %c11}}, {{%am4, %am5, %am6, %am7}}, {{%bn0, %bn1}}, {{%c8, %c9, %c10, %c11}};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%c12, %c13, %c14, %c15}}, {{%am4, %am5, %am6, %am7}}, {{%bn2, %bn3}}, {{%c12, %c13, %c14, %c15}};
"#,
            o0 = kk_b,
            o1 = kk_b + 640,
            o2 = kk_b + 16,
            o3 = kk_b + 656,
        ));
    }
    s.push_str(&format!(
r#".visible .entry dsv41_f16_gemm_tc_64x32_f32(
    .param .u64 p_x_f32,
    .param .u64 p_w_f16,
    .param .u64 p_y_f32,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k,
    .param .u32 p_x_stride,
    .param .u32 p_y_stride
)
{{
    .shared .align 16 .u16 s_A[2560];
    .shared .align 16 .u16 s_B[1280];
    .reg .pred %p<10>;
    .reg .u32 %r<34>;
    .reg .b32 %am<8>;
    .reg .b32 %bn<4>;
    .reg .u32 %wb<4>;
    .reg .b32 %ap<2>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<4>;
    .reg .f32 %c<16>;

    ld.param.u64 %rd0, [p_x_f32];
    ld.param.u64 %rd1, [p_w_f16];
    ld.param.u64 %rd2, [p_y_f32];
    ld.param.u32 %r0, [p_m];
    ld.param.u32 %r1, [p_n];
    ld.param.u32 %r2, [p_k];
    ld.param.u32 %r3, [p_x_stride];
    ld.param.u32 %r4, [p_y_stride];

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 5;   // n_blk = ctaid.x * 32
    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;   // m_blk = ctaid.y * 64
    mov.u32 %r7, %tid.x;
    shr.u32 %r8, %r7, 5;                          // warp 0..3
    and.b32 %r9, %r7, 31;                         // lane 0..31
    shr.u32 %r10, %r9, 2;                         // g 0..7
    and.b32 %r11, %r9, 3;                         // t 0..3
    shr.u32 %r12, %r8, 1; shl.b32 %r12, %r12, 5;  // wm = (warp>>1) * 32
    and.b32 %r13, %r8, 1; shl.b32 %r13, %r13, 4;  // wn = (warp&1) * 16

    // Cooperative s_A load coords: rA = tid>>3 (0..15), cA = (tid&7)*4 (0..28)
    shr.u32 %r14, %r7, 3;
    and.b32 %r15, %r7, 7; shl.b32 %r15, %r15, 2;
    mul.lo.u32 %r30, %r14, 80;
    shl.b32 %r31, %r15, 1;
    add.u32 %r30, %r30, %r31;
    mov.u64 %rd3, s_A;
    cvt.u64.u32 %rd16, %r30;
    add.u64 %rd3, %rd3, %rd16;

    add.u32 %r16, %r6, %r14; setp.lt.u32 %p0, %r16, %r0;
    add.u32 %r17, %r16, 16;  setp.lt.u32 %p1, %r17, %r0;
    add.u32 %r18, %r16, 32;  setp.lt.u32 %p2, %r18, %r0;
    add.u32 %r19, %r16, 48;  setp.lt.u32 %p3, %r19, %r0;

    cvt.u64.u32 %rd4, %r3; shl.b64 %rd4, %rd4, 2;        // x_row_bytes
    mul.wide.u32 %rd5, %r16, %r3;
    cvt.u64.u32 %rd16, %r15;
    add.u64 %rd5, %rd5, %rd16;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd0, %rd5;                             // gx0
    shl.b64 %rd16, %rd4, 4;                               // 16 * x_row_bytes
    add.u64 %rd6, %rd5, %rd16;                            // gx1
    add.u64 %rd7, %rd6, %rd16;                            // gx2
    add.u64 %rd8, %rd7, %rd16;                            // gx3

    // Cooperative s_B load coords: rB = tid>>2 (0..31), cB = (tid&3)*8 (0..24)
    shr.u32 %r20, %r7, 2;
    and.b32 %r21, %r7, 3; shl.b32 %r21, %r21, 3;
    mul.lo.u32 %r30, %r20, 80;
    shl.b32 %r31, %r21, 1;
    add.u32 %r30, %r30, %r31;
    mov.u64 %rd9, s_B;
    cvt.u64.u32 %rd16, %r30;
    add.u64 %rd9, %rd9, %rd16;

    add.u32 %r22, %r5, %r20; setp.lt.u32 %p4, %r22, %r1;
    mul.wide.u32 %rd10, %r22, %r2;
    cvt.u64.u32 %rd16, %r21;
    add.u64 %rd10, %rd10, %rd16;
    shl.b64 %rd10, %rd10, 1;
    add.u64 %rd10, %rd1, %rd10;                           // gw

    // Warp MMA read pointers (constant across K loop)
    add.u32 %r30, %r12, %r10; mul.lo.u32 %r30, %r30, 80;
    shl.b32 %r31, %r11, 2;    add.u32 %r30, %r30, %r31;
    mov.u64 %rd11, s_A; cvt.u64.u32 %rd16, %r30; add.u64 %rd11, %rd11, %rd16;
    add.u64 %rd12, %rd11, 1280;

    add.u32 %r30, %r13, %r10; mul.lo.u32 %r30, %r30, 80;
    add.u32 %r30, %r30, %r31;
    mov.u64 %rd13, s_B; cvt.u64.u32 %rd16, %r30; add.u64 %rd13, %rd13, %rd16;
    add.u64 %rd14, %rd13, 640;

    mov.f32 %c0, 0.0;  mov.f32 %c1, 0.0;  mov.f32 %c2, 0.0;  mov.f32 %c3, 0.0;
    mov.f32 %c4, 0.0;  mov.f32 %c5, 0.0;  mov.f32 %c6, 0.0;  mov.f32 %c7, 0.0;
    mov.f32 %c8, 0.0;  mov.f32 %c9, 0.0;  mov.f32 %c10, 0.0; mov.f32 %c11, 0.0;
    mov.f32 %c12, 0.0; mov.f32 %c13, 0.0; mov.f32 %c14, 0.0; mov.f32 %c15, 0.0;

    mov.u32 %r23, 0;
L_G64_KLOOP:
    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    @%p0 ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd5];
    cvt.rn.f16x2.f32 %ap0, %f1, %f0; cvt.rn.f16x2.f32 %ap1, %f3, %f2;
    st.shared.v2.u32 [%rd3 + 0], {{%ap0, %ap1}};

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    @%p1 ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd6];
    cvt.rn.f16x2.f32 %ap0, %f1, %f0; cvt.rn.f16x2.f32 %ap1, %f3, %f2;
    st.shared.v2.u32 [%rd3 + 1280], {{%ap0, %ap1}};

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    @%p2 ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd7];
    cvt.rn.f16x2.f32 %ap0, %f1, %f0; cvt.rn.f16x2.f32 %ap1, %f3, %f2;
    st.shared.v2.u32 [%rd3 + 2560], {{%ap0, %ap1}};

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    @%p3 ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd8];
    cvt.rn.f16x2.f32 %ap0, %f1, %f0; cvt.rn.f16x2.f32 %ap1, %f3, %f2;
    st.shared.v2.u32 [%rd3 + 3840], {{%ap0, %ap1}};

    mov.u32 %wb0, 0; mov.u32 %wb1, 0; mov.u32 %wb2, 0; mov.u32 %wb3, 0;
    @%p4 ld.global.nc.v4.u32 {{%wb0, %wb1, %wb2, %wb3}}, [%rd10];
    st.shared.v4.u32 [%rd9], {{%wb0, %wb1, %wb2, %wb3}};

    bar.sync 0;
{kk_body}    bar.sync 0;

    add.u64 %rd5, %rd5, 128;
    add.u64 %rd6, %rd6, 128;
    add.u64 %rd7, %rd7, 128;
    add.u64 %rd8, %rd8, 128;
    add.u64 %rd10, %rd10, 64;
    add.u32 %r23, %r23, 32;
    setp.lt.u32 %p9, %r23, %r2;
    @%p9 bra L_G64_KLOOP;

    // Store 16 f32 accumulators as 8 coalesced v2.f32 stores
    add.u32 %r24, %r6, %r12; add.u32 %r24, %r24, %r10;   // m0
    add.u32 %r25, %r24, 8;                               // m1
    add.u32 %r26, %r24, 16;                              // m2
    add.u32 %r27, %r24, 24;                              // m3
    shl.b32 %r28, %r11, 1; add.u32 %r28, %r28, %r13; add.u32 %r28, %r28, %r5; // n0
    add.u32 %r29, %r28, 8;                                                    // n1

    setp.lt.u32 %p5, %r28, %r1;
    setp.lt.u32 %p6, %r29, %r1;

    cvt.u64.u32 %rd15, %r4; shl.b64 %rd15, %rd15, 2;     // y_row_bytes
    shl.b64 %rd16, %rd15, 3;                             // 8 * y_row_bytes
    mul.wide.u32 %rd17, %r24, %r4;
    cvt.u64.u32 %rd18, %r28;
    add.u64 %rd17, %rd17, %rd18;
    shl.b64 %rd17, %rd17, 2;
    add.u64 %rd17, %rd2, %rd17;                          // gy(m0, n0)
    add.u64 %rd18, %rd17, %rd16;                         // gy(m1, n0)
    add.u64 %rd19, %rd18, %rd16;                         // gy(m2, n0)
    add.u64 %rd20, %rd19, %rd16;                         // gy(m3, n0)

    setp.lt.u32 %p0, %r24, %r0;
    and.pred %p7, %p0, %p5; @%p7 st.global.v2.f32 [%rd17 + 0],  {{%c0, %c1}};
    and.pred %p8, %p0, %p6; @%p8 st.global.v2.f32 [%rd17 + 32], {{%c4, %c5}};

    setp.lt.u32 %p1, %r25, %r0;
    and.pred %p7, %p1, %p5; @%p7 st.global.v2.f32 [%rd18 + 0],  {{%c2, %c3}};
    and.pred %p8, %p1, %p6; @%p8 st.global.v2.f32 [%rd18 + 32], {{%c6, %c7}};

    setp.lt.u32 %p2, %r26, %r0;
    and.pred %p7, %p2, %p5; @%p7 st.global.v2.f32 [%rd19 + 0],  {{%c8, %c9}};
    and.pred %p8, %p2, %p6; @%p8 st.global.v2.f32 [%rd19 + 32], {{%c12, %c13}};

    setp.lt.u32 %p3, %r27, %r0;
    and.pred %p7, %p3, %p5; @%p7 st.global.v2.f32 [%rd20 + 0],  {{%c10, %c11}};
    and.pred %p8, %p3, %p6; @%p8 st.global.v2.f32 [%rd20 + 32], {{%c14, %c15}};

    ret;
}}

.visible .entry dsv41_q8_dequant_f16(
    .param .u64 p_w_i8,
    .param .u64 p_scale,
    .param .u64 p_w_f16,
    .param .u32 p_cols
)
{{
    .reg .pred %p0;
    .reg .u32 %r<8>;
    .reg .s32 %s<4>;
    .reg .b32 %h<2>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<5>;

    ld.param.u64 %rd0, [p_w_i8];
    ld.param.u64 %rd1, [p_scale];
    ld.param.u64 %rd2, [p_w_f16];
    ld.param.u32 %r0, [p_cols];

    mov.u32 %r1, %ctaid.y;
    mov.u32 %r2, %ctaid.x;
    shl.b32 %r2, %r2, 8;
    mov.u32 %r3, %tid.x;
    add.u32 %r2, %r2, %r3;
    shl.b32 %r4, %r2, 2;
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra L_Q8D_EX;

    cvt.u64.u32 %rd3, %r1;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd3, %rd1, %rd3;
    ld.global.nc.f32 %f4, [%rd3];

    mul.wide.u32 %rd4, %r1, %r0;
    cvt.u64.u32 %rd5, %r4;
    add.u64 %rd4, %rd4, %rd5;
    add.u64 %rd6, %rd0, %rd4;
    ld.global.nc.u32 %r5, [%rd6];

    bfe.s32 %s0, %r5,  0, 8; cvt.rn.f32.s32 %f0, %s0; mul.f32 %f0, %f0, %f4;
    bfe.s32 %s1, %r5,  8, 8; cvt.rn.f32.s32 %f1, %s1; mul.f32 %f1, %f1, %f4;
    bfe.s32 %s2, %r5, 16, 8; cvt.rn.f32.s32 %f2, %s2; mul.f32 %f2, %f2, %f4;
    bfe.s32 %s3, %r5, 24, 8; cvt.rn.f32.s32 %f3, %s3; mul.f32 %f3, %f3, %f4;

    cvt.rn.f16x2.f32 %h0, %f1, %f0;
    cvt.rn.f16x2.f32 %h1, %f3, %f2;

    shl.b64 %rd7, %rd4, 1;
    add.u64 %rd7, %rd2, %rd7;
    st.global.v2.u32 [%rd7], {{%h0, %h1}};

L_Q8D_EX:
    ret;
}}
"#,
        kk_body = kk_body,
    ));

    // =========================================================================
    // Pure-FP32 0-ULP 2D-grid Q8 prefill kernels (`dsv41_q8_gemm_prefill_f32`:
    // 16 rows/warp = 64 rows/CTA, 16x less x HBM reads; `dsv41_q8_gemm_wide_prefill_f32`:
    // 24 rows/CTA, 24x less h HBM reads; both 0-ULP identical reduction order!)
    // + Non-PDL SM CPU-slot scatter & fused 8-slot MoE reduce-add.
    // =========================================================================
    {
        let mut bp_zero = String::new();
        let mut bp_loop = String::new();
        let mut bp_red = String::new();
        for ri in 0..16usize {
            bp_zero.push_str(&format!("    mov.f32 %a{ri}, 0.0;\n"));
            if ri > 0 {
                bp_loop.push_str(&format!(
                    "    setp.le.u32 %p1, %r13, {ri}; @%p1 bra L_Q8BP_NEXT;\n    add.u64 %rd6, %rd6, %rd10;\n"
                ));
            }
            bp_loop.push_str(&format!(
                "    ld.global.nc.u32 %r11, [%rd6];\n\
                 \x20   bfe.s32 %s0, %r11,  0, 8; cvt.rn.f32.s32 %f0, %s0;\n\
                 \x20   bfe.s32 %s1, %r11,  8, 8; cvt.rn.f32.s32 %f1, %s1;\n\
                 \x20   bfe.s32 %s2, %r11, 16, 8; cvt.rn.f32.s32 %f2, %s2;\n\
                 \x20   bfe.s32 %s3, %r11, 24, 8; cvt.rn.f32.s32 %f3, %s3;\n\
                 \x20   fma.rn.f32 %a{ri}, %f0, %f4, %a{ri}; fma.rn.f32 %a{ri}, %f1, %f5, %a{ri};\n\
                 \x20   fma.rn.f32 %a{ri}, %f2, %f6, %a{ri}; fma.rn.f32 %a{ri}, %f3, %f7, %a{ri};\n"
            ));
            if ri > 0 {
                bp_red.push_str(&format!("    setp.le.u32 %p1, %r13, {ri}; @%p1 bra L_Q8BP_EX;\n"));
            }
            bp_red.push_str(&format!(
                "    shfl.sync.bfly.b32 %f8, %a{ri}, 16, 0x1f, 0xffffffff; add.f32 %a{ri}, %a{ri}, %f8;\n\
                 \x20   shfl.sync.bfly.b32 %f8, %a{ri},  8, 0x1f, 0xffffffff; add.f32 %a{ri}, %a{ri}, %f8;\n\
                 \x20   shfl.sync.bfly.b32 %f8, %a{ri},  4, 0x1f, 0xffffffff; add.f32 %a{ri}, %a{ri}, %f8;\n\
                 \x20   shfl.sync.bfly.b32 %f8, %a{ri},  2, 0x1f, 0xffffffff; add.f32 %a{ri}, %a{ri}, %f8;\n\
                 \x20   shfl.sync.bfly.b32 %f8, %a{ri},  1, 0x1f, 0xffffffff; add.f32 %a{ri}, %a{ri}, %f8;\n\
                 \x20   @%p0 ld.global.nc.f32 %f9, [%rd15 + {off}];\n\
                 \x20   @%p0 mul.f32 %a{ri}, %a{ri}, %f9;\n\
                 \x20   @%p0 st.global.f32 [%rd12 + {off}], %a{ri};\n",
                off = ri * 4
            ));
        }
        s.push_str(&format!(
            r#"
.visible .entry dsv41_q8_gemm_prefill_f32(
    .param .u64 p_w_i8,
    .param .u64 p_scale_f32,
    .param .u64 p_x_f32,
    .param .u64 p_y_f32,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_batch_m
)
{{
    .reg .pred %p<2>;
    .reg .s32 %s<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<10>;
    .reg .f32 %a<16>;

    ld.param.u64 %rd0, [p_w_i8];
    ld.param.u64 %rd1, [p_scale_f32];
    ld.param.u64 %rd2, [p_x_f32];
    ld.param.u64 %rd3, [p_y_f32];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    ld.param.u32 %r12, [p_batch_m];

    mov.u32 %r2, %ctaid.y;
    setp.ge.u32 %p0, %r2, %r12;
    @%p0 bra L_Q8BP_EX;

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    shl.b32 %r7, %r3, 6;
    shl.b32 %r14, %r5, 4;
    add.u32 %r7, %r7, %r14;
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra L_Q8BP_EX;
    sub.u32 %r13, %r0, %r7;
    min.u32 %r13, %r13, 16;

    mul.wide.u32 %rd13, %r2, %r1; shl.b64 %rd13, %rd13, 2; add.u64 %rd2, %rd2, %rd13;
    mul.wide.u32 %rd14, %r2, %r0; shl.b64 %rd14, %rd14, 2; add.u64 %rd3, %rd3, %rd14;

    mul.wide.u32 %rd4, %r7, %r1;
    add.u64 %rd4, %rd0, %rd4;
    cvt.u64.u32 %rd10, %r1;

{bp_zero}
    shl.b32 %r8, %r6, 2;
L_Q8BP_LOOP:
    setp.ge.u32 %p1, %r8, %r1;
    @%p1 bra L_Q8BP_RED;
    cvt.u64.u32 %rd5, %r8;
    shl.b64 %rd7, %rd5, 2; add.u64 %rd7, %rd2, %rd7;
    ld.global.nc.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd7];
    add.u64 %rd6, %rd4, %rd5;
{bp_loop}
L_Q8BP_NEXT:
    add.u32 %r8, %r8, 128;
    bra L_Q8BP_LOOP;

L_Q8BP_RED:
    setp.eq.u32 %p0, %r6, 0;
    cvt.u64.u32 %rd11, %r7; shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd3, %rd11;
    add.u64 %rd15, %rd1, %rd11;
{bp_red}
L_Q8BP_EX:
    ret;
}}
"#,
            bp_zero = bp_zero,
            bp_loop = bp_loop,
            bp_red = bp_red,
        ));

        let mut wp_zero = String::new();
        let mut wp_loop = String::new();
        let mut wp_red = String::new();
        for ri in 0..24usize {
            wp_zero.push_str(&format!("    mov.f32 %a{ri}, 0.0;\n"));
            if ri > 0 {
                wp_loop.push_str(&format!(
                    "    setp.le.u32 %p1, %r13, {ri}; @%p1 bra L_Q8WP_NEXT;\n    add.u64 %rd6, %rd6, %rd10;\n"
                ));
            }
            wp_loop.push_str(&format!(
                "    ld.global.nc.u32 %r11, [%rd6];\n\
                 \x20   bfe.s32 %s0, %r11,  0, 8; cvt.rn.f32.s32 %f0, %s0;\n\
                 \x20   bfe.s32 %s1, %r11,  8, 8; cvt.rn.f32.s32 %f1, %s1;\n\
                 \x20   bfe.s32 %s2, %r11, 16, 8; cvt.rn.f32.s32 %f2, %s2;\n\
                 \x20   bfe.s32 %s3, %r11, 24, 8; cvt.rn.f32.s32 %f3, %s3;\n\
                 \x20   fma.rn.f32 %a{ri}, %f0, %f4, %a{ri}; fma.rn.f32 %a{ri}, %f1, %f5, %a{ri};\n\
                 \x20   fma.rn.f32 %a{ri}, %f2, %f6, %a{ri}; fma.rn.f32 %a{ri}, %f3, %f7, %a{ri};\n"
            ));
            if ri > 0 {
                wp_red.push_str(&format!("    setp.le.u32 %p1, %r13, {ri}; @%p1 bra L_Q8WP_SYNC;\n"));
            }
            wp_red.push_str(&format!(
                "    shfl.sync.bfly.b32 %f8, %a{ri}, 16, 0x1f, 0xffffffff; add.f32 %a{ri}, %a{ri}, %f8;\n\
                 \x20   shfl.sync.bfly.b32 %f8, %a{ri},  8, 0x1f, 0xffffffff; add.f32 %a{ri}, %a{ri}, %f8;\n\
                 \x20   shfl.sync.bfly.b32 %f8, %a{ri},  4, 0x1f, 0xffffffff; add.f32 %a{ri}, %a{ri}, %f8;\n\
                 \x20   shfl.sync.bfly.b32 %f8, %a{ri},  2, 0x1f, 0xffffffff; add.f32 %a{ri}, %a{ri}, %f8;\n\
                 \x20   shfl.sync.bfly.b32 %f8, %a{ri},  1, 0x1f, 0xffffffff; add.f32 %a{ri}, %a{ri}, %f8;\n\
                 \x20   @%p2 st.shared.f32 [%rd8 + {off}], %a{ri};\n",
                off = ri * 4
            ));
        }
        s.push_str(&format!(
            r#"
.visible .entry dsv41_q8_gemm_wide_prefill_f32(
    .param .u64 p_w_i8,
    .param .u64 p_scale_f32,
    .param .u64 p_x_f32,
    .param .u64 p_y_f32,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_batch_m
)
{{
    .shared .align 16 .f32 s_red_wp[192];
    .reg .pred %p<3>;
    .reg .s32 %s<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<18>;
    .reg .f32 %a<24>;

    ld.param.u64 %rd0, [p_w_i8];
    ld.param.u64 %rd1, [p_scale_f32];
    ld.param.u64 %rd2, [p_x_f32];
    ld.param.u64 %rd3, [p_y_f32];
    ld.param.u32 %r0,  [p_rows];
    ld.param.u32 %r1,  [p_cols];
    ld.param.u32 %r12, [p_batch_m];

    mov.u32 %r2, %ctaid.y;
    setp.ge.u32 %p0, %r2, %r12;
    @%p0 bra L_Q8WP_EX;

    mov.u32 %r14, %ctaid.x;
    mul.lo.u32 %r3, %r14, 24;
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_Q8WP_EX;
    sub.u32 %r13, %r0, %r3;
    min.u32 %r13, %r13, 24;

    mul.wide.u32 %rd13, %r2, %r1; shl.b64 %rd13, %rd13, 2; add.u64 %rd2, %rd2, %rd13;
    mul.wide.u32 %rd14, %r2, %r0; shl.b64 %rd14, %rd14, 2; add.u64 %rd3, %rd3, %rd14;

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;

    mul.wide.u32 %rd4, %r3, %r1;
    add.u64 %rd4, %rd0, %rd4;
    cvt.u64.u32 %rd10, %r1;

{wp_zero}
    shl.b32 %r8, %r4, 2;
L_Q8WP_LOOP:
    setp.ge.u32 %p1, %r8, %r1;
    @%p1 bra L_Q8WP_RED;
    cvt.u64.u32 %rd5, %r8;
    shl.b64 %rd7, %rd5, 2; add.u64 %rd7, %rd2, %rd7;
    ld.global.nc.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd7];
    add.u64 %rd6, %rd4, %rd5;
{wp_loop}
L_Q8WP_NEXT:
    add.u32 %r8, %r8, 1024;
    bra L_Q8WP_LOOP;

L_Q8WP_RED:
    mov.u64 %rd8, s_red_wp;
    mul.lo.u32 %r9, %r5, 96;
    cvt.u64.u32 %rd9, %r9;
    add.u64 %rd8, %rd8, %rd9;
    setp.eq.u32 %p2, %r6, 0;
{wp_red}
L_Q8WP_SYNC:
    bar.sync 0;
    setp.ge.u32 %p1, %r4, %r13;
    @%p1 bra L_Q8WP_EX;

    mov.u64 %rd8, s_red_wp;
    cvt.u64.u32 %rd9, %r4; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd8, %rd8, %rd9;
    ld.shared.f32 %f8,  [%rd8 +   0];
    ld.shared.f32 %f9,  [%rd8 +  96];
    ld.shared.f32 %f10, [%rd8 + 192];
    ld.shared.f32 %f11, [%rd8 + 288];
    add.f32 %f8, %f8, %f9;
    add.f32 %f10, %f10, %f11;
    add.f32 %f8, %f8, %f10;
    ld.shared.f32 %f12, [%rd8 + 384];
    ld.shared.f32 %f13, [%rd8 + 480];
    ld.shared.f32 %f14, [%rd8 + 576];
    ld.shared.f32 %f15, [%rd8 + 672];
    add.f32 %f12, %f12, %f13;
    add.f32 %f14, %f14, %f15;
    add.f32 %f12, %f12, %f14;
    add.f32 %f8, %f8, %f12;

    add.u32 %r10, %r3, %r4;
    cvt.u64.u32 %rd11, %r10; shl.b64 %rd11, %rd11, 2;
    add.u64 %rd15, %rd1, %rd11;
    ld.global.nc.f32 %f16, [%rd15];
    mul.f32 %f8, %f8, %f16;

    add.u64 %rd12, %rd3, %rd11;
    st.global.f32 [%rd12], %f8;

L_Q8WP_EX:
    ret;
}}
"#,
            wp_zero = wp_zero,
            wp_loop = wp_loop,
            wp_red = wp_red,
        ));
    }

    s.push_str(
        r#"
.visible .entry dsv41_scatter_ep_slots_f32(
    .param .u64 p_src,
    .param .u64 p_slot_idx_u16,
    .param .u64 p_moe_slots,
    .param .u32 p_dim_v4
)
{
    .reg .pred %p0;
    .reg .u32 %r<6>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd0, [p_src];
    ld.param.u64 %rd1, [p_slot_idx_u16];
    ld.param.u64 %rd2, [p_moe_slots];
    ld.param.u32 %r0, [p_dim_v4];

    mov.u32 %r1, %ctaid.x;
    shl.b32 %r1, %r1, 8;
    mov.u32 %r2, %tid.x;
    add.u32 %r1, %r1, %r2;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_SEP_EX;

    mov.u32 %r3, %ctaid.y;
    cvt.u64.u32 %rd3, %r3;
    shl.b64 %rd3, %rd3, 1;
    add.u64 %rd3, %rd1, %rd3;
    ld.global.nc.u16 %r4, [%rd3];

    mul.wide.u32 %rd4, %r3, %r0;
    cvt.u64.u32 %rd5, %r1;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 4;
    add.u64 %rd4, %rd0, %rd4;

    mul.wide.u32 %rd6, %r4, %r0;
    add.u64 %rd6, %rd6, %rd5;
    shl.b64 %rd6, %rd6, 4;
    add.u64 %rd6, %rd2, %rd6;

    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];
    st.global.v4.f32 [%rd6], {%f0, %f1, %f2, %f3};

L_SEP_EX:
    ret;
}

.visible .entry dsv41_moe_reduce8_add_f32(
    .param .u64 p_moe_slots,
    .param .u64 p_sub_y,
    .param .u32 p_dim
)
{
    .reg .pred %p0;
    .reg .u32 %r<8>;
    .reg .u64 %rd<8>;
    .reg .f32 %fa<4>, %fb<4>;

    ld.param.u64 %rd0, [p_moe_slots];
    ld.param.u64 %rd1, [p_sub_y];
    ld.param.u32 %r0, [p_dim];

    mov.u32 %r1, %ctaid.x;
    shl.b32 %r1, %r1, 9;
    mov.u32 %r2, %tid.x;
    shl.b32 %r2, %r2, 2;
    add.u32 %r1, %r1, %r2;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_MR8A_EX;

    mov.u32 %r3, %ctaid.y;
    cvt.u64.u32 %rd2, %r0;
    shl.b64 %rd2, %rd2, 2;
    shl.b32 %r4, %r3, 3;
    mul.wide.u32 %rd3, %r4, %r0;
    cvt.u64.u32 %rd4, %r1;
    add.u64 %rd3, %rd3, %rd4;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd5, %rd0, %rd3;

    ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd5];
    mov.u32 %r5, 1;
L_MR8A_K:
    add.u64 %rd5, %rd5, %rd2;
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd5];
    add.f32 %fa0, %fa0, %fb0;
    add.f32 %fa1, %fa1, %fb1;
    add.f32 %fa2, %fa2, %fb2;
    add.f32 %fa3, %fa3, %fb3;
    add.u32 %r5, %r5, 1;
    setp.lt.u32 %p0, %r5, 8;
    @%p0 bra L_MR8A_K;

    mul.wide.u32 %rd6, %r3, %r0;
    add.u64 %rd6, %rd6, %rd4;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd1, %rd6;
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd6];
    add.f32 %fa0, %fb0, %fa0;
    add.f32 %fa1, %fb1, %fa1;
    add.f32 %fa2, %fb2, %fa2;
    add.f32 %fa3, %fb3, %fa3;
    st.global.v4.f32 [%rd6], {%fa0, %fa1, %fa2, %fa3};

L_MR8A_EX:
    ret;
}
"#,
    );

    // 18. dsv41_exl3_dual_tc_8nb_m32_grouped_f32 & dsv41_exl3_tc_8nb_m32_grouped_f32:
    //     4x-reuse M<=32 register-tiled 8nb grouped EXL3 prefill TC (0-ULP bit-identical to M<=8!).
    //     Decodes each 16x16 EXL3 weight tile ONCE into %ma0..%ma3 and executes up to 4 mma.sync
    //     sub-batches (m=0..7, 8..15, 16..23, 24..31) with zero register spills and zero s_red syncs.
    let m32_body = |lbl: &str, dual: bool| -> String {
        let entry = if dual {
            "dsv41_exl3_dual_tc_8nb_m32_grouped_f32"
        } else {
            "dsv41_exl3_tc_8nb_m32_grouped_f32"
        };
        let params = if dual {
            r#"    .param .u64 p_desc,
    .param .u64 p_x0_base,
    .param .u64 p_x1_base,
    .param .u64 p_y0_base,
    .param .u64 p_y1_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks"#
        } else {
            r#"    .param .u64 p_desc,
    .param .u64 p_x_base,
    .param .u64 p_y_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks"#
        };
        let load_ptrs = if dual {
            r#"    mov.u32 %r41, %ctaid.y;
    setp.eq.u32 %p0, %r41, 0;
    ld.global.nc.u64 %rd22, [%rd25 +  0]; ld.global.nc.u64 %rd23, [%rd25 + 24]; selp.u64 %rd0, %rd22, %rd23, %p0;
    ld.global.nc.u32 %r42,  [%rd25 + 72]; ld.global.nc.u32 %r43,  [%rd25 + 76]; selp.u32 %r2,  %r42,  %r43,  %p0;
    ld.param.u64 %rd22, [p_x0_base]; ld.param.u64 %rd23, [p_x1_base]; selp.u64 %rd1, %rd22, %rd23, %p0;
    ld.param.u64 %rd22, [p_y0_base]; ld.param.u64 %rd23, [p_y1_base]; selp.u64 %rd2, %rd22, %rd23, %p0;"#
        } else {
            r#"    ld.global.nc.u64 %rd0, [%rd25 + 48];
    ld.global.nc.u32 %r2,  [%rd25 + 80];
    ld.param.u64 %rd1, [p_x_base];
    ld.param.u64 %rd2, [p_y_base];"#
        };
        format!(
r#".visible .entry {entry}(
{params}
)
{{
    .shared .align 16 .u32 s_tile[512];
    .reg .pred %p<12>;
    .reg .u32 %r<48>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<32>;
    .reg .f32 %f<8>;
    .reg .f32 %d<16>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;
    cvt.u64.u32 %rd25, %r44;
    shl.b64 %rd25, %rd25, 7;
    add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.global.nc.u32 %r45, [%rd25 + 84];
    ld.global.nc.u32 %r40, [%rd25 + 88];
{load_ptrs}

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;

    shl.b32 %r14, %r3, 3;
    add.u32 %r14, %r14, %r5;
    setp.ge.u32 %p0, %r14, %r1;
    @%p0 bra {lbl}_EX;
{setup}
    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    setp.lt.u32 %p1, %r6, %r36;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    mul.wide.u32 %rd19, %r1, %r2;
    shl.b64 %rd19, %rd19, 1;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    add.u32 %r46, %r18, 8;  setp.lt.u32 %p6, %r46, %r40;
    add.u32 %r46, %r18, 16; setp.lt.u32 %p7, %r46, %r40;
    add.u32 %r46, %r18, 24; setp.lt.u32 %p8, %r46, %r40;
    setp.gt.u32 %p9,  %r40, 8;
    setp.gt.u32 %p10, %r40, 16;
    setp.gt.u32 %p11, %r40, 24;

    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    cvt.u64.u32 %rd9, %r11;
    shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd13, %r18;
    mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;
    shl.b64 %rd26, %rd16, 3;
    add.u64 %rd27, %rd9,  %rd26;
    add.u64 %rd28, %rd27, %rd26;
    add.u64 %rd29, %rd28, %rd26;

    mov.f32 %d0,  0.0; mov.f32 %d1,  0.0; mov.f32 %d2,  0.0; mov.f32 %d3,  0.0;
    mov.f32 %d4,  0.0; mov.f32 %d5,  0.0; mov.f32 %d6,  0.0; mov.f32 %d7,  0.0;
    mov.f32 %d8,  0.0; mov.f32 %d9,  0.0; mov.f32 %d10, 0.0; mov.f32 %d11, 0.0;
    mov.f32 %d12, 0.0; mov.f32 %d13, 0.0; mov.f32 %d14, 0.0; mov.f32 %d15, 0.0;

    mov.u32 %r13, 0;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_DONE;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

{lbl}_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_COMP;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

{lbl}_COMP:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + 32];
    @%p6 ld.global.nc.v2.f32 {{%f4, %f5}}, [%rd27];
    @%p6 ld.global.nc.v2.f32 {{%f6, %f7}}, [%rd27 + 32];
{dec}
    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;
    @%p7 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd28];
    @%p7 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd28 + 32];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d0, %d1, %d2, %d3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d0, %d1, %d2, %d3}};
    @!%p9 bra {lbl}_ADV;

    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p6 cvt.rn.f16x2.f32 %mb0, %f5, %f4;
    @%p6 cvt.rn.f16x2.f32 %mb1, %f7, %f6;
    @%p8 ld.global.nc.v2.f32 {{%f4, %f5}}, [%rd29];
    @%p8 ld.global.nc.v2.f32 {{%f6, %f7}}, [%rd29 + 32];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d4, %d5, %d6, %d7}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d4, %d5, %d6, %d7}};
    @!%p10 bra {lbl}_ADV;

    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p7 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p7 cvt.rn.f16x2.f32 %mb1, %f3, %f2;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d8, %d9, %d10, %d11}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d8, %d9, %d10, %d11}};
    @!%p11 bra {lbl}_ADV;

    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p8 cvt.rn.f16x2.f32 %mb0, %f5, %f4;
    @%p8 cvt.rn.f16x2.f32 %mb1, %f7, %f6;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d12, %d13, %d14, %d15}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d12, %d13, %d14, %d15}};

{lbl}_ADV:
    add.u64 %rd9,  %rd9,  64;
    add.u64 %rd27, %rd27, 64;
    add.u64 %rd28, %rd28, 64;
    add.u64 %rd29, %rd29, 64;
    @%p0 bra {lbl}_LOOP;

{lbl}_DONE:
    shl.b32 %r35, %r14, 4;
    add.u32 %r35, %r35, %r18;
    cvt.u64.u32 %rd20, %r35; shl.b64 %rd20, %rd20, 2;
    cvt.u64.u32 %rd21, %r11; mul.lo.u64 %rd21, %rd21, %rd17;
    add.u64 %rd20, %rd20, %rd21;
    add.u64 %rd20, %rd2, %rd20;
    shl.b64 %rd26, %rd17, 3;

    setp.lt.u32 %p1, %r11, %r40;
    @%p1 st.global.f32 [%rd20 +  0], %d0;
    @%p1 st.global.f32 [%rd20 + 32], %d2;
    add.u32 %r47, %r11, 1;
    setp.lt.u32 %p2, %r47, %r40;
    add.u64 %rd30, %rd20, %rd17;
    @%p2 st.global.f32 [%rd30 +  0], %d1;
    @%p2 st.global.f32 [%rd30 + 32], %d3;
    @!%p9 bra {lbl}_EX;

    add.u64 %rd20, %rd20, %rd26;
    add.u32 %r46, %r11, 8;
    setp.lt.u32 %p1, %r46, %r40;
    @%p1 st.global.f32 [%rd20 +  0], %d4;
    @%p1 st.global.f32 [%rd20 + 32], %d6;
    add.u32 %r47, %r46, 1;
    setp.lt.u32 %p2, %r47, %r40;
    add.u64 %rd30, %rd20, %rd17;
    @%p2 st.global.f32 [%rd30 +  0], %d5;
    @%p2 st.global.f32 [%rd30 + 32], %d7;
    @!%p10 bra {lbl}_EX;

    add.u64 %rd20, %rd20, %rd26;
    add.u32 %r46, %r11, 16;
    setp.lt.u32 %p1, %r46, %r40;
    @%p1 st.global.f32 [%rd20 +  0], %d8;
    @%p1 st.global.f32 [%rd20 + 32], %d10;
    add.u32 %r47, %r46, 1;
    setp.lt.u32 %p2, %r47, %r40;
    add.u64 %rd30, %rd20, %rd17;
    @%p2 st.global.f32 [%rd30 +  0], %d9;
    @%p2 st.global.f32 [%rd30 + 32], %d11;
    @!%p11 bra {lbl}_EX;

    add.u64 %rd20, %rd20, %rd26;
    add.u32 %r46, %r11, 24;
    setp.lt.u32 %p1, %r46, %r40;
    @%p1 st.global.f32 [%rd20 +  0], %d12;
    @%p1 st.global.f32 [%rd20 + 32], %d14;
    add.u32 %r47, %r46, 1;
    setp.lt.u32 %p2, %r47, %r40;
    add.u64 %rd30, %rd20, %rd17;
    @%p2 st.global.f32 [%rd30 +  0], %d13;
    @%p2 st.global.f32 [%rd30 + 32], %d15;

{lbl}_EX:
    ret;
}}

"#,
            entry = entry,
            params = params,
            load_ptrs = load_ptrs,
            lbl = lbl,
            setup = HALFINT_BIT_SETUP_PTX,
            dec = HALFINT_DECODE8_PTX,
        )
    };
    s.push_str(&m32_body("L_M32D", true));
    s.push_str(&m32_body("L_M32S", false));

    // 19. dsv41_exl3_dequant_grouped_f16: Batched `o_groups` EXL3 dequant in 1 single launch!
    //     grid = ((n_blocks * k_blocks + 7) / 8, o_groups, 1), block = (256, 1, 1).
    s.push_str(&format!(
r#".visible .entry dsv41_exl3_dequant_grouped_f16(
    .param .u64 p_tr_base,
    .param .u64 p_slice_meta,
    .param .u64 p_w_f16,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks
)
{{
    .shared .align 16 .u32 s_tile[512];
    .shared .align 16 .u32 s_out[1024];
    .reg .pred %p<6>;
    .reg .u32 %r<44>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<20>;

    ld.param.u64 %rd0, [p_tr_base];
    ld.param.u64 %rd16, [p_slice_meta];
    ld.param.u64 %rd1, [p_w_f16];
    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];

    mov.u32 %r42, %ctaid.y;
    cvt.u64.u32 %rd17, %r42; shl.b64 %rd17, %rd17, 4;
    add.u64 %rd17, %rd16, %rd17;
    ld.global.nc.u64 %rd18, [%rd17 + 0];
    ld.global.nc.u64 %rd19, [%rd17 + 8];
    add.u64 %rd0, %rd0, %rd18;
    cvt.u32.u64 %r2, %rd19;

    mul.wide.u32 %rd18, %r1, %r0;
    shl.b64 %rd18, %rd18, 9;
    cvt.u64.u32 %rd19, %r42;
    mul.lo.u64 %rd18, %rd18, %rd19;
    add.u64 %rd1, %rd1, %rd18;

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;

    shl.b32 %r11, %r3, 3;
    add.u32 %r11, %r11, %r5;
    mul.lo.u32 %r12, %r1, %r0;
    setp.ge.u32 %p0, %r11, %r12;
    @%p0 bra L_DEQG_RET;

{setup}
    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    div.u32 %r14, %r11, %r0;
    rem.u32 %r13, %r11, %r0;
    mad.lo.u32 %r18, %r13, %r1, %r14;

    setp.lt.u32 %p1, %r6, %r36;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    mul.wide.u32 %rd5, %r18, %r2;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];
    @%p1 st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;

{dec}
    mov.u64 %rd8, s_out;
    shl.b32 %r38, %r5, 9;
    cvt.u64.u32 %rd9, %r38;
    add.u64 %rd8, %rd8, %rd9;

    shr.u32 %r34, %r6, 2;
    shl.b32 %r34, %r34, 5;
    and.b32 %r35, %r6, 3;
    shl.b32 %r35, %r35, 2;
    add.u32 %r39, %r34, %r35;
    cvt.u64.u32 %rd7, %r39;
    add.u64 %rd7, %rd8, %rd7;

    st.shared.u32 [%rd7 +   0], %ma0;
    st.shared.u32 [%rd7 +  16], %ma2;
    st.shared.u32 [%rd7 + 256], %ma1;
    st.shared.u32 [%rd7 + 272], %ma3;
    bar.warp.sync 0xffffffff;

    add.u64 %rd8, %rd8, %rd15;
    ld.shared.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd8];

    shl.b32 %r34, %r14, 4;
    shr.u32 %r38, %r6, 1;
    add.u32 %r34, %r34, %r38;
    shl.b32 %r35, %r13, 5;
    and.b32 %r39, %r6, 1;
    shl.b32 %r39, %r39, 4;
    add.u32 %r35, %r35, %r39;
    shl.b32 %r37, %r0, 5;

    mul.wide.u32 %rd6, %r34, %r37;
    cvt.u64.u32 %rd7, %r35;
    add.u64 %rd6, %rd1, %rd6;
    add.u64 %rd6, %rd6, %rd7;

    st.global.v4.u32 [%rd6], {{%pf0, %pf1, %pf2, %pf3}};

L_DEQG_RET:
    ret;
}}

"#,
        setup = HALFINT_BIT_SETUP_PTX,
        dec = HALFINT_DECODE8_PTX,
    ));

    // 20. dsv41_f16_gemm_tc_64x32_grouped_f32: Batched `o_groups` (`grid_z = o_groups`) FP16 TC GEMM!
    //     Replaces 64 serial 4-CTA `wo_a` launches with 1 single 100%-SM-saturated launch!
    s.push_str(&format!(
r#".visible .entry dsv41_f16_gemm_tc_64x32_grouped_f32(
    .param .u64 p_x_f32,
    .param .u64 p_w_f16,
    .param .u64 p_y_f32,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k,
    .param .u32 p_x_stride,
    .param .u32 p_y_stride
)
{{
    .shared .align 16 .u16 s_A[2560];
    .shared .align 16 .u16 s_B[1280];
    .reg .pred %p<10>;
    .reg .u32 %r<36>;
    .reg .b32 %am<8>;
    .reg .b32 %bn<4>;
    .reg .u32 %wb<4>;
    .reg .b32 %ap<2>;
    .reg .u64 %rd<24>;
    .reg .f32 %f<4>;
    .reg .f32 %c<16>;

    ld.param.u64 %rd0, [p_x_f32];
    ld.param.u64 %rd1, [p_w_f16];
    ld.param.u64 %rd2, [p_y_f32];
    ld.param.u32 %r0, [p_m];
    ld.param.u32 %r1, [p_n];
    ld.param.u32 %r2, [p_k];
    ld.param.u32 %r3, [p_x_stride];
    ld.param.u32 %r4, [p_y_stride];

    mov.u32 %r32, %ctaid.z;
    cvt.u64.u32 %rd22, %r32;
    mul.wide.u32 %rd23, %r0, %r3; shl.b64 %rd23, %rd23, 2; mul.lo.u64 %rd23, %rd23, %rd22; add.u64 %rd0, %rd0, %rd23;
    mul.wide.u32 %rd23, %r1, %r2; shl.b64 %rd23, %rd23, 1; mul.lo.u64 %rd23, %rd23, %rd22; add.u64 %rd1, %rd1, %rd23;
    mul.wide.u32 %rd23, %r0, %r4; shl.b64 %rd23, %rd23, 2; mul.lo.u64 %rd23, %rd23, %rd22; add.u64 %rd2, %rd2, %rd23;

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 5;
    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;
    mov.u32 %r7, %tid.x;
    shr.u32 %r8, %r7, 5;
    and.b32 %r9, %r7, 31;
    shr.u32 %r10, %r9, 2;
    and.b32 %r11, %r9, 3;
    shr.u32 %r12, %r8, 1; shl.b32 %r12, %r12, 5;
    and.b32 %r13, %r8, 1; shl.b32 %r13, %r13, 4;

    shr.u32 %r14, %r7, 3;
    and.b32 %r15, %r7, 7; shl.b32 %r15, %r15, 2;
    mul.lo.u32 %r30, %r14, 80;
    shl.b32 %r31, %r15, 1;
    add.u32 %r30, %r30, %r31;
    mov.u64 %rd3, s_A;
    cvt.u64.u32 %rd16, %r30;
    add.u64 %rd3, %rd3, %rd16;

    add.u32 %r16, %r6, %r14; setp.lt.u32 %p0, %r16, %r0;
    add.u32 %r17, %r16, 16;  setp.lt.u32 %p1, %r17, %r0;
    add.u32 %r18, %r16, 32;  setp.lt.u32 %p2, %r18, %r0;
    add.u32 %r19, %r16, 48;  setp.lt.u32 %p3, %r19, %r0;

    cvt.u64.u32 %rd4, %r3; shl.b64 %rd4, %rd4, 2;
    mul.wide.u32 %rd5, %r16, %r3;
    cvt.u64.u32 %rd16, %r15;
    add.u64 %rd5, %rd5, %rd16;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd0, %rd5;
    shl.b64 %rd16, %rd4, 4;
    add.u64 %rd6, %rd5, %rd16;
    add.u64 %rd7, %rd6, %rd16;
    add.u64 %rd8, %rd7, %rd16;

    shr.u32 %r20, %r7, 2;
    and.b32 %r21, %r7, 3; shl.b32 %r21, %r21, 3;
    mul.lo.u32 %r30, %r20, 80;
    shl.b32 %r31, %r21, 1;
    add.u32 %r30, %r30, %r31;
    mov.u64 %rd9, s_B;
    cvt.u64.u32 %rd16, %r30;
    add.u64 %rd9, %rd9, %rd16;

    add.u32 %r22, %r5, %r20; setp.lt.u32 %p4, %r22, %r1;
    mul.wide.u32 %rd10, %r22, %r2;
    cvt.u64.u32 %rd16, %r21;
    add.u64 %rd10, %rd10, %rd16;
    shl.b64 %rd10, %rd10, 1;
    add.u64 %rd10, %rd1, %rd10;

    add.u32 %r30, %r12, %r10; mul.lo.u32 %r30, %r30, 80;
    shl.b32 %r31, %r11, 2;    add.u32 %r30, %r30, %r31;
    mov.u64 %rd11, s_A; cvt.u64.u32 %rd16, %r30; add.u64 %rd11, %rd11, %rd16;
    add.u64 %rd12, %rd11, 1280;

    add.u32 %r30, %r13, %r10; mul.lo.u32 %r30, %r30, 80;
    add.u32 %r30, %r30, %r31;
    mov.u64 %rd13, s_B; cvt.u64.u32 %rd16, %r30; add.u64 %rd13, %rd13, %rd16;
    add.u64 %rd14, %rd13, 640;

    mov.f32 %c0, 0.0;  mov.f32 %c1, 0.0;  mov.f32 %c2, 0.0;  mov.f32 %c3, 0.0;
    mov.f32 %c4, 0.0;  mov.f32 %c5, 0.0;  mov.f32 %c6, 0.0;  mov.f32 %c7, 0.0;
    mov.f32 %c8, 0.0;  mov.f32 %c9, 0.0;  mov.f32 %c10, 0.0; mov.f32 %c11, 0.0;
    mov.f32 %c12, 0.0; mov.f32 %c13, 0.0; mov.f32 %c14, 0.0; mov.f32 %c15, 0.0;

    mov.u32 %r23, 0;
L_G64G_KLOOP:
    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    @%p0 ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd5];
    cvt.rn.f16x2.f32 %ap0, %f1, %f0; cvt.rn.f16x2.f32 %ap1, %f3, %f2;
    st.shared.v2.u32 [%rd3 + 0], {{%ap0, %ap1}};

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    @%p1 ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd6];
    cvt.rn.f16x2.f32 %ap0, %f1, %f0; cvt.rn.f16x2.f32 %ap1, %f3, %f2;
    st.shared.v2.u32 [%rd3 + 1280], {{%ap0, %ap1}};

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    @%p2 ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd7];
    cvt.rn.f16x2.f32 %ap0, %f1, %f0; cvt.rn.f16x2.f32 %ap1, %f3, %f2;
    st.shared.v2.u32 [%rd3 + 2560], {{%ap0, %ap1}};

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    @%p3 ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd8];
    cvt.rn.f16x2.f32 %ap0, %f1, %f0; cvt.rn.f16x2.f32 %ap1, %f3, %f2;
    st.shared.v2.u32 [%rd3 + 3840], {{%ap0, %ap1}};

    mov.u32 %wb0, 0; mov.u32 %wb1, 0; mov.u32 %wb2, 0; mov.u32 %wb3, 0;
    @%p4 ld.global.nc.v4.u32 {{%wb0, %wb1, %wb2, %wb3}}, [%rd10];
    st.shared.v4.u32 [%rd9], {{%wb0, %wb1, %wb2, %wb3}};

    bar.sync 0;
{kk_body}    bar.sync 0;

    add.u64 %rd5, %rd5, 128;
    add.u64 %rd6, %rd6, 128;
    add.u64 %rd7, %rd7, 128;
    add.u64 %rd8, %rd8, 128;
    add.u64 %rd10, %rd10, 64;
    add.u32 %r23, %r23, 32;
    setp.lt.u32 %p9, %r23, %r2;
    @%p9 bra L_G64G_KLOOP;

    add.u32 %r24, %r6, %r12; add.u32 %r24, %r24, %r10;
    add.u32 %r25, %r24, 8;
    add.u32 %r26, %r24, 16;
    add.u32 %r27, %r24, 24;
    shl.b32 %r28, %r11, 1; add.u32 %r28, %r28, %r13; add.u32 %r28, %r28, %r5;
    add.u32 %r29, %r28, 8;

    setp.lt.u32 %p5, %r28, %r1;
    setp.lt.u32 %p6, %r29, %r1;

    cvt.u64.u32 %rd15, %r4; shl.b64 %rd15, %rd15, 2;
    shl.b64 %rd16, %rd15, 3;
    mul.wide.u32 %rd17, %r24, %r4;
    cvt.u64.u32 %rd18, %r28;
    add.u64 %rd17, %rd17, %rd18;
    shl.b64 %rd17, %rd17, 2;
    add.u64 %rd17, %rd2, %rd17;
    add.u64 %rd18, %rd17, %rd16;
    add.u64 %rd19, %rd18, %rd16;
    add.u64 %rd20, %rd19, %rd16;

    setp.lt.u32 %p0, %r24, %r0;
    and.pred %p7, %p0, %p5; @%p7 st.global.v2.f32 [%rd17 + 0],  {{%c0, %c1}};
    and.pred %p8, %p0, %p6; @%p8 st.global.v2.f32 [%rd17 + 32], {{%c4, %c5}};

    setp.lt.u32 %p1, %r25, %r0;
    and.pred %p7, %p1, %p5; @%p7 st.global.v2.f32 [%rd18 + 0],  {{%c2, %c3}};
    and.pred %p8, %p1, %p6; @%p8 st.global.v2.f32 [%rd18 + 32], {{%c6, %c7}};

    setp.lt.u32 %p2, %r26, %r0;
    and.pred %p7, %p2, %p5; @%p7 st.global.v2.f32 [%rd19 + 0],  {{%c8, %c9}};
    and.pred %p8, %p2, %p6; @%p8 st.global.v2.f32 [%rd19 + 32], {{%c12, %c13}};

    setp.lt.u32 %p3, %r27, %r0;
    and.pred %p7, %p3, %p5; @%p7 st.global.v2.f32 [%rd20 + 0],  {{%c10, %c11}};
    and.pred %p8, %p3, %p6; @%p8 st.global.v2.f32 [%rd20 + 32], {{%c14, %c15}};

    ret;
}}
"#,
        kk_body = kk_body,
    ));

    // 15. dsv41_exl3_dual_tc_4nb_k4_grouped_f32 (Lean 4 Theorems 23.1-23.2: cooperative 1-warp 4-NBlock
    //     K-split-4 grouped dual w1/w3 TC GEMM — 128B cache-line aligned, 4x activation reuse, 4-warp s_red!)
    //     grid = (n_blocks / 4, 2, num_experts), block = (128, 1, 1), requires packed_u16 <= 64 (<= 4.0 bpw).
    let setup_512 = HALFINT_BIT_SETUP_PTX.replace("shl.b32 %r10, %r5, 8;", "shl.b32 %r10, %r5, 9;");
    let s_red_4nb_tail = r#"
    shl.b32 %r39, %r5, 9;
    shl.b32 %r35, %r11, 6;
    add.u32 %r39, %r39, %r35;
    add.u32 %r39, %r39, %r18;
    mov.u64 %rd14, s_red;
    cvt.u64.u32 %rd18, %r39; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd14, %rd14, %rd18;

    st.shared.f32 [%rd14 +   0], %d0;  st.shared.f32 [%rd14 +  32], %d2;
    st.shared.f32 [%rd14 + 256], %d1;  st.shared.f32 [%rd14 + 288], %d3;
    st.shared.f32 [%rd14 +  64], %d4;  st.shared.f32 [%rd14 +  96], %d6;
    st.shared.f32 [%rd14 + 320], %d5;  st.shared.f32 [%rd14 + 352], %d7;
    st.shared.f32 [%rd14 + 128], %d8;  st.shared.f32 [%rd14 + 160], %d10;
    st.shared.f32 [%rd14 + 384], %d9;  st.shared.f32 [%rd14 + 416], %d11;
    st.shared.f32 [%rd14 + 192], %d12; st.shared.f32 [%rd14 + 224], %d14;
    st.shared.f32 [%rd14 + 448], %d13; st.shared.f32 [%rd14 + 480], %d15;

    bar.sync 0;
    and.b32 %r38, %r4, 63;
    shr.u32 %r35, %r4, 6;
    shl.b32 %r34, %r3, 6;
    add.u32 %r34, %r34, %r38;
    cvt.u64.u32 %rd21, %r34; shl.b64 %rd21, %rd21, 2;
    add.u64 %rd21, %rd2, %rd21;
    shl.b64 %rd28, %rd17, 1;
    cvt.u64.u32 %rd20, %r35;
    mul.lo.u64 %rd20, %rd20, %rd17;
    add.u64 %rd20, %rd21, %rd20;

    shl.b32 %r39, %r35, 6;
    add.u32 %r39, %r39, %r38;
    mov.u64 %rd14, s_red;
    cvt.u64.u32 %rd18, %r39; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd14, %rd14, %rd18;

L_R4_LOOP:
    setp.ge.u32 %p1, %r35, %r40;
    @%p1 bra L_EX;
    ld.shared.f32 %f10, [%rd14 +    0];
    ld.shared.f32 %f11, [%rd14 + 2048];
    ld.shared.f32 %f12, [%rd14 + 4096];
    ld.shared.f32 %f13, [%rd14 + 6144];
    add.f32 %f10, %f10, %f11;
    add.f32 %f12, %f12, %f13;
    add.f32 %f10, %f10, %f12;
    st.global.f32 [%rd20], %f10;
    add.u32 %r35, %r35, 2;
    add.u64 %rd14, %rd14, 512;
    add.u64 %rd20, %rd20, %rd28;
    bra L_R4_LOOP;
"#;
    s.push_str(&format!(
r#".visible .entry dsv41_exl3_dual_tc_4nb_k4_grouped_f32(
    .param .u64 p_desc,
    .param .u64 p_x0_base,
    .param .u64 p_x1_base,
    .param .u64 p_y0_base,
    .param .u64 p_y1_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks
)
{{
    .shared .align 16 .u32 s_tile[512];
    .shared .align 16 .f32 s_red[2048];
    .reg .pred %p<6>;
    .reg .u32 %r<48>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<30>;
    .reg .f32 %f<16>;
    .reg .f32 %d<16>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;
    cvt.u64.u32 %rd25, %r44;
    shl.b64 %rd25, %rd25, 7;
    add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.global.nc.u32 %r45, [%rd25 + 84];
    ld.global.nc.u32 %r40, [%rd25 + 88];

    mov.u32 %r41, %ctaid.y;
    setp.eq.u32 %p0, %r41, 0;
    ld.global.nc.u64 %rd22, [%rd25 +  0]; ld.global.nc.u64 %rd23, [%rd25 + 24]; selp.u64 %rd0, %rd22, %rd23, %p0;
    ld.global.nc.u32 %r42,  [%rd25 + 72]; ld.global.nc.u32 %r43,  [%rd25 + 76]; selp.u32 %r2,  %r42,  %r43,  %p0;
    ld.param.u64 %rd22, [p_x0_base]; ld.param.u64 %rd23, [p_x1_base]; selp.u64 %rd1, %rd22, %rd23, %p0;
    ld.param.u64 %rd22, [p_y0_base]; ld.param.u64 %rd23, [p_y1_base]; selp.u64 %rd2, %rd22, %rd23, %p0;

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;

    mov.u32 %r3, %ctaid.x;
    shl.b32 %r34, %r3, 2;
    setp.ge.u32 %p0, %r34, %r1;
    @%p0 bra L_HI15_EX;

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
{setup}
    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    setp.lt.u32 %p1, %r6, %r7;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    cvt.u64.u32 %rd26, %r2;
    shl.b64 %rd26, %rd26, 1;
    shl.b64 %rd27, %rd26, 1;
    add.u64 %rd27, %rd27, %rd26;

    mad.lo.u32 %r14, %r5, %r1, %r34;
    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    mul.wide.u32 %rd19, %r1, %r2;
    shl.b64 %rd19, %rd19, 3;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    shl.b32 %r17, %r5, 4;
    add.u32 %r17, %r17, %r11;
    cvt.u64.u32 %rd9, %r17;
    shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd13, %r18;
    mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0,  0.0; mov.f32 %d1,  0.0; mov.f32 %d2,  0.0; mov.f32 %d3,  0.0;
    mov.f32 %d4,  0.0; mov.f32 %d5,  0.0; mov.f32 %d6,  0.0; mov.f32 %d7,  0.0;
    mov.f32 %d8,  0.0; mov.f32 %d9,  0.0; mov.f32 %d10, 0.0; mov.f32 %d11, 0.0;
    mov.f32 %d12, 0.0; mov.f32 %d13, 0.0; mov.f32 %d14, 0.0; mov.f32 %d15, 0.0;

    mov.u32 %r13, %r5;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_HI15_DONE;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI15_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 4;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_HI15_COMP;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI15_COMP:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + 32];
{dec}
    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d0, %d1, %d2, %d3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d0, %d1, %d2, %d3}};

    add.u64 %rd10, %rd10, %rd26; add.u64 %rd11, %rd11, %rd26; add.u64 %rd12, %rd12, %rd26;
{dec}
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d4, %d5, %d6, %d7}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d4, %d5, %d6, %d7}};

    add.u64 %rd10, %rd10, %rd26; add.u64 %rd11, %rd11, %rd26; add.u64 %rd12, %rd12, %rd26;
{dec}
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d8, %d9, %d10, %d11}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d8, %d9, %d10, %d11}};

    add.u64 %rd10, %rd10, %rd26; add.u64 %rd11, %rd11, %rd26; add.u64 %rd12, %rd12, %rd26;
{dec}
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d12, %d13, %d14, %d15}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d12, %d13, %d14, %d15}};

    sub.u64 %rd10, %rd10, %rd27; sub.u64 %rd11, %rd11, %rd27; sub.u64 %rd12, %rd12, %rd27;
    add.u64 %rd9, %rd9, 256;
    @%p0 bra L_HI15_LOOP;

L_HI15_DONE:
{tail}
L_HI15_EX:
    ret;
}}

"#,
        setup = setup_512,
        dec = HALFINT_DECODE8_PTX,
        tail = s_red_4nb_tail.replace("L_R4_LOOP", "L_HI15_RL").replace("L_EX", "L_HI15_EX"),
    ));

    // 16. dsv41_exl3_tc_4nb_k4_grouped_f32 (cooperative 1-warp 4-NBlock K-split-4 grouped w2 TC GEMM!)
    //     grid = (n_blocks / 4, 1, num_experts), block = (128, 1, 1), requires packed_u16 <= 64 (<= 4.0 bpw).
    s.push_str(&format!(
r#".visible .entry dsv41_exl3_tc_4nb_k4_grouped_f32(
    .param .u64 p_desc,
    .param .u64 p_x_base,
    .param .u64 p_y_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks
)
{{
    .shared .align 16 .u32 s_tile[512];
    .shared .align 16 .f32 s_red[2048];
    .reg .pred %p<6>;
    .reg .u32 %r<48>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<30>;
    .reg .f32 %f<16>;
    .reg .f32 %d<16>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;
    cvt.u64.u32 %rd25, %r44;
    shl.b64 %rd25, %rd25, 7;
    add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.global.nc.u64 %rd0, [%rd25 + 48];
    ld.global.nc.u32 %r2,  [%rd25 + 80];
    ld.global.nc.u32 %r45, [%rd25 + 84];
    ld.global.nc.u32 %r40, [%rd25 + 88];

    ld.param.u64 %rd1, [p_x_base];
    ld.param.u64 %rd2, [p_y_base];
    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;

    mov.u32 %r3, %ctaid.x;
    shl.b32 %r34, %r3, 2;
    setp.ge.u32 %p0, %r34, %r1;
    @%p0 bra L_HI16_EX;

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
{setup}
    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    setp.lt.u32 %p1, %r6, %r7;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    cvt.u64.u32 %rd26, %r2;
    shl.b64 %rd26, %rd26, 1;
    shl.b64 %rd27, %rd26, 1;
    add.u64 %rd27, %rd27, %rd26;

    mad.lo.u32 %r14, %r5, %r1, %r34;
    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    mul.wide.u32 %rd19, %r1, %r2;
    shl.b64 %rd19, %rd19, 3;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    shl.b32 %r17, %r5, 4;
    add.u32 %r17, %r17, %r11;
    cvt.u64.u32 %rd9, %r17;
    shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd13, %r18;
    mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0,  0.0; mov.f32 %d1,  0.0; mov.f32 %d2,  0.0; mov.f32 %d3,  0.0;
    mov.f32 %d4,  0.0; mov.f32 %d5,  0.0; mov.f32 %d6,  0.0; mov.f32 %d7,  0.0;
    mov.f32 %d8,  0.0; mov.f32 %d9,  0.0; mov.f32 %d10, 0.0; mov.f32 %d11, 0.0;
    mov.f32 %d12, 0.0; mov.f32 %d13, 0.0; mov.f32 %d14, 0.0; mov.f32 %d15, 0.0;

    mov.u32 %r13, %r5;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_HI16_DONE;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI16_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 4;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_HI16_COMP;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI16_COMP:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + 32];
{dec}
    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d0, %d1, %d2, %d3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d0, %d1, %d2, %d3}};

    add.u64 %rd10, %rd10, %rd26; add.u64 %rd11, %rd11, %rd26; add.u64 %rd12, %rd12, %rd26;
{dec}
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d4, %d5, %d6, %d7}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d4, %d5, %d6, %d7}};

    add.u64 %rd10, %rd10, %rd26; add.u64 %rd11, %rd11, %rd26; add.u64 %rd12, %rd12, %rd26;
{dec}
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d8, %d9, %d10, %d11}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d8, %d9, %d10, %d11}};

    add.u64 %rd10, %rd10, %rd26; add.u64 %rd11, %rd11, %rd26; add.u64 %rd12, %rd12, %rd26;
{dec}
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d12, %d13, %d14, %d15}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d12, %d13, %d14, %d15}};

    sub.u64 %rd10, %rd10, %rd27; sub.u64 %rd11, %rd11, %rd27; sub.u64 %rd12, %rd12, %rd27;
    add.u64 %rd9, %rd9, 256;
    @%p0 bra L_HI16_LOOP;

L_HI16_DONE:
{tail}
L_HI16_EX:
    ret;
}}

"#,
        setup = setup_512,
        dec = HALFINT_DECODE8_PTX,
        tail = s_red_4nb_tail.replace("L_R4_LOOP", "L_HI16_RL").replace("L_EX", "L_HI16_EX"),
    ));

    // 17. dsv41_exl3_dual_tc_2nb_k4_grouped_f32 (Lean 4 Theorem 24.2: high-occupancy 2-NBlock K-split-4
    //     grouped dual w1/w3 TC GEMM — <= 48 regs, 5 KB SMEM, 40-48 warps/SM, 2x x reuse, 4-warp s_red!)
    //     grid = (n_blocks / 2, 2, num_experts), block = (128, 1, 1), requires packed_u16 <= 64 (<= 4.0 bpw).
    let s_red_2nb_tail = r#"
    shl.b32 %r39, %r5, 8;
    shl.b32 %r35, %r11, 5;
    add.u32 %r39, %r39, %r35;
    add.u32 %r39, %r39, %r18;
    mov.u64 %rd14, s_red;
    cvt.u64.u32 %rd18, %r39; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd14, %rd14, %rd18;

    st.shared.f32 [%rd14 +   0], %d0; st.shared.f32 [%rd14 +  32], %d2;
    st.shared.f32 [%rd14 + 128], %d1; st.shared.f32 [%rd14 + 160], %d3;
    st.shared.f32 [%rd14 +  64], %d4; st.shared.f32 [%rd14 +  96], %d6;
    st.shared.f32 [%rd14 + 192], %d5; st.shared.f32 [%rd14 + 224], %d7;

    bar.sync 0;
    and.b32 %r38, %r4, 31;
    shr.u32 %r35, %r4, 5;
    shl.b32 %r34, %r3, 5;
    add.u32 %r34, %r34, %r38;
    cvt.u64.u32 %rd21, %r34; shl.b64 %rd21, %rd21, 2;
    add.u64 %rd21, %rd2, %rd21;
    shl.b64 %rd28, %rd17, 2;
    cvt.u64.u32 %rd20, %r35;
    mul.lo.u64 %rd20, %rd20, %rd17;
    add.u64 %rd20, %rd21, %rd20;

    shl.b32 %r39, %r35, 5;
    add.u32 %r39, %r39, %r38;
    mov.u64 %rd14, s_red;
    cvt.u64.u32 %rd18, %r39; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd14, %rd14, %rd18;

L_R2_LOOP:
    setp.ge.u32 %p1, %r35, %r40;
    @%p1 bra L_EX;
    ld.shared.f32 %f10, [%rd14 +    0];
    ld.shared.f32 %f11, [%rd14 + 1024];
    ld.shared.f32 %f12, [%rd14 + 2048];
    ld.shared.f32 %f13, [%rd14 + 3072];
    add.f32 %f10, %f10, %f11;
    add.f32 %f12, %f12, %f13;
    add.f32 %f10, %f10, %f12;
    st.global.f32 [%rd20], %f10;
    add.u32 %r35, %r35, 4;
    add.u64 %rd14, %rd14, 512;
    add.u64 %rd20, %rd20, %rd28;
    bra L_R2_LOOP;
"#;
    s.push_str(&format!(
r#".visible .entry dsv41_exl3_dual_tc_2nb_k4_grouped_f32(
    .param .u64 p_desc,
    .param .u64 p_x0_base,
    .param .u64 p_x1_base,
    .param .u64 p_y0_base,
    .param .u64 p_y1_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks
)
{{
    .shared .align 16 .u32 s_tile[256];
    .shared .align 16 .f32 s_red[1024];
    .reg .pred %p<6>;
    .reg .u32 %r<48>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<30>;
    .reg .f32 %f<16>;
    .reg .f32 %d<8>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;
    cvt.u64.u32 %rd25, %r44;
    shl.b64 %rd25, %rd25, 7;
    add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.global.nc.u32 %r45, [%rd25 + 84];
    ld.global.nc.u32 %r40, [%rd25 + 88];

    mov.u32 %r41, %ctaid.y;
    setp.eq.u32 %p0, %r41, 0;
    ld.global.nc.u64 %rd22, [%rd25 +  0]; ld.global.nc.u64 %rd23, [%rd25 + 24]; selp.u64 %rd0, %rd22, %rd23, %p0;
    ld.global.nc.u32 %r42,  [%rd25 + 72]; ld.global.nc.u32 %r43,  [%rd25 + 76]; selp.u32 %r2,  %r42,  %r43,  %p0;
    ld.param.u64 %rd22, [p_x0_base]; ld.param.u64 %rd23, [p_x1_base]; selp.u64 %rd1, %rd22, %rd23, %p0;
    ld.param.u64 %rd22, [p_y0_base]; ld.param.u64 %rd23, [p_y1_base]; selp.u64 %rd2, %rd22, %rd23, %p0;

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;

    mov.u32 %r3, %ctaid.x;
    shl.b32 %r34, %r3, 1;
    setp.ge.u32 %p0, %r34, %r1;
    @%p0 bra L_HI17_EX;

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
{setup}
    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    shl.b32 %r37, %r36, 1;
    setp.lt.u32 %p1, %r6, %r37;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    cvt.u64.u32 %rd26, %r2;
    shl.b64 %rd26, %rd26, 1;

    mad.lo.u32 %r14, %r5, %r1, %r34;
    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    mul.wide.u32 %rd19, %r1, %r2;
    shl.b64 %rd19, %rd19, 3;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    shl.b32 %r17, %r5, 4;
    add.u32 %r17, %r17, %r11;
    cvt.u64.u32 %rd9, %r17;
    shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd13, %r18;
    mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;
    mov.f32 %d4, 0.0; mov.f32 %d5, 0.0; mov.f32 %d6, 0.0; mov.f32 %d7, 0.0;

    mov.u32 %r13, %r5;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_HI17_DONE;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI17_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 4;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_HI17_COMP;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI17_COMP:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + 32];
{dec}
    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d0, %d1, %d2, %d3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d0, %d1, %d2, %d3}};

    add.u64 %rd10, %rd10, %rd26; add.u64 %rd11, %rd11, %rd26; add.u64 %rd12, %rd12, %rd26;
{dec}
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d4, %d5, %d6, %d7}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d4, %d5, %d6, %d7}};

    sub.u64 %rd10, %rd10, %rd26; sub.u64 %rd11, %rd11, %rd26; sub.u64 %rd12, %rd12, %rd26;
    add.u64 %rd9, %rd9, 256;
    @%p0 bra L_HI17_LOOP;

L_HI17_DONE:
{tail}
L_HI17_EX:
    ret;
}}

"#,
        setup = HALFINT_BIT_SETUP_PTX,
        dec = HALFINT_DECODE8_PTX,
        tail = s_red_2nb_tail.replace("L_R2_LOOP", "L_HI17_RL").replace("L_EX", "L_HI17_EX"),
    ));

    // 18. dsv41_exl3_tc_2nb_k4_grouped_f32 (high-occupancy 2-NBlock K-split-4 grouped w2 TC GEMM!)
    s.push_str(&format!(
r#".visible .entry dsv41_exl3_tc_2nb_k4_grouped_f32(
    .param .u64 p_desc,
    .param .u64 p_x_base,
    .param .u64 p_y_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks
)
{{
    .shared .align 16 .u32 s_tile[256];
    .shared .align 16 .f32 s_red[1024];
    .reg .pred %p<6>;
    .reg .u32 %r<48>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<30>;
    .reg .f32 %f<16>;
    .reg .f32 %d<8>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;
    cvt.u64.u32 %rd25, %r44;
    shl.b64 %rd25, %rd25, 7;
    add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.global.nc.u64 %rd0, [%rd25 + 48];
    ld.global.nc.u32 %r2,  [%rd25 + 80];
    ld.global.nc.u32 %r45, [%rd25 + 84];
    ld.global.nc.u32 %r40, [%rd25 + 88];

    ld.param.u64 %rd1, [p_x_base];
    ld.param.u64 %rd2, [p_y_base];
    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;

    mov.u32 %r3, %ctaid.x;
    shl.b32 %r34, %r3, 1;
    setp.ge.u32 %p0, %r34, %r1;
    @%p0 bra L_HI18_EX;

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
{setup}
    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    shl.b32 %r37, %r36, 1;
    setp.lt.u32 %p1, %r6, %r37;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    cvt.u64.u32 %rd26, %r2;
    shl.b64 %rd26, %rd26, 1;

    mad.lo.u32 %r14, %r5, %r1, %r34;
    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    mul.wide.u32 %rd19, %r1, %r2;
    shl.b64 %rd19, %rd19, 3;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    shl.b32 %r17, %r5, 4;
    add.u32 %r17, %r17, %r11;
    cvt.u64.u32 %rd9, %r17;
    shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd13, %r18;
    mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;
    mov.f32 %d4, 0.0; mov.f32 %d5, 0.0; mov.f32 %d6, 0.0; mov.f32 %d7, 0.0;

    mov.u32 %r13, %r5;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_HI18_DONE;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI18_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 4;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_HI18_COMP;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_HI18_COMP:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + 32];
{dec}
    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d0, %d1, %d2, %d3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d0, %d1, %d2, %d3}};

    add.u64 %rd10, %rd10, %rd26; add.u64 %rd11, %rd11, %rd26; add.u64 %rd12, %rd12, %rd26;
{dec}
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d4, %d5, %d6, %d7}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d4, %d5, %d6, %d7}};

    sub.u64 %rd10, %rd10, %rd26; sub.u64 %rd11, %rd11, %rd26; sub.u64 %rd12, %rd12, %rd26;
    add.u64 %rd9, %rd9, 256;
    @%p0 bra L_HI18_LOOP;

L_HI18_DONE:
{tail}
L_HI18_EX:
    ret;
}}

"#,
        setup = HALFINT_BIT_SETUP_PTX,
        dec = HALFINT_DECODE8_PTX,
        tail = s_red_2nb_tail.replace("L_R2_LOOP", "L_HI18_RL").replace("L_EX", "L_HI18_EX"),
    ));

    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use cocoon_format::exl3::{exl3_dequant_tile_mul1_cpu, exl3_mul1_decode_f16};
    use cocoon_format::safetensors::f16_to_f32;

    #[test]
    fn ptx_dsv41_halfint_builds_cleanly() {
        let ptx = build_dsv41_halfint_ptx();
        assert_eq!(ptx.matches('{').count(), ptx.matches('}').count());
        for entry in [
            "dsv41_exl3_tc_f32",
            "dsv41_exl3_dual_tc_f32",
            "dsv41_exl3_grouped_tc_f32",
            "dsv41_exl3_w2_had128_scatter_tc_f32",
            "dsv41_exl3_dual_tc_grouped_f32",
            "dsv41_exl3_tc_grouped_f32",
            "dsv41_exl3_dequant_f16",
            "dsv41_f16_gemm_tc_64x32_f32",
            "dsv41_q8_dequant_f16",
            "dsv41_exl3_dual_tc_8nb_grouped_f32",
            "dsv41_exl3_tc_8nb_grouped_f32",
            "dsv41_exl3_tc_4nb_f32",
            "dsv41_prefill_had128_gather_pre2_f32",
            "dsv41_prefill_had128_scatter_slot_f32",
            "dsv41_prefill_scatter_raw_slots_f32",
            "dsv41_q8_gemm_prefill_f32",
            "dsv41_q8_gemm_wide_prefill_f32",
            "dsv41_scatter_ep_slots_f32",
            "dsv41_moe_reduce8_add_f32",
            "dsv41_exl3_dual_tc_8nb_m32_grouped_f32",
            "dsv41_exl3_tc_8nb_m32_grouped_f32",
            "dsv41_exl3_dequant_grouped_f16",
            "dsv41_f16_gemm_tc_64x32_grouped_f32",
            "dsv41_exl3_dual_tc_4nb_k4_grouped_f32",
            "dsv41_exl3_tc_4nb_k4_grouped_f32",
            "dsv41_exl3_dual_tc_2nb_k4_grouped_f32",
            "dsv41_exl3_tc_2nb_k4_grouped_f32",
        ] {
            assert!(ptx.contains(entry), "missing entry {entry}");
        }
        assert!(ptx.is_ascii(), "ptx_dsv41_halfint must be strictly ASCII");
        assert!(!ptx.contains("push_str"), "stray Rust code in PTX");
    }

    #[test]
    fn halfint_shift_schedule_matches_cpu_reference_bit_for_bit() {
        // Simulate the exact PTX shift-register algorithm against `exl3_dequant_tile_mul1_cpu`
        // for EVERY integer and half-integer bitrate in 1.0..=6.0 bpw!
        for packed_u16 in [16usize, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96] {
            let mut tile_u16 = vec![0u16; packed_u16];
            let mut st = 0x9E37_79B9_7F4A_7C15u64 ^ (packed_u16 as u64);
            for x in &mut tile_u16 {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *x = (st >> 48) as u16;
            }
            let mut ref_out = [0.0f32; 256];
            exl3_dequant_tile_mul1_cpu(&tile_u16, &mut ref_out);

            let words = packed_u16 / 2;
            let mut ptr = vec![0u32; words];
            for i in 0..words {
                ptr[i] = (tile_u16[2 * i] as u32) | ((tile_u16[2 * i + 1] as u32) << 16);
            }
            let bits = (packed_u16 >> 4) as u32;
            let is_half = (packed_u16 & 8) != 0;
            let r8 = bits;
            let r9 = if is_half { bits + 1 } else { bits };

            let mut sim_out = [0.0f32; 256];
            for lane in 0..32u32 {
                let start_bit = if is_half {
                    (128 + lane * 4) * (2 * bits + 1) + bits - 16
                } else {
                    (lane * 8 + 257) * bits - 16
                };
                let r21 = start_bit & 31;
                let mut r22 = start_bit >> 5;
                if r22 >= words as u32 {
                    r22 -= words as u32;
                }
                let mut r23 = r22 + 1;
                if r23 >= words as u32 {
                    r23 = 0;
                }
                let mut r24 = r23 + 1;
                if r24 >= words as u32 {
                    r24 = 0;
                }
                let shf_l = |lo: u32, hi: u32, sh: u32| -> u32 {
                    let v = ((hi as u64) << 32) | (lo as u64);
                    ((v << sh.min(32)) >> 32) as u32
                };
                let mut r28 = shf_l(ptr[r23 as usize], ptr[r22 as usize], r21);
                let mut r29 = shf_l(ptr[r24 as usize], ptr[r23 as usize], r21);

                let mut vals = [0.0f32; 8];
                let shifts = [r9, r8, r9, r8, r9, r8, r9];
                for q in 0..8usize {
                    let cw = (r28 >> 16) as u16;
                    vals[q] = f16_to_f32(exl3_mul1_decode_f16(cw));
                    if q < 7 {
                        let sh = shifts[q];
                        r28 = shf_l(r29, r28, sh);
                        r29 = r29.wrapping_shl(sh);
                    }
                }
                let lid = lane as usize;
                let r0 = (lid & 3) * 2;
                let c_lo = (lid >> 3) * 2 + ((lid >> 2) & 1);
                sim_out[r0 * 16 + c_lo] = vals[0];
                sim_out[(r0 + 1) * 16 + c_lo] = vals[1];
                sim_out[(r0 + 8) * 16 + c_lo] = vals[2];
                sim_out[(r0 + 9) * 16 + c_lo] = vals[3];
                sim_out[r0 * 16 + c_lo + 8] = vals[4];
                sim_out[(r0 + 1) * 16 + c_lo + 8] = vals[5];
                sim_out[(r0 + 8) * 16 + c_lo + 8] = vals[6];
                sim_out[(r0 + 9) * 16 + c_lo + 8] = vals[7];
            }
            for i in 0..256 {
                assert_eq!(
                    sim_out[i].to_bits(),
                    ref_out[i].to_bits(),
                    "bit mismatch at packed_u16={packed_u16} elem={i}"
                );
            }
        }
    }
}
