//! Hand-crafted NVIDIA PTX 8.0 Kernels for DeepSeek-V4.1 Arena C Multi-GPU Expert-Parallel
//! Placement- & GPU-Count-Invariant MoE Slot Scatter (`ptx_dsv41_ep.rs`).
//!
//! Kept in a dedicated module (< 200 lines, Rule R6) so DeepSeek-V4.1 EP extensions do not
//! alter unrelated PTX module hashes (`ptx_exl3.rs`).

pub const COCOON_NV_DSV41_EP_PTX: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// ============================================================================
// 1. exl3_had128_scatter_slot_grouped_f32: Placement- & EP-Invariant Disjoint
//    Slot Scatter for DeepSeek-V4.1 MoE. Each warp `(chunk, dst_m, e)` writes
//    `H_128(y_rot) * svh * rw` directly into disjoint slot `[dst_m, rank_k, col]`
//    of `p_moe_slots` (`[batch_m, 8, dim]`), followed by canonical `reduce8`.
//    grid = (dim_chunks, batch_m, num_experts), block = (32, 1, 1).
// ============================================================================
.visible .entry exl3_had128_scatter_slot_grouped_f32(
    .param .u64 p_desc,
    .param .u64 p_ranks,
    .param .u64 p_in_rot,
    .param .u64 p_moe_slots,
    .param .u32 p_chunks_per_row,
    .param .u32 p_num_experts
)
{
    .reg .pred %p<5>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<26>;
    .reg .u64 %rd<15>;
    .reg .f32 %f<20>;
    .reg .f32 %rw;

    ld.param.u64 %rd10, [p_desc];
    ld.param.u64 %rd13, [p_ranks];
    ld.param.u64 %rd0,  [p_in_rot];
    ld.param.u64 %rd1,  [p_moe_slots];
    ld.param.u32 %r0,   [p_chunks_per_row];
    ld.param.u32 %r18,  [p_num_experts];

    mov.u32 %r5,  %ctaid.x;       // chunk
    mov.u32 %r17, %ctaid.y;       // dst_m
    mov.u32 %r19, %ctaid.z;       // expert idx e
    mov.u32 %r3,  %tid.x;         // lane 0..31

    setp.ge.u32 %p0, %r19, %r18;
    @%p0 bra L_GSS_RET;

    cvt.u64.u32 %rd11, %r19; shl.b64 %rd11, %rd11, 7;
    add.u64 %rd11, %rd10, %rd11;  // &desc[e]
    ld.global.nc.u32 %r20, [%rd11 + 88]; // run_m
    ld.global.nc.u32 %r15, [%rd11 + 92]; // slots_u32

    mov.u32 %r4, 0;               // ai = 0..run_m-1
L_GSS_SCAN:
    setp.ge.u32 %p2, %r4, %r20;
    @%p2 bra L_GSS_RET;
    shl.b32 %r16, %r4, 2;
    shr.u32 %r21, %r15, %r16;
    and.b32 %r21, %r21, 15;
    setp.eq.u32 %p3, %r21, %r17;
    @%p3 bra L_GSS_HIT;
    add.u32 %r4, %r4, 1;
    bra L_GSS_SCAN;

L_GSS_HIT:
    cvt.u64.u32 %rd14, %r19; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd14, %rd13, %rd14;
    ld.global.nc.u32 %r23, [%rd14]; // ranks_u32[e]
    shr.u32 %r24, %r23, %r16;
    and.b32 %r24, %r24, 15;         // rank_k in 0..7

    shl.b32 %r6, %r5, 7;
    shl.b32 %r7, %r3, 2;
    add.u32 %r8, %r6, %r7;          // col_base
    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 1; // svh byte offset

    shl.b32 %r25, %r17, 3;
    add.u32 %r25, %r25, %r24;       // slot_row = dst_m * 8 + rank_k
    mul.lo.u32 %r1, %r25, %r0; shl.b32 %r1, %r1, 7; add.u32 %r1, %r1, %r8;
    cvt.u64.u32 %rd8, %r1; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd5, %rd1, %rd8;       // &moe_slots[dst_m, rank_k, col_base]

    ld.global.nc.u32 %r22, [%rd11 + 84]; // row_off
    add.u32 %r22, %r22, %r4;             // src_row = row_off + ai
    ld.global.nc.u64 %rd2, [%rd11 + 64]; // w2_svh
    cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd12, %rd11, %rd12;
    ld.global.nc.f32 %rw, [%rd12 + 96];  // desc[e].w[ai]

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

L_GSS_RET:
    ret;
}
"#;
