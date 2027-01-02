//! Multi-Slot Batched Attention, KV-Store & RoPE NVIDIA PTX 8.0 Kernels (`ptx_dsv41_batch.rs`).
//!
//! Kept in a dedicated E1 module so `ptx_exl3.rs` remains untouched.
//! Driven by a compact 48-byte per-token `Dsv41BatchSlotDesc` array:
//! ```c
//! struct Dsv41BatchSlotDesc {
//!     u64 d_ring_kv;   // +0:  sequence's ring KV pointer for this layer (0 = skip ring store)
//!     u64 d_comp_kv;   // +8:  sequence's CSA2 compressed KV ptr (or DSpark temp block KV ptr)
//!     u64 d_c_idx;     // +16: token's compressed key index array ptr (iota or d_batch_c_idx[m])
//!     u32 pos;         // +24: token's exact RoPE position (and ring slot = pos % ring_size)
//!     u32 w_lo;        // +28: sliding-window start position (inclusive)
//!     u32 w_hi;        // +32: sliding-window end position (exclusive)
//!     u32 n_comp;      // +36: compressed / DSpark block KV count
//!     u64 d_comp_sc;   // +40: sequence's CSA2 FP4 E4M3 scale ptr (Wave-8 fused FP4 MQA; 0 if F32)
//! }; // 48 bytes (16B aligned)
//! ```
//!
//! Powers 3 Cycle 2 E1 pipelines with 100% 0-ULP bit-identical math to `B=1` single-sequence kernels:
//! 1. Batched `B=2..=8` decode (`batch_step_to_logits`): collapses 320x KV-store, 320x RoPE, and 320x
//!    4-CTA MQA launches/step down to 40x each (-88% launch count, full SM saturation).
//! 2. Packed multi-sequence prefill (`batch_prefill_packed_sampled`): packs `B=8` prompts into one
//!    dense+MoE forward pass while preserving exact per-sequence causal windows and positions.
//! 3. Batched `B=2..=8` DSpark draft & multi-token target verify (`M = B*(1+K)` up to 48 tokens).

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Dsv41BatchSlotDesc {
    pub d_ring_kv: u64,
    pub d_comp_kv: u64,
    pub d_c_idx: u64,
    pub pos: u32,
    pub w_lo: u32,
    pub w_hi: u32,
    pub n_comp: u32,
    pub d_comp_sc: u64,
}

pub fn build_dsv41_batch_ptx() -> String {
    let mut s = String::with_capacity(48 * 1024);
    s.push_str(
        r#".version 8.0
.target sm_80
.address_size 64

// ============================================================================
// 1. dsv41_kv_had128_rmsnorm_rope_store_multislot_f32:
//    Instruction-identical to `dsv41_kv_had128_rmsnorm_rope_store_f32` (0-ULP == B=1),
//    reading per-token `d_ring_kv` (+0) and `pos` (+24) from `p_slot_desc[m]`.
//    grid = (batch_m, 1, 1), block = (128, 1, 1).
// ============================================================================
.visible .entry dsv41_kv_had128_rmsnorm_rope_store_multislot_f32(
    .param .u64 p_in_rot,
    .param .u64 p_svh_f16,
    .param .u64 p_norm_w,
    .param .u64 p_kv_out,
    .param .u64 p_slot_desc,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u32 p_ring_size,
    .param .f32 p_eps
)
{
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p<5>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<19>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd0, [p_in_rot];
    ld.param.u64 %rd1, [p_svh_f16];
    ld.param.u64 %rd2, [p_norm_w];
    ld.param.u64 %rd3, [p_kv_out];
    ld.param.u64 %rd7, [p_slot_desc];
    ld.param.u64 %rd5, [p_cos];
    ld.param.u64 %rd6, [p_sin];
    ld.param.u32 %r1,  [p_ring_size];
    ld.param.f32 %f19, [p_eps];

    mov.u32 %r2, %ctaid.x;           // m
    mul.wide.u32 %rd18, %r2, 48;
    add.u64 %rd18, %rd7, %rd18;
    ld.global.nc.u64 %rd4, [%rd18 +  0]; // d_ring_kv for slot m
    ld.global.nc.u32 %r0,  [%rd18 + 24]; // exact pos for slot m

    mov.u32 %r3, %tid.x;             // 0..127
    shr.u32 %r4, %r3, 5;             // warp 0..3
    and.b32 %r5, %r3, 31;            // lane 0..31
    shl.b32 %r6, %r3, 2;             // d = tid * 4 (0..508)

    shl.b32 %r7, %r2, 9;
    add.u32 %r7, %r7, %r6;
    cvt.u64.u32 %rd8, %r7; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9,  %rd0, %rd8;       // &in_rot[m, d]
    add.u64 %rd10, %rd3, %rd8;       // &kv_out[m, d]

    cvt.u64.u32 %rd11, %r6; shl.b64 %rd12, %rd11, 1; add.u64 %rd12, %rd1, %rd12;
    shl.b64 %rd13, %rd11, 2; add.u64 %rd13, %rd2, %rd13;

    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd9];
    ld.global.nc.v2.u32 {%r8, %r9}, [%rd12];

    // 7-stage H_128 within each 32-lane warp
    add.f32 %f8,  %f0, %f1; sub.f32 %f9,  %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;

    shfl.sync.bfly.b32 %f12, %f0,  1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1,  1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2,  1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3,  1, 0x1f, 0xffffffff;
    and.b32 %r10, %r5, 1; setp.ne.u32 %p1, %r10, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0,  2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1,  2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2,  2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3,  2, 0x1f, 0xffffffff;
    and.b32 %r10, %r5, 2; setp.ne.u32 %p1, %r10, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0,  4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1,  4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2,  4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3,  4, 0x1f, 0xffffffff;
    and.b32 %r10, %r5, 4; setp.ne.u32 %p1, %r10, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0,  8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1,  8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2,  8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3,  8, 0x1f, 0xffffffff;
    and.b32 %r10, %r5, 8; setp.ne.u32 %p1, %r10, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r10, %r5, 16; setp.ne.u32 %p1, %r10, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    cvt.u16.u32 %rs0, %r8; shr.u32 %r11, %r8, 16; cvt.u16.u32 %rs1, %r11;
    cvt.u16.u32 %rs2, %r9; shr.u32 %r12, %r9, 16; cvt.u16.u32 %rs3, %r12;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %f0, 0f3DB504F3; mul.f32 %f0, %f0, %f4;
    mul.f32 %f1, %f1, 0f3DB504F3; mul.f32 %f1, %f1, %f5;
    mul.f32 %f2, %f2, 0f3DB504F3; mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f3, 0f3DB504F3; mul.f32 %f3, %f3, %f7;

    mul.f32 %f16, %f0, %f0;
    fma.rn.f32 %f16, %f1, %f1, %f16;
    fma.rn.f32 %f16, %f2, %f2, %f16;
    fma.rn.f32 %f16, %f3, %f3, %f16;
    shfl.sync.bfly.b32 %f17, %f16, 16, 0x1f, 0xffffffff; add.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  8, 0x1f, 0xffffffff; add.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  4, 0x1f, 0xffffffff; add.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  2, 0x1f, 0xffffffff; add.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  1, 0x1f, 0xffffffff; add.f32 %f16, %f16, %f17;
    setp.eq.u32 %p2, %r5, 0;
    mov.u64 %rd14, s_warp; cvt.u64.u32 %rd15, %r4; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    @%p2 st.shared.f32 [%rd14], %f16;
    bar.sync 0;

    ld.shared.f32 %f16, [s_warp +  0];
    ld.shared.f32 %f17, [s_warp +  4]; add.f32 %f16, %f16, %f17;
    ld.shared.f32 %f17, [s_warp +  8]; add.f32 %f16, %f16, %f17;
    ld.shared.f32 %f17, [s_warp + 12]; add.f32 %f16, %f16, %f17;
    fma.rn.f32 %f16, %f16, 0f3B000000, %f19;
    rsqrt.approx.f32 %f16, %f16;

    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd13];
    mul.f32 %f0, %f0, %f16; mul.f32 %f0, %f0, %f4;
    mul.f32 %f1, %f1, %f16; mul.f32 %f1, %f1, %f5;
    mul.f32 %f2, %f2, %f16; mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f3, %f16; mul.f32 %f3, %f3, %f7;

    setp.ne.u64 %p3, %rd5, 0;
    setp.ge.u32 %p4, %r3, 112;
    and.pred %p3, %p3, %p4;
    @!%p3 bra L_KVM_STORE;

    shl.b32 %r13, %r0, 5;            // pos * 32
    sub.u32 %r14, %r3, 112;
    shl.b32 %r14, %r14, 1;
    add.u32 %r13, %r13, %r14;
    cvt.u64.u32 %rd15, %r13; shl.b64 %rd15, %rd15, 2;
    add.u64 %rd16, %rd5, %rd15;
    add.u64 %rd17, %rd6, %rd15;
    ld.global.nc.v2.f32 {%f8,  %f9},  [%rd16];
    ld.global.nc.v2.f32 {%f10, %f11}, [%rd17];

    mul.f32 %f12, %f0, %f8;  mul.f32 %f13, %f1, %f10; sub.f32 %f12, %f12, %f13;
    mul.f32 %f14, %f0, %f10; fma.rn.f32 %f14, %f1, %f8, %f14;
    mov.f32 %f0, %f12; mov.f32 %f1, %f14;

    mul.f32 %f12, %f2, %f9;  mul.f32 %f13, %f3, %f11; sub.f32 %f12, %f12, %f13;
    mul.f32 %f14, %f2, %f11; fma.rn.f32 %f14, %f3, %f9, %f14;
    mov.f32 %f2, %f12; mov.f32 %f3, %f14;

L_KVM_STORE:
    setp.ne.u64 %p3, %rd3, 0;
    @%p3 st.global.v4.f32 [%rd10], {%f0, %f1, %f2, %f3};
    setp.eq.u64 %p3, %rd4, 0;
    @%p3 bra L_KVM_EX;
    rem.u32 %r14, %r0, %r1;          // slot = pos % ring_size
    shl.b32 %r15, %r14, 9;
    add.u32 %r15, %r15, %r6;
    cvt.u64.u32 %rd16, %r15; shl.b64 %rd16, %rd16, 2;
    add.u64 %rd16, %rd4, %rd16;
    st.global.v4.f32 [%rd16], {%f0, %f1, %f2, %f3};

L_KVM_EX:
    ret;
}

// ============================================================================
// 2. dsv41_kv_ring_scatter_multislot_f32:
//    Single-launch scatter of `[batch_m, hd]` f32 KV vectors into each token's
//    `desc[m].d_ring_kv[(desc[m].pos % ring_size) * hd]` (hd % 4 == 0).
//    grid = (batch_m, 1, 1), block = (128, 1, 1).
// ============================================================================
.visible .entry dsv41_kv_ring_scatter_multislot_f32(
    .param .u64 p_kv_in,
    .param .u64 p_slot_desc,
    .param .u32 p_head_dim,
    .param .u32 p_ring_size
)
{
    .reg .pred %p<3>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd0, [p_kv_in];
    ld.param.u64 %rd1, [p_slot_desc];
    ld.param.u32 %r0,  [p_head_dim];
    ld.param.u32 %r1,  [p_ring_size];

    mov.u32 %r2, %ctaid.x;           // m
    mul.wide.u32 %rd2, %r2, 48;
    add.u64 %rd2, %rd1, %rd2;
    ld.global.nc.u64 %rd3, [%rd2 +  0]; // d_ring_kv
    setp.eq.u64 %p0, %rd3, 0;
    @%p0 bra L_KVS_EX;
    ld.global.nc.u32 %r3,  [%rd2 + 24]; // pos
    rem.u32 %r4, %r3, %r1;              // slot = pos % ring_size

    mul.wide.u32 %rd4, %r2, %r0; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd0, %rd4;
    mul.wide.u32 %rd5, %r4, %r0; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd3, %rd5;

    mov.u32 %r5, %tid.x;
    shl.b32 %r6, %r5, 2;             // d = tid * 4
L_KVS_LP:
    setp.ge.u32 %p1, %r6, %r0;
    @%p1 bra L_KVS_EX;
    cvt.u64.u32 %rd6, %r6; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd4, %rd6;
    add.u64 %rd8, %rd5, %rd6;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd7];
    st.global.v4.f32 [%rd8], {%f0, %f1, %f2, %f3};
    add.u32 %r6, %r6, 512;
    bra L_KVS_LP;

L_KVS_EX:
    ret;
}

// ============================================================================
// 3. dsv41_rope_tail_multislot_f32:
//    Instruction-identical to `dsv41_rope_tail_f32` (0-ULP == B=1), reading
//    per-token `pos` (+24) from `p_slot_desc[m]`.
//    grid = (batch_m * num_heads, 1, 1), block = (rd / 2, 1, 1).
// ============================================================================
.visible .entry dsv41_rope_tail_multislot_f32(
    .param .u64 p_vec,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_slot_desc,
    .param .u32 p_num_heads,
    .param .u32 p_head_dim,
    .param .u32 p_rope_dim,
    .param .u32 p_inverse
)
{
    .reg .pred %p<3>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd0, [p_vec];
    ld.param.u64 %rd1, [p_cos];
    ld.param.u64 %rd2, [p_sin];
    ld.param.u64 %rd8, [p_slot_desc];
    ld.param.u32 %r1,  [p_num_heads];
    ld.param.u32 %r2,  [p_head_dim];
    ld.param.u32 %r3,  [p_rope_dim];
    ld.param.u32 %r4,  [p_inverse];

    mov.u32 %r5, %ctaid.x;        // m * H + h
    mov.u32 %r6, %tid.x;          // pair j in 0..(rd/2 - 1)
    shr.u32 %r7, %r3, 1;          // half = rd / 2
    setp.ge.u32 %p0, %r6, %r7;
    @%p0 bra L_RTM_EX;

    div.u32 %r8, %r5, %r1;        // m
    mul.wide.u32 %rd9, %r8, 48;
    add.u64 %rd9, %rd8, %rd9;
    ld.global.nc.u32 %r9, [%rd9 + 24]; // exact pos for token m

    mad.lo.u32 %r10, %r9, %r7, %r6;
    cvt.u64.u32 %rd3, %r10; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    ld.global.nc.f32 %f0, [%rd4];
    ld.global.nc.f32 %f1, [%rd5];
    setp.ne.u32 %p1, %r4, 0;
    @%p1 neg.f32 %f1, %f1;

    sub.u32 %r10, %r2, %r3;
    shl.b32 %r11, %r6, 1;
    add.u32 %r10, %r10, %r11;
    mad.lo.u32 %r11, %r5, %r2, %r10;
    cvt.u64.u32 %rd6, %r11; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd0, %rd6;

    ld.global.f32 %f2, [%rd7];
    ld.global.f32 %f3, [%rd7 + 4];
    mul.f32 %f4, %f2, %f0;
    mul.f32 %f5, %f3, %f1;
    sub.f32 %f4, %f4, %f5;
    mul.f32 %f6, %f2, %f1;
    fma.rn.f32 %f6, %f3, %f0, %f6;
    st.global.f32 [%rd7], %f4;
    st.global.f32 [%rd7 + 4], %f6;

L_RTM_EX:
    ret;
}

// ============================================================================
// 4. dsv41_mqa_sparse_attn_tc_multislot_f32:
//    Instruction-identical to `dsv41_mqa_sparse_attn_tc_f32` (0-ULP == B=1),
//    reading per-token `d_ring_kv, d_comp_kv, d_c_idx, pos, w_lo, w_hi, n_comp`
//    from `p_slot_desc[m]` so B=8 decode, packed prefill, and batched DSpark
//    execute in ONE high-occupancy GPU launch!
//    Requires: `head_dim == 512`, `num_heads % 16 == 0`, `ring_size.is_power_of_two()`.
//    grid = (num_heads / 16, batch_m, 1), block = (128, 1, 1).
// ============================================================================
.visible .entry dsv41_mqa_sparse_attn_tc_multislot_f32(
    .param .u64 p_q_all,
    .param .u64 p_slot_desc,
    .param .u64 p_sink,
    .param .u64 p_out_all,
    .param .u32 p_ring_size,
    .param .u32 p_num_heads,
    .param .u64 p_inv_cos,
    .param .u64 p_inv_sin
)
{
    .shared .align 16 .u16 s_k[8320];
    .shared .align 16 .f32 s_red[1024];
    .shared .align 4  .s32 s_idx[16];
    .reg .pred %p<12>;
    .reg .u16 %hu<4>;
    .reg .u32 %r<44>;
    .reg .s32 %si<4>;
    .reg .u64 %rd<30>;
    .reg .b32 %qa<32>;
    .reg .b32 %mb<2>;
    .reg .b32 %pa<4>;
    .reg .f32 %o<64>;
    .reg .f32 %d<4>;
    .reg .f32 %e<4>;
    .reg .f32 %f<16>;
    .reg .f32 %mc0, %mc1, %lc0, %lc1, %mn0, %mn1, %al0, %al1, %invd;

    ld.param.u64 %rd0,  [p_q_all];
    ld.param.u64 %rd20, [p_slot_desc];
    ld.param.u64 %rd4,  [p_sink];
    ld.param.u64 %rd5,  [p_out_all];
    ld.param.u32 %r2,   [p_ring_size];
    ld.param.u32 %r13,  [p_num_heads];
    ld.param.u64 %rd18, [p_inv_cos];
    ld.param.u64 %rd19, [p_inv_sin];

    mov.u32 %r15, %ctaid.y;       // token m
    mul.wide.u32 %rd14, %r15, 48;
    add.u64 %rd14, %rd20, %rd14;
    ld.global.nc.u64 %rd1, [%rd14 +  0]; // d_ring_kv
    ld.global.nc.u64 %rd2, [%rd14 +  8]; // d_comp_kv
    ld.global.nc.u64 %rd3, [%rd14 + 16]; // d_c_idx
    ld.global.nc.u32 %r10, [%rd14 + 24]; // exact pos (for inline inverse RoPE)
    ld.global.nc.u32 %r0,  [%rd14 + 28]; // w_lo
    ld.global.nc.u32 %r1,  [%rd14 + 32]; // w_hi
    ld.global.nc.u32 %r3,  [%rd14 + 36]; // n_comp

    sub.u32 %r22, %r2, 1;
    mov.u32 %r23, %tid.x;
    shr.u32 %r24, %r23, 5;
    and.b32 %r6,  %r23, 31;
    shr.u32 %r25, %r6, 2;
    and.b32 %r26, %r6, 3;
    shl.b32 %r27, %r26, 1;

    mov.u32 %r5,  %ctaid.x;
    shl.b32 %r5,  %r5, 4;

    add.u32 %r28, %r5, %r25;
    mad.lo.u32 %r16, %r15, %r13, %r28;
    cvt.u64.u32 %rd6, %r16; shl.b64 %rd6, %rd6, 11;
    shl.b32 %r19, %r24, 9;
    shl.b32 %r20, %r27, 2;
    add.u32 %r19, %r19, %r20;
    cvt.u64.u32 %rd7, %r19;
    add.u64 %rd6, %rd6, %rd7;
    add.u64 %rd7, %rd0, %rd6;
    add.u64 %rd8, %rd5, %rd6;
    add.u64 %rd9, %rd7, 16384;

    ld.global.nc.v2.f32 {%f0, %f1}, [%rd7 +   0]; cvt.rn.f16x2.f32 %qa0, %f1, %f0;
    ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 +   0]; cvt.rn.f16x2.f32 %qa1, %f3, %f2;
    ld.global.nc.v2.f32 {%f4, %f5}, [%rd7 +  32]; cvt.rn.f16x2.f32 %qa2, %f5, %f4;
    ld.global.nc.v2.f32 {%f6, %f7}, [%rd9 +  32]; cvt.rn.f16x2.f32 %qa3, %f7, %f6;
    ld.global.nc.v2.f32 {%f0, %f1}, [%rd7 +  64]; cvt.rn.f16x2.f32 %qa4, %f1, %f0;
    ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 +  64]; cvt.rn.f16x2.f32 %qa5, %f3, %f2;
    ld.global.nc.v2.f32 {%f4, %f5}, [%rd7 +  96]; cvt.rn.f16x2.f32 %qa6, %f5, %f4;
    ld.global.nc.v2.f32 {%f6, %f7}, [%rd9 +  96]; cvt.rn.f16x2.f32 %qa7, %f7, %f6;
    ld.global.nc.v2.f32 {%f0, %f1}, [%rd7 + 128]; cvt.rn.f16x2.f32 %qa8, %f1, %f0;
    ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 + 128]; cvt.rn.f16x2.f32 %qa9, %f3, %f2;
    ld.global.nc.v2.f32 {%f4, %f5}, [%rd7 + 160]; cvt.rn.f16x2.f32 %qa10, %f5, %f4;
    ld.global.nc.v2.f32 {%f6, %f7}, [%rd9 + 160]; cvt.rn.f16x2.f32 %qa11, %f7, %f6;
    ld.global.nc.v2.f32 {%f0, %f1}, [%rd7 + 192]; cvt.rn.f16x2.f32 %qa12, %f1, %f0;
    ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 + 192]; cvt.rn.f16x2.f32 %qa13, %f3, %f2;
    ld.global.nc.v2.f32 {%f4, %f5}, [%rd7 + 224]; cvt.rn.f16x2.f32 %qa14, %f5, %f4;
    ld.global.nc.v2.f32 {%f6, %f7}, [%rd9 + 224]; cvt.rn.f16x2.f32 %qa15, %f7, %f6;
    ld.global.nc.v2.f32 {%f0, %f1}, [%rd7 + 256]; cvt.rn.f16x2.f32 %qa16, %f1, %f0;
    ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 + 256]; cvt.rn.f16x2.f32 %qa17, %f3, %f2;
    ld.global.nc.v2.f32 {%f4, %f5}, [%rd7 + 288]; cvt.rn.f16x2.f32 %qa18, %f5, %f4;
    ld.global.nc.v2.f32 {%f6, %f7}, [%rd9 + 288]; cvt.rn.f16x2.f32 %qa19, %f7, %f6;
    ld.global.nc.v2.f32 {%f0, %f1}, [%rd7 + 320]; cvt.rn.f16x2.f32 %qa20, %f1, %f0;
    ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 + 320]; cvt.rn.f16x2.f32 %qa21, %f3, %f2;
    ld.global.nc.v2.f32 {%f4, %f5}, [%rd7 + 352]; cvt.rn.f16x2.f32 %qa22, %f5, %f4;
    ld.global.nc.v2.f32 {%f6, %f7}, [%rd9 + 352]; cvt.rn.f16x2.f32 %qa23, %f7, %f6;
    ld.global.nc.v2.f32 {%f0, %f1}, [%rd7 + 384]; cvt.rn.f16x2.f32 %qa24, %f1, %f0;
    ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 + 384]; cvt.rn.f16x2.f32 %qa25, %f3, %f2;
    ld.global.nc.v2.f32 {%f4, %f5}, [%rd7 + 416]; cvt.rn.f16x2.f32 %qa26, %f5, %f4;
    ld.global.nc.v2.f32 {%f6, %f7}, [%rd9 + 416]; cvt.rn.f16x2.f32 %qa27, %f7, %f6;
    ld.global.nc.v2.f32 {%f0, %f1}, [%rd7 + 448]; cvt.rn.f16x2.f32 %qa28, %f1, %f0;
    ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 + 448]; cvt.rn.f16x2.f32 %qa29, %f3, %f2;
    ld.global.nc.v2.f32 {%f4, %f5}, [%rd7 + 480]; cvt.rn.f16x2.f32 %qa30, %f5, %f4;
    ld.global.nc.v2.f32 {%f6, %f7}, [%rd9 + 480]; cvt.rn.f16x2.f32 %qa31, %f7, %f6;

    cvt.u64.u32 %rd10, %r28; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd4, %rd10;
    ld.global.nc.f32 %mc0, [%rd10 +  0];
    ld.global.nc.f32 %mc1, [%rd10 + 32];
    mov.f32 %lc0, 1.0;
    mov.f32 %lc1, 1.0;
    mov.f32 %invd, 0f3D3504F3;

    mov.f32 %o0, 0.0; mov.f32 %o1, 0.0; mov.f32 %o2, 0.0; mov.f32 %o3, 0.0;
    mov.f32 %o4, 0.0; mov.f32 %o5, 0.0; mov.f32 %o6, 0.0; mov.f32 %o7, 0.0;
    mov.f32 %o8, 0.0; mov.f32 %o9, 0.0; mov.f32 %o10, 0.0; mov.f32 %o11, 0.0;
    mov.f32 %o12, 0.0; mov.f32 %o13, 0.0; mov.f32 %o14, 0.0; mov.f32 %o15, 0.0;
    mov.f32 %o16, 0.0; mov.f32 %o17, 0.0; mov.f32 %o18, 0.0; mov.f32 %o19, 0.0;
    mov.f32 %o20, 0.0; mov.f32 %o21, 0.0; mov.f32 %o22, 0.0; mov.f32 %o23, 0.0;
    mov.f32 %o24, 0.0; mov.f32 %o25, 0.0; mov.f32 %o26, 0.0; mov.f32 %o27, 0.0;
    mov.f32 %o28, 0.0; mov.f32 %o29, 0.0; mov.f32 %o30, 0.0; mov.f32 %o31, 0.0;
    mov.f32 %o32, 0.0; mov.f32 %o33, 0.0; mov.f32 %o34, 0.0; mov.f32 %o35, 0.0;
    mov.f32 %o36, 0.0; mov.f32 %o37, 0.0; mov.f32 %o38, 0.0; mov.f32 %o39, 0.0;
    mov.f32 %o40, 0.0; mov.f32 %o41, 0.0; mov.f32 %o42, 0.0; mov.f32 %o43, 0.0;
    mov.f32 %o44, 0.0; mov.f32 %o45, 0.0; mov.f32 %o46, 0.0; mov.f32 %o47, 0.0;
    mov.f32 %o48, 0.0; mov.f32 %o49, 0.0; mov.f32 %o50, 0.0; mov.f32 %o51, 0.0;
    mov.f32 %o52, 0.0; mov.f32 %o53, 0.0; mov.f32 %o54, 0.0; mov.f32 %o55, 0.0;
    mov.f32 %o56, 0.0; mov.f32 %o57, 0.0; mov.f32 %o58, 0.0; mov.f32 %o59, 0.0;
    mov.f32 %o60, 0.0; mov.f32 %o61, 0.0; mov.f32 %o62, 0.0; mov.f32 %o63, 0.0;

    mov.u64 %rd21, s_k;
    cvt.u64.u32 %rd22, %r23; shl.b64 %rd22, %rd22, 3; add.u64 %rd24, %rd21, %rd22;
    cvt.u64.u32 %rd25, %r23; shl.b64 %rd25, %rd25, 4;

    mul.lo.u32 %r29, %r25, 1040;
    shl.b32 %r30, %r24, 8;
    shl.b32 %r31, %r26, 2;
    add.u32 %r29, %r29, %r30; add.u32 %r29, %r29, %r31;
    cvt.u64.u32 %rd26, %r29; add.u64 %rd26, %rd21, %rd26;

    and.b32 %r31, %r6, 15;
    mul.lo.u32 %r29, %r31, 1040;
    add.u32 %r29, %r29, %r30;
    cvt.u64.u32 %rd27, %r29; add.u64 %rd27, %rd21, %rd27;

    mov.u64 %rd22, s_red;
    shl.b32 %r29, %r6, 5;
    cvt.u64.u32 %rd23, %r29; add.u64 %rd29, %rd22, %rd23;
    shl.b32 %r30, %r24, 10;
    cvt.u64.u32 %rd23, %r30; add.u64 %rd28, %rd29, %rd23;

    mov.u32 %r43, 0;
    mov.u32 %r7, %r0;
L_MTCM_PHASE_CHECK:
    setp.eq.u32 %p0, %r43, 0;
    @%p0 bra L_MTCM_WIN_HEAD;
    setp.ge.u32 %p0, %r7, %r3;
    @%p0 bra L_MTCM_STORE;
    bra L_MTCM_LOAD_COMP;

L_MTCM_WIN_HEAD:
    setp.ge.u32 %p0, %r7, %r1;
    @!%p0 bra L_MTCM_LOAD_WIN;
    mov.u32 %r43, 1;
    mov.u32 %r7, 0;
    setp.ge.u32 %p0, %r7, %r3;
    @%p0 bra L_MTCM_STORE;
    bra L_MTCM_LOAD_COMP;

L_MTCM_LOAD_WIN:
    sub.u32 %r32, %r1, %r7;
    min.u32 %r32, %r32, 16;
    mov.u32 %r33, 1;
    shl.b32 %r34, %r33, %r32;
    sub.u32 %r40, %r34, 1;
    mov.u32 %r35, 0;
    mov.u64 %rd11, %rd24;
L_MTCM_W_KLOOP:
    add.u32 %r36, %r35, 0; setp.lt.u32 %p1, %r36, %r32;
    add.u32 %r36, %r35, 1; setp.lt.u32 %p2, %r36, %r32;
    add.u32 %r36, %r35, 2; setp.lt.u32 %p3, %r36, %r32;
    add.u32 %r36, %r35, 3; setp.lt.u32 %p8, %r36, %r32;

    mov.f32 %f0,  0.0; mov.f32 %f1,  0.0; mov.f32 %f2,  0.0; mov.f32 %f3,  0.0;
    mov.f32 %f4,  0.0; mov.f32 %f5,  0.0; mov.f32 %f6,  0.0; mov.f32 %f7,  0.0;
    mov.f32 %f8,  0.0; mov.f32 %f9,  0.0; mov.f32 %f10, 0.0; mov.f32 %f11, 0.0;
    mov.f32 %f12, 0.0; mov.f32 %f13, 0.0; mov.f32 %f14, 0.0; mov.f32 %f15, 0.0;

    add.u32 %r36, %r7, %r35; and.b32 %r37, %r36, %r22;
    cvt.u64.u32 %rd10, %r37; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd1, %rd10;
    @%p1 ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd10];

    add.u32 %r36, %r36, 1; and.b32 %r37, %r36, %r22;
    cvt.u64.u32 %rd10, %r37; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd1, %rd10;
    @%p2 ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd10];

    add.u32 %r36, %r36, 1; and.b32 %r37, %r36, %r22;
    cvt.u64.u32 %rd10, %r37; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd1, %rd10;
    @%p3 ld.global.nc.v4.f32 {%f8, %f9, %f10, %f11}, [%rd10];

    add.u32 %r36, %r36, 1; and.b32 %r37, %r36, %r22;
    cvt.u64.u32 %rd10, %r37; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd1, %rd10;
    @%p8 ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd10];

    cvt.rn.f16x2.f32 %mb0, %f1,  %f0;  cvt.rn.f16x2.f32 %mb1, %f3,  %f2;  st.shared.v2.b32 [%rd11 +    0], {%mb0, %mb1};
    cvt.rn.f16x2.f32 %mb0, %f5,  %f4;  cvt.rn.f16x2.f32 %mb1, %f7,  %f6;  st.shared.v2.b32 [%rd11 + 1040], {%mb0, %mb1};
    cvt.rn.f16x2.f32 %mb0, %f9,  %f8;  cvt.rn.f16x2.f32 %mb1, %f11, %f10; st.shared.v2.b32 [%rd11 + 2080], {%mb0, %mb1};
    cvt.rn.f16x2.f32 %mb0, %f13, %f12; cvt.rn.f16x2.f32 %mb1, %f15, %f14; st.shared.v2.b32 [%rd11 + 3120], {%mb0, %mb1};

    add.u64 %rd11, %rd11, 4160;
    add.u32 %r35, %r35, 4;
    setp.lt.u32 %p1, %r35, 16;
    @%p1 bra L_MTCM_W_KLOOP;
    bar.sync 0;
    bra L_MTCM_COMPUTE_TILE;

L_MTCM_LOAD_COMP:
    setp.lt.u32 %p8, %r23, 16;
    @!%p8 bra L_MTCM_C_IDXSYNC;
    add.u32 %r36, %r7, %r23;
    setp.lt.u32 %p9, %r36, %r3;
    mov.s32 %si0, -1;
    cvt.u64.u32 %rd12, %r36; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;
    @%p9 ld.global.nc.s32 %si0, [%rd12];
    mov.u64 %rd13, s_idx;
    cvt.u64.u32 %rd12, %r23; shl.b64 %rd12, %rd12, 2; add.u64 %rd13, %rd13, %rd12;
    st.shared.s32 [%rd13], %si0;
L_MTCM_C_IDXSYNC:
    bar.sync 0;

    mov.u32 %r40, 0;
    mov.u32 %r35, 0;
    mov.u64 %rd11, %rd24;
    mov.u64 %rd13, s_idx;
L_MTCM_C_KLOOP:
    ld.shared.s32 %si0, [%rd13 +  0]; setp.ge.s32 %p1, %si0, 0;
    ld.shared.s32 %si1, [%rd13 +  4]; setp.ge.s32 %p2, %si1, 0;
    ld.shared.s32 %si2, [%rd13 +  8]; setp.ge.s32 %p3, %si2, 0;
    ld.shared.s32 %si3, [%rd13 + 12]; setp.ge.s32 %p8, %si3, 0;

    mov.u32 %r33, 0;
    @%p1 or.b32 %r33, %r33, 1;
    @%p2 or.b32 %r33, %r33, 2;
    @%p3 or.b32 %r33, %r33, 4;
    @%p8 or.b32 %r33, %r33, 8;
    shl.b32 %r33, %r33, %r35;
    or.b32 %r40, %r40, %r33;

    mov.f32 %f0,  0.0; mov.f32 %f1,  0.0; mov.f32 %f2,  0.0; mov.f32 %f3,  0.0;
    mov.f32 %f4,  0.0; mov.f32 %f5,  0.0; mov.f32 %f6,  0.0; mov.f32 %f7,  0.0;
    mov.f32 %f8,  0.0; mov.f32 %f9,  0.0; mov.f32 %f10, 0.0; mov.f32 %f11, 0.0;
    mov.f32 %f12, 0.0; mov.f32 %f13, 0.0; mov.f32 %f14, 0.0; mov.f32 %f15, 0.0;

    cvt.u64.s32 %rd10, %si0; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd2, %rd10;
    @%p1 ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd10];

    cvt.u64.s32 %rd10, %si1; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd2, %rd10;
    @%p2 ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd10];

    cvt.u64.s32 %rd10, %si2; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd2, %rd10;
    @%p3 ld.global.nc.v4.f32 {%f8, %f9, %f10, %f11}, [%rd10];

    cvt.u64.s32 %rd10, %si3; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd2, %rd10;
    @%p8 ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd10];

    cvt.rn.f16x2.f32 %mb0, %f1,  %f0;  cvt.rn.f16x2.f32 %mb1, %f3,  %f2;  st.shared.v2.b32 [%rd11 +    0], {%mb0, %mb1};
    cvt.rn.f16x2.f32 %mb0, %f5,  %f4;  cvt.rn.f16x2.f32 %mb1, %f7,  %f6;  st.shared.v2.b32 [%rd11 + 1040], {%mb0, %mb1};
    cvt.rn.f16x2.f32 %mb0, %f9,  %f8;  cvt.rn.f16x2.f32 %mb1, %f11, %f10; st.shared.v2.b32 [%rd11 + 2080], {%mb0, %mb1};
    cvt.rn.f16x2.f32 %mb0, %f13, %f12; cvt.rn.f16x2.f32 %mb1, %f15, %f14; st.shared.v2.b32 [%rd11 + 3120], {%mb0, %mb1};

    add.u64 %rd11, %rd11, 4160;
    add.u64 %rd13, %rd13, 16;
    add.u32 %r35, %r35, 4;
    setp.lt.u32 %p1, %r35, 16;
    @%p1 bra L_MTCM_C_KLOOP;
    setp.eq.u32 %p1, %r40, 0;
    @%p1 bra L_MTCM_TILE_NEXT;
    bar.sync 0;

L_MTCM_COMPUTE_TILE:
    mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;
    mov.f32 %e0, 0.0; mov.f32 %e1, 0.0; mov.f32 %e2, 0.0; mov.f32 %e3, 0.0;

    ld.shared.b32 %mb0, [%rd26 +    0]; ld.shared.b32 %mb1, [%rd26 +   16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%qa0, %qa1, %qa2, %qa3}, {%mb0, %mb1}, {%d0, %d1, %d2, %d3};
    ld.shared.b32 %mb0, [%rd26 + 8320]; ld.shared.b32 %mb1, [%rd26 + 8336];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%e0, %e1, %e2, %e3}, {%qa0, %qa1, %qa2, %qa3}, {%mb0, %mb1}, {%e0, %e1, %e2, %e3};
    ld.shared.b32 %mb0, [%rd26 +   32]; ld.shared.b32 %mb1, [%rd26 +   48];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%qa4, %qa5, %qa6, %qa7}, {%mb0, %mb1}, {%d0, %d1, %d2, %d3};
    ld.shared.b32 %mb0, [%rd26 + 8352]; ld.shared.b32 %mb1, [%rd26 + 8368];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%e0, %e1, %e2, %e3}, {%qa4, %qa5, %qa6, %qa7}, {%mb0, %mb1}, {%e0, %e1, %e2, %e3};
    ld.shared.b32 %mb0, [%rd26 +   64]; ld.shared.b32 %mb1, [%rd26 +   80];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%qa8, %qa9, %qa10, %qa11}, {%mb0, %mb1}, {%d0, %d1, %d2, %d3};
    ld.shared.b32 %mb0, [%rd26 + 8384]; ld.shared.b32 %mb1, [%rd26 + 8400];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%e0, %e1, %e2, %e3}, {%qa8, %qa9, %qa10, %qa11}, {%mb0, %mb1}, {%e0, %e1, %e2, %e3};
    ld.shared.b32 %mb0, [%rd26 +   96]; ld.shared.b32 %mb1, [%rd26 +  112];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%qa12, %qa13, %qa14, %qa15}, {%mb0, %mb1}, {%d0, %d1, %d2, %d3};
    ld.shared.b32 %mb0, [%rd26 + 8416]; ld.shared.b32 %mb1, [%rd26 + 8432];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%e0, %e1, %e2, %e3}, {%qa12, %qa13, %qa14, %qa15}, {%mb0, %mb1}, {%e0, %e1, %e2, %e3};
    ld.shared.b32 %mb0, [%rd26 +  128]; ld.shared.b32 %mb1, [%rd26 +  144];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%qa16, %qa17, %qa18, %qa19}, {%mb0, %mb1}, {%d0, %d1, %d2, %d3};
    ld.shared.b32 %mb0, [%rd26 + 8448]; ld.shared.b32 %mb1, [%rd26 + 8464];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%e0, %e1, %e2, %e3}, {%qa16, %qa17, %qa18, %qa19}, {%mb0, %mb1}, {%e0, %e1, %e2, %e3};
    ld.shared.b32 %mb0, [%rd26 +  160]; ld.shared.b32 %mb1, [%rd26 +  176];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%qa20, %qa21, %qa22, %qa23}, {%mb0, %mb1}, {%d0, %d1, %d2, %d3};
    ld.shared.b32 %mb0, [%rd26 + 8480]; ld.shared.b32 %mb1, [%rd26 + 8496];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%e0, %e1, %e2, %e3}, {%qa20, %qa21, %qa22, %qa23}, {%mb0, %mb1}, {%e0, %e1, %e2, %e3};
    ld.shared.b32 %mb0, [%rd26 +  192]; ld.shared.b32 %mb1, [%rd26 +  208];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%qa24, %qa25, %qa26, %qa27}, {%mb0, %mb1}, {%d0, %d1, %d2, %d3};
    ld.shared.b32 %mb0, [%rd26 + 8512]; ld.shared.b32 %mb1, [%rd26 + 8528];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%e0, %e1, %e2, %e3}, {%qa24, %qa25, %qa26, %qa27}, {%mb0, %mb1}, {%e0, %e1, %e2, %e3};
    ld.shared.b32 %mb0, [%rd26 +  224]; ld.shared.b32 %mb1, [%rd26 +  240];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%qa28, %qa29, %qa30, %qa31}, {%mb0, %mb1}, {%d0, %d1, %d2, %d3};
    ld.shared.b32 %mb0, [%rd26 + 8544]; ld.shared.b32 %mb1, [%rd26 + 8560];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%e0, %e1, %e2, %e3}, {%qa28, %qa29, %qa30, %qa31}, {%mb0, %mb1}, {%e0, %e1, %e2, %e3};

    st.shared.v4.f32 [%rd28 +  0], {%d0, %d1, %d2, %d3};
    st.shared.v4.f32 [%rd28 + 16], {%e0, %e1, %e2, %e3};
    bar.sync 0;

    ld.shared.v4.f32 {%d0, %d1, %d2, %d3}, [%rd29 +    0];
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd29 + 1024];
    add.f32 %d0, %d0, %f0; add.f32 %d1, %d1, %f1; add.f32 %d2, %d2, %f2; add.f32 %d3, %d3, %f3;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd29 + 2048];
    add.f32 %d0, %d0, %f0; add.f32 %d1, %d1, %f1; add.f32 %d2, %d2, %f2; add.f32 %d3, %d3, %f3;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd29 + 3072];
    add.f32 %d0, %d0, %f0; add.f32 %d1, %d1, %f1; add.f32 %d2, %d2, %f2; add.f32 %d3, %d3, %f3;

    ld.shared.v4.f32 {%e0, %e1, %e2, %e3}, [%rd29 +   16];
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd29 + 1040];
    add.f32 %e0, %e0, %f0; add.f32 %e1, %e1, %f1; add.f32 %e2, %e2, %f2; add.f32 %e3, %e3, %f3;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd29 + 2064];
    add.f32 %e0, %e0, %f0; add.f32 %e1, %e1, %f1; add.f32 %e2, %e2, %f2; add.f32 %e3, %e3, %f3;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd29 + 3088];
    add.f32 %e0, %e0, %f0; add.f32 %e1, %e1, %f1; add.f32 %e2, %e2, %f2; add.f32 %e3, %e3, %f3;

    mul.f32 %d0, %d0, %invd; mul.f32 %d1, %d1, %invd; mul.f32 %d2, %d2, %invd; mul.f32 %d3, %d3, %invd;
    mul.f32 %e0, %e0, %invd; mul.f32 %e1, %e1, %invd; mul.f32 %e2, %e2, %invd; mul.f32 %e3, %e3, %invd;

    shr.u32 %r36, %r40, %r27;
    and.b32 %r37, %r36, 1; setp.ne.u32 %p4, %r37, 0;
    and.b32 %r37, %r36, 2; setp.ne.u32 %p5, %r37, 0;
    shr.u32 %r36, %r36, 8;
    and.b32 %r37, %r36, 1; setp.ne.u32 %p6, %r37, 0;
    and.b32 %r37, %r36, 2; setp.ne.u32 %p7, %r37, 0;

    @!%p4 mov.f32 %d0, 0fFF7FFFFF; @!%p4 mov.f32 %d2, 0fFF7FFFFF;
    @!%p5 mov.f32 %d1, 0fFF7FFFFF; @!%p5 mov.f32 %d3, 0fFF7FFFFF;
    @!%p6 mov.f32 %e0, 0fFF7FFFFF; @!%p6 mov.f32 %e2, 0fFF7FFFFF;
    @!%p7 mov.f32 %e1, 0fFF7FFFFF; @!%p7 mov.f32 %e3, 0fFF7FFFFF;

    max.f32 %f0, %d0, %d1; max.f32 %f1, %e0, %e1; max.f32 %mn0, %f0, %f1;
    shfl.sync.bfly.b32 %f2, %mn0, 1, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f2;
    shfl.sync.bfly.b32 %f2, %mn0, 2, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f2;
    max.f32 %mn0, %mc0, %mn0;

    max.f32 %f0, %d2, %d3; max.f32 %f1, %e2, %e3; max.f32 %mn1, %f0, %f1;
    shfl.sync.bfly.b32 %f2, %mn1, 1, 0x1f, 0xffffffff; max.f32 %mn1, %mn1, %f2;
    shfl.sync.bfly.b32 %f2, %mn1, 2, 0x1f, 0xffffffff; max.f32 %mn1, %mn1, %f2;
    max.f32 %mn1, %mc1, %mn1;

    sub.f32 %al0, %mc0, %mn0; mul.f32 %al0, %al0, 0f3FB8AA3B; ex2.approx.f32 %al0, %al0;
    sub.f32 %al1, %mc1, %mn1; mul.f32 %al1, %al1, 0f3FB8AA3B; ex2.approx.f32 %al1, %al1;

    sub.f32 %d0, %d0, %mn0; mul.f32 %d0, %d0, 0f3FB8AA3B; ex2.approx.f32 %d0, %d0; @!%p4 mov.f32 %d0, 0.0;
    sub.f32 %d1, %d1, %mn0; mul.f32 %d1, %d1, 0f3FB8AA3B; ex2.approx.f32 %d1, %d1; @!%p5 mov.f32 %d1, 0.0;
    sub.f32 %e0, %e0, %mn0; mul.f32 %e0, %e0, 0f3FB8AA3B; ex2.approx.f32 %e0, %e0; @!%p6 mov.f32 %e0, 0.0;
    sub.f32 %e1, %e1, %mn0; mul.f32 %e1, %e1, 0f3FB8AA3B; ex2.approx.f32 %e1, %e1; @!%p7 mov.f32 %e1, 0.0;

    sub.f32 %d2, %d2, %mn1; mul.f32 %d2, %d2, 0f3FB8AA3B; ex2.approx.f32 %d2, %d2; @!%p4 mov.f32 %d2, 0.0;
    sub.f32 %d3, %d3, %mn1; mul.f32 %d3, %d3, 0f3FB8AA3B; ex2.approx.f32 %d3, %d3; @!%p5 mov.f32 %d3, 0.0;
    sub.f32 %e2, %e2, %mn1; mul.f32 %e2, %e2, 0f3FB8AA3B; ex2.approx.f32 %e2, %e2; @!%p6 mov.f32 %e2, 0.0;
    sub.f32 %e3, %e3, %mn1; mul.f32 %e3, %e3, 0f3FB8AA3B; ex2.approx.f32 %e3, %e3; @!%p7 mov.f32 %e3, 0.0;

    add.f32 %f0, %d0, %d1; add.f32 %f1, %e0, %e1; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f2, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    fma.rn.f32 %lc0, %lc0, %al0, %f0;
    mov.f32 %mc0, %mn0;

    add.f32 %f0, %d2, %d3; add.f32 %f1, %e2, %e3; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f2, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    fma.rn.f32 %lc1, %lc1, %al1, %f0;
    mov.f32 %mc1, %mn1;

    cvt.rn.f16x2.f32 %pa0, %d1, %d0;
    cvt.rn.f16x2.f32 %pa1, %d3, %d2;
    cvt.rn.f16x2.f32 %pa2, %e1, %e0;
    cvt.rn.f16x2.f32 %pa3, %e3, %e2;

    mul.f32 %o0, %o0, %al0; mul.f32 %o1, %o1, %al0; mul.f32 %o2, %o2, %al1; mul.f32 %o3, %o3, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +    0];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o0, %o1, %o2, %o3}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o0, %o1, %o2, %o3};
    mul.f32 %o4, %o4, %al0; mul.f32 %o5, %o5, %al0; mul.f32 %o6, %o6, %al1; mul.f32 %o7, %o7, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +   16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o4, %o5, %o6, %o7}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o4, %o5, %o6, %o7};
    mul.f32 %o8, %o8, %al0; mul.f32 %o9, %o9, %al0; mul.f32 %o10, %o10, %al1; mul.f32 %o11, %o11, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +   32];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o8, %o9, %o10, %o11}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o8, %o9, %o10, %o11};
    mul.f32 %o12, %o12, %al0; mul.f32 %o13, %o13, %al0; mul.f32 %o14, %o14, %al1; mul.f32 %o15, %o15, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +   48];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o12, %o13, %o14, %o15}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o12, %o13, %o14, %o15};
    mul.f32 %o16, %o16, %al0; mul.f32 %o17, %o17, %al0; mul.f32 %o18, %o18, %al1; mul.f32 %o19, %o19, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +   64];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o16, %o17, %o18, %o19}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o16, %o17, %o18, %o19};
    mul.f32 %o20, %o20, %al0; mul.f32 %o21, %o21, %al0; mul.f32 %o22, %o22, %al1; mul.f32 %o23, %o23, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +   80];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o20, %o21, %o22, %o23}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o20, %o21, %o22, %o23};
    mul.f32 %o24, %o24, %al0; mul.f32 %o25, %o25, %al0; mul.f32 %o26, %o26, %al1; mul.f32 %o27, %o27, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +   96];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o24, %o25, %o26, %o27}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o24, %o25, %o26, %o27};
    mul.f32 %o28, %o28, %al0; mul.f32 %o29, %o29, %al0; mul.f32 %o30, %o30, %al1; mul.f32 %o31, %o31, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +  112];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o28, %o29, %o30, %o31}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o28, %o29, %o30, %o31};
    mul.f32 %o32, %o32, %al0; mul.f32 %o33, %o33, %al0; mul.f32 %o34, %o34, %al1; mul.f32 %o35, %o35, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +  128];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o32, %o33, %o34, %o35}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o32, %o33, %o34, %o35};
    mul.f32 %o36, %o36, %al0; mul.f32 %o37, %o37, %al0; mul.f32 %o38, %o38, %al1; mul.f32 %o39, %o39, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +  144];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o36, %o37, %o38, %o39}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o36, %o37, %o38, %o39};
    mul.f32 %o40, %o40, %al0; mul.f32 %o41, %o41, %al0; mul.f32 %o42, %o42, %al1; mul.f32 %o43, %o43, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +  160];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o40, %o41, %o42, %o43}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o40, %o41, %o42, %o43};
    mul.f32 %o44, %o44, %al0; mul.f32 %o45, %o45, %al0; mul.f32 %o46, %o46, %al1; mul.f32 %o47, %o47, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +  176];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o44, %o45, %o46, %o47}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o44, %o45, %o46, %o47};
    mul.f32 %o48, %o48, %al0; mul.f32 %o49, %o49, %al0; mul.f32 %o50, %o50, %al1; mul.f32 %o51, %o51, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +  192];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o48, %o49, %o50, %o51}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o48, %o49, %o50, %o51};
    mul.f32 %o52, %o52, %al0; mul.f32 %o53, %o53, %al0; mul.f32 %o54, %o54, %al1; mul.f32 %o55, %o55, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +  208];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o52, %o53, %o54, %o55}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o52, %o53, %o54, %o55};
    mul.f32 %o56, %o56, %al0; mul.f32 %o57, %o57, %al0; mul.f32 %o58, %o58, %al1; mul.f32 %o59, %o59, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +  224];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o56, %o57, %o58, %o59}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o56, %o57, %o58, %o59};
    mul.f32 %o60, %o60, %al0; mul.f32 %o61, %o61, %al0; mul.f32 %o62, %o62, %al1; mul.f32 %o63, %o63, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +  240];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o60, %o61, %o62, %o63}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o60, %o61, %o62, %o63};

L_MTCM_TILE_NEXT:
    bar.sync 0;
    add.u32 %r7, %r7, 16;
    bra L_MTCM_PHASE_CHECK;

L_MTCM_STORE:
    rcp.approx.f32 %al0, %lc0;
    rcp.approx.f32 %al1, %lc1;
    add.u64 %rd9, %rd8, 16384;

    mul.f32 %o0, %o0, %al0; mul.f32 %o1, %o1, %al0; st.global.v2.f32 [%rd8 +   0], {%o0, %o1};
    mul.f32 %o2, %o2, %al1; mul.f32 %o3, %o3, %al1; st.global.v2.f32 [%rd9 +   0], {%o2, %o3};
    mul.f32 %o4, %o4, %al0; mul.f32 %o5, %o5, %al0; st.global.v2.f32 [%rd8 +  32], {%o4, %o5};
    mul.f32 %o6, %o6, %al1; mul.f32 %o7, %o7, %al1; st.global.v2.f32 [%rd9 +  32], {%o6, %o7};
    mul.f32 %o8, %o8, %al0; mul.f32 %o9, %o9, %al0; st.global.v2.f32 [%rd8 +  64], {%o8, %o9};
    mul.f32 %o10, %o10, %al1; mul.f32 %o11, %o11, %al1; st.global.v2.f32 [%rd9 +  64], {%o10, %o11};
    mul.f32 %o12, %o12, %al0; mul.f32 %o13, %o13, %al0; st.global.v2.f32 [%rd8 +  96], {%o12, %o13};
    mul.f32 %o14, %o14, %al1; mul.f32 %o15, %o15, %al1; st.global.v2.f32 [%rd9 +  96], {%o14, %o15};
    mul.f32 %o16, %o16, %al0; mul.f32 %o17, %o17, %al0; st.global.v2.f32 [%rd8 + 128], {%o16, %o17};
    mul.f32 %o18, %o18, %al1; mul.f32 %o19, %o19, %al1; st.global.v2.f32 [%rd9 + 128], {%o18, %o19};
    mul.f32 %o20, %o20, %al0; mul.f32 %o21, %o21, %al0; st.global.v2.f32 [%rd8 + 160], {%o20, %o21};
    mul.f32 %o22, %o22, %al1; mul.f32 %o23, %o23, %al1; st.global.v2.f32 [%rd9 + 160], {%o22, %o23};
    mul.f32 %o24, %o24, %al0; mul.f32 %o25, %o25, %al0; st.global.v2.f32 [%rd8 + 192], {%o24, %o25};
    mul.f32 %o26, %o26, %al1; mul.f32 %o27, %o27, %al1; st.global.v2.f32 [%rd9 + 192], {%o26, %o27};
    mul.f32 %o28, %o28, %al0; mul.f32 %o29, %o29, %al0; st.global.v2.f32 [%rd8 + 224], {%o28, %o29};
    mul.f32 %o30, %o30, %al1; mul.f32 %o31, %o31, %al1; st.global.v2.f32 [%rd9 + 224], {%o30, %o31};

    mul.f32 %o32, %o32, %al0; mul.f32 %o33, %o33, %al0; mul.f32 %o34, %o34, %al1; mul.f32 %o35, %o35, %al1;
    mul.f32 %o36, %o36, %al0; mul.f32 %o37, %o37, %al0; mul.f32 %o38, %o38, %al1; mul.f32 %o39, %o39, %al1;
    mul.f32 %o40, %o40, %al0; mul.f32 %o41, %o41, %al0; mul.f32 %o42, %o42, %al1; mul.f32 %o43, %o43, %al1;
    mul.f32 %o44, %o44, %al0; mul.f32 %o45, %o45, %al0; mul.f32 %o46, %o46, %al1; mul.f32 %o47, %o47, %al1;
    mul.f32 %o48, %o48, %al0; mul.f32 %o49, %o49, %al0; mul.f32 %o50, %o50, %al1; mul.f32 %o51, %o51, %al1;
    mul.f32 %o52, %o52, %al0; mul.f32 %o53, %o53, %al0; mul.f32 %o54, %o54, %al1; mul.f32 %o55, %o55, %al1;
    mul.f32 %o56, %o56, %al0; mul.f32 %o57, %o57, %al0; mul.f32 %o58, %o58, %al1; mul.f32 %o59, %o59, %al1;
    mul.f32 %o60, %o60, %al0; mul.f32 %o61, %o61, %al0; mul.f32 %o62, %o62, %al1; mul.f32 %o63, %o63, %al1;

    setp.eq.u32 %p6, %r24, 3;
    setp.ne.u64 %p7, %rd18, 0;
    and.pred %p6, %p6, %p7;
    @!%p6 bra L_MTCM_STORE_TAIL;

    shl.b32 %r19, %r10, 5;        // pos * 32
    add.u32 %r19, %r19, %r26;     // pos * 32 + t
    cvt.u64.u32 %rd21, %r19; shl.b64 %rd21, %rd21, 2;
    add.u64 %rd22, %rd18, %rd21;
    add.u64 %rd23, %rd19, %rd21;

    ld.global.nc.f32 %f0, [%rd22 +   0]; ld.global.nc.f32 %f1, [%rd23 +   0]; neg.f32 %f2, %f1;
    mul.f32 %f4, %o32, %f0; fma.rn.f32 %f4, %o33, %f1, %f4; mul.f32 %f5, %o33, %f0; fma.rn.f32 %f5, %o32, %f2, %f5; mov.f32 %o32, %f4; mov.f32 %o33, %f5;
    mul.f32 %f4, %o34, %f0; fma.rn.f32 %f4, %o35, %f1, %f4; mul.f32 %f5, %o35, %f0; fma.rn.f32 %f5, %o34, %f2, %f5; mov.f32 %o34, %f4; mov.f32 %o35, %f5;
    ld.global.nc.f32 %f0, [%rd22 +  16]; ld.global.nc.f32 %f1, [%rd23 +  16]; neg.f32 %f2, %f1;
    mul.f32 %f4, %o36, %f0; fma.rn.f32 %f4, %o37, %f1, %f4; mul.f32 %f5, %o37, %f0; fma.rn.f32 %f5, %o36, %f2, %f5; mov.f32 %o36, %f4; mov.f32 %o37, %f5;
    mul.f32 %f4, %o38, %f0; fma.rn.f32 %f4, %o39, %f1, %f4; mul.f32 %f5, %o39, %f0; fma.rn.f32 %f5, %o38, %f2, %f5; mov.f32 %o38, %f4; mov.f32 %o39, %f5;
    ld.global.nc.f32 %f0, [%rd22 +  32]; ld.global.nc.f32 %f1, [%rd23 +  32]; neg.f32 %f2, %f1;
    mul.f32 %f4, %o40, %f0; fma.rn.f32 %f4, %o41, %f1, %f4; mul.f32 %f5, %o41, %f0; fma.rn.f32 %f5, %o40, %f2, %f5; mov.f32 %o40, %f4; mov.f32 %o41, %f5;
    mul.f32 %f4, %o42, %f0; fma.rn.f32 %f4, %o43, %f1, %f4; mul.f32 %f5, %o43, %f0; fma.rn.f32 %f5, %o42, %f2, %f5; mov.f32 %o42, %f4; mov.f32 %o43, %f5;
    ld.global.nc.f32 %f0, [%rd22 +  48]; ld.global.nc.f32 %f1, [%rd23 +  48]; neg.f32 %f2, %f1;
    mul.f32 %f4, %o44, %f0; fma.rn.f32 %f4, %o45, %f1, %f4; mul.f32 %f5, %o45, %f0; fma.rn.f32 %f5, %o44, %f2, %f5; mov.f32 %o44, %f4; mov.f32 %o45, %f5;
    mul.f32 %f4, %o46, %f0; fma.rn.f32 %f4, %o47, %f1, %f4; mul.f32 %f5, %o47, %f0; fma.rn.f32 %f5, %o46, %f2, %f5; mov.f32 %o46, %f4; mov.f32 %o47, %f5;
    ld.global.nc.f32 %f0, [%rd22 +  64]; ld.global.nc.f32 %f1, [%rd23 +  64]; neg.f32 %f2, %f1;
    mul.f32 %f4, %o48, %f0; fma.rn.f32 %f4, %o49, %f1, %f4; mul.f32 %f5, %o49, %f0; fma.rn.f32 %f5, %o48, %f2, %f5; mov.f32 %o48, %f4; mov.f32 %o49, %f5;
    mul.f32 %f4, %o50, %f0; fma.rn.f32 %f4, %o51, %f1, %f4; mul.f32 %f5, %o51, %f0; fma.rn.f32 %f5, %o50, %f2, %f5; mov.f32 %o50, %f4; mov.f32 %o51, %f5;
    ld.global.nc.f32 %f0, [%rd22 +  80]; ld.global.nc.f32 %f1, [%rd23 +  80]; neg.f32 %f2, %f1;
    mul.f32 %f4, %o52, %f0; fma.rn.f32 %f4, %o53, %f1, %f4; mul.f32 %f5, %o53, %f0; fma.rn.f32 %f5, %o52, %f2, %f5; mov.f32 %o52, %f4; mov.f32 %o53, %f5;
    mul.f32 %f4, %o54, %f0; fma.rn.f32 %f4, %o55, %f1, %f4; mul.f32 %f5, %o55, %f0; fma.rn.f32 %f5, %o54, %f2, %f5; mov.f32 %o54, %f4; mov.f32 %o55, %f5;
    ld.global.nc.f32 %f0, [%rd22 +  96]; ld.global.nc.f32 %f1, [%rd23 +  96]; neg.f32 %f2, %f1;
    mul.f32 %f4, %o56, %f0; fma.rn.f32 %f4, %o57, %f1, %f4; mul.f32 %f5, %o57, %f0; fma.rn.f32 %f5, %o56, %f2, %f5; mov.f32 %o56, %f4; mov.f32 %o57, %f5;
    mul.f32 %f4, %o58, %f0; fma.rn.f32 %f4, %o59, %f1, %f4; mul.f32 %f5, %o59, %f0; fma.rn.f32 %f5, %o58, %f2, %f5; mov.f32 %o58, %f4; mov.f32 %o59, %f5;
    ld.global.nc.f32 %f0, [%rd22 + 112]; ld.global.nc.f32 %f1, [%rd23 + 112]; neg.f32 %f2, %f1;
    mul.f32 %f4, %o60, %f0; fma.rn.f32 %f4, %o61, %f1, %f4; mul.f32 %f5, %o61, %f0; fma.rn.f32 %f5, %o60, %f2, %f5; mov.f32 %o60, %f4; mov.f32 %o61, %f5;
    mul.f32 %f4, %o62, %f0; fma.rn.f32 %f4, %o63, %f1, %f4; mul.f32 %f5, %o63, %f0; fma.rn.f32 %f5, %o62, %f2, %f5; mov.f32 %o62, %f4; mov.f32 %o63, %f5;

L_MTCM_STORE_TAIL:
    st.global.v2.f32 [%rd8 + 256], {%o32, %o33};
    st.global.v2.f32 [%rd9 + 256], {%o34, %o35};
    st.global.v2.f32 [%rd8 + 288], {%o36, %o37};
    st.global.v2.f32 [%rd9 + 288], {%o38, %o39};
    st.global.v2.f32 [%rd8 + 320], {%o40, %o41};
    st.global.v2.f32 [%rd9 + 320], {%o42, %o43};
    st.global.v2.f32 [%rd8 + 352], {%o44, %o45};
    st.global.v2.f32 [%rd9 + 352], {%o46, %o47};
    st.global.v2.f32 [%rd8 + 384], {%o48, %o49};
    st.global.v2.f32 [%rd9 + 384], {%o50, %o51};
    st.global.v2.f32 [%rd8 + 416], {%o52, %o53};
    st.global.v2.f32 [%rd9 + 416], {%o54, %o55};
    st.global.v2.f32 [%rd8 + 448], {%o56, %o57};
    st.global.v2.f32 [%rd9 + 448], {%o58, %o59};
    st.global.v2.f32 [%rd8 + 480], {%o60, %o61};
    st.global.v2.f32 [%rd9 + 480], {%o62, %o63};
    ret;
}

// ============================================================================
// 5. dsv41_gather_rows_f32:
//    Single-launch coalesced row gather: `dst[m, 0..dim] = src[idx[m], 0..dim]`
//    (dim % 4 == 0). Powers packed-prefill last-token gather, batched DSpark
//    Markov-step gather, and batched DSpark accepted-tap gather!
//    grid = (n_out, 1, 1), block = (256, 1, 1).
// ============================================================================
.visible .entry dsv41_gather_rows_f32(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u64 p_idx,
    .param .u32 p_dim
)
{
    .reg .pred %p<2>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd0, [p_src];
    ld.param.u64 %rd1, [p_dst];
    ld.param.u64 %rd2, [p_idx];
    ld.param.u32 %r0,  [p_dim];

    mov.u32 %r1, %ctaid.x;
    cvt.u64.u32 %rd3, %r1; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd2, %rd3;
    ld.global.nc.u32 %r2, [%rd3];

    mul.wide.u32 %rd4, %r2, %r0; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd0, %rd4;
    mul.wide.u32 %rd5, %r1, %r0; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd1, %rd5;

    mov.u32 %r3, %tid.x;
    shl.b32 %r4, %r3, 2;
L_GR_LP:
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra L_GR_EX;
    cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd4, %rd6;
    add.u64 %rd8, %rd5, %rd6;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd7];
    st.global.v4.f32 [%rd8], {%f0, %f1, %f2, %f3};
    add.u32 %r4, %r4, 1024;
    bra L_GR_LP;

L_GR_EX:
    ret;
}

// ============================================================================
// 6. dsv41_scatter_rows_f32:
//    Single-launch coalesced row scatter: `dst[idx[m], 0..dim] = src[m, 0..dim]`
//    (dim % 4 == 0). Powers compact zero-copy PCIe-only EP combine on Rank 0!
//    grid = (n_in, 1, 1), block = (256, 1, 1).
// ============================================================================
.visible .entry dsv41_scatter_rows_f32(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u64 p_idx,
    .param .u32 p_dim
)
{
    .reg .pred %p<2>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd0, [p_src];
    ld.param.u64 %rd1, [p_dst];
    ld.param.u64 %rd2, [p_idx];
    ld.param.u32 %r0,  [p_dim];

    mov.u32 %r1, %ctaid.x;
    cvt.u64.u32 %rd3, %r1; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd2, %rd3;
    ld.global.nc.u32 %r2, [%rd3];

    mul.wide.u32 %rd4, %r1, %r0; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd0, %rd4;
    mul.wide.u32 %rd5, %r2, %r0; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd1, %rd5;

    mov.u32 %r3, %tid.x;
    shl.b32 %r4, %r3, 2;
L_SR_LP:
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra L_SR_EX;
    cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd4, %rd6;
    add.u64 %rd8, %rd5, %rd6;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd7];
    st.global.v4.f32 [%rd8], {%f0, %f1, %f2, %f3};
    add.u32 %r4, %r4, 1024;
    bra L_SR_LP;

L_SR_EX:
    ret;
}
"#,
    );
    s.push_str(&emit_mqa_splitkv_kernel(false));
    s.push_str(&emit_mqa_splitkv_kernel(true));
    s.push_str(MQA_SPLITKV_REDUCE_PTX);
    s
}

/// Emit fixed-split (`grid.z = num_splits`, e.g. `S = 8`) MQA sparse attention TC kernel for BOTH
/// single-slot/DSpark (`multislot = false`) and batched multislot (`multislot = true`).
/// Instruction-identical online softmax + Lean 4 Theorem 9.4a exact contiguous tile partition
/// `[s*T/S, (s+1)*T/S)` -> strict `0-ULP K1 == K8` when `S` is constant across `batch_m`!
fn emit_mqa_splitkv_kernel(multislot: bool) -> String {
    let (name, tag, params, header_setup) = if multislot {
        (
            "dsv41_mqa_sparse_attn_tc_multislot_splitkv_f32",
            "MTSKM",
            r#"    .param .u64 p_q_all,
    .param .u64 p_slot_desc,
    .param .u64 p_split_ml,
    .param .u64 p_split_o,
    .param .u32 p_ring_size,
    .param .u32 p_num_heads"#,
            r#"    ld.param.u64 %rd0,  [p_q_all];
    ld.param.u64 %rd20, [p_slot_desc];
    ld.param.u64 %rd4,  [p_split_ml];
    ld.param.u64 %rd5,  [p_split_o];
    ld.param.u32 %r2,   [p_ring_size];
    ld.param.u32 %r13,  [p_num_heads];

    mov.u32 %r15, %ctaid.y;       // token m
    mul.wide.u32 %rd14, %r15, 48;
    add.u64 %rd14, %rd20, %rd14;
    ld.global.nc.u64 %rd1, [%rd14 +  0]; // d_ring_kv
    ld.global.nc.u64 %rd2, [%rd14 +  8]; // d_comp_kv
    ld.global.nc.u64 %rd3, [%rd14 + 16]; // d_c_idx
    ld.global.nc.u32 %r0,  [%rd14 + 28]; // w_lo
    ld.global.nc.u32 %r1,  [%rd14 + 32]; // w_hi
    ld.global.nc.u32 %r3,  [%rd14 + 36]; // n_comp"#,
        )
    } else {
        (
            "dsv41_mqa_sparse_attn_tc_splitkv_f32",
            "MTSKS",
            r#"    .param .u64 p_q_all,
    .param .u64 p_w_ring,
    .param .u64 p_comp,
    .param .u64 p_c_idx_base,
    .param .u64 p_split_ml,
    .param .u64 p_split_o,
    .param .u32 p_base_pos,
    .param .u32 p_sliding_window,
    .param .u32 p_ring_size,
    .param .u32 p_idx_stride_elems,
    .param .u64 p_n_comp_lo,
    .param .u64 p_n_comp_hi,
    .param .u32 p_num_heads,
    .param .u32 p_pos_step,
    .param .u64 p_ubo,
    .param .u32 p_ubo_ncomp_off"#,
            r#"    ld.param.u64 %rd0,  [p_q_all];
    ld.param.u64 %rd1,  [p_w_ring];
    ld.param.u64 %rd2,  [p_comp];
    ld.param.u64 %rd3,  [p_c_idx_base];
    ld.param.u64 %rd4,  [p_split_ml];
    ld.param.u64 %rd5,  [p_split_o];
    ld.param.u32 %r10,  [p_base_pos];
    ld.param.u32 %r11,  [p_sliding_window];
    ld.param.u32 %r2,   [p_ring_size];
    ld.param.u32 %r12,  [p_idx_stride_elems];
    ld.param.u64 %rd14, [p_n_comp_lo];
    ld.param.u64 %rd15, [p_n_comp_hi];
    ld.param.u32 %r13,  [p_num_heads];
    ld.param.u32 %r14,  [p_pos_step];
    ld.param.u64 %rd20, [p_ubo];
    ld.param.u32 %r18,  [p_ubo_ncomp_off];

    setp.ne.u64 %p6, %rd20, 0;
    @%p6 ld.global.nc.u32 %r10, [%rd20];
    mov.u32 %r15, %ctaid.y;

    setp.eq.u32 %p4, %r14, 0;
    @%p4 bra L_MTSKS_BIDIR;
    add.u32 %r16, %r10, %r15;
    sub.u32 %r17, %r11, 1;
    setp.gt.u32 %p5, %r16, %r17;
    sub.u32 %r0, %r16, %r17;
    selp.u32 %r0, %r0, 0, %p5;
    add.u32 %r1, %r16, 1;
    bra L_MTSKS_NCOMP;
L_MTSKS_BIDIR:
    setp.gt.u32 %p5, %r10, %r11;
    sub.u32 %r0, %r10, %r11;
    selp.u32 %r0, %r0, 0, %p5;
    mov.u32 %r1, %r10;

L_MTSKS_NCOMP:
    setp.ne.u64 %p6, %rd20, 0;
    setp.ne.u32 %p7, %r18, 0;
    and.pred %p6, %p6, %p7;
    @!%p6 bra L_MTSKS_NCOMP_IMM;
    shl.b32 %r19, %r15, 2;
    add.u32 %r19, %r19, %r18;
    cvt.u64.u32 %rd21, %r19;
    add.u64 %rd21, %rd20, %rd21;
    ld.global.nc.u32 %r3, [%rd21];
    bra L_MTSKS_NCOMP_DONE;
L_MTSKS_NCOMP_IMM:
    setp.lt.u32 %p3, %r15, 4;
    selp.u64 %rd16, %rd14, %rd15, %p3;
    and.b32 %r16, %r15, 3;
    shl.b32 %r16, %r16, 4;
    shr.u64 %rd16, %rd16, %r16;
    cvt.u32.u64 %r3, %rd16;
    and.b32 %r3, %r3, 0xFFFF;
L_MTSKS_NCOMP_DONE:
    mul.wide.u32 %rd17, %r15, %r12;
    shl.b64 %rd17, %rd17, 2;
    add.u64 %rd3, %rd3, %rd17;"#,
        )
    };
    let mut qa_loads = String::with_capacity(2048);
    for i in 0..16u32 {
        let off = i * 32;
        let q0 = i * 2;
        let q1 = q0 + 1;
        qa_loads.push_str(&format!(
            "    ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd7 + {off:3}]; cvt.rn.f16x2.f32 %qa{q0}, %f1, %f0;\n\
             \x20   ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + {off:3}]; cvt.rn.f16x2.f32 %qa{q1}, %f3, %f2;\n"
        ));
    }
    let mut o_zero = String::with_capacity(1024);
    for i in 0..64u32 {
        o_zero.push_str(&format!("    mov.f32 %o{i}, 0.0;"));
        if i % 4 == 3 { o_zero.push('\n'); }
    }
    let mut qk_mma = String::with_capacity(2048);
    for i in 0..8u32 {
        let off0 = i * 32;
        let off1 = off0 + 16;
        let offe0 = 8320 + off0;
        let offe1 = 8320 + off1;
        let a = i * 4;
        qk_mma.push_str(&format!(
            "    ld.shared.b32 %mb0, [%rd26 + {off0:4}]; ld.shared.b32 %mb1, [%rd26 + {off1:4}];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%d0, %d1, %d2, %d3}}, {{%qa{a0}, %qa{a1}, %qa{a2}, %qa{a3}}}, {{%mb0, %mb1}}, {{%d0, %d1, %d2, %d3}};\n\
             \x20   ld.shared.b32 %mb0, [%rd26 + {offe0:4}]; ld.shared.b32 %mb1, [%rd26 + {offe1:4}];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%e0, %e1, %e2, %e3}}, {{%qa{a0}, %qa{a1}, %qa{a2}, %qa{a3}}}, {{%mb0, %mb1}}, {{%e0, %e1, %e2, %e3}};\n",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
        ));
    }
    let mut pv_mma = String::with_capacity(4096);
    for i in 0..16u32 {
        let o0 = i * 4;
        let o1 = o0 + 1;
        let o2 = o0 + 2;
        let o3 = o0 + 3;
        let off = i * 16;
        pv_mma.push_str(&format!(
            "    mul.f32 %o{o0}, %o{o0}, %al0; mul.f32 %o{o1}, %o{o1}, %al0; mul.f32 %o{o2}, %o{o2}, %al1; mul.f32 %o{o3}, %o{o3}, %al1;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {{%mb0, %mb1}}, [%rd27 + {off:3}];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%o{o0}, %o{o1}, %o{o2}, %o{o3}}}, {{%pa0, %pa1, %pa2, %pa3}}, {{%mb0, %mb1}}, {{%o{o0}, %o{o1}, %o{o2}, %o{o3}}};\n"
        ));
    }
    let mut o_store = String::with_capacity(2048);
    for i in 0..16u32 {
        let o0 = i * 4;
        let o1 = o0 + 1;
        let o2 = o0 + 2;
        let o3 = o0 + 3;
        let off = i * 32;
        o_store.push_str(&format!(
            "    st.global.v2.f32 [%rd8 + {off:3}], {{%o{o0}, %o{o1}}}; st.global.v2.f32 [%rd9 + {off:3}], {{%o{o2}, %o{o3}}};\n"
        ));
    }

    format!(
        r#"
.visible .entry {name}(
{params}
)
{{
    .shared .align 16 .u16 s_k[8320];
    .shared .align 16 .f32 s_red[1024];
    .shared .align 4  .s32 s_idx[16];
    .reg .pred %p<12>;
    .reg .u32 %r<52>;
    .reg .s32 %si<4>;
    .reg .u64 %rd<30>;
    .reg .b32 %qa<32>;
    .reg .b32 %mb<2>;
    .reg .b32 %pa<4>;
    .reg .f32 %o<64>;
    .reg .f32 %d<4>;
    .reg .f32 %e<4>;
    .reg .f32 %f<16>;
    .reg .f32 %mc0, %mc1, %lc0, %lc1, %mn0, %mn1, %al0, %al1, %invd;

{header_setup}

    sub.u32 %r22, %r2, 1;
    mov.u32 %r23, %tid.x;
    shr.u32 %r24, %r23, 5;
    and.b32 %r6,  %r23, 31;
    shr.u32 %r25, %r6, 2;
    and.b32 %r26, %r6, 3;
    shl.b32 %r27, %r26, 1;

    mov.u32 %r5,  %ctaid.x;
    shl.b32 %r5,  %r5, 4;
    mov.u32 %r44, %ctaid.z;       // split s in 0..S-1
    mov.u32 %r45, %nctaid.z;      // S

    // Lean 4 Theorem 9.4a: exact disjoint partition [s*T/S, (s+1)*T/S) of T = n_win_tiles + n_comp_tiles
    sub.u32 %r46, %r1, %r0;
    setp.le.u32 %p0, %r1, %r0;
    selp.u32 %r46, 0, %r46, %p0;
    add.u32 %r46, %r46, 15;
    shr.u32 %r46, %r46, 4;        // n_win_tiles
    add.u32 %r47, %r3, 15;
    shr.u32 %r47, %r47, 4;        // n_comp_tiles
    add.u32 %r48, %r46, %r47;     // T
    mul.lo.u32 %r49, %r44, %r48;
    div.u32 %r49, %r49, %r45;     // t_lo = (s * T) / S
    add.u32 %r50, %r44, 1;
    mul.lo.u32 %r50, %r50, %r48;
    div.u32 %r50, %r50, %r45;     // t_hi = ((s + 1) * T) / S

    add.u32 %r28, %r5, %r25;      // h0
    // Output slot row = (m * S + s) * num_heads + h0
    mad.lo.u32 %r51, %r15, %r45, %r44;
    mad.lo.u32 %r16, %r51, %r13, %r28;
    cvt.u64.u32 %rd10, %r16; shl.b64 %rd10, %rd10, 3; add.u64 %rd10, %rd4, %rd10; // split_ml[m,s,h0]

    mov.f32 %mc0, 0fFF7FFFFF;
    mov.f32 %mc1, 0fFF7FFFFF;
    mov.f32 %lc0, 0.0;
    mov.f32 %lc1, 0.0;

    // Fast path for empty split (t_lo >= t_hi): write lc=0 and return without loading Q or writing split_o!
    setp.ge.u32 %p0, %r49, %r50;
    @%p0 bra L_{tag}_STORE_ML_ONLY;

    // Q ptr for token m, head h0
    mad.lo.u32 %r17, %r15, %r13, %r28;
    cvt.u64.u32 %rd6, %r17; shl.b64 %rd6, %rd6, 11;
    shl.b32 %r19, %r24, 9;
    shl.b32 %r20, %r27, 2;
    add.u32 %r19, %r19, %r20;
    cvt.u64.u32 %rd7, %r19;
    add.u64 %rd7, %rd6, %rd7;
    add.u64 %rd7, %rd0, %rd7;
    add.u64 %rd9, %rd7, 16384;

    // split_o ptr for (m*S + s), head h0
    cvt.u64.u32 %rd8, %r16; shl.b64 %rd8, %rd8, 11;
    cvt.u64.u32 %rd6, %r19;
    add.u64 %rd8, %rd8, %rd6;
    add.u64 %rd8, %rd5, %rd8;

{qa_loads}
    mov.f32 %invd, 0f3D3504F3;
{o_zero}
    mov.u64 %rd21, s_k;
    cvt.u64.u32 %rd22, %r23; shl.b64 %rd22, %rd22, 3; add.u64 %rd24, %rd21, %rd22;
    cvt.u64.u32 %rd25, %r23; shl.b64 %rd25, %rd25, 4;

    mul.lo.u32 %r29, %r25, 1040;
    shl.b32 %r30, %r24, 8;
    shl.b32 %r31, %r26, 2;
    add.u32 %r29, %r29, %r30; add.u32 %r29, %r29, %r31;
    cvt.u64.u32 %rd26, %r29; add.u64 %rd26, %rd21, %rd26;

    and.b32 %r31, %r6, 15;
    mul.lo.u32 %r29, %r31, 1040;
    add.u32 %r29, %r29, %r30;
    cvt.u64.u32 %rd27, %r29; add.u64 %rd27, %rd21, %rd27;

    mov.u64 %rd22, s_red;
    shl.b32 %r29, %r6, 5;
    cvt.u64.u32 %rd23, %r29; add.u64 %rd29, %rd22, %rd23;
    shl.b32 %r30, %r24, 10;
    cvt.u64.u32 %rd23, %r30; add.u64 %rd28, %rd29, %rd23;

L_{tag}_TILE_CHECK:
    setp.ge.u32 %p0, %r49, %r50;
    @%p0 bra L_{tag}_STORE;
    setp.lt.u32 %p0, %r49, %r46;
    @!%p0 bra L_{tag}_PREP_COMP;
    shl.b32 %r7, %r49, 4;
    add.u32 %r7, %r0, %r7;
    bra L_{tag}_LOAD_WIN;
L_{tag}_PREP_COMP:
    sub.u32 %r7, %r49, %r46;
    shl.b32 %r7, %r7, 4;
    bra L_{tag}_LOAD_COMP;

L_{tag}_LOAD_WIN:
    sub.u32 %r32, %r1, %r7;
    min.u32 %r32, %r32, 16;
    mov.u32 %r33, 1;
    shl.b32 %r34, %r33, %r32;
    sub.u32 %r40, %r34, 1;
    mov.u32 %r35, 0;
    mov.u64 %rd11, %rd24;
L_{tag}_W_KLOOP:
    add.u32 %r36, %r35, 0; setp.lt.u32 %p1, %r36, %r32;
    add.u32 %r36, %r35, 1; setp.lt.u32 %p2, %r36, %r32;
    add.u32 %r36, %r35, 2; setp.lt.u32 %p3, %r36, %r32;
    add.u32 %r36, %r35, 3; setp.lt.u32 %p8, %r36, %r32;
    mov.f32 %f0,  0.0; mov.f32 %f1,  0.0; mov.f32 %f2,  0.0; mov.f32 %f3,  0.0;
    mov.f32 %f4,  0.0; mov.f32 %f5,  0.0; mov.f32 %f6,  0.0; mov.f32 %f7,  0.0;
    mov.f32 %f8,  0.0; mov.f32 %f9,  0.0; mov.f32 %f10, 0.0; mov.f32 %f11, 0.0;
    mov.f32 %f12, 0.0; mov.f32 %f13, 0.0; mov.f32 %f14, 0.0; mov.f32 %f15, 0.0;
    add.u32 %r36, %r7, %r35; and.b32 %r37, %r36, %r22;
    cvt.u64.u32 %rd12, %r37; shl.b64 %rd12, %rd12, 11; add.u64 %rd12, %rd12, %rd25; add.u64 %rd12, %rd1, %rd12;
    @%p1 ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd12];
    add.u32 %r36, %r36, 1; and.b32 %r37, %r36, %r22;
    cvt.u64.u32 %rd12, %r37; shl.b64 %rd12, %rd12, 11; add.u64 %rd12, %rd12, %rd25; add.u64 %rd12, %rd1, %rd12;
    @%p2 ld.global.nc.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd12];
    add.u32 %r36, %r36, 1; and.b32 %r37, %r36, %r22;
    cvt.u64.u32 %rd12, %r37; shl.b64 %rd12, %rd12, 11; add.u64 %rd12, %rd12, %rd25; add.u64 %rd12, %rd1, %rd12;
    @%p3 ld.global.nc.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd12];
    add.u32 %r36, %r36, 1; and.b32 %r37, %r36, %r22;
    cvt.u64.u32 %rd12, %r37; shl.b64 %rd12, %rd12, 11; add.u64 %rd12, %rd12, %rd25; add.u64 %rd12, %rd1, %rd12;
    @%p8 ld.global.nc.v4.f32 {{%f12, %f13, %f14, %f15}}, [%rd12];
    cvt.rn.f16x2.f32 %mb0, %f1,  %f0;  cvt.rn.f16x2.f32 %mb1, %f3,  %f2;  st.shared.v2.b32 [%rd11 +    0], {{%mb0, %mb1}};
    cvt.rn.f16x2.f32 %mb0, %f5,  %f4;  cvt.rn.f16x2.f32 %mb1, %f7,  %f6;  st.shared.v2.b32 [%rd11 + 1040], {{%mb0, %mb1}};
    cvt.rn.f16x2.f32 %mb0, %f9,  %f8;  cvt.rn.f16x2.f32 %mb1, %f11, %f10; st.shared.v2.b32 [%rd11 + 2080], {{%mb0, %mb1}};
    cvt.rn.f16x2.f32 %mb0, %f13, %f12; cvt.rn.f16x2.f32 %mb1, %f15, %f14; st.shared.v2.b32 [%rd11 + 3120], {{%mb0, %mb1}};
    add.u64 %rd11, %rd11, 4160;
    add.u32 %r35, %r35, 4;
    setp.lt.u32 %p1, %r35, 16;
    @%p1 bra L_{tag}_W_KLOOP;
    bar.sync 0;
    bra L_{tag}_COMPUTE_TILE;

L_{tag}_LOAD_COMP:
    setp.lt.u32 %p8, %r23, 16;
    @!%p8 bra L_{tag}_C_IDXSYNC;
    add.u32 %r36, %r7, %r23;
    setp.lt.u32 %p9, %r36, %r3;
    mov.s32 %si0, -1;
    cvt.u64.u32 %rd12, %r36; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;
    @%p9 ld.global.nc.s32 %si0, [%rd12];
    mov.u64 %rd13, s_idx;
    cvt.u64.u32 %rd12, %r23; shl.b64 %rd12, %rd12, 2; add.u64 %rd13, %rd13, %rd12;
    st.shared.s32 [%rd13], %si0;
L_{tag}_C_IDXSYNC:
    bar.sync 0;
    mov.u32 %r40, 0;
    mov.u32 %r35, 0;
    mov.u64 %rd11, %rd24;
    mov.u64 %rd13, s_idx;
L_{tag}_C_KLOOP:
    ld.shared.s32 %si0, [%rd13 +  0]; setp.ge.s32 %p1, %si0, 0;
    ld.shared.s32 %si1, [%rd13 +  4]; setp.ge.s32 %p2, %si1, 0;
    ld.shared.s32 %si2, [%rd13 +  8]; setp.ge.s32 %p3, %si2, 0;
    ld.shared.s32 %si3, [%rd13 + 12]; setp.ge.s32 %p8, %si3, 0;
    mov.u32 %r33, 0;
    @%p1 or.b32 %r33, %r33, 1;
    @%p2 or.b32 %r33, %r33, 2;
    @%p3 or.b32 %r33, %r33, 4;
    @%p8 or.b32 %r33, %r33, 8;
    shl.b32 %r33, %r33, %r35;
    or.b32 %r40, %r40, %r33;
    mov.f32 %f0,  0.0; mov.f32 %f1,  0.0; mov.f32 %f2,  0.0; mov.f32 %f3,  0.0;
    mov.f32 %f4,  0.0; mov.f32 %f5,  0.0; mov.f32 %f6,  0.0; mov.f32 %f7,  0.0;
    mov.f32 %f8,  0.0; mov.f32 %f9,  0.0; mov.f32 %f10, 0.0; mov.f32 %f11, 0.0;
    mov.f32 %f12, 0.0; mov.f32 %f13, 0.0; mov.f32 %f14, 0.0; mov.f32 %f15, 0.0;
    cvt.u64.s32 %rd12, %si0; shl.b64 %rd12, %rd12, 11; add.u64 %rd12, %rd12, %rd25; add.u64 %rd12, %rd2, %rd12;
    @%p1 ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd12];
    cvt.u64.s32 %rd12, %si1; shl.b64 %rd12, %rd12, 11; add.u64 %rd12, %rd12, %rd25; add.u64 %rd12, %rd2, %rd12;
    @%p2 ld.global.nc.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd12];
    cvt.u64.s32 %rd12, %si2; shl.b64 %rd12, %rd12, 11; add.u64 %rd12, %rd12, %rd25; add.u64 %rd12, %rd2, %rd12;
    @%p3 ld.global.nc.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd12];
    cvt.u64.s32 %rd12, %si3; shl.b64 %rd12, %rd12, 11; add.u64 %rd12, %rd12, %rd25; add.u64 %rd12, %rd2, %rd12;
    @%p8 ld.global.nc.v4.f32 {{%f12, %f13, %f14, %f15}}, [%rd12];
    cvt.rn.f16x2.f32 %mb0, %f1,  %f0;  cvt.rn.f16x2.f32 %mb1, %f3,  %f2;  st.shared.v2.b32 [%rd11 +    0], {{%mb0, %mb1}};
    cvt.rn.f16x2.f32 %mb0, %f5,  %f4;  cvt.rn.f16x2.f32 %mb1, %f7,  %f6;  st.shared.v2.b32 [%rd11 + 1040], {{%mb0, %mb1}};
    cvt.rn.f16x2.f32 %mb0, %f9,  %f8;  cvt.rn.f16x2.f32 %mb1, %f11, %f10; st.shared.v2.b32 [%rd11 + 2080], {{%mb0, %mb1}};
    cvt.rn.f16x2.f32 %mb0, %f13, %f12; cvt.rn.f16x2.f32 %mb1, %f15, %f14; st.shared.v2.b32 [%rd11 + 3120], {{%mb0, %mb1}};
    add.u64 %rd11, %rd11, 4160;
    add.u64 %rd13, %rd13, 16;
    add.u32 %r35, %r35, 4;
    setp.lt.u32 %p1, %r35, 16;
    @%p1 bra L_{tag}_C_KLOOP;
    setp.eq.u32 %p1, %r40, 0;
    @%p1 bra L_{tag}_TILE_NEXT;
    bar.sync 0;

L_{tag}_COMPUTE_TILE:
    mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;
    mov.f32 %e0, 0.0; mov.f32 %e1, 0.0; mov.f32 %e2, 0.0; mov.f32 %e3, 0.0;
{qk_mma}
    st.shared.v4.f32 [%rd28 +  0], {{%d0, %d1, %d2, %d3}};
    st.shared.v4.f32 [%rd28 + 16], {{%e0, %e1, %e2, %e3}};
    bar.sync 0;

    ld.shared.v4.f32 {{%d0, %d1, %d2, %d3}}, [%rd29 +    0];
    ld.shared.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd29 + 1024];
    add.f32 %d0, %d0, %f0; add.f32 %d1, %d1, %f1; add.f32 %d2, %d2, %f2; add.f32 %d3, %d3, %f3;
    ld.shared.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd29 + 2048];
    add.f32 %d0, %d0, %f0; add.f32 %d1, %d1, %f1; add.f32 %d2, %d2, %f2; add.f32 %d3, %d3, %f3;
    ld.shared.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd29 + 3072];
    add.f32 %d0, %d0, %f0; add.f32 %d1, %d1, %f1; add.f32 %d2, %d2, %f2; add.f32 %d3, %d3, %f3;

    ld.shared.v4.f32 {{%e0, %e1, %e2, %e3}}, [%rd29 +   16];
    ld.shared.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd29 + 1040];
    add.f32 %e0, %e0, %f0; add.f32 %e1, %e1, %f1; add.f32 %e2, %e2, %f2; add.f32 %e3, %e3, %f3;
    ld.shared.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd29 + 2064];
    add.f32 %e0, %e0, %f0; add.f32 %e1, %e1, %f1; add.f32 %e2, %e2, %f2; add.f32 %e3, %e3, %f3;
    ld.shared.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd29 + 3088];
    add.f32 %e0, %e0, %f0; add.f32 %e1, %e1, %f1; add.f32 %e2, %e2, %f2; add.f32 %e3, %e3, %f3;

    mul.f32 %d0, %d0, %invd; mul.f32 %d1, %d1, %invd; mul.f32 %d2, %d2, %invd; mul.f32 %d3, %d3, %invd;
    mul.f32 %e0, %e0, %invd; mul.f32 %e1, %e1, %invd; mul.f32 %e2, %e2, %invd; mul.f32 %e3, %e3, %invd;

    shr.u32 %r36, %r40, %r27;
    and.b32 %r37, %r36, 1; setp.ne.u32 %p4, %r37, 0;
    and.b32 %r37, %r36, 2; setp.ne.u32 %p5, %r37, 0;
    shr.u32 %r36, %r36, 8;
    and.b32 %r37, %r36, 1; setp.ne.u32 %p6, %r37, 0;
    and.b32 %r37, %r36, 2; setp.ne.u32 %p7, %r37, 0;

    @!%p4 mov.f32 %d0, 0fFF7FFFFF; @!%p4 mov.f32 %d2, 0fFF7FFFFF;
    @!%p5 mov.f32 %d1, 0fFF7FFFFF; @!%p5 mov.f32 %d3, 0fFF7FFFFF;
    @!%p6 mov.f32 %e0, 0fFF7FFFFF; @!%p6 mov.f32 %e2, 0fFF7FFFFF;
    @!%p7 mov.f32 %e1, 0fFF7FFFFF; @!%p7 mov.f32 %e3, 0fFF7FFFFF;

    max.f32 %f0, %d0, %d1; max.f32 %f1, %e0, %e1; max.f32 %mn0, %f0, %f1;
    shfl.sync.bfly.b32 %f2, %mn0, 1, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f2;
    shfl.sync.bfly.b32 %f2, %mn0, 2, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f2;
    max.f32 %mn0, %mc0, %mn0;

    max.f32 %f0, %d2, %d3; max.f32 %f1, %e2, %e3; max.f32 %mn1, %f0, %f1;
    shfl.sync.bfly.b32 %f2, %mn1, 1, 0x1f, 0xffffffff; max.f32 %mn1, %mn1, %f2;
    shfl.sync.bfly.b32 %f2, %mn1, 2, 0x1f, 0xffffffff; max.f32 %mn1, %mn1, %f2;
    max.f32 %mn1, %mc1, %mn1;

    sub.f32 %al0, %mc0, %mn0; mul.f32 %al0, %al0, 0f3FB8AA3B; ex2.approx.f32 %al0, %al0;
    sub.f32 %al1, %mc1, %mn1; mul.f32 %al1, %al1, 0f3FB8AA3B; ex2.approx.f32 %al1, %al1;
    setp.eq.f32 %p10, %lc0, 0.0; @%p10 mov.f32 %al0, 0.0;
    setp.eq.f32 %p11, %lc1, 0.0; @%p11 mov.f32 %al1, 0.0;

    sub.f32 %d0, %d0, %mn0; mul.f32 %d0, %d0, 0f3FB8AA3B; ex2.approx.f32 %d0, %d0; @!%p4 mov.f32 %d0, 0.0;
    sub.f32 %d1, %d1, %mn0; mul.f32 %d1, %d1, 0f3FB8AA3B; ex2.approx.f32 %d1, %d1; @!%p5 mov.f32 %d1, 0.0;
    sub.f32 %e0, %e0, %mn0; mul.f32 %e0, %e0, 0f3FB8AA3B; ex2.approx.f32 %e0, %e0; @!%p6 mov.f32 %e0, 0.0;
    sub.f32 %e1, %e1, %mn0; mul.f32 %e1, %e1, 0f3FB8AA3B; ex2.approx.f32 %e1, %e1; @!%p7 mov.f32 %e1, 0.0;

    sub.f32 %d2, %d2, %mn1; mul.f32 %d2, %d2, 0f3FB8AA3B; ex2.approx.f32 %d2, %d2; @!%p4 mov.f32 %d2, 0.0;
    sub.f32 %d3, %d3, %mn1; mul.f32 %d3, %d3, 0f3FB8AA3B; ex2.approx.f32 %d3, %d3; @!%p5 mov.f32 %d3, 0.0;
    sub.f32 %e2, %e2, %mn1; mul.f32 %e2, %e2, 0f3FB8AA3B; ex2.approx.f32 %e2, %e2; @!%p6 mov.f32 %e2, 0.0;
    sub.f32 %e3, %e3, %mn1; mul.f32 %e3, %e3, 0f3FB8AA3B; ex2.approx.f32 %e3, %e3; @!%p7 mov.f32 %e3, 0.0;

    add.f32 %f0, %d0, %d1; add.f32 %f1, %e0, %e1; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f2, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    fma.rn.f32 %lc0, %lc0, %al0, %f0;
    mov.f32 %mc0, %mn0;

    add.f32 %f0, %d2, %d3; add.f32 %f1, %e2, %e3; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f2, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    fma.rn.f32 %lc1, %lc1, %al1, %f0;
    mov.f32 %mc1, %mn1;

    cvt.rn.f16x2.f32 %pa0, %d1, %d0;
    cvt.rn.f16x2.f32 %pa1, %d3, %d2;
    cvt.rn.f16x2.f32 %pa2, %e1, %e0;
    cvt.rn.f16x2.f32 %pa3, %e3, %e2;
{pv_mma}
L_{tag}_TILE_NEXT:
    bar.sync 0;
    add.u32 %r49, %r49, 1;
    bra L_{tag}_TILE_CHECK;

L_{tag}_STORE:
    add.u64 %rd9, %rd8, 16384;
{o_store}
L_{tag}_STORE_ML_ONLY:
    setp.eq.u32 %p0, %r24, 0;
    setp.eq.u32 %p1, %r26, 0;
    and.pred %p0, %p0, %p1;
    @!%p0 bra L_{tag}_RET;
    st.global.v2.f32 [%rd10 +  0], {{%mc0, %lc0}};
    st.global.v2.f32 [%rd10 + 64], {{%mc1, %lc1}};
L_{tag}_RET:
    ret;
}}
"#
    )
}

const MQA_SPLITKV_REDUCE_PTX: &str = r#"
// ============================================================================
// 6. dsv41_mqa_splitkv_reduce_f32:
//    Zero-SMEM, zero-barrier exact sequential merge over s = 0..num_splits-1
//    with attention sink + inline inverse RoPE on tail dims 448..511!
//    grid = (num_heads, batch_m, 1), block = (128, 1, 1).
// ============================================================================
.visible .entry dsv41_mqa_splitkv_reduce_f32(
    .param .u64 p_split_o,
    .param .u64 p_split_ml,
    .param .u64 p_sink,
    .param .u64 p_out_all,
    .param .u32 p_num_heads,
    .param .u32 p_num_splits,
    .param .u32 p_base_pos,
    .param .u32 p_pos_step,
    .param .u64 p_ubo,
    .param .u64 p_slot_desc,
    .param .u64 p_inv_cos,
    .param .u64 p_inv_sin
)
{
    .reg .pred %p<6>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<16>;
    .reg .f32 %a<4>;
    .reg .f32 %ms, %ls, %mt, %lt, %ws, %invl, %sink;

    ld.param.u64 %rd0,  [p_split_o];
    ld.param.u64 %rd1,  [p_split_ml];
    ld.param.u64 %rd2,  [p_sink];
    ld.param.u64 %rd3,  [p_out_all];
    ld.param.u32 %r0,   [p_num_heads];
    ld.param.u32 %r1,   [p_num_splits];
    ld.param.u32 %r2,   [p_base_pos];
    ld.param.u32 %r3,   [p_pos_step];
    ld.param.u64 %rd4,  [p_ubo];
    ld.param.u64 %rd5,  [p_slot_desc];
    ld.param.u64 %rd6,  [p_inv_cos];
    ld.param.u64 %rd7,  [p_inv_sin];

    mov.u32 %r4, %ctaid.x;        // head h
    mov.u32 %r5, %ctaid.y;        // token m
    mov.u32 %r6, %tid.x;          // 0..127 (owns 4 dims: d0 = tid * 4)

    cvt.u64.u32 %rd8, %r4; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;
    ld.global.nc.f32 %sink, [%rd8];
    mov.f32 %mt, %sink;

    // ml base for (m, s=0, h): ((m * S) * num_heads + h) * 8; stride per split = num_heads * 8
    mul.lo.u32 %r7, %r5, %r1;
    mad.lo.u32 %r8, %r7, %r0, %r4;
    cvt.u64.u32 %rd9, %r8; shl.b64 %rd9, %rd9, 3; add.u64 %rd9, %rd1, %rd9;
    cvt.u64.u32 %rd10, %r0; shl.b64 %rd10, %rd10, 3;

    // Pass 1: exact global max m_tot = max(sink, max_{l_s > 0} m_s)
    mov.u32 %r9, 0;
    mov.u64 %rd11, %rd9;
L_MRED_P1:
    setp.ge.u32 %p0, %r9, %r1;
    @%p0 bra L_MRED_P2_INIT;
    ld.global.nc.v2.f32 {%ms, %ls}, [%rd11];
    setp.gt.f32 %p1, %ls, 0.0;
    @%p1 max.f32 %mt, %mt, %ms;
    add.u64 %rd11, %rd11, %rd10;
    add.u32 %r9, %r9, 1;
    bra L_MRED_P1;

L_MRED_P2_INIT:
    sub.f32 %ws, %sink, %mt;
    mul.f32 %ws, %ws, 0f3FB8AA3B;
    ex2.approx.f32 %lt, %ws;      // l_tot = exp(sink - m_tot)
    mov.f32 %a0, 0.0; mov.f32 %a1, 0.0; mov.f32 %a2, 0.0; mov.f32 %a3, 0.0;

    // split_o base for (m, s=0, h, tid*4): (((m * S) * num_heads + h) * 512 + tid * 4) * 4
    cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 11;
    cvt.u64.u32 %rd13, %r6; shl.b64 %rd13, %rd13, 4;
    add.u64 %rd12, %rd12, %rd13;
    add.u64 %rd12, %rd0, %rd12;
    cvt.u64.u32 %rd14, %r0; shl.b64 %rd14, %rd14, 11; // stride per split = num_heads * 2048 B

    // Pass 2: fixed sequential s = 0..S-1 weighted accumulation!
    mov.u32 %r9, 0;
    mov.u64 %rd11, %rd9;
L_MRED_P2:
    setp.ge.u32 %p0, %r9, %r1;
    @%p0 bra L_MRED_FIN;
    ld.global.nc.v2.f32 {%ms, %ls}, [%rd11];
    setp.gt.f32 %p1, %ls, 0.0;
    @!%p1 bra L_MRED_NEXT;
    sub.f32 %ws, %ms, %mt;
    mul.f32 %ws, %ws, 0f3FB8AA3B;
    ex2.approx.f32 %ws, %ws;
    fma.rn.f32 %lt, %ls, %ws, %lt;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd12];
    fma.rn.f32 %a0, %f0, %ws, %a0;
    fma.rn.f32 %a1, %f1, %ws, %a1;
    fma.rn.f32 %a2, %f2, %ws, %a2;
    fma.rn.f32 %a3, %f3, %ws, %a3;
L_MRED_NEXT:
    add.u64 %rd11, %rd11, %rd10;
    add.u64 %rd12, %rd12, %rd14;
    add.u32 %r9, %r9, 1;
    bra L_MRED_P2;

L_MRED_FIN:
    rcp.approx.f32 %invl, %lt;
    mul.f32 %a0, %a0, %invl;
    mul.f32 %a1, %a1, %invl;
    mul.f32 %a2, %a2, %invl;
    mul.f32 %a3, %a3, %invl;

    // Inline inverse RoPE on tail dims 448..511 (tid >= 112) when p_inv_cos != 0
    setp.ge.u32 %p2, %r6, 112;
    setp.ne.u64 %p3, %rd6, 0;
    and.pred %p2, %p2, %p3;
    @!%p2 bra L_MRED_STORE;

    setp.ne.u64 %p4, %rd5, 0;
    @%p4 bra L_MRED_POS_DESC;
    setp.ne.u64 %p5, %rd4, 0;
    @%p5 ld.global.nc.u32 %r2, [%rd4];
    setp.ne.u32 %p5, %r3, 0;
    add.u32 %r10, %r2, %r5;
    selp.u32 %r10, %r10, %r2, %p5;
    bra L_MRED_ROPE;
L_MRED_POS_DESC:
    mul.wide.u32 %rd15, %r5, 48;
    add.u64 %rd15, %rd5, %rd15;
    ld.global.nc.u32 %r10, [%rd15 + 24];

L_MRED_ROPE:
    sub.u32 %r11, %r6, 112;       // 0..15
    shl.b32 %r11, %r11, 1;        // pair j0 in 0, 2, ..., 30
    shl.b32 %r12, %r10, 5;        // pos * 32
    add.u32 %r12, %r12, %r11;     // pos * 32 + j0
    cvt.u64.u32 %rd15, %r12; shl.b64 %rd15, %rd15, 2;
    add.u64 %rd16, %rd6, %rd15;
    add.u64 %rd17, %rd7, %rd15;
    ld.global.nc.v2.f32 {%f0, %f1}, [%rd16]; // cos0, cos1
    ld.global.nc.v2.f32 {%f2, %f3}, [%rd17]; // sin0, sin1
    neg.f32 %f4, %f2;
    neg.f32 %f5, %f3;
    mul.f32 %f6, %a0, %f0; fma.rn.f32 %f6, %a1, %f2, %f6;
    mul.f32 %f7, %a1, %f0; fma.rn.f32 %f7, %a0, %f4, %f7;
    mov.f32 %a0, %f6; mov.f32 %a1, %f7;
    mul.f32 %f6, %a2, %f1; fma.rn.f32 %f6, %a3, %f3, %f6;
    mul.f32 %f7, %a3, %f1; fma.rn.f32 %f7, %a2, %f5, %f7;
    mov.f32 %a2, %f6; mov.f32 %a3, %f7;

L_MRED_STORE:
    mad.lo.u32 %r13, %r5, %r0, %r4;
    cvt.u64.u32 %rd15, %r13; shl.b64 %rd15, %rd15, 11;
    cvt.u64.u32 %rd16, %r6;  shl.b64 %rd16, %rd16, 4;
    add.u64 %rd15, %rd15, %rd16;
    add.u64 %rd15, %rd3, %rd15;
    st.global.v4.f32 [%rd15], {%a0, %a1, %a2, %a3};
    ret;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ptx_dsv41_batch_is_ascii_and_jit_ok() {
        assert_eq!(std::mem::size_of::<Dsv41BatchSlotDesc>(), 48);
        let ptx = build_dsv41_batch_ptx();
        assert!(ptx.is_ascii(), "PTX must be strictly ASCII");
        for sym in [
            "dsv41_kv_had128_rmsnorm_rope_store_multislot_f32",
            "dsv41_kv_ring_scatter_multislot_f32",
            "dsv41_rope_tail_multislot_f32",
            "dsv41_mqa_sparse_attn_tc_multislot_f32",
            "dsv41_mqa_sparse_attn_tc_multislot_splitkv_f32",
            "dsv41_mqa_sparse_attn_tc_splitkv_f32",
            "dsv41_mqa_splitkv_reduce_f32",
            "dsv41_gather_rows_f32",
            "dsv41_scatter_rows_f32",
        ] {
            assert!(ptx.contains(sym), "missing symbol {sym}");
        }
        if let Ok(drv) = crate::driver::CudaDriver::load() {
            if let Ok(dev) = drv.device_get(0) {
                if let Ok(ctx) = drv.create_context(dev) {
                    let res = drv.load_ptx(&ptx);
                    if let Ok(m) = res {
                        drv.unload_module(m);
                    }
                    drv.destroy_context(ctx);
                    res.expect("ptx_dsv41_batch PTX JIT failed on local GPU");
                }
            }
        }
    }
}
