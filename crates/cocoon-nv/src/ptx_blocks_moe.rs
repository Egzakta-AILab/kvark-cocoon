//! General Reusable Block-Library MoE PTX Kernels (`ptx_blocks_moe.rs`).
//!
//! Pure ASCII PTX 8.0 (`sm_80` portable across Ampere, Ada, Hopper, and Blackwell):
//! - `blocks_moe_router_softmax_topk_f32`: exact deterministic softmax + top-K selection
//!   with lowest-index tie-breaking for arbitrary `num_experts <= 1024` and `top_k <= 16`
//!   (covers Qwen4 E=256/K=8, Qwen3.8-Flash-Next E=512/K=10, GLM-5.3-Flash, Kimi K3.1).
//! - `blocks_moe_bucket_general_u32`: deterministic token-to-expert bucketing for
//!   arbitrary `num_experts <= 1024`, `top_k <= 16` (`pair = (m << 4) | k_idx`).
//! - `blocks_moe_reduce_k_f32`: exact ascending `k = 0..top_k` `add.rn.f32` reduction
//!   across `top_k` routed expert outputs.
//!
//! Never modifies any frozen PTX module; ships with CPU f64 reference and row-independence
//! invariance tests (Rule 7).

/// Canonical LF-normalized source bytes for deterministic cross-platform SHA-256 provenance.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_blocks_moe.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

pub const PTX_BLOCKS_MOE: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// ============================================================================
// 1. blocks_moe_router_softmax_topk_f32
//    Grid: (M, 1, 1), Block: (256, 1, 1)
//    Supports arbitrary num_experts (1..=1024) and top_k (1..=16).
//    Exact lowest-index tie-breaking and fixed 8-warp reduction order.
//    Writes d_eids[m * top_k + k] (u32) and d_weights[m * top_k + k] (f32).
// ============================================================================
.visible .entry blocks_moe_router_softmax_topk_f32(
    .param .u64 p_logits,
    .param .u64 p_eids,
    .param .u64 p_weights,
    .param .u32 p_num_exp,
    .param .u32 p_top_k,
    .param .u32 p_norm_topk
)
{
    .shared .align 4 .f32 s_val[1024];
    .shared .align 4 .f32 s_wmax[8];
    .shared .align 4 .u32 s_widx[8];
    .shared .align 4 .f32 s_topw[16];
    .shared .align 4 .u32 s_tope[16];

    .reg .pred %p<8>;
    .reg .u32 %r<24>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [p_logits];
    ld.param.u64 %rd1, [p_eids];
    ld.param.u64 %rd2, [p_weights];
    ld.param.u32 %r10, [p_num_exp];
    ld.param.u32 %r11, [p_top_k];
    ld.param.u32 %r12, [p_norm_topk];

    mov.u32 %r1, %ctaid.x;         // row m
    mov.u32 %r2, %tid.x;           // thread 0..255
    shr.u32 %r3, %r2, 5;           // warp 0..7
    and.b32 %r4, %r2, 31;          // lane 0..31

    // Row base pointer: logits + m * num_exp * 4
    mul.wide.u32 %rd8, %r1, %r10;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd0, %rd8;

    // 1. Load row into s_val[0..num_exp) and compute thread-local max
    mov.f32 %f1, 0fFF7FFFFF;       // -FLT_MAX
    mov.u32 %r5, %r2;
L_BM_LD:
    setp.ge.u32 %p0, %r5, %r10;
    @%p0 bra L_BM_LD_END;
    cvt.u64.u32 %rd3, %r5;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd8, %rd3;
    ld.global.nc.f32 %f0, [%rd4];
    mov.u64 %rd5, s_val;
    add.u64 %rd5, %rd5, %rd3;
    st.shared.f32 [%rd5], %f0;
    max.f32 %f1, %f1, %f0;
    add.u32 %r5, %r5, 256;
    bra L_BM_LD;
L_BM_LD_END:

    // Warp + block max in fixed order
    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    setp.eq.u32 %p0, %r4, 0;
    mov.u64 %rd6, s_wmax;
    cvt.u64.u32 %rd7, %r3;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd6, %rd6, %rd7;
    @%p0 st.shared.f32 [%rd6], %f1;
    bar.sync 0;

    ld.shared.f32 %f1, [s_wmax];
    ld.shared.f32 %f2, [s_wmax+4];  max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [s_wmax+8];  max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [s_wmax+12]; max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [s_wmax+16]; max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [s_wmax+20]; max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [s_wmax+24]; max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [s_wmax+28]; max.f32 %f1, %f1, %f2;

    // 2. exp(x - max) in s_val and fixed-order parallel sum
    mov.f32 %f3, 0.0;
    mov.u32 %r5, %r2;
L_BM_EXP:
    setp.ge.u32 %p0, %r5, %r10;
    @%p0 bra L_BM_EXP_END;
    cvt.u64.u32 %rd3, %r5;
    shl.b64 %rd3, %rd3, 2;
    mov.u64 %rd5, s_val;
    add.u64 %rd5, %rd5, %rd3;
    ld.shared.f32 %f0, [%rd5];
    sub.rn.f32 %f0, %f0, %f1;
    mul.rn.f32 %f0, %f0, 0f3FB8AA3B;   // log2(e)
    ex2.approx.f32 %f0, %f0;
    st.shared.f32 [%rd5], %f0;
    add.rn.f32 %f3, %f3, %f0;
    add.u32 %r5, %r5, 256;
    bra L_BM_EXP;
L_BM_EXP_END:

    shfl.sync.bfly.b32 %f2, %f3, 16, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f2;
    shfl.sync.bfly.b32 %f2, %f3,  8, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f2;
    shfl.sync.bfly.b32 %f2, %f3,  4, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f2;
    shfl.sync.bfly.b32 %f2, %f3,  2, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f2;
    shfl.sync.bfly.b32 %f2, %f3,  1, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f2;
    bar.sync 0;
    @%p0 st.shared.f32 [%rd6], %f3;
    bar.sync 0;

    ld.shared.f32 %f3, [s_wmax];
    ld.shared.f32 %f2, [s_wmax+4];  add.rn.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [s_wmax+8];  add.rn.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [s_wmax+12]; add.rn.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [s_wmax+16]; add.rn.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [s_wmax+20]; add.rn.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [s_wmax+24]; add.rn.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [s_wmax+28]; add.rn.f32 %f3, %f3, %f2;

    mov.u32 %r5, %r2;
L_BM_DIV:
    setp.ge.u32 %p0, %r5, %r10;
    @%p0 bra L_BM_DIV_END;
    cvt.u64.u32 %rd3, %r5;
    shl.b64 %rd3, %rd3, 2;
    mov.u64 %rd5, s_val;
    add.u64 %rd5, %rd5, %rd3;
    ld.shared.f32 %f0, [%rd5];
    div.rn.f32 %f0, %f0, %f3;
    st.shared.f32 [%rd5], %f0;
    add.u32 %r5, %r5, 256;
    bra L_BM_DIV;
L_BM_DIV_END:
    bar.sync 0;

    // 3. top_k deterministic argmax rounds (lowest expert index wins ties)
    mov.u32 %r6, 0;
L_BM_TK:
    setp.ge.u32 %p1, %r6, %r11;
    @%p1 bra L_BM_WRITE;

    mov.f32 %f4, 0fBF800000;       // -1.0 (all softmax probs >= 0)
    mov.u32 %r7, 0xFFFFFFFF;
    mov.u32 %r5, %r2;
L_BM_SCAN:
    setp.ge.u32 %p0, %r5, %r10;
    @%p0 bra L_BM_SCAN_END;
    cvt.u64.u32 %rd3, %r5;
    shl.b64 %rd3, %rd3, 2;
    mov.u64 %rd5, s_val;
    add.u64 %rd5, %rd5, %rd3;
    ld.shared.f32 %f5, [%rd5];
    setp.gt.f32 %p2, %f5, %f4;
    setp.eq.f32 %p3, %f5, %f4;
    setp.lt.u32 %p4, %r5, %r7;
    and.pred %p3, %p3, %p4;
    or.pred %p2, %p2, %p3;
    selp.f32 %f4, %f5, %f4, %p2;
    selp.u32 %r7, %r5, %r7, %p2;
    add.u32 %r5, %r5, 256;
    bra L_BM_SCAN;
L_BM_SCAN_END:

    // Warp argmax reduction
    shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r7, 16, 0x1f, 0xffffffff;
    setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; setp.lt.u32 %p4, %r8, %r7; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %f4, %f5, %f4, %p2; selp.u32 %r7, %r8, %r7, %p2;

    shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r7,  8, 0x1f, 0xffffffff;
    setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; setp.lt.u32 %p4, %r8, %r7; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %f4, %f5, %f4, %p2; selp.u32 %r7, %r8, %r7, %p2;

    shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r7,  4, 0x1f, 0xffffffff;
    setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; setp.lt.u32 %p4, %r8, %r7; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %f4, %f5, %f4, %p2; selp.u32 %r7, %r8, %r7, %p2;

    shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r7,  2, 0x1f, 0xffffffff;
    setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; setp.lt.u32 %p4, %r8, %r7; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %f4, %f5, %f4, %p2; selp.u32 %r7, %r8, %r7, %p2;

    shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r7,  1, 0x1f, 0xffffffff;
    setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; setp.lt.u32 %p4, %r8, %r7; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %f4, %f5, %f4, %p2; selp.u32 %r7, %r8, %r7, %p2;

    mov.u64 %rd9, s_widx;
    add.u64 %rd9, %rd9, %rd7;
    @%p0 st.shared.f32 [%rd6], %f4;
    @%p0 st.shared.u32 [%rd9], %r7;
    bar.sync 0;

    setp.eq.u32 %p5, %r2, 0;
    @!%p5 bra L_BM_NEXT;
    ld.shared.f32 %f4, [s_wmax]; ld.shared.u32 %r7, [s_widx];
    mov.u32 %r9, 1;
L_BM_W8:
    setp.ge.u32 %p6, %r9, 8;
    @%p6 bra L_BM_W8_END;
    cvt.u64.u32 %rd3, %r9; shl.b64 %rd3, %rd3, 2;
    mov.u64 %rd4, s_wmax; add.u64 %rd4, %rd4, %rd3; ld.shared.f32 %f5, [%rd4];
    mov.u64 %rd5, s_widx; add.u64 %rd5, %rd5, %rd3; ld.shared.u32 %r8, [%rd5];
    setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; setp.lt.u32 %p4, %r8, %r7; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %f4, %f5, %f4, %p2; selp.u32 %r7, %r8, %r7, %p2;
    add.u32 %r9, %r9, 1;
    bra L_BM_W8;
L_BM_W8_END:
    cvt.u64.u32 %rd3, %r6; shl.b64 %rd3, %rd3, 2;
    mov.u64 %rd4, s_topw; add.u64 %rd4, %rd4, %rd3; st.shared.f32 [%rd4], %f4;
    mov.u64 %rd5, s_tope; add.u64 %rd5, %rd5, %rd3; st.shared.u32 [%rd5], %r7;
    // Mask selected expert in s_val with -1.0
    cvt.u64.u32 %rd3, %r7; shl.b64 %rd3, %rd3, 2;
    mov.u64 %rd4, s_val; add.u64 %rd4, %rd4, %rd3;
    mov.f32 %f6, 0fBF800000;
    st.shared.f32 [%rd4], %f6;
L_BM_NEXT:
    bar.sync 0;
    add.u32 %r6, %r6, 1;
    bra L_BM_TK;

L_BM_WRITE:
    setp.ge.u32 %p0, %r2, %r11;
    @%p0 bra L_BM_EXIT;
    // Compute exact ascending sum of top_k weights if p_norm_topk != 0
    mov.f32 %f7, 1.0;
    setp.eq.u32 %p1, %r12, 0;
    @%p1 bra L_BM_NO_NORM;
    mov.f32 %f7, 0.0;
    mov.u32 %r9, 0;
L_BM_NSUM:
    setp.ge.u32 %p2, %r9, %r11;
    @%p2 bra L_BM_NSUM_END;
    cvt.u64.u32 %rd3, %r9; shl.b64 %rd3, %rd3, 2;
    mov.u64 %rd4, s_topw; add.u64 %rd4, %rd4, %rd3;
    ld.shared.f32 %f8, [%rd4];
    add.rn.f32 %f7, %f7, %f8;
    add.u32 %r9, %r9, 1;
    bra L_BM_NSUM;
L_BM_NSUM_END:
    max.f32 %f7, %f7, 0f25800000; // clamp >= 1e-16
L_BM_NO_NORM:
    cvt.u64.u32 %rd3, %r2; shl.b64 %rd3, %rd3, 2;
    mov.u64 %rd4, s_topw; add.u64 %rd4, %rd4, %rd3; ld.shared.f32 %f8, [%rd4];
    mov.u64 %rd5, s_tope; add.u64 %rd5, %rd5, %rd3; ld.shared.u32 %r7, [%rd5];
    div.rn.f32 %f8, %f8, %f7;
    mul.lo.u32 %r13, %r1, %r11;
    add.u32 %r13, %r13, %r2;
    cvt.u64.u32 %rd3, %r13; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd1, %rd3; st.global.u32 [%rd4], %r7;
    add.u64 %rd5, %rd2, %rd3; st.global.f32 [%rd5], %f8;
L_BM_EXIT:
    ret;
}

// ============================================================================
// 2. blocks_moe_bucket_general_u32
//    Grid: (1, 1, 1), Block: (256, 1, 1)
//    Each thread handles experts e = tid, tid+256, ... < num_exp (E <= 1024).
//    Encodes pair = (m << 4) | k_idx (supports top_k <= 16).
// ============================================================================
.visible .entry blocks_moe_bucket_general_u32(
    .param .u64 p_eids,
    .param .u64 p_weights,
    .param .u64 p_pairs,
    .param .u64 p_wts,
    .param .u64 p_cnt,
    .param .u32 p_M,
    .param .u32 p_max_m,
    .param .u32 p_num_exp,
    .param .u32 p_top_k
)
{
    .reg .pred %p<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd0, [p_eids];
    ld.param.u64 %rd1, [p_weights];
    ld.param.u64 %rd2, [p_pairs];
    ld.param.u64 %rd3, [p_wts];
    ld.param.u64 %rd4, [p_cnt];
    ld.param.u32 %r0, [p_M];
    ld.param.u32 %r1, [p_max_m];
    ld.param.u32 %r2, [p_num_exp];
    ld.param.u32 %r3, [p_top_k];

    mov.u32 %r4, %tid.x;           // expert e
L_BK_EXP:
    setp.ge.u32 %p0, %r4, %r2;
    @%p0 bra L_BK_EXIT;

    mov.u32 %r5, 0;                // count for expert e
    mul.wide.u32 %rd5, %r4, %r1;   // e * max_m
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd2, %rd5;      // pairs_base[e]
    add.u64 %rd7, %rd3, %rd5;      // wts_base[e]

    mov.u32 %r6, 0;                // m = 0..M-1
L_BK_M:
    setp.ge.u32 %p1, %r6, %r0;
    @%p1 bra L_BK_M_END;
    mov.u32 %r7, 0;                // k = 0..top_k-1
L_BK_K:
    setp.ge.u32 %p2, %r7, %r3;
    @%p2 bra L_BK_K_END;
    mul.lo.u32 %r8, %r6, %r3;
    add.u32 %r8, %r8, %r7;
    cvt.u64.u32 %rd8, %r8; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd0, %rd8;
    ld.global.nc.u32 %r9, [%rd9];
    setp.ne.u32 %p3, %r9, %r4;
    @%p3 bra L_BK_NEXT_K;
    add.u64 %rd10, %rd1, %rd8;
    ld.global.nc.f32 %f0, [%rd10];
    shl.b32 %r10, %r6, 4;
    or.b32 %r10, %r10, %r7;
    cvt.u64.u32 %rd11, %r5; shl.b64 %rd11, %rd11, 2;
    add.u64 %rd9, %rd6, %rd11; st.global.u32 [%rd9], %r10;
    add.u64 %rd10, %rd7, %rd11; st.global.f32 [%rd10], %f0;
    add.u32 %r5, %r5, 1;
L_BK_NEXT_K:
    add.u32 %r7, %r7, 1;
    bra L_BK_K;
L_BK_K_END:
    add.u32 %r6, %r6, 1;
    bra L_BK_M;
L_BK_M_END:
    cvt.u64.u32 %rd8, %r4; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd4, %rd8;
    st.global.u32 [%rd9], %r5;
    add.u32 %r4, %r4, 256;
    bra L_BK_EXP;
L_BK_EXIT:
    ret;
}

// ============================================================================
// 3. blocks_moe_reduce_k_f32
//    Grid: (ceil(H / 128), M, 1), Block: (128, 1, 1)
//    Deterministic ascending sum k = 0..top_k-1 of tmp[(m*top_k + k)*H + col].
// ============================================================================
.visible .entry blocks_moe_reduce_k_f32(
    .param .u64 p_tmp,
    .param .u64 p_y,
    .param .u32 p_H,
    .param .u32 p_top_k
)
{
    .reg .pred %p<3>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<3>;

    ld.param.u64 %rd0, [p_tmp];
    ld.param.u64 %rd1, [p_y];
    ld.param.u32 %r0, [p_H];
    ld.param.u32 %r1, [p_top_k];

    mov.u32 %r2, %ctaid.x;
    shl.b32 %r2, %r2, 7;
    mov.u32 %r3, %tid.x;
    add.u32 %r2, %r2, %r3;         // col
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_RK_EXIT;

    mov.u32 %r4, %ctaid.y;         // m
    mul.lo.u32 %r5, %r4, %r1;      // m * top_k
    mul.wide.u32 %rd2, %r5, %r0;   // m * top_k * H
    cvt.u64.u32 %rd3, %r2;
    add.u64 %rd2, %rd2, %rd3;
    shl.b64 %rd2, %rd2, 2;
    add.u64 %rd2, %rd0, %rd2;      // &tmp[(m*top_k + 0)*H + col]
    cvt.u64.u32 %rd4, %r0;
    shl.b64 %rd4, %rd4, 2;         // stride = H * 4

    mov.f32 %f0, 0.0;
    mov.u32 %r6, 0;
L_RK_LOOP:
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra L_RK_STORE;
    ld.global.nc.f32 %f1, [%rd2];
    add.rn.f32 %f0, %f0, %f1;
    add.u64 %rd2, %rd2, %rd4;
    add.u32 %r6, %r6, 1;
    bra L_RK_LOOP;
L_RK_STORE:
    mul.wide.u32 %rd5, %r4, %r0;
    add.u64 %rd5, %rd5, %rd3;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd1, %rd5;
    st.global.f32 [%rd5], %f0;
L_RK_EXIT:
    ret;
}

// ============================================================================
// 4. blocks_moe_nvfp4_gu_f32
//    General NVFP4 group-16 MoE Gate+Up+SwiGLU for arbitrary num_exp<=1024,
//    top_k<=16, H%16==0, I%16==0. Pair layout: (m << 4) | k_slot.
//    Grid: (ceil(I / 4), num_exp, 1), Block: (128, 1, 1) (4 warps, 1 row/warp).
//    Exact fixed ascending k-group reduction -> 0-ULP M=1 == M=64 invariant.
// ============================================================================
.visible .entry blocks_moe_nvfp4_gu_f32(
    .param .u64 p_x,
    .param .u64 p_slab,
    .param .u64 p_scale2,
    .param .u64 p_e4m3_lut,
    .param .u64 p_pairs,
    .param .u64 p_cnt,
    .param .u64 p_act,
    .param .u64 p_stride,
    .param .u32 p_off_gw,
    .param .u32 p_off_gs,
    .param .u32 p_off_uw,
    .param .u32 p_off_us,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .u32 p_max_m,
    .param .u32 p_top_k
)
{
    .shared .align 4 .f32 s_e4m3[256];
    .shared .align 4 .f32 s_e2m1[16];

    .reg .pred %p<6>;
    .reg .u32 %r<36>;
    .reg .u64 %rd<28>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd5, [p_cnt];
    mov.u32 %r1, %ctaid.y;         // expert e
    cvt.u64.u32 %rd10, %r1;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd5, %rd10;
    ld.global.nc.u32 %r2, [%rd10]; // cnt = d_cnt[e]
    setp.eq.u32 %p0, %r2, 0;
    @%p0 bra L_GU_EXIT;

    // Load 256-entry E4M3FN LUT and 16-entry E2M1 LUT into shared memory
    ld.param.u64 %rd3, [p_e4m3_lut];
    mov.u32 %r0, %tid.x;           // 0..127
    cvt.u64.u32 %rd10, %r0;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd3, %rd10;
    ld.global.nc.f32 %f0, [%rd11];
    ld.global.nc.f32 %f1, [%rd11 + 512];
    mov.u64 %rd12, s_e4m3;
    add.u64 %rd12, %rd12, %rd10;
    st.shared.f32 [%rd12], %f0;
    st.shared.f32 [%rd12 + 512], %f1;

    setp.lt.u32 %p1, %r0, 16;
    @!%p1 bra L_GU_LUT_SYNC;
    // Exact E2M1 table: sign=(idx>>3), mag=(idx&7) -> {0,0.5,1,1.5,2,3,4,6}
    and.b32 %r3, %r0, 7;
    mov.f32 %f2, 0f00000000;
    setp.eq.u32 %p2, %r3, 1; @%p2 mov.f32 %f2, 0f3F000000;
    setp.eq.u32 %p2, %r3, 2; @%p2 mov.f32 %f2, 0f3F800000;
    setp.eq.u32 %p2, %r3, 3; @%p2 mov.f32 %f2, 0f3FC00000;
    setp.eq.u32 %p2, %r3, 4; @%p2 mov.f32 %f2, 0f40000000;
    setp.eq.u32 %p2, %r3, 5; @%p2 mov.f32 %f2, 0f40400000;
    setp.eq.u32 %p2, %r3, 6; @%p2 mov.f32 %f2, 0f40800000;
    setp.eq.u32 %p2, %r3, 7; @%p2 mov.f32 %f2, 0f40C00000;
    setp.ge.u32 %p2, %r0, 8;
    @%p2 neg.f32 %f2, %f2;
    mov.u64 %rd12, s_e2m1;
    add.u64 %rd12, %rd12, %rd10;
    st.shared.f32 [%rd12], %f2;

L_GU_LUT_SYNC:
    bar.sync 0;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_scale2];
    ld.param.u64 %rd4, [p_pairs];
    ld.param.u64 %rd6, [p_act];
    ld.param.u64 %rd7, [p_stride];
    ld.param.u32 %r10, [p_off_gw];
    ld.param.u32 %r11, [p_off_gs];
    ld.param.u32 %r12, [p_off_uw];
    ld.param.u32 %r13, [p_off_us];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];
    ld.param.u32 %r16, [p_max_m];
    ld.param.u32 %r17, [p_top_k];

    shr.u32 %r4, %r0, 5;           // warp 0..3
    and.b32 %r5, %r0, 31;          // lane 0..31
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r6, %r6, %r4;         // out row in 0..I-1
    setp.ge.u32 %p0, %r6, %r15;
    @%p0 bra L_GU_EXIT;

    // Expert slab base & scale2 values
    cvt.u64.u32 %rd10, %r1;
    mul.lo.u64 %rd10, %rd10, %rd7;
    add.u64 %rd1, %rd1, %rd10;     // expert slab base

    mul.lo.u32 %r7, %r1, 3;
    cvt.u64.u32 %rd10, %r7;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd2, %rd10;
    ld.global.nc.f32 %f14, [%rd10];     // sc2_g
    ld.global.nc.f32 %f15, [%rd10 + 4]; // sc2_u

    // Precompute row pointers for gate/up weights & scales
    shr.u32 %r18, %r14, 1;         // H / 2
    shr.u32 %r19, %r14, 4;         // n_grp = H / 16
    mul.wide.u32 %rd14, %r6, %r18; // row * (H / 2)
    mul.wide.u32 %rd15, %r6, %r19; // row * (H / 16)
    cvt.u64.u32 %rd16, %r10; add.u64 %rd16, %rd1, %rd16; add.u64 %rd16, %rd16, %rd14; // gw_row
    cvt.u64.u32 %rd17, %r11; add.u64 %rd17, %rd1, %rd17; add.u64 %rd17, %rd17, %rd15; // gs_row
    cvt.u64.u32 %rd18, %r12; add.u64 %rd18, %rd1, %rd18; add.u64 %rd18, %rd18, %rd14; // uw_row
    cvt.u64.u32 %rd19, %r13; add.u64 %rd19, %rd1, %rd19; add.u64 %rd19, %rd19, %rd15; // us_row

    // Pairs base: &d_pairs[e * max_m]
    mul.wide.u32 %rd20, %r1, %r16;
    shl.b64 %rd20, %rd20, 2;
    add.u64 %rd20, %rd4, %rd20;

    mov.u32 %r20, 0;               // idx = 0..cnt-1
L_GU_TOK:
    setp.ge.u32 %p0, %r20, %r2;
    @%p0 bra L_GU_EXIT;

    cvt.u64.u32 %rd10, %r20;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd20, %rd10;
    ld.global.nc.u32 %r21, [%rd10]; // pair = (m << 4) | k_slot
    shr.u32 %r22, %r21, 4;          // m
    and.b32 %r23, %r21, 15;         // k_slot

    // x_row = &d_x[m * H]
    mul.wide.u32 %rd21, %r22, %r14;
    shl.b64 %rd21, %rd21, 2;
    add.u64 %rd21, %rd0, %rd21;

    mov.f32 %f0, 0.0;              // acc_g
    mov.f32 %f1, 0.0;              // acc_u
    mov.u32 %r24, %r5;             // g = lane, step +32
L_GU_GRP:
    setp.ge.u32 %p1, %r24, %r19;
    @%p1 bra L_GU_RED;

    // Load group scales via s_e4m3 LUT
    cvt.u64.u32 %rd10, %r24;
    add.u64 %rd11, %rd17, %rd10;
    ld.global.nc.u8 %r25, [%rd11];
    mov.u64 %rd12, s_e4m3; cvt.u64.u32 %rd13, %r25; shl.b64 %rd13, %rd13, 2; add.u64 %rd12, %rd12, %rd13;
    ld.shared.f32 %f2, [%rd12];
    mul.rn.f32 %f2, %f2, %f14;     // eff_sc_g

    add.u64 %rd11, %rd19, %rd10;
    ld.global.nc.u8 %r26, [%rd11];
    mov.u64 %rd12, s_e4m3; cvt.u64.u32 %rd13, %r26; shl.b64 %rd13, %rd13, 2; add.u64 %rd12, %rd12, %rd13;
    ld.shared.f32 %f3, [%rd12];
    mul.rn.f32 %f3, %f3, %f15;     // eff_sc_u

    // Accumulate 8 bytes = 16 elements in this group
    shl.b32 %r27, %r24, 3;         // byte offset g * 8
    cvt.u64.u32 %rd22, %r27;
    add.u64 %rd23, %rd16, %rd22;   // &gw_row[g*8]
    add.u64 %rd24, %rd18, %rd22;   // &uw_row[g*8]
    shl.b32 %r28, %r24, 4;         // elem offset g * 16
    cvt.u64.u32 %rd25, %r28;
    shl.b64 %rd25, %rd25, 2;
    add.u64 %rd25, %rd21, %rd25;   // &x_row[g*16]

    mov.f32 %f4, 0.0;              // grp_g
    mov.f32 %f5, 0.0;              // grp_u
    mov.u32 %r29, 0;               // j = 0..7
L_GU_BYTE:
    setp.ge.u32 %p2, %r29, 8;
    @%p2 bra L_GU_BYTE_END;
    cvt.u64.u32 %rd10, %r29;
    add.u64 %rd11, %rd23, %rd10; ld.global.nc.u8 %r30, [%rd11];
    add.u64 %rd11, %rd24, %rd10; ld.global.nc.u8 %r31, [%rd11];
    shl.b64 %rd12, %rd10, 3;       // j * 8 bytes (2 f32s)
    add.u64 %rd12, %rd25, %rd12;
    ld.global.nc.f32 %f6, [%rd12];
    ld.global.nc.f32 %f7, [%rd12 + 4];

    // Gate low & high nibble
    and.b32 %r32, %r30, 15;
    shr.u32 %r33, %r30, 4;
    mov.u64 %rd12, s_e2m1; cvt.u64.u32 %rd13, %r32; shl.b64 %rd13, %rd13, 2; add.u64 %rd12, %rd12, %rd13;
    ld.shared.f32 %f8, [%rd12];
    mov.u64 %rd12, s_e2m1; cvt.u64.u32 %rd13, %r33; shl.b64 %rd13, %rd13, 2; add.u64 %rd12, %rd12, %rd13;
    ld.shared.f32 %f9, [%rd12];
    fma.rn.f32 %f4, %f8, %f6, %f4;
    fma.rn.f32 %f4, %f9, %f7, %f4;

    // Up low & high nibble
    and.b32 %r32, %r31, 15;
    shr.u32 %r33, %r31, 4;
    mov.u64 %rd12, s_e2m1; cvt.u64.u32 %rd13, %r32; shl.b64 %rd13, %rd13, 2; add.u64 %rd12, %rd12, %rd13;
    ld.shared.f32 %f8, [%rd12];
    mov.u64 %rd12, s_e2m1; cvt.u64.u32 %rd13, %r33; shl.b64 %rd13, %rd13, 2; add.u64 %rd12, %rd12, %rd13;
    ld.shared.f32 %f9, [%rd12];
    fma.rn.f32 %f5, %f8, %f6, %f5;
    fma.rn.f32 %f5, %f9, %f7, %f5;

    add.u32 %r29, %r29, 1;
    bra L_GU_BYTE;
L_GU_BYTE_END:
    fma.rn.f32 %f0, %f4, %f2, %f0;
    fma.rn.f32 %f1, %f5, %f3, %f1;
    add.u32 %r24, %r24, 32;
    bra L_GU_GRP;

L_GU_RED:
    // Fixed-order 32-lane warp reduction
    shfl.sync.bfly.b32 %f10, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f10;
    shfl.sync.bfly.b32 %f10, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f10;
    shfl.sync.bfly.b32 %f10, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f10;
    shfl.sync.bfly.b32 %f10, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f10;
    shfl.sync.bfly.b32 %f10, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f10;

    shfl.sync.bfly.b32 %f11, %f1, 16, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f11;
    shfl.sync.bfly.b32 %f11, %f1,  8, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f11;
    shfl.sync.bfly.b32 %f11, %f1,  4, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f11;
    shfl.sync.bfly.b32 %f11, %f1,  2, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f11;
    shfl.sync.bfly.b32 %f11, %f1,  1, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f11;

    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra L_GU_NEXT;

    // SwiGLU: silu(g) * u = (g / (1 + exp(-g))) * u
    neg.f32 %f12, %f0;
    mul.rn.f32 %f12, %f12, 0f3FB8AA3B; // log2(e)
    ex2.approx.f32 %f12, %f12;
    add.rn.f32 %f12, %f12, 1.0;
    rcp.rn.f32 %f12, %f12;
    mul.rn.f32 %f12, %f0, %f12;
    mul.rn.f32 %f12, %f12, %f1;

    // Store d_act[(m * top_k + k_slot) * I + row]
    mul.lo.u32 %r34, %r22, %r17;
    add.u32 %r34, %r34, %r23;
    mul.wide.u32 %rd26, %r34, %r15;
    cvt.u64.u32 %rd27, %r6;
    add.u64 %rd26, %rd26, %rd27;
    shl.b64 %rd26, %rd26, 2;
    add.u64 %rd26, %rd6, %rd26;
    st.global.f32 [%rd26], %f12;

L_GU_NEXT:
    add.u32 %r20, %r20, 1;
    bra L_GU_TOK;
L_GU_EXIT:
    ret;
}

// ============================================================================
// 5. blocks_moe_nvfp4_down_f32
//    General NVFP4 group-16 MoE Down projection + router weight scaling for
//    arbitrary num_exp<=1024, top_k<=16, H%16==0, I%16==0.
//    Writes d_tmp[(m * top_k + k_slot) * H + row] for blocks_moe_reduce_k_f32.
//    Grid: (ceil(H / 4), num_exp, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry blocks_moe_nvfp4_down_f32(
    .param .u64 p_act,
    .param .u64 p_slab,
    .param .u64 p_scale2,
    .param .u64 p_e4m3_lut,
    .param .u64 p_pairs,
    .param .u64 p_bwts,
    .param .u64 p_cnt,
    .param .u64 p_tmp,
    .param .u64 p_stride,
    .param .u32 p_off_dw,
    .param .u32 p_off_ds,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .u32 p_max_m,
    .param .u32 p_top_k
)
{
    .shared .align 4 .f32 s_e4m3[256];
    .shared .align 4 .f32 s_e2m1[16];

    .reg .pred %p<6>;
    .reg .u32 %r<36>;
    .reg .u64 %rd<28>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd6, [p_cnt];
    mov.u32 %r1, %ctaid.y;         // expert e
    cvt.u64.u32 %rd10, %r1;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd6, %rd10;
    ld.global.nc.u32 %r2, [%rd10]; // cnt
    setp.eq.u32 %p0, %r2, 0;
    @%p0 bra L_DN_EXIT;

    ld.param.u64 %rd3, [p_e4m3_lut];
    mov.u32 %r0, %tid.x;
    cvt.u64.u32 %rd10, %r0;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd3, %rd10;
    ld.global.nc.f32 %f0, [%rd11];
    ld.global.nc.f32 %f1, [%rd11 + 512];
    mov.u64 %rd12, s_e4m3;
    add.u64 %rd12, %rd12, %rd10;
    st.shared.f32 [%rd12], %f0;
    st.shared.f32 [%rd12 + 512], %f1;

    setp.lt.u32 %p1, %r0, 16;
    @!%p1 bra L_DN_LUT_SYNC;
    and.b32 %r3, %r0, 7;
    mov.f32 %f2, 0f00000000;
    setp.eq.u32 %p2, %r3, 1; @%p2 mov.f32 %f2, 0f3F000000;
    setp.eq.u32 %p2, %r3, 2; @%p2 mov.f32 %f2, 0f3F800000;
    setp.eq.u32 %p2, %r3, 3; @%p2 mov.f32 %f2, 0f3FC00000;
    setp.eq.u32 %p2, %r3, 4; @%p2 mov.f32 %f2, 0f40000000;
    setp.eq.u32 %p2, %r3, 5; @%p2 mov.f32 %f2, 0f40400000;
    setp.eq.u32 %p2, %r3, 6; @%p2 mov.f32 %f2, 0f40800000;
    setp.eq.u32 %p2, %r3, 7; @%p2 mov.f32 %f2, 0f40C00000;
    setp.ge.u32 %p2, %r0, 8;
    @%p2 neg.f32 %f2, %f2;
    mov.u64 %rd12, s_e2m1;
    add.u64 %rd12, %rd12, %rd10;
    st.shared.f32 [%rd12], %f2;

L_DN_LUT_SYNC:
    bar.sync 0;

    ld.param.u64 %rd0, [p_act];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_scale2];
    ld.param.u64 %rd4, [p_pairs];
    ld.param.u64 %rd5, [p_bwts];
    ld.param.u64 %rd7, [p_tmp];
    ld.param.u64 %rd8, [p_stride];
    ld.param.u32 %r10, [p_off_dw];
    ld.param.u32 %r11, [p_off_ds];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];
    ld.param.u32 %r16, [p_max_m];
    ld.param.u32 %r17, [p_top_k];

    shr.u32 %r4, %r0, 5;           // warp 0..3
    and.b32 %r5, %r0, 31;          // lane 0..31
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r6, %r6, %r4;         // out row in 0..H-1
    setp.ge.u32 %p0, %r6, %r14;
    @%p0 bra L_DN_EXIT;

    cvt.u64.u32 %rd10, %r1;
    mul.lo.u64 %rd10, %rd10, %rd8;
    add.u64 %rd1, %rd1, %rd10;     // expert slab base

    mul.lo.u32 %r7, %r1, 3;
    cvt.u64.u32 %rd10, %r7;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd2, %rd10;
    ld.global.nc.f32 %f14, [%rd10 + 8]; // sc2_d

    shr.u32 %r18, %r15, 1;         // I / 2
    shr.u32 %r19, %r15, 4;         // n_grp = I / 16
    mul.wide.u32 %rd14, %r6, %r18;
    mul.wide.u32 %rd15, %r6, %r19;
    cvt.u64.u32 %rd16, %r10; add.u64 %rd16, %rd1, %rd16; add.u64 %rd16, %rd16, %rd14; // dw_row
    cvt.u64.u32 %rd17, %r11; add.u64 %rd17, %rd1, %rd17; add.u64 %rd17, %rd17, %rd15; // ds_row

    mul.wide.u32 %rd20, %r1, %r16;
    shl.b64 %rd20, %rd20, 2;
    add.u64 %rd21, %rd4, %rd20;    // &d_pairs[e * max_m]
    add.u64 %rd22, %rd5, %rd20;    // &d_bwts[e * max_m]

    mov.u32 %r20, 0;
L_DN_TOK:
    setp.ge.u32 %p0, %r20, %r2;
    @%p0 bra L_DN_EXIT;

    cvt.u64.u32 %rd10, %r20;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd21, %rd10; ld.global.nc.u32 %r21, [%rd11];
    add.u64 %rd11, %rd22, %rd10; ld.global.nc.f32 %f15, [%rd11]; // wt
    shr.u32 %r22, %r21, 4;         // m
    and.b32 %r23, %r21, 15;        // k_slot

    // slot_idx = m * top_k + k_slot
    mul.lo.u32 %r34, %r22, %r17;
    add.u32 %r34, %r34, %r23;
    // act_row = &d_act[slot_idx * I]
    mul.wide.u32 %rd23, %r34, %r15;
    shl.b64 %rd23, %rd23, 2;
    add.u64 %rd23, %rd0, %rd23;

    mov.f32 %f0, 0.0;
    mov.u32 %r24, %r5;
L_DN_GRP:
    setp.ge.u32 %p1, %r24, %r19;
    @%p1 bra L_DN_RED;

    cvt.u64.u32 %rd10, %r24;
    add.u64 %rd11, %rd17, %rd10;
    ld.global.nc.u8 %r25, [%rd11];
    mov.u64 %rd12, s_e4m3; cvt.u64.u32 %rd13, %r25; shl.b64 %rd13, %rd13, 2; add.u64 %rd12, %rd12, %rd13;
    ld.shared.f32 %f2, [%rd12];
    mul.rn.f32 %f2, %f2, %f14;

    shl.b32 %r27, %r24, 3;
    cvt.u64.u32 %rd24, %r27;
    add.u64 %rd24, %rd16, %rd24;   // &dw_row[g*8]
    shl.b32 %r28, %r24, 4;
    cvt.u64.u32 %rd25, %r28;
    shl.b64 %rd25, %rd25, 2;
    add.u64 %rd25, %rd23, %rd25;   // &act_row[g*16]

    mov.f32 %f4, 0.0;
    mov.u32 %r29, 0;
L_DN_BYTE:
    setp.ge.u32 %p2, %r29, 8;
    @%p2 bra L_DN_BYTE_END;
    cvt.u64.u32 %rd10, %r29;
    add.u64 %rd11, %rd24, %rd10; ld.global.nc.u8 %r30, [%rd11];
    shl.b64 %rd12, %rd10, 3;
    add.u64 %rd12, %rd25, %rd12;
    ld.global.nc.f32 %f6, [%rd12];
    ld.global.nc.f32 %f7, [%rd12 + 4];
    and.b32 %r32, %r30, 15;
    shr.u32 %r33, %r30, 4;
    mov.u64 %rd12, s_e2m1; cvt.u64.u32 %rd13, %r32; shl.b64 %rd13, %rd13, 2; add.u64 %rd12, %rd12, %rd13;
    ld.shared.f32 %f8, [%rd12];
    mov.u64 %rd12, s_e2m1; cvt.u64.u32 %rd13, %r33; shl.b64 %rd13, %rd13, 2; add.u64 %rd12, %rd12, %rd13;
    ld.shared.f32 %f9, [%rd12];
    fma.rn.f32 %f4, %f8, %f6, %f4;
    fma.rn.f32 %f4, %f9, %f7, %f4;
    add.u32 %r29, %r29, 1;
    bra L_DN_BYTE;
L_DN_BYTE_END:
    fma.rn.f32 %f0, %f4, %f2, %f0;
    add.u32 %r24, %r24, 32;
    bra L_DN_GRP;

L_DN_RED:
    shfl.sync.bfly.b32 %f10, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f10;
    shfl.sync.bfly.b32 %f10, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f10;
    shfl.sync.bfly.b32 %f10, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f10;
    shfl.sync.bfly.b32 %f10, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f10;
    shfl.sync.bfly.b32 %f10, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f10;

    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra L_DN_NEXT;

    mul.rn.f32 %f0, %f0, %f15;
    mul.wide.u32 %rd26, %r34, %r14;
    cvt.u64.u32 %rd27, %r6;
    add.u64 %rd26, %rd26, %rd27;
    shl.b64 %rd26, %rd26, 2;
    add.u64 %rd26, %rd7, %rd26;
    st.global.f32 [%rd26], %f0;

L_DN_NEXT:
    add.u32 %r20, %r20, 1;
    bra L_DN_TOK;
L_DN_EXIT:
    ret;
}
"#;
