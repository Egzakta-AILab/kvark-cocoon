//! Bit-Exact (`0-ULP`) `EXACT-I14` CPU==GPU NVIDIA PTX 8.0 EXL3 MoE Kernels (`ptx_dsv41_exact.rs`).
//!
//! Kept in a dedicated E1 module so `ptx_exl3.rs` and `ptx_dsv41_halfint.rs` stay untouched.
//!
//! Uses exact 14-bit signed block-floating-point activations (`q in [-16256..+16256]` per `K = 32`
//! block with shared IEEE-754 `f32` scale -- 8x finer than FP16!) multiplied by exact 10-bit
//! integer EXL3 trellis weights (`w_int in [0..=1020]`) in exact `s32` arithmetic:
//! - Prefill (`M > 8`): 4-pass `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (`IMMA` Tensor
//!   Cores: 660 TOPS RTX 4090, 838 TOPS RTX 5090, 1008 TOPS PRO 6000!) on `w_hi*128+w_lo` and
//!   `q_hi*128+q_lo`, producing the EXACT same `s32` block dot product as CPU AVX-512 `VPDPWSSD`!
//! - Decode (`M == 1`, `M = 2..=8`): exact `mad.lo.s32` K-split-8 over identical `K = 32` blocks.
//! - Guaranteed `0-ULP` bit-for-bit identical across GPU `M=1`, GPU `M=2..8`, GPU `IMMA M=9..64`,
//!   CPU AVX-512 VNNI, `sm_89`, and `sm_120`!

const HAD128_RSCALE_HEX: &str = "0f3DB504F3"; // 1.0 / sqrt(128.0)
const EXACT_I14_MAX_HEX: &str = "0f467E0000"; // 16256.0f32 (= 127 * 128)
const EXACT_I14_INV_HEX: &str = "0f38810204"; // 1.0f32 / 16256.0f32

fn emit_had128_rn(dst_prefix: &str, scale_rscale: bool) -> String {
    let mut s = String::with_capacity(2048);
    s.push_str(
        r#"    add.rn.f32 %f8, %f0, %f1; sub.rn.f32 %f9, %f0, %f1;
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
"#,
    );
    if scale_rscale {
        s.push_str(&format!(
            "    mul.rn.f32 {p}0, %f0, {sc}; mul.rn.f32 {p}1, %f1, {sc};\n    mul.rn.f32 {p}2, %f2, {sc}; mul.rn.f32 {p}3, %f3, {sc};\n",
            p = dst_prefix,
            sc = HAD128_RSCALE_HEX
        ));
    }
    s
}

fn emit_f16_round4() -> &'static str {
    r#"    cvt.rn.f16.f32 %h0, %f0; cvt.f32.f16 %f0, %h0;
    cvt.rn.f16.f32 %h1, %f1; cvt.f32.f16 %f1, %h1;
    cvt.rn.f16.f32 %h2, %f2; cvt.f32.f16 %f2, %h2;
    cvt.rn.f16.f32 %h3, %f3; cvt.f32.f16 %f3, %h3;
"#
}

/// Quantize 4 consecutive rotated f32 values `%f0..%f3` (with 8 lanes = 1 block of 32 elements)
/// into in-place packed `EXACT-I14` row format (`row_stride = 4 * K` bytes):
///   `[0 .. K)`:                   `q_hi` (`[K]` i8, in `[-127..127]`)
///   `[K .. 2*K)`:                 `q_lo` (`[K]` i8, in `[-64..63]`)
///   `[2*K .. 2*K + (K/32)*4)`:    `scale` (`[K/32]` f32)
///   `[2*K + (K/32)*4 .. +8)`:     `qsum_f32` (`[K/32]` f32 = exact int sum of 32 `q`s as f32)
/// Inputs: `p_qhi` (`row_base + k_off`), `p_qlo` (`row_base + K + k_off`),
///         `p_sc` (`row_base + 2*K + blk*4`), `p_qs` (`row_base + 2*K + (K>>3) + blk*4`),
///         `%p2` (`(lane & 7) == 0`).
/// Uses scratch regs `%f8..%f17`, `%q0..%q3`, `%qh0..%qh3`, `%ql0..%ql3`, `%qs0..%qs1`, `%pk0..%pk2`, `%p1`.
fn emit_quant_store_i14(p_qhi: &str, p_qlo: &str, p_sc: &str, p_qs: &str) -> String {
    format!(
        r#"    abs.f32 %f8, %f0; abs.f32 %f9, %f1; max.f32 %f8, %f8, %f9;
    abs.f32 %f10, %f2; abs.f32 %f11, %f3; max.f32 %f10, %f10, %f11;
    max.f32 %f8, %f8, %f10;
    shfl.sync.bfly.b32 %f9, %f8, 4, 0x1f, 0xffffffff; max.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8, 2, 0x1f, 0xffffffff; max.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8, 1, 0x1f, 0xffffffff; max.f32 %f8, %f8, %f9;
    setp.eq.f32 %p1, %f8, 0.0;
    mul.rn.f32 %f9, %f8, {inv_hex};
    div.rn.f32 %f10, {max_hex}, %f8;
    @%p1 mov.f32 %f9, 0.0;
    @%p1 mov.f32 %f10, 0.0;
    mul.rn.f32 %f11, %f0, %f10; cvt.rni.s32.f32 %q0, %f11; max.s32 %q0, %q0, -16256; min.s32 %q0, %q0, 16256;
    mul.rn.f32 %f12, %f1, %f10; cvt.rni.s32.f32 %q1, %f12; max.s32 %q1, %q1, -16256; min.s32 %q1, %q1, 16256;
    mul.rn.f32 %f13, %f2, %f10; cvt.rni.s32.f32 %q2, %f13; max.s32 %q2, %q2, -16256; min.s32 %q2, %q2, 16256;
    mul.rn.f32 %f14, %f3, %f10; cvt.rni.s32.f32 %q3, %f14; max.s32 %q3, %q3, -16256; min.s32 %q3, %q3, 16256;
    add.s32 %qh0, %q0, 64; shr.s32 %qh0, %qh0, 7; shl.b32 %ql0, %qh0, 7; sub.s32 %ql0, %q0, %ql0;
    add.s32 %qh1, %q1, 64; shr.s32 %qh1, %qh1, 7; shl.b32 %ql1, %qh1, 7; sub.s32 %ql1, %q1, %ql1;
    add.s32 %qh2, %q2, 64; shr.s32 %qh2, %qh2, 7; shl.b32 %ql2, %qh2, 7; sub.s32 %ql2, %q2, %ql2;
    add.s32 %qh3, %q3, 64; shr.s32 %qh3, %qh3, 7; shl.b32 %ql3, %qh3, 7; sub.s32 %ql3, %q3, %ql3;
    and.b32 %pk0, %qh0, 255;
    and.b32 %pk1, %qh1, 255; shl.b32 %pk1, %pk1, 8; or.b32 %pk0, %pk0, %pk1;
    and.b32 %pk1, %qh2, 255; shl.b32 %pk1, %pk1, 16; or.b32 %pk0, %pk0, %pk1;
    shl.b32 %pk1, %qh3, 24; or.b32 %pk0, %pk0, %pk1;
    st.global.u32 [{p_qhi}], %pk0;
    and.b32 %pk0, %ql0, 255;
    and.b32 %pk1, %ql1, 255; shl.b32 %pk1, %pk1, 8; or.b32 %pk0, %pk0, %pk1;
    and.b32 %pk1, %ql2, 255; shl.b32 %pk1, %pk1, 16; or.b32 %pk0, %pk0, %pk1;
    shl.b32 %pk1, %ql3, 24; or.b32 %pk0, %pk0, %pk1;
    st.global.u32 [{p_qlo}], %pk0;
    add.s32 %qs0, %q0, %q1; add.s32 %qs1, %q2, %q3; add.s32 %qs0, %qs0, %qs1;
    shfl.sync.bfly.b32 %qs1, %qs0, 4, 0x1f, 0xffffffff; add.s32 %qs0, %qs0, %qs1;
    shfl.sync.bfly.b32 %qs1, %qs0, 2, 0x1f, 0xffffffff; add.s32 %qs0, %qs0, %qs1;
    shfl.sync.bfly.b32 %qs1, %qs0, 1, 0x1f, 0xffffffff; add.s32 %qs0, %qs0, %qs1;
    cvt.rn.f32.s32 %f15, %qs0;
    @%p2 st.global.f32 [{p_sc}], %f9;
    @%p2 st.global.f32 [{p_qs}], %f15;
"#,
        inv_hex = EXACT_I14_INV_HEX,
        max_hex = EXACT_I14_MAX_HEX,
        p_qhi = p_qhi,
        p_qlo = p_qlo,
        p_sc = p_sc,
        p_qs = p_qs,
    )
}

fn emit_exact_swiglu_lane(lane: usize) -> String {
    let s_reg = 4 + lane;
    format!(
        r#"    min.f32 %g{l}, %g{l}, %lim;
    max.f32 %u{l}, %u{l}, %nlim;
    min.f32 %u{l}, %u{l}, %lim;
    neg.f32 %t0, %g{l};
    max.f32 %t0, %t0, 0fC2AE0000;
    min.f32 %t0, %t0, 0f42AE0000;
    mul.rn.f32 %t1, %t0, 0f3FB8AA3B;
    cvt.rni.f32.f32 %t1, %t1;
    cvt.rni.s32.f32 %si0, %t1;
    fma.rn.f32 %t2, %t1, 0fBF317200, %t0;
    fma.rn.f32 %t2, %t1, 0fB5BFBE8E, %t2;
    fma.rn.f32 %t3, %t2, 0f3AB60B61, 0f3C088889;
    fma.rn.f32 %t3, %t2, %t3, 0f3D2AAAAB;
    fma.rn.f32 %t3, %t2, %t3, 0f3E2AAAAB;
    fma.rn.f32 %t3, %t2, %t3, 0f3F000000;
    fma.rn.f32 %t3, %t2, %t3, 0f3F800000;
    fma.rn.f32 %t3, %t2, %t3, 0f3F800000;
    add.s32 %si0, %si0, 127;
    mov.b32 %sb0, %si0;
    shl.b32 %sb0, %sb0, 23;
    mov.b32 %t4, %sb0;
    mul.rn.f32 %t3, %t3, %t4;
    add.rn.f32 %t3, %t3, 0f3F800000;
    div.rn.f32 %t3, 0f3F800000, %t3;
    mul.rn.f32 %f{l}, %g{l}, %t3;
    mul.rn.f32 %f{l}, %f{l}, %u{l};
    mul.rn.f32 %f{l}, %f{l}, %f{sr};
"#,
        l = lane,
        sr = s_reg
    )
}

/// Ultra-fast K-split-8 `x_sum` kernel reading packed `[scale, qsum_f32]` (`K/32` blocks, 32x less traffic!).
/// Lanes `0..7` compute `q = 0..7` in parallel (`fma.rn.f32(qsum_f32[b], scale[b], xs_q)`),
/// then Lane 0 sums `q = 0..7` in exact sequential order and multiplies by `c0`.
fn emit_xsum_kernel(dual: bool) -> String {
    let k_inv: f32 = f32::from_bits(0x3BDD_C000);
    let k_bias: f32 = f32::from_bits(0xC126_2000);
    let c0: f32 = 1024.0f32 * k_inv + k_bias;
    let c0_hex = format!("0f{:08X}", c0.to_bits());
    let (name, tag, params, sel_x, out_idx_code) = if dual {
        (
            "dsv41_exact_xsum_dual_f32",
            "XSD",
            r#"    .param .u64 p_desc,
    .param .u64 p_x0_base,
    .param .u64 p_x1_base,
    .param .u64 p_xsum_base,
    .param .u32 p_k_blocks"#,
            r#"    mov.u32 %r4, %ctaid.y;
    setp.eq.u32 %p1, %r4, 0;
    ld.param.u64 %rd2, [p_x0_base];
    ld.param.u64 %rd3, [p_x1_base];
    selp.u64 %rd1, %rd2, %rd3, %p1;"#,
            r#"    shl.b32 %r6, %r5, 1;
    or.b32 %r6, %r6, %r4;"#,
        )
    } else {
        (
            "dsv41_exact_xsum_f32",
            "XSS",
            r#"    .param .u64 p_desc,
    .param .u64 p_x_base,
    .param .u64 p_xsum_base,
    .param .u32 p_k_blocks"#,
            r#"    ld.param.u64 %rd1, [p_x_base];"#,
            r#"    mov.u32 %r6, %r5;"#,
        )
    };
    format!(
        r#".visible .entry {name}(
{params}
)
{{
    .reg .pred %p<5>;
    .reg .u32 %r<14>;
    .reg .u64 %rd<12>;
    .reg .f32 %fs, %ftot, %fsc, %fqs, %ft;

    ld.param.u64 %rd0, [p_desc];
    mov.u32 %r0, %ctaid.z;
    cvt.u64.u32 %rd4, %r0; shl.b64 %rd4, %rd4, 7; add.u64 %rd4, %rd0, %rd4;
    mov.u32 %r1, %ctaid.x;
    ld.global.nc.u32 %r2, [%rd4 + 84];
    ld.global.nc.u32 %r3, [%rd4 + 88];
    setp.ge.u32 %p0, %r1, %r3;
    @%p0 bra L_{tag}_EX;

{sel_x}
    ld.param.u64 %rd5, [p_xsum_base];
    ld.param.u32 %r7, [p_k_blocks];
    shr.u32 %r10, %r7, 4;
    add.u32 %r5, %r2, %r1;
    mov.u32 %r8, %tid.x;
    setp.lt.u32 %p2, %r8, 8;

    // row_base = p_x + row * (k_blocks * 64)
    cvt.u64.u32 %rd6, %r7; shl.b64 %rd6, %rd6, 6;
    cvt.u64.u32 %rd7, %r5; mul.lo.u64 %rd7, %rd7, %rd6;
    add.u64 %rd1, %rd1, %rd7;
    // scale_base = row_base + 2*K (= row_base + k_blocks*32), qsum_base = scale_base + k_blocks*2
    cvt.u64.u32 %rd8, %r7; shl.b64 %rd8, %rd8, 5; add.u64 %rd10, %rd1, %rd8;
    cvt.u64.u32 %rd9, %r7; shl.b64 %rd9, %rd9, 1; add.u64 %rd11, %rd10, %rd9;

    mul.lo.u32 %r11, %r8, %r10;
    cvt.u64.u32 %rd8, %r11; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd10, %rd10, %rd8;
    add.u64 %rd11, %rd11, %rd8;

    mov.f32 %fs, 0.0;
    mov.u32 %r9, 0;
L_{tag}_LP:
    @%p2 ld.global.nc.f32 %fsc, [%rd10];
    @%p2 ld.global.nc.f32 %fqs, [%rd11];
    @%p2 fma.rn.f32 %fs, %fqs, %fsc, %fs;
    add.u64 %rd10, %rd10, 4;
    add.u64 %rd11, %rd11, 4;
    add.u32 %r9, %r9, 1;
    setp.lt.u32 %p3, %r9, %r10;
    @%p3 bra L_{tag}_LP;

    mov.f32 %ftot, 0.0;
    shfl.sync.idx.b32 %ft, %fs, 0, 0x1f, 0xffffffff; add.rn.f32 %ftot, %ftot, %ft;
    shfl.sync.idx.b32 %ft, %fs, 1, 0x1f, 0xffffffff; add.rn.f32 %ftot, %ftot, %ft;
    shfl.sync.idx.b32 %ft, %fs, 2, 0x1f, 0xffffffff; add.rn.f32 %ftot, %ftot, %ft;
    shfl.sync.idx.b32 %ft, %fs, 3, 0x1f, 0xffffffff; add.rn.f32 %ftot, %ftot, %ft;
    shfl.sync.idx.b32 %ft, %fs, 4, 0x1f, 0xffffffff; add.rn.f32 %ftot, %ftot, %ft;
    shfl.sync.idx.b32 %ft, %fs, 5, 0x1f, 0xffffffff; add.rn.f32 %ftot, %ftot, %ft;
    shfl.sync.idx.b32 %ft, %fs, 6, 0x1f, 0xffffffff; add.rn.f32 %ftot, %ftot, %ft;
    shfl.sync.idx.b32 %ft, %fs, 7, 0x1f, 0xffffffff; add.rn.f32 %ftot, %ftot, %ft;

    setp.eq.u32 %p3, %r8, 0;
    @!%p3 bra L_{tag}_EX;
    mul.rn.f32 %ftot, %ftot, {c0_hex};
{out_idx_code}
    cvt.u64.u32 %rd9, %r6; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd5, %rd9;
    st.global.f32 [%rd9], %ftot;
L_{tag}_EX:
    ret;
}}
"#,
        name = name,
        params = params,
        tag = tag,
        sel_x = sel_x,
        c0_hex = c0_hex,
        out_idx_code = out_idx_code,
    )
}

fn emit_lane_bit_plan_half(
    lane_reg: &str,
    sh_out: &str,
    p0_out: &str,
    p1_out: &str,
    p2_out: &str,
) -> String {
    format!(
        r#"    shl.b32 %r19, {lane}, 3;
    add.u32 %r19, %r19, 257;
    mul.lo.u32 %r20, %r19, %r8;
    sub.u32 %r20, %r20, 16;

    shl.b32 %r16, %r8, 1;
    add.u32 %r16, %r16, 1;
    shl.b32 %r19, {lane}, 2;
    add.u32 %r19, %r19, 128;
    mul.lo.u32 %r16, %r19, %r16;
    add.u32 %r16, %r16, %r8;
    sub.u32 %r16, %r16, 16;
    selp.u32 %r20, %r16, %r20, %p4;

    add.u32 %r20, %r20, %r39;

    and.b32 {sh}, %r20, 31;
    shr.u32 %r22, %r20, 5;
    setp.ge.u32 %p1, %r22, %r7;
    sub.u32 %r23, %r22, %r7;
    selp.u32 %r22, %r23, %r22, %p1;
    add.u32 %r23, %r22, 1;
    setp.ge.u32 %p1, %r23, %r7;
    selp.u32 %r23, 0, %r23, %p1;
    add.u32 %r24, %r23, 1;
    setp.ge.u32 %p1, %r24, %r7;
    selp.u32 %r24, 0, %r24, %p1;

    cvt.u64.u32 {p0}, %r22; shl.b64 {p0}, {p0}, 2; add.u64 {p0}, %rd3, {p0};
    cvt.u64.u32 {p1}, %r23; shl.b64 {p1}, {p1}, 2; add.u64 {p1}, %rd3, {p1};
    cvt.u64.u32 {p2}, %r24; shl.b64 {p2}, {p2}, 2; add.u64 {p2}, %rd3, {p2};
"#,
        lane = lane_reg,
        sh = sh_out,
        p0 = p0_out,
        p1 = p1_out,
        p2 = p2_out,
    )
}

/// Single-bitstream 8-weight exact integer `mad.lo.s32` step for `M == 1` (`HALFINT_DECODE8` lane layout):
/// - Uses ONE 3-word `ld.shared.u32` stream (half the shared loads of dual-g4!).
/// - Decodes 4 weights for row `n = c_lo` -> `%ia0`, and 4 weights for row `n = c_lo + 8` -> `%ia1`,
///   reusing the EXACT same 4 `%qx0..%qx3` activations across both output rows!
fn emit_exact_g8_m1_i32(p0: &str, p1: &str, p2: &str, sh: &str) -> String {
    format!(
        r#"    ld.shared.u32 %r25, [{p0}];
    ld.shared.u32 %r26, [{p1}];
    ld.shared.u32 %r27, [{p2}];
    shf.l.clamp.b32 %r28, %r26, %r25, {sh};
    shf.l.clamp.b32 %r29, %r27, %r26, {sh};
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0; mad.lo.s32 %ia0, %qx0, %r32, %ia0;
    shf.l.clamp.b32 %r28, %r29, %r28, %r9; shl.b32 %r29, %r29, %r9;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0; mad.lo.s32 %ia0, %qx1, %r32, %ia0;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0; mad.lo.s32 %ia0, %qx2, %r32, %ia0;
    shf.l.clamp.b32 %r28, %r29, %r28, %r9; shl.b32 %r29, %r29, %r9;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0; mad.lo.s32 %ia0, %qx3, %r32, %ia0;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0; mad.lo.s32 %ia1, %qx0, %r32, %ia1;
    shf.l.clamp.b32 %r28, %r29, %r28, %r9; shl.b32 %r29, %r29, %r9;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0; mad.lo.s32 %ia1, %qx1, %r32, %ia1;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0; mad.lo.s32 %ia1, %qx2, %r32, %ia1;
    shf.l.clamp.b32 %r28, %r29, %r28, %r9;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0; mad.lo.s32 %ia1, %qx3, %r32, %ia1;
"#,
        p0 = p0,
        p1 = p1,
        p2 = p2,
        sh = sh,
    )
}

/// Register-direct 8-weight EXL3 decode directly into `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`
/// `A` operand (`{ah0, al0}` = col `gid`, `{ah1, al1}` = col `gid+8`) — ZERO `s_whi/s_wlo` shmem traffic!
fn emit_exact_g8_to_imma_a(
    p0: &str,
    p1: &str,
    p2: &str,
    sh: &str,
    ah0: &str,
    al0: &str,
    ah1: &str,
    al1: &str,
) -> String {
    let mut s = format!(
        r#"    ld.shared.u32 %r25, [{p0}];
    ld.shared.u32 %r26, [{p1}];
    ld.shared.u32 %r27, [{p2}];
    shf.l.clamp.b32 %r28, %r26, %r25, {sh};
    shf.l.clamp.b32 %r29, %r27, %r26, {sh};
"#,
        p0 = p0,
        p1 = p1,
        p2 = p2,
        sh = sh,
    );
    for wi in 0..8usize {
        let (ah, al) = if wi < 4 { (ah0, al0) } else { (ah1, al1) };
        let byte_sh = (wi & 3) * 8;
        s.push_str(
            "    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0;\n",
        );
        if byte_sh == 0 {
            s.push_str(&format!(
                "    shr.u32 {ah}, %r32, 7; and.b32 {al}, %r32, 127;\n"
            ));
        } else {
            s.push_str(&format!(
                "    shr.u32 %wh0, %r32, 7; and.b32 %wl0, %r32, 127; shl.b32 %wh0, %wh0, {byte_sh}; shl.b32 %wl0, %wl0, {byte_sh}; or.b32 {ah}, {ah}, %wh0; or.b32 {al}, {al}, %wl0;\n"
            ));
        }
        if wi < 7 {
            let sr = if (wi & 1) == 0 { "%r9" } else { "%r8" };
            if wi < 6 {
                s.push_str(&format!(
                    "    shf.l.clamp.b32 %r28, %r29, %r28, {sr}; shl.b32 %r29, %r29, {sr};\n"
                ));
            } else {
                s.push_str(&format!(
                    "    shf.l.clamp.b32 %r28, %r29, %r28, {sr};\n"
                ));
            }
        }
    }
    s
}

/// Cycle 2.2 WP6b: Register-Direct Transposed `IMMA.16832` (`W[16x32]` as `A`, `X[32x8]` as `B`)
/// K-split-8 kernel for ALL `M = 2..=8` (`ED8R` / `ES8R`)!
/// - ZERO `s_whi`/`s_wlo` shared memory (`5.8 KB` total shmem vs `19.4 KB` in `ED16` -> 3.3x higher occupancy!).
/// - ZERO `shfl.sync` in inner loop; ZERO inner `bar.sync 0`!
/// - Only 4 `mma.m16n8k32` per K=32 block (half of `ED16`!) using exact permutation invariance of integer dot products!
/// - Strict `0-ULP` bit-for-bit identical to `EM1`, `ED16`, `ED32`, and CPU AVX-512 VNNI!
fn emit_exact_ed8_reg_kernel(dual: bool) -> String {
    let k_inv: f32 = f32::from_bits(0x3BDD_C000);
    let k_bias: f32 = f32::from_bits(0xC126_2000);
    let c0: f32 = 1024.0f32 * k_inv + k_bias;
    let kinv_hex = format!("0f{:08X}", k_inv.to_bits());
    let c0_hex = format!("0f{:08X}", c0.to_bits());
    let (name, tag, params, select_ptrs) = if dual {
        (
            "dsv41_exl3_exact_dual_m8_reg_grouped_f32",
            "ED8R",
            r#"    .param .u64 p_desc,
    .param .u64 p_x0_base,
    .param .u64 p_x1_base,
    .param .u64 p_y0_base,
    .param .u64 p_y1_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks"#,
            r#"    mov.u32 %r41, %ctaid.y;
    setp.eq.u32 %p0, %r41, 0;
    ld.global.nc.u64 %rd22, [%rd25 +  0]; ld.global.nc.u64 %rd23, [%rd25 + 24]; selp.u64 %rd0, %rd22, %rd23, %p0;
    ld.global.nc.u32 %r42,  [%rd25 + 72]; ld.global.nc.u32 %r43,  [%rd25 + 76]; selp.u32 %r2,  %r42,  %r43,  %p0;
    ld.param.u64 %rd22, [p_x0_base]; ld.param.u64 %rd23, [p_x1_base]; selp.u64 %rd1, %rd22, %rd23, %p0;
    ld.param.u64 %rd22, [p_y0_base]; ld.param.u64 %rd23, [p_y1_base]; selp.u64 %rd2, %rd22, %rd23, %p0;"#,
        )
    } else {
        (
            "dsv41_exl3_exact_m8_reg_grouped_f32",
            "ES8R",
            r#"    .param .u64 p_desc,
    .param .u64 p_x_base,
    .param .u64 p_y_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks"#,
            r#"    ld.global.nc.u64 %rd0, [%rd25 + 48];
    ld.global.nc.u32 %r2,  [%rd25 + 80];
    ld.param.u64 %rd1, [p_x_base];
    ld.param.u64 %rd2, [p_y_base];"#,
        )
    };
    let plan_g8 = emit_lane_bit_plan_half("%r4", "%r33", "%rd10", "%rd11", "%rd12");
    let dec_kh0 = emit_exact_g8_to_imma_a("%rd10", "%rd11", "%rd12", "%r33", "%ah0", "%al0", "%ah1", "%al1");
    let dec_kh1 = emit_exact_g8_to_imma_a("%rd10", "%rd11", "%rd12", "%r33", "%ah2", "%al2", "%ah3", "%al3");

    format!(
        r#".visible .entry {name}(
{params}
)
.maxntid 256, 1, 1
{{
    .shared .align 16 .u32 s_tile[384];
    .shared .align 16 .f32 s_red[1024];
    .shared .align 16 .f32 s_xsum[64];
    .reg .pred %p<6>;
    .reg .pred %p_tload, %p_more, %p_mb, %p_m0, %p_m1, %p_x0, %p_x0m0, %p_x0m1;
    .reg .u32 %r<56>;
    .reg .u32 %pf<4>;
    .reg .u32 %wh0, %wl0, %t<4>;
    .reg .u32 %ah<4>, %al<4>, %bh<2>, %bl<2>;
    .reg .s32 %d<4>, %e<4>, %f<4>, %z0;
    .reg .f32 %a<4>;
    .reg .f32 %xs0, %xs1, %sc0, %sc1, %fqs0, %fqs1, %fv, %fxb, %fr0;
    .reg .u64 %rd<38>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;
    cvt.u64.u32 %rd25, %r44; shl.b64 %rd25, %rd25, 7; add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    mov.u32 %r14, %ctaid.x;
    ld.global.nc.u32 %r45, [%rd25 + 84];
    ld.global.nc.u32 %r40, [%rd25 + 88];

    setp.eq.u32 %p0, %r40, 0;
    setp.eq.u32 %p1, %r0, 0;
    setp.ge.u32 %p2, %r14, %r1;
    or.pred %p0, %p0, %p1;
    or.pred %p0, %p0, %p2;
    @%p0 bra L_{tag}_EX;

{select_ptrs}
    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;

    mov.u32 %r48, %tid.x;
    shr.u32 %r49, %r48, 5;          // wid = q in 0..7
    and.b32 %r4,  %r48, 31;         // lane in 0..31
    shr.u32 %r51, %r4, 2;           // gid = lane >> 2 (0..7)
    and.b32 %r52, %r4, 3;           // tidg = lane & 3 (0..3)

    shl.b32 %r37, %r52, 1;          // m0 = tidg * 2
    add.u32 %r38, %r37, 1;          // m1 = tidg * 2 + 1
    setp.lt.u32 %p_mb, %r51, %r40;
    setp.lt.u32 %p_m0, %r37, %r40;
    setp.lt.u32 %p_m1, %r38, %r40;
    setp.eq.u32 %p_x0, %r51, 0;
    and.pred %p_x0m0, %p_x0, %p_m0;
    and.pred %p_x0m1, %p_x0, %p_m1;

    // b_q = k_blocks / 16, b_start = wid * b_q
    shr.u32 %r50, %r0, 4;
    mul.lo.u32 %r53, %r49, %r50;

    shr.u32 %r7,  %r2, 1;
    shr.u32 %r36, %r7, 2;
    shr.u32 %r8,  %r2, 4;
    and.b32 %r15, %r2, 8;
    setp.ne.u32 %p4, %r15, 0;
    add.u32 %r9,  %r8, 1;
    selp.u32 %r9, %r9, %r8, %p4;
    mov.u32 %r39, 0;

    mul.lo.u32 %r10, %r49, 192;
    mov.u64 %rd3, s_tile;
    cvt.u64.u32 %rd4, %r10;
    add.u64 %rd3, %rd3, %rd4;
{plan_g8}
    setp.lt.u32 %p_tload, %r4, %r36;
    cvt.u64.u32 %rd4, %r4; shl.b64 %rd4, %rd4, 4;
    add.u64 %rd8, %rd3, %rd4;

    // Trellis global ptr for warp wid starting at kb = 2 * b_start
    mul.wide.u32 %rd7, %r1, %r2; shl.b64 %rd7, %rd7, 1;
    mul.wide.u32 %rd5, %r14, %r2; shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5; add.u64 %rd5, %rd5, %rd4;
    shl.b32 %r10, %r53, 1;
    cvt.u64.u32 %rd4, %r10; mul.lo.u64 %rd4, %rd4, %rd7;
    add.u64 %rd5, %rd5, %rd4;

    // B operand global ptrs for row = gid: q_hi (%rd26) & q_lo (%rd27) at b_start*32 + tidg*2
    cvt.u64.u32 %rd20, %r51; mul.lo.u64 %rd20, %rd20, %rd16;
    add.u64 %rd20, %rd1, %rd20;
    cvt.u64.u32 %rd21, %r53; shl.b64 %rd21, %rd21, 5;
    cvt.u64.u32 %rd4,  %r37;
    add.u64 %rd26, %rd20, %rd21; add.u64 %rd26, %rd26, %rd4;
    cvt.u64.u32 %rd22, %r0; shl.b64 %rd22, %rd22, 4;    // K bytes
    add.u64 %rd27, %rd26, %rd22;

    // Scale & qsum global ptrs for m0 = tidg*2 (%rd34/%rd35) and m1 = tidg*2+1 (%rd36/%rd37)
    cvt.u64.u32 %rd20, %r37; mul.lo.u64 %rd20, %rd20, %rd16;
    add.u64 %rd20, %rd1, %rd20;
    shl.b64 %rd22, %rd22, 1;                            // 2 * K bytes
    cvt.u64.u32 %rd4, %r53; shl.b64 %rd4, %rd4, 2;      // b_start * 4
    add.u64 %rd34, %rd20, %rd22; add.u64 %rd34, %rd34, %rd4;
    cvt.u64.u32 %rd4, %r0; shl.b64 %rd4, %rd4, 1;       // K / 8 bytes
    add.u64 %rd35, %rd34, %rd4;
    add.u64 %rd36, %rd34, %rd16;
    add.u64 %rd37, %rd35, %rd16;

    mov.s32 %z0, 0;
    mov.f32 %a0, 0.0; mov.f32 %a1, 0.0; mov.f32 %a2, 0.0; mov.f32 %a3, 0.0;
    mov.f32 %xs0, 0.0; mov.f32 %xs1, 0.0;
    mov.u32 %r13, 0;
    @%p_tload ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_{tag}_KB:
    // Hoist B-operand (`q_hi`) + scale/qsum global loads to hide L2 latency behind `dec_kh0`!
    mov.u32 %t0, 0; mov.u32 %t1, 0; mov.u32 %t2, 0; mov.u32 %t3, 0;
    @%p_mb ld.global.nc.u16 %t0, [%rd26 +  0];
    @%p_mb ld.global.nc.u16 %t1, [%rd26 +  8];
    @%p_mb ld.global.nc.u16 %t2, [%rd26 + 16];
    @%p_mb ld.global.nc.u16 %t3, [%rd26 + 24];
    mov.f32 %sc0, 0.0; mov.f32 %sc1, 0.0;
    @%p_m0 ld.global.nc.f32 %sc0, [%rd34];
    @%p_m1 ld.global.nc.f32 %sc1, [%rd36];
    @%p_x0m0 ld.global.nc.f32 %fqs0, [%rd35];
    @%p_x0m1 ld.global.nc.f32 %fqs1, [%rd37];
    // Tile kh = 0 (`kb = 2*b`) -> decode directly into `%ah0/%al0/%ah1/%al1`!
    bar.warp.sync 0xffffffff;
    @%p_tload st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;
    add.u64 %rd5, %rd5, %rd7;
    @%p_tload ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];
{dec_kh0}    shl.b32 %bh0, %t1, 16; or.b32 %bh0, %bh0, %t0;
    shl.b32 %bh1, %t3, 16; or.b32 %bh1, %bh1, %t2;
    // Hoist `q_lo` global loads to hide L2 latency behind `dec_kh1`!
    mov.u32 %t0, 0; mov.u32 %t1, 0; mov.u32 %t2, 0; mov.u32 %t3, 0;
    @%p_mb ld.global.nc.u16 %t0, [%rd27 +  0];
    @%p_mb ld.global.nc.u16 %t1, [%rd27 +  8];
    @%p_mb ld.global.nc.u16 %t2, [%rd27 + 16];
    @%p_mb ld.global.nc.u16 %t3, [%rd27 + 24];
    // Tile kh = 1 (`kb = 2*b + 1`) -> decode directly into `%ah2/%al2/%ah3/%al3`!
    bar.warp.sync 0xffffffff;
    @%p_tload st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;
    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p_more, %r13, %r50;
    @!%p_more bra L_{tag}_C1;
    add.u64 %rd5, %rd5, %rd7;
    @%p_tload ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];
L_{tag}_C1:
{dec_kh1}    shl.b32 %bl0, %t1, 16; or.b32 %bl0, %bl0, %t0;
    shl.b32 %bl1, %t3, 16; or.b32 %bl1, %bl1, %t2;
    @%p_x0m0 fma.rn.f32 %xs0, %fqs0, %sc0, %xs0;
    @%p_x0m1 fma.rn.f32 %xs1, %fqs1, %sc1, %xs1;

    // 4-pass exact INT8 IMMA over ALL 16 output cols x ALL 8 batch rows simultaneously!
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%d0, %d1, %d2, %d3}}, {{%ah0, %ah1, %ah2, %ah3}}, {{%bh0, %bh1}}, {{%z0, %z0, %z0, %z0}};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%e0, %e1, %e2, %e3}}, {{%ah0, %ah1, %ah2, %ah3}}, {{%bl0, %bl1}}, {{%z0, %z0, %z0, %z0}};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%e0, %e1, %e2, %e3}}, {{%al0, %al1, %al2, %al3}}, {{%bh0, %bh1}}, {{%e0, %e1, %e2, %e3}};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%f0, %f1, %f2, %f3}}, {{%al0, %al1, %al2, %al3}}, {{%bl0, %bl1}}, {{%z0, %z0, %z0, %z0}};
    shl.b32 %d0, %d0, 14; shl.b32 %e0, %e0, 7; add.s32 %d0, %d0, %e0; add.s32 %d0, %d0, %f0; cvt.rn.f32.s32 %fv, %d0; fma.rn.f32 %a0, %fv, %sc0, %a0;
    shl.b32 %d1, %d1, 14; shl.b32 %e1, %e1, 7; add.s32 %d1, %d1, %e1; add.s32 %d1, %d1, %f1; cvt.rn.f32.s32 %fv, %d1; fma.rn.f32 %a1, %fv, %sc1, %a1;
    shl.b32 %d2, %d2, 14; shl.b32 %e2, %e2, 7; add.s32 %d2, %d2, %e2; add.s32 %d2, %d2, %f2; cvt.rn.f32.s32 %fv, %d2; fma.rn.f32 %a2, %fv, %sc0, %a2;
    shl.b32 %d3, %d3, 14; shl.b32 %e3, %e3, 7; add.s32 %d3, %d3, %e3; add.s32 %d3, %d3, %f3; cvt.rn.f32.s32 %fv, %d3; fma.rn.f32 %a3, %fv, %sc1, %a3;

    add.u64 %rd26, %rd26, 32;
    add.u64 %rd27, %rd27, 32;
    add.u64 %rd34, %rd34, 4;
    add.u64 %rd35, %rd35, 4;
    add.u64 %rd36, %rd36, 4;
    add.u64 %rd37, %rd37, 4;
    @%p_more bra L_{tag}_KB;

    // Store per-warp `s_red[wid][col][m]` (`wid*512 + gid*32 + tidg*8`) and `s_xsum[wid][m]` (`wid*32 + tidg*8`)
    shl.b32 %r10, %r49, 9;
    shl.b32 %r17, %r51, 5;
    shl.b32 %r35, %r52, 3;
    add.u32 %r10, %r10, %r17;
    add.u32 %r10, %r10, %r35;
    mov.u64 %rd20, s_red; cvt.u64.u32 %rd4, %r10; add.u64 %rd20, %rd20, %rd4;
    st.shared.v2.f32 [%rd20 +   0], {{%a0, %a1}};
    st.shared.v2.f32 [%rd20 + 256], {{%a2, %a3}};

    shl.b32 %r10, %r49, 5;
    add.u32 %r10, %r10, %r35;
    mov.u64 %rd21, s_xsum; cvt.u64.u32 %rd4, %r10; add.u64 %rd21, %rd21, %rd4;
    @%p_x0 st.shared.v2.f32 [%rd21], {{%xs0, %xs1}};
    bar.sync 0;

    // First 128 threads reduce `8 rows x 16 cols` in exact sequential `q = 0+1+...+7` order with coalesced stores!
    setp.ge.u32 %p0, %r48, 128;
    @%p0 bra L_{tag}_EX;
    shr.u32 %r35, %r48, 4;          // m_out in 0..7
    and.b32 %r36, %r48, 15;         // c_out in 0..15
    setp.ge.u32 %p1, %r35, %r40;
    @%p1 bra L_{tag}_EX;

    mov.u64 %rd21, s_xsum;
    cvt.u64.u32 %rd4, %r35; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd21, %rd21, %rd4;
    mov.f32 %fxb, 0.0;
    ld.shared.f32 %fv, [%rd21 +   0]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd21 +  32]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd21 +  64]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd21 +  96]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd21 + 128]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd21 + 160]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd21 + 192]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd21 + 224]; add.rn.f32 %fxb, %fxb, %fv;
    mul.rn.f32 %fxb, %fxb, {c0_hex};

    shl.b32 %r10, %r36, 5;          // c_out * 32 B
    shl.b32 %r17, %r35, 2;          // m_out * 4 B
    add.u32 %r10, %r10, %r17;
    mov.u64 %rd20, s_red; cvt.u64.u32 %rd4, %r10; add.u64 %rd20, %rd20, %rd4;
    mov.f32 %fr0, 0.0;
    ld.shared.f32 %fv, [%rd20 +    0]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd20 +  512]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd20 + 1024]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd20 + 1536]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd20 + 2048]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd20 + 2560]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd20 + 3072]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd20 + 3584]; add.rn.f32 %fr0, %fr0, %fv;
    fma.rn.f32 %fr0, %fr0, {kinv_hex}, %fxb;

    shl.b32 %r10, %r14, 4;
    add.u32 %r10, %r10, %r36;       // nb * 16 + c_out
    cvt.u64.u32 %rd4, %r10; shl.b64 %rd4, %rd4, 2;
    cvt.u64.u32 %rd22, %r35; mul.lo.u64 %rd22, %rd22, %rd17;
    add.u64 %rd22, %rd22, %rd4;
    add.u64 %rd22, %rd2, %rd22;
    st.global.f32 [%rd22], %fr0;
L_{tag}_EX:
    ret;
}}
"#,
        name = name,
        params = params,
        tag = tag,
        select_ptrs = select_ptrs,
        plan_g8 = plan_g8,
        dec_kh0 = dec_kh0,
        dec_kh1 = dec_kh1,
        c0_hex = c0_hex,
        kinv_hex = kinv_hex,
    )
}

/// Decode 4 weights from `s_tile[wid]` and pack pairs into `s_w_hi[64][36]` and `s_w_lo[64][36]`
/// (`st.shared.u16`) directly in `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` B-operand layout!
fn emit_imma_decode_4w_to_sw(p0: &str, p1: &str, p2: &str, sh: &str, o_lo: usize, o_hi: usize) -> String {
    format!(
        r#"    ld.shared.u32 %r25, [{p0}];
    ld.shared.u32 %r26, [{p1}];
    ld.shared.u32 %r27, [{p2}];
    shf.l.clamp.b32 %r28, %r26, %r25, {sh};
    shf.l.clamp.b32 %r29, %r27, %r26, {sh};
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0;
    shr.u32 %wh0, %r32, 7; and.b32 %wl0, %r32, 127;
    shf.l.clamp.b32 %r28, %r29, %r28, %r9; shl.b32 %r29, %r29, %r9;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0;
    shr.u32 %wh1, %r32, 7; and.b32 %wl1, %r32, 127;
    shl.b32 %wh1, %wh1, 8; or.b32 %wh0, %wh0, %wh1; cvt.u16.u32 %rs0, %wh0; st.shared.u16 [%rd32 + {olo}], %rs0;
    shl.b32 %wl1, %wl1, 8; or.b32 %wl0, %wl0, %wl1; cvt.u16.u32 %rs1, %wl0; st.shared.u16 [%rd33 + {olo}], %rs1;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0;
    shr.u32 %wh0, %r32, 7; and.b32 %wl0, %r32, 127;
    shf.l.clamp.b32 %r28, %r29, %r28, %r9;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0;
    shr.u32 %wh1, %r32, 7; and.b32 %wl1, %r32, 127;
    shl.b32 %wh1, %wh1, 8; or.b32 %wh0, %wh0, %wh1; cvt.u16.u32 %rs0, %wh0; st.shared.u16 [%rd32 + {ohi}], %rs0;
    shl.b32 %wl1, %wl1, 8; or.b32 %wl0, %wl0, %wl1; cvt.u16.u32 %rs1, %wl0; st.shared.u16 [%rd33 + {ohi}], %rs1;
"#,
        p0 = p0,
        p1 = p1,
        p2 = p2,
        sh = sh,
        olo = o_lo,
        ohi = o_hi,
    )
}

/// Emit 4-pass exact `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` over `4` N-tiles (`32` cols)
/// x `16` M-rows per warp, accumulating exact `blk_i32 * scale_m` into `%a0..%a15` (`f32`)!
fn emit_imma_4nt_compute() -> String {
    let mut s = String::with_capacity(4096);
    s.push_str(
        r#"    ld.shared.u32 %ah0, [%rd26 +   0];
    ld.shared.u32 %ah1, [%rd26 + 288];
    ld.shared.u32 %ah2, [%rd26 +  16];
    ld.shared.u32 %ah3, [%rd26 + 304];
    ld.shared.u32 %al0, [%rd27 +   0];
    ld.shared.u32 %al1, [%rd27 + 288];
    ld.shared.u32 %al2, [%rd27 +  16];
    ld.shared.u32 %al3, [%rd27 + 304];
    ld.shared.f32 %sc0, [%rd28 +  0];
    ld.shared.f32 %sc1, [%rd28 + 32];
"#,
    );
    for nt in 0..4usize {
        let boff0 = nt * 8 * 36;
        let boff1 = boff0 + 16;
        let a0 = nt * 4;
        let a1 = a0 + 1;
        let a2 = a0 + 2;
        let a3 = a0 + 3;
        s.push_str(&format!(
            r#"    ld.shared.u32 %bh0, [%rd30 + {boff0}];
    ld.shared.u32 %bh1, [%rd30 + {boff1}];
    ld.shared.u32 %bl0, [%rd31 + {boff0}];
    ld.shared.u32 %bl1, [%rd31 + {boff1}];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%d0, %d1, %d2, %d3}}, {{%ah0, %ah1, %ah2, %ah3}}, {{%bh0, %bh1}}, {{%z0, %z0, %z0, %z0}};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%e0, %e1, %e2, %e3}}, {{%ah0, %ah1, %ah2, %ah3}}, {{%bl0, %bl1}}, {{%z0, %z0, %z0, %z0}};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%e0, %e1, %e2, %e3}}, {{%al0, %al1, %al2, %al3}}, {{%bh0, %bh1}}, {{%e0, %e1, %e2, %e3}};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%f0, %f1, %f2, %f3}}, {{%al0, %al1, %al2, %al3}}, {{%bl0, %bl1}}, {{%z0, %z0, %z0, %z0}};
    shl.b32 %d0, %d0, 14; shl.b32 %e0, %e0, 7; add.s32 %d0, %d0, %e0; add.s32 %d0, %d0, %f0; cvt.rn.f32.s32 %fv, %d0; fma.rn.f32 %a{a0}, %fv, %sc0, %a{a0};
    shl.b32 %d1, %d1, 14; shl.b32 %e1, %e1, 7; add.s32 %d1, %d1, %e1; add.s32 %d1, %d1, %f1; cvt.rn.f32.s32 %fv, %d1; fma.rn.f32 %a{a1}, %fv, %sc0, %a{a1};
    shl.b32 %d2, %d2, 14; shl.b32 %e2, %e2, 7; add.s32 %d2, %d2, %e2; add.s32 %d2, %d2, %f2; cvt.rn.f32.s32 %fv, %d2; fma.rn.f32 %a{a2}, %fv, %sc1, %a{a2};
    shl.b32 %d3, %d3, 14; shl.b32 %e3, %e3, 7; add.s32 %d3, %d3, %e3; add.s32 %d3, %d3, %f3; cvt.rn.f32.s32 %fv, %d3; fma.rn.f32 %a{a3}, %fv, %sc1, %a{a3};
"#,
            boff0 = boff0,
            boff1 = boff1,
            a0 = a0,
            a1 = a1,
            a2 = a2,
            a3 = a3,
        ));
    }
    s
}

/// Dedicated ultra-low-register `M == 1` K-split-8 `EXACT-I14` (`block = 256` = 8 warps) `.entry`.
fn emit_exact_m1_kernel(dual: bool) -> String {
    let k_inv: f32 = f32::from_bits(0x3BDD_C000);
    let k_bias: f32 = f32::from_bits(0xC126_2000);
    let c0: f32 = 1024.0f32 * k_inv + k_bias;
    let kinv_hex = format!("0f{:08X}", k_inv.to_bits());
    let c0_hex = format!("0f{:08X}", c0.to_bits());
    let (name, tag, params, select_ptrs) = if dual {
        (
            "dsv41_exl3_exact_dual_m1_grouped_f32",
            "EM1D",
            r#"    .param .u64 p_desc,
    .param .u64 p_x0_base,
    .param .u64 p_x1_base,
    .param .u64 p_y0_base,
    .param .u64 p_y1_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks"#,
            r#"    mov.u32 %r41, %ctaid.y;
    setp.eq.u32 %p0, %r41, 0;
    ld.global.nc.u64 %rd22, [%rd25 +  0]; ld.global.nc.u64 %rd23, [%rd25 + 24]; selp.u64 %rd0, %rd22, %rd23, %p0;
    ld.global.nc.u32 %r42,  [%rd25 + 72]; ld.global.nc.u32 %r43,  [%rd25 + 76]; selp.u32 %r2,  %r42,  %r43,  %p0;
    ld.param.u64 %rd22, [p_x0_base]; ld.param.u64 %rd23, [p_x1_base]; selp.u64 %rd1, %rd22, %rd23, %p0;
    ld.param.u64 %rd22, [p_y0_base]; ld.param.u64 %rd23, [p_y1_base]; selp.u64 %rd2, %rd22, %rd23, %p0;"#,
        )
    } else {
        (
            "dsv41_exl3_exact_m1_grouped_f32",
            "EM1S",
            r#"    .param .u64 p_desc,
    .param .u64 p_x_base,
    .param .u64 p_y_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks"#,
            r#"    ld.global.nc.u64 %rd0, [%rd25 + 48];
    ld.global.nc.u32 %r2,  [%rd25 + 80];
    ld.param.u64 %rd1, [p_x_base];
    ld.param.u64 %rd2, [p_y_base];"#,
        )
    };
    let plan_g8 = emit_lane_bit_plan_half("%r4", "%r33", "%rd10", "%rd11", "%rd12");
    let step_g8 = emit_exact_g8_m1_i32("%rd10", "%rd11", "%rd12", "%r33");

    format!(
        r#".visible .entry {name}(
{params}
)
{{
    .shared .align 16 .u32 s_tile[384];
    .shared .align 16 .f32 s_red[128];
    .shared .align 16 .f32 s_xsum[8];
    .reg .pred %p<6>;
    .reg .pred %p_tload, %p_st, %p_more, %p_l0, %p_w0st;
    .reg .u32 %r<56>;
    .reg .u32 %pf<4>;
    .reg .s32 %qh0, %ql0, %qt0;
    .reg .s32 %qx<4>;
    .reg .s32 %ia0, %ia1, %ip0;
    .reg .f32 %a0, %a1, %xs0, %fsc, %fqs, %fv, %fxb, %fr0, %fr1;
    .reg .u64 %rd<38>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;
    cvt.u64.u32 %rd25, %r44; shl.b64 %rd25, %rd25, 7; add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    mov.u32 %r14, %ctaid.x;
    ld.global.nc.u32 %r45, [%rd25 + 84];
    ld.global.nc.u32 %r40, [%rd25 + 88];

    setp.eq.u32 %p0, %r40, 0;
    setp.eq.u32 %p1, %r0, 0;
    setp.ge.u32 %p2, %r14, %r1;
    or.pred %p0, %p0, %p1;
    or.pred %p0, %p0, %p2;
    @%p0 bra L_{tag}_EX;

{select_ptrs}
    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;

    mov.u32 %r48, %tid.x;
    shr.u32 %r49, %r48, 5;          // warp 0..7
    and.b32 %r4, %r48, 31;          // lane 0..31
    and.b32 %r11, %r4, 3;           // k-group 0..3
    // c_lo = (lane >> 3)*2 + ((lane >> 2) & 1) in 0..7 (vals[0..3] -> n=c_lo, vals[4..7] -> n=c_lo+8)
    shr.u32 %r5, %r4, 3; shl.b32 %r5, %r5, 1;
    shr.u32 %r12, %r4, 2; and.b32 %r12, %r12, 1;
    add.u32 %r52, %r5, %r12;        // c_lo in 0..7
    setp.eq.u32 %p_st, %r11, 0;     // 8 lanes/warp (lane % 4 == 0) own rows c_lo and c_lo+8
    setp.eq.u32 %p_l0, %r4, 0;
    setp.eq.u32 %p1, %r49, 0;
    and.pred %p_w0st, %p1, %p_st;

    // Shuffle source lanes for 32-lane K=32 activation broadcast:
    // kh=0: [r0, r0+1, r0+8, r0+9] in 0..15; kh=1: +16 in 16..31
    shl.b32 %r37, %r11, 1;          // r0 = (lane & 3) * 2
    add.u32 %r38, %r37, 1;          // r0 + 1
    add.u32 %r53, %r37, 8;          // r0 + 8
    add.u32 %r54, %r37, 9;          // r0 + 9
    add.u32 %r55, %r37, 16;         // r0 + 16
    add.u32 %r17, %r38, 16;         // r0 + 17
    add.u32 %r18, %r53, 16;         // r0 + 24
    add.u32 %r35, %r54, 16;         // r0 + 25

    // b_q = k_blocks / 16 (number of K=32 blocks per K-split-8 slice!)
    shr.u32 %r50, %r0, 4;
    mul.lo.u32 %r51, %r49, %r50;

    shr.u32 %r7, %r2, 1;
    shr.u32 %r36, %r7, 2;
    shr.u32 %r8, %r2, 4;
    and.b32 %r15, %r2, 8;
    setp.ne.u32 %p4, %r15, 0;
    add.u32 %r9, %r8, 1;
    selp.u32 %r9, %r9, %r8, %p4;
    mov.u32 %r39, 0;

    mul.lo.u32 %r10, %r49, 192;
    mov.u64 %rd3, s_tile;
    cvt.u64.u32 %rd4, %r10;
    add.u64 %rd3, %rd3, %rd4;
{plan_g8}
    setp.lt.u32 %p_tload, %r4, %r36;
    cvt.u64.u32 %rd4, %r4; shl.b64 %rd4, %rd4, 4;
    add.u64 %rd8, %rd3, %rd4;

    mul.wide.u32 %rd7, %r1, %r2; shl.b64 %rd7, %rd7, 1;
    mul.wide.u32 %rd5, %r14, %r2; shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5; add.u64 %rd5, %rd5, %rd4;
    // Start at kb = 2 * b_start
    shl.b32 %r10, %r51, 1;
    cvt.u64.u32 %rd4, %r10; mul.lo.u64 %rd4, %rd4, %rd7;
    add.u64 %rd5, %rd5, %rd4;

    // 32-lane coalesced packed row pointers:
    // rd32 = q_hi + b_start*32 + lane, rd33 = q_lo + b_start*32 + lane
    // rd34 = scale + b_start*4, rd35 = qsum + b_start*4
    cvt.u64.u32 %rd4, %r51; shl.b64 %rd4, %rd4, 5;
    cvt.u64.u32 %rd13, %r4;
    add.u64 %rd32, %rd1, %rd4;
    add.u64 %rd32, %rd32, %rd13;
    cvt.u64.u32 %rd4, %r0; shl.b64 %rd4, %rd4, 4;
    add.u64 %rd33, %rd32, %rd4;
    shl.b64 %rd4, %rd4, 1;
    add.u64 %rd34, %rd1, %rd4;
    cvt.u64.u32 %rd4, %r51; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd34, %rd34, %rd4;
    cvt.u64.u32 %rd4, %r0; shl.b64 %rd4, %rd4, 1;
    add.u64 %rd35, %rd34, %rd4;

    // Output address for row n_block*16 + c_lo (and +32 B for c_lo + 8)
    shl.b32 %r10, %r14, 4;
    add.u32 %r10, %r10, %r52;
    cvt.u64.u32 %rd20, %r10; shl.b64 %rd20, %rd20, 2;
    add.u64 %rd20, %rd2, %rd20;

    mov.f32 %a0, 0.0;
    mov.f32 %a1, 0.0;
    mov.f32 %xs0, 0.0;
    mov.u32 %r13, 0;
    @%p_tload ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_{tag}_KB:
    mov.s32 %ia0, 0;
    mov.s32 %ia1, 0;
    // Load all 32 quantized i14 values for this K=32 block (1 byte per lane!)
    ld.global.nc.s8 %qh0, [%rd32];
    ld.global.nc.s8 %ql0, [%rd33];
    shl.b32 %qt0, %qh0, 7;
    add.s32 %qt0, %qt0, %ql0;
    // Tile kh = 0 (`kb = 2*b`)
    bar.warp.sync 0xffffffff;
    @%p_tload st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;
    add.u64 %rd5, %rd5, %rd7;
    @%p_tload ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];
    shfl.sync.idx.b32 %qx0, %qt0, %r37, 0x1f, 0xffffffff;
    shfl.sync.idx.b32 %qx1, %qt0, %r38, 0x1f, 0xffffffff;
    shfl.sync.idx.b32 %qx2, %qt0, %r53, 0x1f, 0xffffffff;
    shfl.sync.idx.b32 %qx3, %qt0, %r54, 0x1f, 0xffffffff;
{step_g8}
    // Tile kh = 1 (`kb = 2*b + 1`)
    bar.warp.sync 0xffffffff;
    @%p_tload st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;
    ld.global.nc.f32 %fsc, [%rd34];
    ld.global.nc.f32 %fqs, [%rd35];
    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p_more, %r13, %r50;
    @!%p_more bra L_{tag}_C1;
    add.u64 %rd5, %rd5, %rd7;
    @%p_tload ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];
L_{tag}_C1:
    shfl.sync.idx.b32 %qx0, %qt0, %r55, 0x1f, 0xffffffff;
    shfl.sync.idx.b32 %qx1, %qt0, %r17, 0x1f, 0xffffffff;
    shfl.sync.idx.b32 %qx2, %qt0, %r18, 0x1f, 0xffffffff;
    shfl.sync.idx.b32 %qx3, %qt0, %r35, 0x1f, 0xffffffff;
{step_g8}
    // Exact K=32 integer reduction across 4 lanes (lane & 3 == 0..3) for BOTH c_lo and c_lo+8
    shfl.sync.bfly.b32 %ip0, %ia0, 1, 0x1f, 0xffffffff; add.s32 %ia0, %ia0, %ip0;
    shfl.sync.bfly.b32 %ip0, %ia0, 2, 0x1f, 0xffffffff; add.s32 %ia0, %ia0, %ip0;
    shfl.sync.bfly.b32 %ip0, %ia1, 1, 0x1f, 0xffffffff; add.s32 %ia1, %ia1, %ip0;
    shfl.sync.bfly.b32 %ip0, %ia1, 2, 0x1f, 0xffffffff; add.s32 %ia1, %ia1, %ip0;
    cvt.rn.f32.s32 %fv, %ia0; fma.rn.f32 %a0, %fv, %fsc, %a0;
    cvt.rn.f32.s32 %fv, %ia1; fma.rn.f32 %a1, %fv, %fsc, %a1;
    fma.rn.f32 %xs0, %fqs, %fsc, %xs0;
    add.u64 %rd32, %rd32, 32;
    add.u64 %rd33, %rd33, 32;
    add.u64 %rd34, %rd34, 4;
    add.u64 %rd35, %rd35, 4;
    @%p_more bra L_{tag}_KB;

    mov.u64 %rd30, s_xsum;
    cvt.u64.u32 %rd4, %r49; shl.b64 %rd4, %rd4, 2; add.u64 %rd30, %rd30, %rd4;
    @%p_l0 st.shared.f32 [%rd30], %xs0;

    shl.b32 %r10, %r49, 6;
    shl.b32 %r16, %r52, 2;
    add.u32 %r10, %r10, %r16;
    mov.u64 %rd31, s_red;
    cvt.u64.u32 %rd4, %r10; add.u64 %rd31, %rd31, %rd4;
    @%p_st st.shared.f32 [%rd31 +  0], %a0;
    @%p_st st.shared.f32 [%rd31 + 32], %a1;
    bar.sync 0;

    @!%p_w0st bra L_{tag}_EX;
    mov.f32 %fxb, 0.0;
    ld.shared.f32 %fv, [%rd30 +  0]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd30 +  4]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd30 +  8]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd30 + 12]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd30 + 16]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd30 + 20]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd30 + 24]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd30 + 28]; add.rn.f32 %fxb, %fxb, %fv;
    mul.rn.f32 %fxb, %fxb, {c0_hex};
    mov.f32 %fr0, 0.0;
    ld.shared.f32 %fv, [%rd31 +   0]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd31 +  64]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd31 + 128]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd31 + 192]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd31 + 256]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd31 + 320]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd31 + 384]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd31 + 448]; add.rn.f32 %fr0, %fr0, %fv;
    fma.rn.f32 %fr0, %fr0, {kinv_hex}, %fxb;
    st.global.f32 [%rd20 +  0], %fr0;
    mov.f32 %fr1, 0.0;
    ld.shared.f32 %fv, [%rd31 +  32]; add.rn.f32 %fr1, %fr1, %fv;
    ld.shared.f32 %fv, [%rd31 +  96]; add.rn.f32 %fr1, %fr1, %fv;
    ld.shared.f32 %fv, [%rd31 + 160]; add.rn.f32 %fr1, %fr1, %fv;
    ld.shared.f32 %fv, [%rd31 + 224]; add.rn.f32 %fr1, %fr1, %fv;
    ld.shared.f32 %fv, [%rd31 + 288]; add.rn.f32 %fr1, %fr1, %fv;
    ld.shared.f32 %fv, [%rd31 + 352]; add.rn.f32 %fr1, %fr1, %fv;
    ld.shared.f32 %fv, [%rd31 + 416]; add.rn.f32 %fr1, %fr1, %fv;
    ld.shared.f32 %fv, [%rd31 + 480]; add.rn.f32 %fr1, %fr1, %fv;
    fma.rn.f32 %fr1, %fr1, {kinv_hex}, %fxb;
    st.global.f32 [%rd20 + 32], %fr1;
L_{tag}_EX:
    ret;
}}
"#,
        name = name,
        params = params,
        tag = tag,
        select_ptrs = select_ptrs,
        plan_g8 = plan_g8,
        step_g8 = step_g8,
        c0_hex = c0_hex,
        kinv_hex = kinv_hex,
    )
}

/// Emit 8-warp K-split-8 `EM1_4NB` (`M == 1`, 4 contiguous `nb` tiles per CTA, `bpw <= 4.0`, `n_blocks % 4 == 0`).
/// Loads all 4 contiguous `nb` tiles (`256/320/384/448/512 B`) in ONE single coalesced warp `v4.u32` burst
/// (0% DRAM cache-line waste on 2.0/3.0/4.0 bpw), reuses `qx0..qx3` & `xs0` 4x, and reduces `q = 0..7` in
/// exact fixed order -> `0-ULP` bit-for-bit identical to `EM1` and CPU AVX-512 VNNI!
fn emit_exact_m1_4nb_kernel(dual: bool) -> String {
    let k_inv: f32 = f32::from_bits(0x3BDD_C000);
    let k_bias: f32 = f32::from_bits(0xC126_2000);
    let c0: f32 = 1024.0f32 * k_inv + k_bias;
    let kinv_hex = format!("0f{:08X}", k_inv.to_bits());
    let c0_hex = format!("0f{:08X}", c0.to_bits());
    let (name, tag, params, select_ptrs) = if dual {
        (
            "dsv41_exl3_exact_dual_m1_4nb_grouped_f32",
            "EM1D4",
            r#"    .param .u64 p_desc,
    .param .u64 p_x0_base,
    .param .u64 p_x1_base,
    .param .u64 p_y0_base,
    .param .u64 p_y1_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks"#,
            r#"    mov.u32 %r41, %ctaid.y;
    setp.eq.u32 %p0, %r41, 0;
    ld.global.nc.u64 %rd22, [%rd25 +  0]; ld.global.nc.u64 %rd23, [%rd25 + 24]; selp.u64 %rd0, %rd22, %rd23, %p0;
    ld.global.nc.u32 %r42,  [%rd25 + 72]; ld.global.nc.u32 %r43,  [%rd25 + 76]; selp.u32 %r2,  %r42,  %r43,  %p0;
    ld.param.u64 %rd22, [p_x0_base]; ld.param.u64 %rd23, [p_x1_base]; selp.u64 %rd1, %rd22, %rd23, %p0;
    ld.param.u64 %rd22, [p_y0_base]; ld.param.u64 %rd23, [p_y1_base]; selp.u64 %rd2, %rd22, %rd23, %p0;"#,
        )
    } else {
        (
            "dsv41_exl3_exact_m1_4nb_grouped_f32",
            "EM1S4",
            r#"    .param .u64 p_desc,
    .param .u64 p_x_base,
    .param .u64 p_y_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks"#,
            r#"    ld.global.nc.u64 %rd0, [%rd25 + 48];
    ld.global.nc.u32 %r2,  [%rd25 + 80];
    ld.param.u64 %rd1, [p_x_base];
    ld.param.u64 %rd2, [p_y_base];"#,
        )
    };
    let plan_g8 = emit_lane_bit_plan_half("%r4", "%r33", "%rd10", "%rd11", "%rd12");
    let step_s = |s: usize| -> String {
        let base_step = emit_exact_g8_m1_i32("%rd10", "%rd11", "%rd12", "%r33")
            .replace("%ia0", &format!("%ia{}", s * 2))
            .replace("%ia1", &format!("%ia{}", s * 2 + 1));
        if s < 3 {
            format!(
                "{base_step}    add.u64 %rd10, %rd10, %rd36; add.u64 %rd11, %rd11, %rd36; add.u64 %rd12, %rd12, %rd36;\n"
            )
        } else {
            format!(
                "{base_step}    sub.u64 %rd10, %rd10, %rd37; sub.u64 %rd11, %rd11, %rd37; sub.u64 %rd12, %rd12, %rd37;\n"
            )
        }
    };
    let mut steps_4 = String::with_capacity(4096);
    for s in 0..4 {
        steps_4.push_str(&step_s(s));
    }
    let mut red_4 = String::with_capacity(1024);
    for s in 0..4 {
        let i0 = s * 2;
        let i1 = s * 2 + 1;
        red_4.push_str(&format!(
            "    shfl.sync.bfly.b32 %ip0, %ia{i0}, 1, 0x1f, 0xffffffff; add.s32 %ia{i0}, %ia{i0}, %ip0;\n\
             \x20   shfl.sync.bfly.b32 %ip0, %ia{i0}, 2, 0x1f, 0xffffffff; add.s32 %ia{i0}, %ia{i0}, %ip0;\n\
             \x20   shfl.sync.bfly.b32 %ip0, %ia{i1}, 1, 0x1f, 0xffffffff; add.s32 %ia{i1}, %ia{i1}, %ip0;\n\
             \x20   shfl.sync.bfly.b32 %ip0, %ia{i1}, 2, 0x1f, 0xffffffff; add.s32 %ia{i1}, %ia{i1}, %ip0;\n\
             \x20   cvt.rn.f32.s32 %fv, %ia{i0}; fma.rn.f32 %a{i0}, %fv, %fsc, %a{i0};\n\
             \x20   cvt.rn.f32.s32 %fv, %ia{i1}; fma.rn.f32 %a{i1}, %fv, %fsc, %a{i1};\n"
        ));
    }

    format!(
        r#".visible .entry {name}(
{params}
)
.maxntid 256, 1, 1
{{
    .shared .align 16 .u32 s_tile[1024];
    .shared .align 16 .f32 s_red[512];
    .shared .align 16 .f32 s_xsum[8];
    .reg .pred %p<6>;
    .reg .pred %p_tload, %p_st, %p_more, %p_l0, %p_wst;
    .reg .u32 %r<56>;
    .reg .u32 %pf<4>;
    .reg .s32 %qh0, %ql0, %qt0;
    .reg .s32 %qx<4>;
    .reg .s32 %ia<8>, %ip0;
    .reg .f32 %a<8>, %xs0, %fsc, %fqs, %fv, %fxb, %fr0, %fr1;
    .reg .u64 %rd<40>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;
    cvt.u64.u32 %rd25, %r44; shl.b64 %rd25, %rd25, 7; add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    mov.u32 %r14, %ctaid.x; shl.b32 %r14, %r14, 2;  // nb0 = cta_x * 4
    ld.global.nc.u32 %r45, [%rd25 + 84];
    ld.global.nc.u32 %r40, [%rd25 + 88];

    setp.eq.u32 %p0, %r40, 0;
    setp.eq.u32 %p1, %r0, 0;
    setp.ge.u32 %p2, %r14, %r1;
    or.pred %p0, %p0, %p1;
    or.pred %p0, %p0, %p2;
    @%p0 bra L_{tag}_EX;

{select_ptrs}
    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;

    mov.u32 %r48, %tid.x;
    shr.u32 %r49, %r48, 5;          // wid = q in 0..7
    and.b32 %r4,  %r48, 31;         // lane in 0..31
    and.b32 %r11, %r4,  3;          // k-group 0..3
    shr.u32 %r5,  %r4,  3; shl.b32 %r5, %r5, 1;
    shr.u32 %r12, %r4,  2; and.b32 %r12, %r12, 1;
    add.u32 %r52, %r5,  %r12;       // c_lo in 0..7
    setp.eq.u32 %p_st, %r11, 0;
    setp.eq.u32 %p_l0, %r4, 0;
    setp.lt.u32 %p1, %r49, 4;       // warps 0..3 reduce sub_nb 0..3 in parallel!
    and.pred %p_wst, %p1, %p_st;

    shl.b32 %r37, %r11, 1;
    add.u32 %r38, %r37, 1;
    add.u32 %r53, %r37, 8;
    add.u32 %r54, %r37, 9;
    add.u32 %r55, %r37, 16;
    add.u32 %r17, %r38, 16;
    add.u32 %r18, %r53, 16;
    add.u32 %r35, %r54, 16;

    shr.u32 %r50, %r0, 4;
    mul.lo.u32 %r51, %r49, %r50;

    shr.u32 %r7,  %r2, 1;           // words = packed_u16 / 2 (16..32)
    shr.u32 %r36, %r7, 2;           // words_v4 (4..8)
    shl.b32 %r36, %r36, 2;          // 4 * words_v4 (16..32 <= 32!)
    shr.u32 %r8,  %r2, 4;
    and.b32 %r15, %r2, 8;
    setp.ne.u32 %p4, %r15, 0;
    add.u32 %r9,  %r8, 1;
    selp.u32 %r9, %r9, %r8, %p4;
    mov.u32 %r39, 0;

    // tile_bytes = words * 4 (%rd36), 3 * tile_bytes (%rd37)
    cvt.u64.u32 %rd36, %r7; shl.b64 %rd36, %rd36, 2;
    mul.lo.u64 %rd37, %rd36, 3;

    // Per-warp s_tile base = wid * 512 B
    shl.b32 %r10, %r49, 9;
    mov.u64 %rd3, s_tile;
    cvt.u64.u32 %rd4, %r10;
    add.u64 %rd3, %rd3, %rd4;
{plan_g8}
    setp.lt.u32 %p_tload, %r4, %r36;
    cvt.u64.u32 %rd4, %r4; shl.b64 %rd4, %rd4, 4;
    add.u64 %rd8, %rd3, %rd4;

    mul.wide.u32 %rd7, %r1, %r2; shl.b64 %rd7, %rd7, 1;
    mul.wide.u32 %rd5, %r14, %r2; shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5; add.u64 %rd5, %rd5, %rd4;
    shl.b32 %r10, %r51, 1;
    cvt.u64.u32 %rd4, %r10; mul.lo.u64 %rd4, %rd4, %rd7;
    add.u64 %rd5, %rd5, %rd4;

    cvt.u64.u32 %rd4, %r51; shl.b64 %rd4, %rd4, 5;
    cvt.u64.u32 %rd13, %r4;
    add.u64 %rd32, %rd1, %rd4; add.u64 %rd32, %rd32, %rd13;
    cvt.u64.u32 %rd4, %r0; shl.b64 %rd4, %rd4, 4;
    add.u64 %rd33, %rd32, %rd4;
    shl.b64 %rd4, %rd4, 1;
    add.u64 %rd34, %rd1, %rd4;
    cvt.u64.u32 %rd4, %r51; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd34, %rd34, %rd4;
    cvt.u64.u32 %rd4, %r0; shl.b64 %rd4, %rd4, 1;
    add.u64 %rd35, %rd34, %rd4;

    mov.f32 %a0, 0.0; mov.f32 %a1, 0.0; mov.f32 %a2, 0.0; mov.f32 %a3, 0.0;
    mov.f32 %a4, 0.0; mov.f32 %a5, 0.0; mov.f32 %a6, 0.0; mov.f32 %a7, 0.0;
    mov.f32 %xs0, 0.0;
    mov.u32 %r13, 0;
    @%p_tload ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_{tag}_KB:
    mov.s32 %ia0, 0; mov.s32 %ia1, 0; mov.s32 %ia2, 0; mov.s32 %ia3, 0;
    mov.s32 %ia4, 0; mov.s32 %ia5, 0; mov.s32 %ia6, 0; mov.s32 %ia7, 0;
    ld.global.nc.s8 %qh0, [%rd32];
    ld.global.nc.s8 %ql0, [%rd33];
    shl.b32 %qt0, %qh0, 7; add.s32 %qt0, %qt0, %ql0;
    bar.warp.sync 0xffffffff;
    @%p_tload st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;
    add.u64 %rd5, %rd5, %rd7;
    @%p_tload ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];
    shfl.sync.idx.b32 %qx0, %qt0, %r37, 0x1f, 0xffffffff;
    shfl.sync.idx.b32 %qx1, %qt0, %r38, 0x1f, 0xffffffff;
    shfl.sync.idx.b32 %qx2, %qt0, %r53, 0x1f, 0xffffffff;
    shfl.sync.idx.b32 %qx3, %qt0, %r54, 0x1f, 0xffffffff;
{steps_4}    bar.warp.sync 0xffffffff;
    @%p_tload st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;
    ld.global.nc.f32 %fsc, [%rd34];
    ld.global.nc.f32 %fqs, [%rd35];
    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p_more, %r13, %r50;
    @!%p_more bra L_{tag}_C1;
    add.u64 %rd5, %rd5, %rd7;
    @%p_tload ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];
L_{tag}_C1:
    shfl.sync.idx.b32 %qx0, %qt0, %r55, 0x1f, 0xffffffff;
    shfl.sync.idx.b32 %qx1, %qt0, %r17, 0x1f, 0xffffffff;
    shfl.sync.idx.b32 %qx2, %qt0, %r18, 0x1f, 0xffffffff;
    shfl.sync.idx.b32 %qx3, %qt0, %r35, 0x1f, 0xffffffff;
{steps_4}{red_4}    fma.rn.f32 %xs0, %fqs, %fsc, %xs0;
    add.u64 %rd32, %rd32, 32;
    add.u64 %rd33, %rd33, 32;
    add.u64 %rd34, %rd34, 4;
    add.u64 %rd35, %rd35, 4;
    @%p_more bra L_{tag}_KB;

    mov.u64 %rd30, s_xsum;
    cvt.u64.u32 %rd4, %r49; shl.b64 %rd4, %rd4, 2; add.u64 %rd30, %rd30, %rd4;
    @%p_l0 st.shared.f32 [%rd30], %xs0;

    shl.b32 %r10, %r49, 6;
    shl.b32 %r16, %r52, 2;
    add.u32 %r10, %r10, %r16;
    mov.u64 %rd31, s_red;
    cvt.u64.u32 %rd4, %r10; add.u64 %rd31, %rd31, %rd4;
    @%p_st st.shared.f32 [%rd31 +    0], %a0; @%p_st st.shared.f32 [%rd31 +   32], %a1;
    @%p_st st.shared.f32 [%rd31 +  512], %a2; @%p_st st.shared.f32 [%rd31 +  544], %a3;
    @%p_st st.shared.f32 [%rd31 + 1024], %a4; @%p_st st.shared.f32 [%rd31 + 1056], %a5;
    @%p_st st.shared.f32 [%rd31 + 1536], %a6; @%p_st st.shared.f32 [%rd31 + 1568], %a7;
    bar.sync 0;

    @!%p_wst bra L_{tag}_EX;
    mov.u64 %rd30, s_xsum;
    mov.f32 %fxb, 0.0;
    ld.shared.f32 %fv, [%rd30 +  0]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd30 +  4]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd30 +  8]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd30 + 12]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd30 + 16]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd30 + 20]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd30 + 24]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd30 + 28]; add.rn.f32 %fxb, %fxb, %fv;
    mul.rn.f32 %fxb, %fxb, {c0_hex};

    // Warp `wid` (0..3) reduces sub_nb = wid from `s_red + wid*512 + c_lo*4`!
    shl.b32 %r10, %r49, 9;
    add.u32 %r10, %r10, %r16;
    mov.u64 %rd31, s_red; cvt.u64.u32 %rd4, %r10; add.u64 %rd31, %rd31, %rd4;
    mov.f32 %fr0, 0.0;
    ld.shared.f32 %fv, [%rd31 +   0]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd31 +  64]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd31 + 128]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd31 + 192]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd31 + 256]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd31 + 320]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd31 + 384]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd31 + 448]; add.rn.f32 %fr0, %fr0, %fv;
    fma.rn.f32 %fr0, %fr0, {kinv_hex}, %fxb;

    mov.f32 %fr1, 0.0;
    ld.shared.f32 %fv, [%rd31 +  32]; add.rn.f32 %fr1, %fr1, %fv;
    ld.shared.f32 %fv, [%rd31 +  96]; add.rn.f32 %fr1, %fr1, %fv;
    ld.shared.f32 %fv, [%rd31 + 160]; add.rn.f32 %fr1, %fr1, %fv;
    ld.shared.f32 %fv, [%rd31 + 224]; add.rn.f32 %fr1, %fr1, %fv;
    ld.shared.f32 %fv, [%rd31 + 288]; add.rn.f32 %fr1, %fr1, %fv;
    ld.shared.f32 %fv, [%rd31 + 352]; add.rn.f32 %fr1, %fr1, %fv;
    ld.shared.f32 %fv, [%rd31 + 416]; add.rn.f32 %fr1, %fr1, %fv;
    ld.shared.f32 %fv, [%rd31 + 480]; add.rn.f32 %fr1, %fr1, %fv;
    fma.rn.f32 %fr1, %fr1, {kinv_hex}, %fxb;

    add.u32 %r10, %r14, %r49;       // nb = nb0 + wid
    shl.b32 %r10, %r10, 4;
    add.u32 %r10, %r10, %r52;       // nb*16 + c_lo
    cvt.u64.u32 %rd20, %r10; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd2, %rd20;
    st.global.f32 [%rd20 +  0], %fr0;
    st.global.f32 [%rd20 + 32], %fr1;
L_{tag}_EX:
    ret;
}}
"#,
        name = name,
        params = params,
        tag = tag,
        select_ptrs = select_ptrs,
        plan_g8 = plan_g8,
        steps_4 = steps_4,
        red_4 = red_4,
        c0_hex = c0_hex,
        kinv_hex = kinv_hex,
    )
}

/// Emit 8-warp K-split-8 `ED8R_4NB` (`M = 2..=8`, 4 contiguous `nb` tiles per CTA, `bpw <= 4.0`, `n_blocks % 4 == 0`).
/// Double-buffered `s_tile[2048]` (`8 KiB`) holds both `kh = 0` & `kh = 1` for all 4 contiguous `nb`s,
/// loaded in 1 coalesced `256/320/384/448/512 B` warp burst per `kh`, reusing `bh0/bh1/bl0/bl1/sc0/sc1` 4x!
/// Exact `0-ULP` bit-for-bit identical to `ED8R` and CPU AVX-512 VNNI!
fn emit_exact_ed8_reg_4nb_kernel(dual: bool) -> String {
    let k_inv: f32 = f32::from_bits(0x3BDD_C000);
    let k_bias: f32 = f32::from_bits(0xC126_2000);
    let c0: f32 = 1024.0f32 * k_inv + k_bias;
    let kinv_hex = format!("0f{:08X}", k_inv.to_bits());
    let c0_hex = format!("0f{:08X}", c0.to_bits());
    let (name, tag, params, select_ptrs) = if dual {
        (
            "dsv41_exl3_exact_dual_m8_reg_4nb_grouped_f32",
            "ED8R4",
            r#"    .param .u64 p_desc,
    .param .u64 p_x0_base,
    .param .u64 p_x1_base,
    .param .u64 p_y0_base,
    .param .u64 p_y1_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks"#,
            r#"    mov.u32 %r41, %ctaid.y;
    setp.eq.u32 %p0, %r41, 0;
    ld.global.nc.u64 %rd22, [%rd25 +  0]; ld.global.nc.u64 %rd23, [%rd25 + 24]; selp.u64 %rd0, %rd22, %rd23, %p0;
    ld.global.nc.u32 %r42,  [%rd25 + 72]; ld.global.nc.u32 %r43,  [%rd25 + 76]; selp.u32 %r2,  %r42,  %r43,  %p0;
    ld.param.u64 %rd22, [p_x0_base]; ld.param.u64 %rd23, [p_x1_base]; selp.u64 %rd1, %rd22, %rd23, %p0;
    ld.param.u64 %rd22, [p_y0_base]; ld.param.u64 %rd23, [p_y1_base]; selp.u64 %rd2, %rd22, %rd23, %p0;"#,
        )
    } else {
        (
            "dsv41_exl3_exact_m8_reg_4nb_grouped_f32",
            "ES8R4",
            r#"    .param .u64 p_desc,
    .param .u64 p_x_base,
    .param .u64 p_y_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks"#,
            r#"    ld.global.nc.u64 %rd0, [%rd25 + 48];
    ld.global.nc.u32 %r2,  [%rd25 + 80];
    ld.param.u64 %rd1, [p_x_base];
    ld.param.u64 %rd2, [p_y_base];"#,
        )
    };
    let plan_g8 = emit_lane_bit_plan_half("%r4", "%r33", "%rd10", "%rd11", "%rd12");
    let dec_kh0 = emit_exact_g8_to_imma_a("%rd10", "%rd11", "%rd12", "%r33", "%ah0", "%al0", "%ah1", "%al1");
    let dec_kh1 = emit_exact_g8_to_imma_a("%rd28", "%rd29", "%rd30", "%r33", "%ah2", "%al2", "%ah3", "%al3");
    let mut mma_4nb = String::with_capacity(8192);
    for s in 0..4usize {
        let a0 = s * 4;
        let a1 = a0 + 1;
        let a2 = a0 + 2;
        let a3 = a0 + 3;
        mma_4nb.push_str(&dec_kh0);
        mma_4nb.push_str(&dec_kh1);
        mma_4nb.push_str(&format!(
            "    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%d0, %d1, %d2, %d3}}, {{%ah0, %ah1, %ah2, %ah3}}, {{%bh0, %bh1}}, {{%z0, %z0, %z0, %z0}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%e0, %e1, %e2, %e3}}, {{%ah0, %ah1, %ah2, %ah3}}, {{%bl0, %bl1}}, {{%z0, %z0, %z0, %z0}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%e0, %e1, %e2, %e3}}, {{%al0, %al1, %al2, %al3}}, {{%bh0, %bh1}}, {{%e0, %e1, %e2, %e3}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%f0, %f1, %f2, %f3}}, {{%al0, %al1, %al2, %al3}}, {{%bl0, %bl1}}, {{%z0, %z0, %z0, %z0}};\n\
             \x20   shl.b32 %d0, %d0, 14; shl.b32 %e0, %e0, 7; add.s32 %d0, %d0, %e0; add.s32 %d0, %d0, %f0; cvt.rn.f32.s32 %fv, %d0; fma.rn.f32 %a{a0}, %fv, %sc0, %a{a0};\n\
             \x20   shl.b32 %d1, %d1, 14; shl.b32 %e1, %e1, 7; add.s32 %d1, %d1, %e1; add.s32 %d1, %d1, %f1; cvt.rn.f32.s32 %fv, %d1; fma.rn.f32 %a{a1}, %fv, %sc1, %a{a1};\n\
             \x20   shl.b32 %d2, %d2, 14; shl.b32 %e2, %e2, 7; add.s32 %d2, %d2, %e2; add.s32 %d2, %d2, %f2; cvt.rn.f32.s32 %fv, %d2; fma.rn.f32 %a{a2}, %fv, %sc0, %a{a2};\n\
             \x20   shl.b32 %d3, %d3, 14; shl.b32 %e3, %e3, 7; add.s32 %d3, %d3, %e3; add.s32 %d3, %d3, %f3; cvt.rn.f32.s32 %fv, %d3; fma.rn.f32 %a{a3}, %fv, %sc1, %a{a3};\n"
        ));
        if s < 3 {
            mma_4nb.push_str(
                "    add.u64 %rd10, %rd10, %rd38; add.u64 %rd11, %rd11, %rd38; add.u64 %rd12, %rd12, %rd38;\n\
                 \x20   add.u64 %rd28, %rd28, %rd38; add.u64 %rd29, %rd29, %rd38; add.u64 %rd30, %rd30, %rd38;\n"
            );
        } else {
            mma_4nb.push_str(
                "    sub.u64 %rd10, %rd10, %rd39; sub.u64 %rd11, %rd11, %rd39; sub.u64 %rd12, %rd12, %rd39;\n\
                 \x20   sub.u64 %rd28, %rd28, %rd39; sub.u64 %rd29, %rd29, %rd39; sub.u64 %rd30, %rd30, %rd39;\n"
            );
        }
    }

    format!(
        r#".visible .entry {name}(
{params}
)
.maxntid 256, 1, 1
{{
    .shared .align 16 .u32 s_tile[2048];
    .shared .align 16 .f32 s_red[4096];
    .shared .align 16 .f32 s_xsum[64];
    .reg .pred %p<6>;
    .reg .pred %p_tload, %p_more, %p_mb, %p_m0, %p_m1, %p_x0, %p_x0m0, %p_x0m1;
    .reg .u32 %r<56>;
    .reg .u32 %pf<4>;
    .reg .u32 %wh0, %wl0, %t<4>;
    .reg .u32 %ah<4>, %al<4>, %bh<2>, %bl<2>;
    .reg .s32 %d<4>, %e<4>, %f<4>, %z0;
    .reg .f32 %a<16>;
    .reg .f32 %xs0, %xs1, %sc0, %sc1, %fqs0, %fqs1, %fv, %fxb, %fr0;
    .reg .u64 %rd<40>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;
    cvt.u64.u32 %rd25, %r44; shl.b64 %rd25, %rd25, 7; add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    mov.u32 %r14, %ctaid.x; shl.b32 %r14, %r14, 2;  // nb0 = cta_x * 4
    ld.global.nc.u32 %r45, [%rd25 + 84];
    ld.global.nc.u32 %r40, [%rd25 + 88];

    setp.eq.u32 %p0, %r40, 0;
    setp.eq.u32 %p1, %r0, 0;
    setp.ge.u32 %p2, %r14, %r1;
    or.pred %p0, %p0, %p1;
    or.pred %p0, %p0, %p2;
    @%p0 bra L_{tag}_EX;

{select_ptrs}
    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;

    mov.u32 %r48, %tid.x;
    shr.u32 %r49, %r48, 5;          // wid = q in 0..7
    and.b32 %r4,  %r48, 31;         // lane in 0..31
    shr.u32 %r51, %r4,  2;          // gid = lane >> 2 (0..7)
    and.b32 %r52, %r4,  3;          // tidg = lane & 3 (0..3)

    shl.b32 %r37, %r52, 1;          // m0 = tidg * 2
    add.u32 %r38, %r37, 1;          // m1 = tidg * 2 + 1
    setp.lt.u32 %p_mb, %r51, %r40;
    setp.lt.u32 %p_m0, %r37, %r40;
    setp.lt.u32 %p_m1, %r38, %r40;
    setp.eq.u32 %p_x0, %r51, 0;
    and.pred %p_x0m0, %p_x0, %p_m0;
    and.pred %p_x0m1, %p_x0, %p_m1;

    shr.u32 %r50, %r0, 4;
    mul.lo.u32 %r53, %r49, %r50;

    shr.u32 %r7,  %r2, 1;
    shr.u32 %r36, %r7, 2;
    shl.b32 %r36, %r36, 2;          // 4 * words_v4 (16..32)
    shr.u32 %r8,  %r2, 4;
    and.b32 %r15, %r2, 8;
    setp.ne.u32 %p4, %r15, 0;
    add.u32 %r9,  %r8, 1;
    selp.u32 %r9, %r9, %r8, %p4;
    mov.u32 %r39, 0;

    cvt.u64.u32 %rd38, %r7; shl.b64 %rd38, %rd38, 2; // tile_bytes
    mul.lo.u64 %rd39, %rd38, 3;                       // 3 * tile_bytes

    // Per-warp s_tile base = wid * 1024 B (kh0 at +0, kh1 at +512)
    shl.b32 %r10, %r49, 10;
    mov.u64 %rd3, s_tile;
    cvt.u64.u32 %rd4, %r10;
    add.u64 %rd3, %rd3, %rd4;
{plan_g8}
    add.u64 %rd28, %rd10, 512;
    add.u64 %rd29, %rd11, 512;
    add.u64 %rd30, %rd12, 512;

    setp.lt.u32 %p_tload, %r4, %r36;
    cvt.u64.u32 %rd4, %r4; shl.b64 %rd4, %rd4, 4;
    add.u64 %rd8, %rd3, %rd4;

    mul.wide.u32 %rd7, %r1, %r2; shl.b64 %rd7, %rd7, 1;
    mul.wide.u32 %rd5, %r14, %r2; shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5; add.u64 %rd5, %rd5, %rd4;
    shl.b32 %r10, %r53, 1;
    cvt.u64.u32 %rd4, %r10; mul.lo.u64 %rd4, %rd4, %rd7;
    add.u64 %rd5, %rd5, %rd4;

    cvt.u64.u32 %rd20, %r51; mul.lo.u64 %rd20, %rd20, %rd16;
    add.u64 %rd20, %rd1, %rd20;
    cvt.u64.u32 %rd21, %r53; shl.b64 %rd21, %rd21, 5;
    cvt.u64.u32 %rd4,  %r37;
    add.u64 %rd26, %rd20, %rd21; add.u64 %rd26, %rd26, %rd4;
    cvt.u64.u32 %rd22, %r0; shl.b64 %rd22, %rd22, 4;
    add.u64 %rd27, %rd26, %rd22;

    cvt.u64.u32 %rd20, %r37; mul.lo.u64 %rd20, %rd20, %rd16;
    add.u64 %rd20, %rd1, %rd20;
    shl.b64 %rd22, %rd22, 1;
    cvt.u64.u32 %rd4, %r53; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd34, %rd20, %rd22; add.u64 %rd34, %rd34, %rd4;
    cvt.u64.u32 %rd4, %r0; shl.b64 %rd4, %rd4, 1;
    add.u64 %rd35, %rd34, %rd4;
    add.u64 %rd36, %rd34, %rd16;
    add.u64 %rd37, %rd35, %rd16;

    mov.s32 %z0, 0;
    mov.f32 %a0, 0.0;  mov.f32 %a1, 0.0;  mov.f32 %a2, 0.0;  mov.f32 %a3, 0.0;
    mov.f32 %a4, 0.0;  mov.f32 %a5, 0.0;  mov.f32 %a6, 0.0;  mov.f32 %a7, 0.0;
    mov.f32 %a8, 0.0;  mov.f32 %a9, 0.0;  mov.f32 %a10, 0.0; mov.f32 %a11, 0.0;
    mov.f32 %a12, 0.0; mov.f32 %a13, 0.0; mov.f32 %a14, 0.0; mov.f32 %a15, 0.0;
    mov.f32 %xs0, 0.0; mov.f32 %xs1, 0.0;
    mov.u32 %r13, 0;
    @%p_tload ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_{tag}_KB:
    mov.u32 %t0, 0; mov.u32 %t1, 0; mov.u32 %t2, 0; mov.u32 %t3, 0;
    @%p_mb ld.global.nc.u16 %t0, [%rd26 +  0];
    @%p_mb ld.global.nc.u16 %t1, [%rd26 +  8];
    @%p_mb ld.global.nc.u16 %t2, [%rd26 + 16];
    @%p_mb ld.global.nc.u16 %t3, [%rd26 + 24];
    mov.f32 %sc0, 0.0; mov.f32 %sc1, 0.0;
    @%p_m0 ld.global.nc.f32 %sc0, [%rd34];
    @%p_m1 ld.global.nc.f32 %sc1, [%rd36];
    @%p_x0m0 ld.global.nc.f32 %fqs0, [%rd35];
    @%p_x0m1 ld.global.nc.f32 %fqs1, [%rd37];
    bar.warp.sync 0xffffffff;
    @%p_tload st.shared.v4.u32 [%rd8 + 0], {{%pf0, %pf1, %pf2, %pf3}};
    add.u64 %rd5, %rd5, %rd7;
    @%p_tload ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];
    shl.b32 %bh0, %t1, 16; or.b32 %bh0, %bh0, %t0;
    shl.b32 %bh1, %t3, 16; or.b32 %bh1, %bh1, %t2;
    mov.u32 %t0, 0; mov.u32 %t1, 0; mov.u32 %t2, 0; mov.u32 %t3, 0;
    @%p_mb ld.global.nc.u16 %t0, [%rd27 +  0];
    @%p_mb ld.global.nc.u16 %t1, [%rd27 +  8];
    @%p_mb ld.global.nc.u16 %t2, [%rd27 + 16];
    @%p_mb ld.global.nc.u16 %t3, [%rd27 + 24];
    @%p_tload st.shared.v4.u32 [%rd8 + 512], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;
    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p_more, %r13, %r50;
    @!%p_more bra L_{tag}_C1;
    add.u64 %rd5, %rd5, %rd7;
    @%p_tload ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];
L_{tag}_C1:
    shl.b32 %bl0, %t1, 16; or.b32 %bl0, %bl0, %t0;
    shl.b32 %bl1, %t3, 16; or.b32 %bl1, %bl1, %t2;
    @%p_x0m0 fma.rn.f32 %xs0, %fqs0, %sc0, %xs0;
    @%p_x0m1 fma.rn.f32 %xs1, %fqs1, %sc1, %xs1;
{mma_4nb}    add.u64 %rd26, %rd26, 32;
    add.u64 %rd27, %rd27, 32;
    add.u64 %rd34, %rd34, 4;
    add.u64 %rd35, %rd35, 4;
    add.u64 %rd36, %rd36, 4;
    add.u64 %rd37, %rd37, 4;
    @%p_more bra L_{tag}_KB;

    // Store per-warp `s_red[sub_nb][wid][col][m]` (`sub*4096 + wid*512 + gid*32 + tidg*8`)
    shl.b32 %r10, %r49, 9;
    shl.b32 %r17, %r51, 5;
    shl.b32 %r35, %r52, 3;
    add.u32 %r10, %r10, %r17;
    add.u32 %r10, %r10, %r35;
    mov.u64 %rd20, s_red; cvt.u64.u32 %rd4, %r10; add.u64 %rd20, %rd20, %rd4;
    st.shared.v2.f32 [%rd20 +     0], {{%a0,  %a1}};  st.shared.v2.f32 [%rd20 +   256], {{%a2,  %a3}};
    st.shared.v2.f32 [%rd20 +  4096], {{%a4,  %a5}};  st.shared.v2.f32 [%rd20 +  4352], {{%a6,  %a7}};
    st.shared.v2.f32 [%rd20 +  8192], {{%a8,  %a9}};  st.shared.v2.f32 [%rd20 +  8448], {{%a10, %a11}};
    st.shared.v2.f32 [%rd20 + 12288], {{%a12, %a13}}; st.shared.v2.f32 [%rd20 + 12544], {{%a14, %a15}};

    shl.b32 %r10, %r49, 5;
    add.u32 %r10, %r10, %r35;
    mov.u64 %rd21, s_xsum; cvt.u64.u32 %rd4, %r10; add.u64 %rd21, %rd21, %rd4;
    @%p_x0 st.shared.v2.f32 [%rd21], {{%xs0, %xs1}};
    bar.sync 0;

    // All 256 threads reduce 4 sub_nb x 8 m x 16 cols (2 m-rows per thread!) in exact q=0..7 order!
    shr.u32 %r37, %r48, 6;          // sub_nb in 0..3
    shr.u32 %r35, %r48, 4; and.b32 %r35, %r35, 3; // m_lo in 0..3
    and.b32 %r36, %r48, 15;         // c_out in 0..15

    // Pass 0: m_out = m_lo (0..3)
    setp.ge.u32 %p1, %r35, %r40;
    @%p1 bra L_{tag}_EX;
    mov.u64 %rd21, s_xsum; cvt.u64.u32 %rd4, %r35; shl.b64 %rd4, %rd4, 2; add.u64 %rd21, %rd21, %rd4;
    mov.f32 %fxb, 0.0;
    ld.shared.f32 %fv, [%rd21 +   0]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd21 +  32]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd21 +  64]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd21 +  96]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd21 + 128]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd21 + 160]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd21 + 192]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd21 + 224]; add.rn.f32 %fxb, %fxb, %fv;
    mul.rn.f32 %fxb, %fxb, {c0_hex};

    shl.b32 %r10, %r37, 12;         // sub_nb * 4096 B
    shl.b32 %r17, %r36, 5;          // c_out * 32 B
    add.u32 %r10, %r10, %r17;
    shl.b32 %r17, %r35, 2;          // m_lo * 4 B
    add.u32 %r10, %r10, %r17;
    mov.u64 %rd20, s_red; cvt.u64.u32 %rd4, %r10; add.u64 %rd20, %rd20, %rd4;
    mov.f32 %fr0, 0.0;
    ld.shared.f32 %fv, [%rd20 +    0]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd20 +  512]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd20 + 1024]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd20 + 1536]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd20 + 2048]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd20 + 2560]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd20 + 3072]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd20 + 3584]; add.rn.f32 %fr0, %fr0, %fv;
    fma.rn.f32 %fr0, %fr0, {kinv_hex}, %fxb;

    add.u32 %r10, %r14, %r37;
    shl.b32 %r10, %r10, 4; add.u32 %r10, %r10, %r36;
    cvt.u64.u32 %rd4, %r10; shl.b64 %rd4, %rd4, 2;
    cvt.u64.u32 %rd22, %r35; mul.lo.u64 %rd22, %rd22, %rd17;
    add.u64 %rd22, %rd22, %rd4; add.u64 %rd22, %rd2, %rd22;
    st.global.f32 [%rd22], %fr0;

    // Pass 1: m_out = m_lo + 4 (4..7)
    add.u32 %r35, %r35, 4;
    setp.ge.u32 %p1, %r35, %r40;
    @%p1 bra L_{tag}_EX;
    add.u64 %rd21, %rd21, 16;
    mov.f32 %fxb, 0.0;
    ld.shared.f32 %fv, [%rd21 +   0]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd21 +  32]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd21 +  64]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd21 +  96]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd21 + 128]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd21 + 160]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd21 + 192]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd21 + 224]; add.rn.f32 %fxb, %fxb, %fv;
    mul.rn.f32 %fxb, %fxb, {c0_hex};

    add.u64 %rd20, %rd20, 16;
    mov.f32 %fr0, 0.0;
    ld.shared.f32 %fv, [%rd20 +    0]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd20 +  512]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd20 + 1024]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd20 + 1536]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd20 + 2048]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd20 + 2560]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd20 + 3072]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd20 + 3584]; add.rn.f32 %fr0, %fr0, %fv;
    fma.rn.f32 %fr0, %fr0, {kinv_hex}, %fxb;

    shl.b64 %rd4, %rd17, 2;
    add.u64 %rd22, %rd22, %rd4;
    st.global.f32 [%rd22], %fr0;
L_{tag}_EX:
    ret;
}}
"#,
        name = name,
        params = params,
        tag = tag,
        select_ptrs = select_ptrs,
        plan_g8 = plan_g8,
        mma_4nb = mma_4nb,
        c0_hex = c0_hex,
        kinv_hex = kinv_hex,
    )
}

/// Emit 8-warp K-split-8 `IMMA.16832` (`block = 256`, `M = 1..=16`, ZERO inner `bar.sync 0`, exact `EXACT-I14`!)
/// OR 8-warp `IMMA.16832` (`block = 256`, `M = 17..=64`, 4 N-tiles x 64 rows, exact `EXACT-I14` K-split-8!).
fn emit_exact_matmul_kernel(dual: bool, m32: bool) -> String {
    let k_inv: f32 = f32::from_bits(0x3BDD_C000);
    let k_bias: f32 = f32::from_bits(0xC126_2000);
    let c0: f32 = 1024.0f32 * k_inv + k_bias;
    let kinv_hex = format!("0f{:08X}", k_inv.to_bits());
    let c0_hex = format!("0f{:08X}", c0.to_bits());
    let xsum_stride = if dual { 8u32 } else { 4u32 };

    let (name, tag) = match (dual, m32) {
        (true, false) => ("dsv41_exl3_exact_dual_grouped_f32", "ED16"),
        (false, false) => ("dsv41_exl3_exact_grouped_f32", "ES16"),
        (true, true) => ("dsv41_exl3_exact_dual_m32_grouped_f32", "ED32"),
        (false, true) => ("dsv41_exl3_exact_m32_grouped_f32", "ES32"),
    };

    let plan_a = emit_lane_bit_plan_half("%r37", "%r33", "%rd10", "%rd11", "%rd12");
    let plan_b = emit_lane_bit_plan_half("%r38", "%r34", "%rd13", "%rd14", "%rd15");

    if !m32 {
        // 8-warp K-split-8 `IMMA.16832` (`block = 256`, 1 N-tile = 16 cols x up to 16 rows, ZERO inner bar.sync 0!).
        // Each warp `q = wid in 0..7` owns one exact K-split-8 slice (`b_q = k_blocks/16` blocks of K=32),
        // decodes 2x(16x16) EXL3 tiles into per-warp `s_whi/s_wlo`, loads A directly from L2-resident packed
        // `EXACT-I14` global rows, executes 2x4-pass `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`,
        // and finishes with 1 `bar.sync 0` + exact sequential `q = 0+1+...+7` reduction (0-ULP == EM1 == CPU VNNI!).
        let (params, select_ptrs) = if dual {
            (
                r#"    .param .u64 p_desc,
    .param .u64 p_x0_base,
    .param .u64 p_x1_base,
    .param .u64 p_y0_base,
    .param .u64 p_y1_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks"#,
                r#"    mov.u32 %r41, %ctaid.y;
    setp.eq.u32 %p0, %r41, 0;
    ld.global.nc.u64 %rd22, [%rd25 +  0]; ld.global.nc.u64 %rd23, [%rd25 + 24]; selp.u64 %rd0, %rd22, %rd23, %p0;
    ld.global.nc.u32 %r42,  [%rd25 + 72]; ld.global.nc.u32 %r43,  [%rd25 + 76]; selp.u32 %r2,  %r42,  %r43,  %p0;
    ld.param.u64 %rd22, [p_x0_base]; ld.param.u64 %rd23, [p_x1_base]; selp.u64 %rd1, %rd22, %rd23, %p0;
    ld.param.u64 %rd22, [p_y0_base]; ld.param.u64 %rd23, [p_y1_base]; selp.u64 %rd2, %rd22, %rd23, %p0;"#,
            )
        } else {
            (
                r#"    .param .u64 p_desc,
    .param .u64 p_x_base,
    .param .u64 p_y_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks"#,
                r#"    ld.global.nc.u64 %rd0, [%rd25 + 48];
    ld.global.nc.u32 %r2,  [%rd25 + 80];
    ld.param.u64 %rd1, [p_x_base];
    ld.param.u64 %rd2, [p_y_base];"#,
            )
        };

        let dec_a0 = emit_imma_decode_4w_to_sw("%rd10", "%rd11", "%rd12", "%r33", 0, 8);
        let dec_b0 = emit_imma_decode_4w_to_sw("%rd13", "%rd14", "%rd15", "%r34", 4, 12);
        let dec_a1 = emit_imma_decode_4w_to_sw("%rd10", "%rd11", "%rd12", "%r33", 16, 24);
        let dec_b1 = emit_imma_decode_4w_to_sw("%rd13", "%rd14", "%rd15", "%r34", 20, 28);

        let mut imma_2nt = String::with_capacity(2048);
        for nt in 0..2usize {
            let boff0 = nt * 8 * 36;
            let boff1 = boff0 + 16;
            let a0 = nt * 4;
            let a1 = a0 + 1;
            let a2 = a0 + 2;
            let a3 = a0 + 3;
            imma_2nt.push_str(&format!(
                r#"    ld.shared.u32 %bh0, [%rd30 + {boff0}];
    ld.shared.u32 %bh1, [%rd30 + {boff1}];
    ld.shared.u32 %bl0, [%rd31 + {boff0}];
    ld.shared.u32 %bl1, [%rd31 + {boff1}];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%d0, %d1, %d2, %d3}}, {{%ah0, %ah1, %ah2, %ah3}}, {{%bh0, %bh1}}, {{%z0, %z0, %z0, %z0}};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%e0, %e1, %e2, %e3}}, {{%ah0, %ah1, %ah2, %ah3}}, {{%bl0, %bl1}}, {{%z0, %z0, %z0, %z0}};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%e0, %e1, %e2, %e3}}, {{%al0, %al1, %al2, %al3}}, {{%bh0, %bh1}}, {{%e0, %e1, %e2, %e3}};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%f0, %f1, %f2, %f3}}, {{%al0, %al1, %al2, %al3}}, {{%bl0, %bl1}}, {{%z0, %z0, %z0, %z0}};
    shl.b32 %d0, %d0, 14; shl.b32 %e0, %e0, 7; add.s32 %d0, %d0, %e0; add.s32 %d0, %d0, %f0; cvt.rn.f32.s32 %fv, %d0; @%p_r0 fma.rn.f32 %a{a0}, %fv, %sc0, %a{a0};
    shl.b32 %d1, %d1, 14; shl.b32 %e1, %e1, 7; add.s32 %d1, %d1, %e1; add.s32 %d1, %d1, %f1; cvt.rn.f32.s32 %fv, %d1; @%p_r0 fma.rn.f32 %a{a1}, %fv, %sc0, %a{a1};
    shl.b32 %d2, %d2, 14; shl.b32 %e2, %e2, 7; add.s32 %d2, %d2, %e2; add.s32 %d2, %d2, %f2; cvt.rn.f32.s32 %fv, %d2; @%p_r1 fma.rn.f32 %a{a2}, %fv, %sc1, %a{a2};
    shl.b32 %d3, %d3, 14; shl.b32 %e3, %e3, 7; add.s32 %d3, %d3, %e3; add.s32 %d3, %d3, %f3; cvt.rn.f32.s32 %fv, %d3; @%p_r1 fma.rn.f32 %a{a3}, %fv, %sc1, %a{a3};
"#,
                boff0 = boff0,
                boff1 = boff1,
                a0 = a0,
                a1 = a1,
                a2 = a2,
                a3 = a3,
            ));
        }

        format!(
            r#".visible .entry {name}(
{params}
)
.maxntid 256, 1, 1
{{
    .shared .align 16 .u32 s_tile[384];
    .shared .align 16 .u8  s_whi[4608];
    .shared .align 16 .u8  s_wlo[4608];
    .shared .align 16 .f32 s_red[2048];
    .shared .align 16 .f32 s_xsum[128];
    .reg .pred %p<6>;
    .reg .pred %p_tload, %p_more, %p_r0, %p_r1, %p_t0;
    .reg .u16 %rs<2>;
    .reg .u32 %r<56>;
    .reg .u32 %pf<4>;
    .reg .u32 %wh<2>, %wl<2>;
    .reg .u32 %ah<4>, %al<4>, %bh<2>, %bl<2>;
    .reg .s32 %d<4>, %e<4>, %f<4>, %z0;
    .reg .f32 %a<8>;
    .reg .f32 %xs0, %xs1, %sc0, %sc1, %fqs0, %fqs1, %fv, %fxb, %fr0;
    .reg .u64 %rd<38>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;
    cvt.u64.u32 %rd25, %r44; shl.b64 %rd25, %rd25, 7; add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    mov.u32 %r14, %ctaid.x;
    ld.global.nc.u32 %r45, [%rd25 + 84];
    ld.global.nc.u32 %r40, [%rd25 + 88];

    setp.eq.u32 %p0, %r40, 0;
    setp.eq.u32 %p1, %r0, 0;
    setp.ge.u32 %p2, %r14, %r1;
    or.pred %p0, %p0, %p1;
    or.pred %p0, %p0, %p2;
    @%p0 bra L_{tag}_EX;

{select_ptrs}
    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;

    mov.u32 %r48, %tid.x;
    shr.u32 %r49, %r48, 5;          // wid = q in 0..7
    and.b32 %r4,  %r48, 31;         // lane in 0..31

    // Decode role (per-warp 16x16 tile): r5 = lane>>4, r11 = lane&7, r12 = (lane>>3)&1
    shr.u32 %r5,  %r4, 4;
    and.b32 %r11, %r4, 7;
    shr.u32 %r12, %r4, 3;
    and.b32 %r12, %r12, 1;

    shr.u32 %r7,  %r2, 1;
    shr.u32 %r36, %r7, 2;
    shr.u32 %r8,  %r2, 4;
    and.b32 %r15, %r2, 8;
    setp.ne.u32 %p4, %r15, 0;
    add.u32 %r9,  %r8, 1;
    selp.u32 %r9, %r9, %r8, %p4;

    add.u32 %r39, %r8, %r9;
    shl.b32 %r39, %r39, 1;
    mul.lo.u32 %r39, %r39, %r5;

    mul.lo.u32 %r17, %r49, 192;
    mov.u64 %rd3, s_tile;
    cvt.u64.u32 %rd4, %r17;
    add.u64 %rd3, %rd3, %rd4;

    shl.b32 %r37, %r11, 2;
    or.b32  %r37, %r37, %r12;
    add.u32 %r38, %r37, 2;
{plan_a}{plan_b}
    setp.lt.u32 %p_tload, %r4, %r36;
    cvt.u64.u32 %rd4, %r4; shl.b64 %rd4, %rd4, 4;
    add.u64 %rd8, %rd3, %rd4;

    // b_q = k_blocks / 16, b_start = wid * b_q
    shr.u32 %r50, %r0, 4;
    mul.lo.u32 %r53, %r49, %r50;

    // Trellis global ptr for warp wid starting at kb = 2 * b_start
    mul.wide.u32 %rd7, %r1, %r2; shl.b64 %rd7, %rd7, 1;
    mul.wide.u32 %rd5, %r14, %r2; shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5; add.u64 %rd5, %rd5, %rd4;
    shl.b32 %r10, %r53, 1;
    cvt.u64.u32 %rd4, %r10; mul.lo.u64 %rd4, %rd4, %rd7;
    add.u64 %rd5, %rd5, %rd4;

    // Per-warp s_whi / s_wlo base = wid * 576
    mul.lo.u32 %r17, %r49, 576;
    shl.b32 %r35, %r5, 3;
    add.u32 %r35, %r35, %r11;
    mul.lo.u32 %r35, %r35, 36;
    shl.b32 %r10, %r12, 1;
    add.u32 %r35, %r35, %r10;
    add.u32 %r35, %r35, %r17;
    cvt.u64.u32 %rd4, %r35;
    mov.u64 %rd32, s_whi; add.u64 %rd32, %rd32, %rd4;
    mov.u64 %rd33, s_wlo; add.u64 %rd33, %rd33, %rd4;

    // IMMA compute role: gid = lane >> 2 (0..7), tidg = lane & 3 (0..3)
    shr.u32 %r51, %r4, 2;
    and.b32 %r52, %r4, 3;
    setp.eq.u32 %p_t0, %r52, 0;
    setp.lt.u32 %p_r0, %r51, %r40;
    add.u32 %r35, %r51, 8;
    setp.lt.u32 %p_r1, %r35, %r40;

    // s_whi / s_wlo IMMA read ptrs: wid*576 + gid*36 + tidg*4
    mul.lo.u32 %r35, %r51, 36;
    shl.b32 %r10, %r52, 2;
    add.u32 %r35, %r35, %r10;
    add.u32 %r35, %r35, %r17;
    cvt.u64.u32 %rd4, %r35;
    mov.u64 %rd30, s_whi; add.u64 %rd30, %rd30, %rd4;
    mov.u64 %rd31, s_wlo; add.u64 %rd31, %rd31, %rd4;

    // Packed EXACT-I14 global ptrs for row0 = gid (%rd26/%rd27/%rd34/%rd35) and row1 = gid + 8 (%rd28/%rd29/%rd36/%rd37)
    cvt.u64.u32 %rd20, %r51; mul.lo.u64 %rd20, %rd20, %rd16;
    add.u64 %rd20, %rd1, %rd20;     // row0_base
    cvt.u64.u32 %rd21, %r53; shl.b64 %rd21, %rd21, 5;   // b_start * 32
    cvt.u64.u32 %rd4,  %r52; shl.b64 %rd4,  %rd4,  2;   // tidg * 4
    add.u64 %rd26, %rd20, %rd21; add.u64 %rd26, %rd26, %rd4; // q_hi(row0)
    cvt.u64.u32 %rd22, %r0; shl.b64 %rd22, %rd22, 4;    // K bytes
    add.u64 %rd27, %rd26, %rd22;                        // q_lo(row0)
    shl.b64 %rd23, %rd16, 3;                            // 8 * row_stride
    add.u64 %rd28, %rd26, %rd23;                        // q_hi(row1)
    add.u64 %rd29, %rd27, %rd23;                        // q_lo(row1)

    shl.b64 %rd22, %rd22, 1;                            // 2 * K bytes
    cvt.u64.u32 %rd4, %r53; shl.b64 %rd4, %rd4, 2;      // b_start * 4
    add.u64 %rd34, %rd20, %rd22; add.u64 %rd34, %rd34, %rd4; // scale(row0)
    cvt.u64.u32 %rd4, %r0; shl.b64 %rd4, %rd4, 1;       // K/8 bytes
    add.u64 %rd35, %rd34, %rd4;                         // qsum(row0)
    add.u64 %rd36, %rd34, %rd23;                        // scale(row1)
    add.u64 %rd37, %rd35, %rd23;                        // qsum(row1)

    mov.s32 %z0, 0;
    mov.f32 %a0, 0.0; mov.f32 %a1, 0.0; mov.f32 %a2, 0.0; mov.f32 %a3, 0.0;
    mov.f32 %a4, 0.0; mov.f32 %a5, 0.0; mov.f32 %a6, 0.0; mov.f32 %a7, 0.0;
    mov.f32 %xs0, 0.0; mov.f32 %xs1, 0.0;
    mov.u32 %r13, 0;
    @%p_tload ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

L_{tag}_KB:
    // Tile kh = 0 (`kb = 2*b`)
    bar.warp.sync 0xffffffff;
    @%p_tload st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;
    add.u64 %rd5, %rd5, %rd7;
    @%p_tload ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];
{dec_a0}{dec_b0}    // Tile kh = 1 (`kb = 2*b + 1`)
    bar.warp.sync 0xffffffff;
    @%p_tload st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;
    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p_more, %r13, %r50;
    @!%p_more bra L_{tag}_C1;
    add.u64 %rd5, %rd5, %rd7;
    @%p_tload ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];
L_{tag}_C1:
{dec_a1}{dec_b1}    bar.warp.sync 0xffffffff;

    mov.u32 %ah0, 0; mov.u32 %ah1, 0; mov.u32 %ah2, 0; mov.u32 %ah3, 0;
    mov.u32 %al0, 0; mov.u32 %al1, 0; mov.u32 %al2, 0; mov.u32 %al3, 0;
    mov.f32 %sc0, 0.0; mov.f32 %sc1, 0.0;
    @%p_r0 ld.global.nc.u32 %ah0, [%rd26 +  0];
    @%p_r0 ld.global.nc.u32 %ah2, [%rd26 + 16];
    @%p_r0 ld.global.nc.u32 %al0, [%rd27 +  0];
    @%p_r0 ld.global.nc.u32 %al2, [%rd27 + 16];
    @%p_r0 ld.global.nc.f32 %sc0, [%rd34];
    @%p_r0 ld.global.nc.f32 %fqs0, [%rd35];
    @%p_r0 fma.rn.f32 %xs0, %fqs0, %sc0, %xs0;
    @%p_r1 ld.global.nc.u32 %ah1, [%rd28 +  0];
    @%p_r1 ld.global.nc.u32 %ah3, [%rd28 + 16];
    @%p_r1 ld.global.nc.u32 %al1, [%rd29 +  0];
    @%p_r1 ld.global.nc.u32 %al3, [%rd29 + 16];
    @%p_r1 ld.global.nc.f32 %sc1, [%rd36];
    @%p_r1 ld.global.nc.f32 %fqs1, [%rd37];
    @%p_r1 fma.rn.f32 %xs1, %fqs1, %sc1, %xs1;

{imma_2nt}    add.u64 %rd26, %rd26, 32;
    add.u64 %rd27, %rd27, 32;
    add.u64 %rd28, %rd28, 32;
    add.u64 %rd29, %rd29, 32;
    add.u64 %rd34, %rd34, 4;
    add.u64 %rd35, %rd35, 4;
    add.u64 %rd36, %rd36, 4;
    add.u64 %rd37, %rd37, 4;
    @%p_more bra L_{tag}_KB;

    // Store per-warp s_red[wid][row][col] and s_xsum[wid][row]
    shl.b32 %r10, %r49, 10;         // wid * 1024 B
    shl.b32 %r17, %r51, 6;          // gid * 64 B
    shl.b32 %r35, %r52, 3;          // tidg * 8 B
    add.u32 %r10, %r10, %r17;
    add.u32 %r10, %r10, %r35;
    mov.u64 %rd20, s_red; cvt.u64.u32 %rd4, %r10; add.u64 %rd20, %rd20, %rd4;
    st.shared.v2.f32 [%rd20 +   0], {{%a0, %a1}};
    st.shared.v2.f32 [%rd20 +  32], {{%a4, %a5}};
    st.shared.v2.f32 [%rd20 + 512], {{%a2, %a3}};
    st.shared.v2.f32 [%rd20 + 544], {{%a6, %a7}};

    shl.b32 %r10, %r49, 6;          // wid * 64 B
    shl.b32 %r17, %r51, 2;          // gid * 4 B
    add.u32 %r10, %r10, %r17;
    mov.u64 %rd21, s_xsum; cvt.u64.u32 %rd4, %r10; add.u64 %rd21, %rd21, %rd4;
    @%p_t0 st.shared.f32 [%rd21 +  0], %xs0;
    @%p_t0 st.shared.f32 [%rd21 + 32], %xs1;
    bar.sync 0;

    // All 256 threads reduce 16x16 output elements in exact sequential q = 0+1+...+7 order!
    shr.u32 %r35, %r48, 4;          // r_out in 0..15
    and.b32 %r36, %r48, 15;         // c_out in 0..15
    setp.ge.u32 %p0, %r35, %r40;
    @%p0 bra L_{tag}_EX;

    mov.u64 %rd21, s_xsum;
    cvt.u64.u32 %rd4, %r35; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd21, %rd21, %rd4;
    mov.f32 %fxb, 0.0;
    ld.shared.f32 %fv, [%rd21 +   0]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd21 +  64]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd21 + 128]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd21 + 192]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd21 + 256]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd21 + 320]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd21 + 384]; add.rn.f32 %fxb, %fxb, %fv;
    ld.shared.f32 %fv, [%rd21 + 448]; add.rn.f32 %fxb, %fxb, %fv;
    mul.rn.f32 %fxb, %fxb, {c0_hex};

    shl.b32 %r10, %r35, 6;          // r_out * 64 B
    shl.b32 %r17, %r36, 2;          // c_out * 4 B
    add.u32 %r10, %r10, %r17;
    mov.u64 %rd20, s_red; cvt.u64.u32 %rd4, %r10; add.u64 %rd20, %rd20, %rd4;
    mov.f32 %fr0, 0.0;
    ld.shared.f32 %fv, [%rd20 +    0]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd20 + 1024]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd20 + 2048]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd20 + 3072]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd20 + 4096]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd20 + 5120]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd20 + 6144]; add.rn.f32 %fr0, %fr0, %fv;
    ld.shared.f32 %fv, [%rd20 + 7168]; add.rn.f32 %fr0, %fr0, %fv;
    fma.rn.f32 %fr0, %fr0, {kinv_hex}, %fxb;

    shl.b32 %r10, %r14, 4;
    add.u32 %r10, %r10, %r36;       // nb * 16 + c_out
    cvt.u64.u32 %rd4, %r10; shl.b64 %rd4, %rd4, 2;
    cvt.u64.u32 %rd22, %r35; mul.lo.u64 %rd22, %rd22, %rd17;
    add.u64 %rd22, %rd22, %rd4;
    add.u64 %rd22, %rd2, %rd22;
    st.global.f32 [%rd22], %fr0;
L_{tag}_EX:
    ret;
}}
"#,
            name = name,
            params = params,
            tag = tag,
            select_ptrs = select_ptrs,
            plan_a = plan_a,
            plan_b = plan_b,
            dec_a0 = dec_a0,
            dec_b0 = dec_b0,
            dec_a1 = dec_a1,
            dec_b1 = dec_b1,
            imma_2nt = imma_2nt,
            c0_hex = c0_hex,
            kinv_hex = kinv_hex,
        )
    } else {
        // 8-warp `IMMA.16832` (`block = 256`, 4 N-tiles = 64 cols x 64 rows, exact `EXACT-I14` K-split-8!)
        // ALL 8 warps decode 8 EXL3 16x16 tiles (`4 N-tiles x 2 K-tiles = K=32`) into `s_w_hi/s_w_lo` in parallel,
        // then all 8 warps execute 4-pass exact `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`!
        let (params, select_ptrs, xsum_base_init) = if dual {
            (
                r#"    .param .u64 p_desc,
    .param .u64 p_x0_base,
    .param .u64 p_x1_base,
    .param .u64 p_xsum_base,
    .param .u64 p_y0_base,
    .param .u64 p_y1_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks"#,
                r#"    mov.u32 %r41, %ctaid.y;
    setp.eq.u32 %p0, %r41, 0;
    ld.global.nc.u64 %rd22, [%rd25 +  0]; ld.global.nc.u64 %rd23, [%rd25 + 24]; selp.u64 %rd0, %rd22, %rd23, %p0;
    ld.global.nc.u32 %r42,  [%rd25 + 72]; ld.global.nc.u32 %r43,  [%rd25 + 76]; selp.u32 %r2,  %r42,  %r43,  %p0;
    ld.param.u64 %rd22, [p_x0_base]; ld.param.u64 %rd23, [p_x1_base]; selp.u64 %rd1, %rd22, %rd23, %p0;
    ld.param.u64 %rd22, [p_y0_base]; ld.param.u64 %rd23, [p_y1_base]; selp.u64 %rd2, %rd22, %rd23, %p0;"#,
                r#"    ld.param.u64 %rd19, [p_xsum_base];
    shl.b32 %r10, %r45, 1;
    or.b32 %r10, %r10, %r41;
    cvt.u64.u32 %rd4, %r10; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd19, %rd19, %rd4;"#,
            )
        } else {
            (
                r#"    .param .u64 p_desc,
    .param .u64 p_x_base,
    .param .u64 p_xsum_base,
    .param .u64 p_y_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks"#,
                r#"    ld.global.nc.u64 %rd0, [%rd25 + 48];
    ld.global.nc.u32 %r2,  [%rd25 + 80];
    ld.param.u64 %rd1, [p_x_base];
    ld.param.u64 %rd2, [p_y_base];"#,
                r#"    ld.param.u64 %rd19, [p_xsum_base];
    cvt.u64.u32 %rd4, %r45; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd19, %rd19, %rd4;"#,
            )
        };

        let dec_a = emit_imma_decode_4w_to_sw("%rd10", "%rd11", "%rd12", "%r33", 0, 8);
        let dec_b = emit_imma_decode_4w_to_sw("%rd13", "%rd14", "%rd15", "%r34", 4, 12);
        let imma_comp = emit_imma_4nt_compute();

        let mut q_accum = String::new();
        q_accum.push_str("    setp.eq.u32 %p_q0, %r54, 0;\n");
        for i in 0..16usize {
            q_accum.push_str(&format!(
                "    @%p_q0 mov.f32 %t{i}, %a{i}; @!%p_q0 add.rn.f32 %t{i}, %t{i}, %a{i};\n"
            ));
        }
        q_accum.push_str(&format!("L_{tag}_QDN:\n"));

        let mut epilogue = String::new();
        epilogue.push_str(&format!(
            r#"    @!%p_wact bra L_{tag}_EX;
    mov.f32 %fxb0, 0.0; mov.f32 %fxb1, 0.0;
    @%p_r0 ld.global.nc.f32 %fxb0, [%rd19 + 0];
    @%p_r1 ld.global.nc.f32 %fxb1, [%rd19 + {xsum_r8}];
"#,
            tag = tag,
            xsum_r8 = 8 * xsum_stride,
        ));
        for nt in 0..4usize {
            let col_off = nt * 8 * 4;
            let a0 = nt * 4;
            let a1 = a0 + 1;
            let a2 = a0 + 2;
            let a3 = a0 + 3;
            epilogue.push_str(&format!(
                r#"    add.u32 %r35, %r52, {nt8};
    setp.lt.u32 %p5, %r35, %r55;
    and.pred %p6, %p_r0, %p5;
    @%p6 fma.rn.f32 %fr0, %t{a0}, {kinv}, %fxb0;
    @%p6 fma.rn.f32 %fr1, %t{a1}, {kinv}, %fxb0;
    @%p6 st.global.v2.f32 [%rd20 + {co}], {{%fr0, %fr1}};
    and.pred %p6, %p_r1, %p5;
    @%p6 fma.rn.f32 %fr0, %t{a2}, {kinv}, %fxb1;
    @%p6 fma.rn.f32 %fr1, %t{a3}, {kinv}, %fxb1;
    @%p6 st.global.v2.f32 [%rd21 + {co}], {{%fr0, %fr1}};
"#,
                nt8 = nt * 8,
                co = col_off,
                a0 = a0,
                a1 = a1,
                a2 = a2,
                a3 = a3,
                kinv = kinv_hex,
            ));
        }

        format!(
            r#".visible .entry {name}(
{params}
)
.maxntid 256, 1, 1
{{
    .shared .align 16 .u32 s_tile[384];
    .shared .align 16 .u8  s_whi[2304];
    .shared .align 16 .u8  s_wlo[2304];
    .shared .align 16 .u8  s_xhi[2304];
    .shared .align 16 .u8  s_xlo[2304];
    .shared .align 16 .f32 s_sc[64];
    .reg .pred %p<7>;
    .reg .pred %p_tload, %p_more, %p_qmore, %p_wact, %p_xld, %p_w0, %p_scld, %p_q0, %p_r0, %p_r1;
    .reg .u16 %rs<2>;
    .reg .u32 %r<56>;
    .reg .u32 %pf<4>;
    .reg .u32 %wh<2>, %wl<2>;
    .reg .u32 %pxh<2>, %pxl<2>;
    .reg .u32 %ah<4>, %al<4>, %bh<2>, %bl<2>;
    .reg .s32 %d<4>, %e<4>, %f<4>, %z0;
    .reg .f32 %a<16>;
    .reg .f32 %t<16>;
    .reg .f32 %psc, %sc0, %sc1, %fv, %fxb0, %fxb1, %fr0, %fr1;
    .reg .u64 %rd<38>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;
    cvt.u64.u32 %rd25, %r44; shl.b64 %rd25, %rd25, 7; add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    mov.u32 %r14, %ctaid.x;
    shl.b32 %r14, %r14, 2;
    ld.global.nc.u32 %r45, [%rd25 + 84];
    ld.global.nc.u32 %r40, [%rd25 + 88];

    setp.eq.u32 %p0, %r40, 0;
    setp.eq.u32 %p1, %r0, 0;
    setp.ge.u32 %p2, %r14, %r1;
    or.pred %p0, %p0, %p1;
    or.pred %p0, %p0, %p2;
    @%p0 bra L_{tag}_EX;

{select_ptrs}
{xsum_base_init}

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;

    mov.u32 %r48, %tid.x;
    shr.u32 %r49, %r48, 5;
    and.b32 %r4, %r48, 31;

    // Decode role: t = wid & 3 (0..3), kh = wid >> 2 (0..1)
    and.b32 %r10, %r49, 3;
    shr.u32 %r50, %r49, 2;
    shr.u32 %r5, %r4, 4;
    and.b32 %r11, %r4, 7;
    shr.u32 %r12, %r4, 3;
    and.b32 %r12, %r12, 1;

    shr.u32 %r7, %r2, 1;
    shr.u32 %r36, %r7, 2;
    shr.u32 %r8, %r2, 4;
    and.b32 %r15, %r2, 8;
    setp.ne.u32 %p4, %r15, 0;
    add.u32 %r9, %r8, 1;
    selp.u32 %r9, %r9, %r8, %p4;

    add.u32 %r39, %r8, %r9;
    shl.b32 %r39, %r39, 1;
    mul.lo.u32 %r39, %r39, %r5;

    mul.lo.u32 %r17, %r49, 192;
    mov.u64 %rd3, s_tile;
    cvt.u64.u32 %rd4, %r17;
    add.u64 %rd3, %rd3, %rd4;

    shl.b32 %r37, %r11, 2;
    or.b32 %r37, %r37, %r12;
    add.u32 %r38, %r37, 2;
{plan_a}{plan_b}
    add.u32 %r35, %r14, %r10;
    setp.lt.u32 %p1, %r35, %r1;
    setp.lt.u32 %p2, %r4, %r36;
    and.pred %p_tload, %p1, %p2;
    cvt.u64.u32 %rd4, %r4; shl.b64 %rd4, %rd4, 4;
    add.u64 %rd8, %rd3, %rd4;

    // Trellis global ptr: rd5 starts at kb = kh, stride per K=32 block = 2 * row_bytes (%rd7)
    mul.wide.u32 %rd7, %r1, %r2; shl.b64 %rd7, %rd7, 1;
    mul.wide.u32 %rd5, %r35, %r2; shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5; add.u64 %rd5, %rd5, %rd4;
    cvt.u64.u32 %rd4, %r50; mul.lo.u64 %rd4, %rd4, %rd7;
    add.u64 %rd5, %rd5, %rd4;
    shl.b64 %rd7, %rd7, 1;

    // s_whi / s_wlo store ptrs: (t*16 + r5*8 + r11)*36 + kh*16 + r12*2
    shl.b32 %r17, %r10, 4;
    shl.b32 %r35, %r5, 3;
    add.u32 %r17, %r17, %r35;
    add.u32 %r17, %r17, %r11;
    mul.lo.u32 %r17, %r17, 36;
    shl.b32 %r35, %r50, 4;
    add.u32 %r17, %r17, %r35;
    shl.b32 %r35, %r12, 1;
    add.u32 %r17, %r17, %r35;
    cvt.u64.u32 %rd4, %r17;
    mov.u64 %rd32, s_whi; add.u64 %rd32, %rd32, %rd4;
    mov.u64 %rd33, s_wlo; add.u64 %rd33, %rd33, %rd4;

    // Input load role (256 threads = 64 rows x 4 word-pairs of 8 B): row_ld = tid >> 2, w_ld = tid & 3
    shr.u32 %r46, %r48, 2;
    and.b32 %r47, %r48, 3;
    setp.lt.u32 %p_xld, %r46, %r40;
    setp.eq.u32 %p_w0, %r47, 0;
    and.pred %p_scld, %p_xld, %p_w0;

    cvt.u64.u32 %rd18, %r46; mul.lo.u64 %rd18, %rd18, %rd16;
    add.u64 %rd18, %rd1, %rd18;
    // scale global ptr (%rd36) = row_base + 2*K
    cvt.u64.u32 %rd4, %r0; shl.b64 %rd4, %rd4, 5;
    add.u64 %rd36, %rd18, %rd4;
    // q_hi global ptr (%rd18) = row_base + w_ld*8, q_lo global ptr (%rd35) = q_hi + K
    cvt.u64.u32 %rd4, %r47; shl.b64 %rd4, %rd4, 3;
    add.u64 %rd18, %rd18, %rd4;
    cvt.u64.u32 %rd4, %r0; shl.b64 %rd4, %rd4, 4;
    add.u64 %rd35, %rd18, %rd4;

    // s_xhi / s_xlo store ptrs: row_ld*36 + w_ld*8
    mul.lo.u32 %r17, %r46, 36;
    shl.b32 %r35, %r47, 3;
    add.u32 %r17, %r17, %r35;
    cvt.u64.u32 %rd4, %r17;
    mov.u64 %rd29, s_xhi; add.u64 %rd29, %rd29, %rd4;
    mov.u64 %rd34, s_xlo; add.u64 %rd34, %rd34, %rd4;
    mov.u64 %rd37, s_sc; cvt.u64.u32 %rd4, %r46; shl.b64 %rd4, %rd4, 2; add.u64 %rd37, %rd37, %rd4;

    // IMMA compute role: wm = wid >> 1 (0..3 -> rows wm*16..+15), wn = wid & 1 (0..1 -> cols wn*32..+31)
    shr.u32 %r50, %r49, 1;
    and.b32 %r51, %r49, 1;
    shl.b32 %r17, %r50, 4;
    setp.lt.u32 %p_wact, %r17, %r40;

    // gid = lane >> 2 (0..7), tidg = lane & 3 (0..3)
    shr.u32 %r10, %r4, 2;
    and.b32 %r11, %r4, 3;
    add.u32 %r35, %r17, %r10;
    setp.lt.u32 %p_r0, %r35, %r40;
    add.u32 %r17, %r35, 8;
    setp.lt.u32 %p_r1, %r17, %r40;

    // s_xhi / s_xlo read ptrs: row0*36 + tidg*4; s_sc read ptr: row0*4
    mul.lo.u32 %r17, %r35, 36;
    shl.b32 %r12, %r11, 2;
    add.u32 %r17, %r17, %r12;
    cvt.u64.u32 %rd4, %r17;
    mov.u64 %rd26, s_xhi; add.u64 %rd26, %rd26, %rd4;
    mov.u64 %rd27, s_xlo; add.u64 %rd27, %rd27, %rd4;
    mov.u64 %rd28, s_sc; cvt.u64.u32 %rd4, %r35; shl.b64 %rd4, %rd4, 2; add.u64 %rd28, %rd28, %rd4;

    // s_whi / s_wlo read ptrs: (wn*32 + gid)*36 + tidg*4
    shl.b32 %r17, %r51, 5;
    add.u32 %r17, %r17, %r10;
    mul.lo.u32 %r17, %r17, 36;
    add.u32 %r17, %r17, %r12;
    cvt.u64.u32 %rd4, %r17;
    mov.u64 %rd30, s_whi; add.u64 %rd30, %rd30, %rd4;
    mov.u64 %rd31, s_wlo; add.u64 %rd31, %rd31, %rd4;

    // Output y ptrs for row0 (%rd20) and row1 (%rd21), and xsum ptr for row0 (%rd19)
    // col_base (%r52) = nb_base*16 + wn*32 + tidg*2; total_n (%r55) = n_blocks * 16
    shl.b32 %r55, %r1, 4;
    shl.b32 %r52, %r14, 4;
    shl.b32 %r17, %r51, 5;
    add.u32 %r52, %r52, %r17;
    shl.b32 %r17, %r11, 1;
    add.u32 %r52, %r52, %r17;

    cvt.u64.u32 %rd20, %r52; shl.b64 %rd20, %rd20, 2;
    add.u64 %rd20, %rd2, %rd20;
    cvt.u64.u32 %rd4, %r35; mul.lo.u64 %rd4, %rd4, %rd17;
    add.u64 %rd20, %rd20, %rd4;
    shl.b64 %rd4, %rd17, 3;
    add.u64 %rd21, %rd20, %rd4;

    mul.lo.u32 %r17, %r35, {xsum_stride};
    cvt.u64.u32 %rd4, %r17;
    add.u64 %rd19, %rd19, %rd4;

    // b_q = k_blocks >> 4 (K/256 blocks per K-split-8 slice), total b = k_blocks >> 1
    shr.u32 %r53, %r0, 4;
    mov.u32 %r54, 0;
    mov.u32 %r46, 0;
    shr.u32 %r47, %r0, 1;

    mov.s32 %z0, 0;
    mov.f32 %t0,  0.0; mov.f32 %t1,  0.0; mov.f32 %t2,  0.0; mov.f32 %t3,  0.0;
    mov.f32 %t4,  0.0; mov.f32 %t5,  0.0; mov.f32 %t6,  0.0; mov.f32 %t7,  0.0;
    mov.f32 %t8,  0.0; mov.f32 %t9,  0.0; mov.f32 %t10, 0.0; mov.f32 %t11, 0.0;
    mov.f32 %t12, 0.0; mov.f32 %t13, 0.0; mov.f32 %t14, 0.0; mov.f32 %t15, 0.0;
    @%p_tload ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];
    mov.u32 %pxh0, 0; mov.u32 %pxh1, 0; mov.u32 %pxl0, 0; mov.u32 %pxl1, 0; mov.f32 %psc, 0.0;
    @%p_xld ld.global.nc.v2.u32 {{%pxh0, %pxh1}}, [%rd18];
    @%p_xld ld.global.nc.v2.u32 {{%pxl0, %pxl1}}, [%rd35];
    @%p_scld ld.global.nc.f32 %psc, [%rd36];

L_{tag}_Q:
    mov.f32 %a0,  0.0; mov.f32 %a1,  0.0; mov.f32 %a2,  0.0; mov.f32 %a3,  0.0;
    mov.f32 %a4,  0.0; mov.f32 %a5,  0.0; mov.f32 %a6,  0.0; mov.f32 %a7,  0.0;
    mov.f32 %a8,  0.0; mov.f32 %a9,  0.0; mov.f32 %a10, 0.0; mov.f32 %a11, 0.0;
    mov.f32 %a12, 0.0; mov.f32 %a13, 0.0; mov.f32 %a14, 0.0; mov.f32 %a15, 0.0;
    mov.u32 %r13, 0;

L_{tag}_KB:
    bar.sync 0;
    st.shared.u32 [%rd29 + 0], %pxh0; st.shared.u32 [%rd29 + 4], %pxh1;
    st.shared.u32 [%rd34 + 0], %pxl0; st.shared.u32 [%rd34 + 4], %pxl1;
    @%p_w0 st.shared.f32 [%rd37], %psc;
    @%p_tload st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;
{dec_a}{dec_b}    add.u32 %r46, %r46, 1;
    setp.lt.u32 %p5, %r46, %r47;
    @!%p5 bra L_{tag}_BAR2;
    add.u64 %rd5, %rd5, %rd7;
    @%p_tload ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];
    add.u64 %rd18, %rd18, 32;
    add.u64 %rd35, %rd35, 32;
    add.u64 %rd36, %rd36, 4;
    @%p_xld ld.global.nc.v2.u32 {{%pxh0, %pxh1}}, [%rd18];
    @%p_xld ld.global.nc.v2.u32 {{%pxl0, %pxl1}}, [%rd35];
    @%p_scld ld.global.nc.f32 %psc, [%rd36];

L_{tag}_BAR2:
    bar.sync 0;
    @!%p_wact bra L_{tag}_SKIP;
{imma_comp}L_{tag}_SKIP:
    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p_more, %r13, %r53;
    @%p_more bra L_{tag}_KB;

    @!%p_wact bra L_{tag}_QDN;
{q_accum}    add.u32 %r54, %r54, 1;
    setp.lt.u32 %p_qmore, %r54, 8;
    @%p_qmore bra L_{tag}_Q;

{epilogue}L_{tag}_EX:
    ret;
}}
"#,
            name = name,
            params = params,
            tag = tag,
            select_ptrs = select_ptrs,
            xsum_base_init = xsum_base_init,
            plan_a = plan_a,
            plan_b = plan_b,
            dec_a = dec_a,
            dec_b = dec_b,
            imma_comp = imma_comp,
            xsum_stride = xsum_stride,
            q_accum = q_accum,
            epilogue = epilogue,
        )
    }
}

/// Build the complete PTX 8.0 module for bit-exact (`0-ULP` `EXACT-I14` IMMA) CPU==GPU routed MoE execution.
pub fn build_dsv41_exact_ptx() -> String {
    let mut s = String::with_capacity(128 * 1024);
    s.push_str(".version 8.0\n.target sm_80\n.address_size 64\n\n");

    let had_rn_scaled = emit_had128_rn("%f", true);
    let f16_r4 = emit_f16_round4();
    let qst_1 = emit_quant_store_i14("%rd5", "%rd18", "%rd19", "%rd20");
    let qst_2 = emit_quant_store_i14("%rd9", "%rd21", "%rd22", "%rd23");
    let qst_sw = emit_quant_store_i14("%rd6", "%rd18", "%rd19", "%rd20");

    // 0a-0b. Hoisted K-split-8 `x_sum` kernels (M > 8 prefill waves only)
    s.push_str(&emit_xsum_kernel(true));
    s.push('\n');
    s.push_str(&emit_xsum_kernel(false));
    s.push('\n');

    // 1. dsv41_had128_gather_pre2_exact_f32 (decode Step 1 -> writes packed EXACT-I14!)
    s.push_str(&format!(
        r#".visible .entry dsv41_had128_gather_pre2_exact_f32(
    .param .u64 p_desc,
    .param .u64 p_in,
    .param .u64 p_out1,
    .param .u64 p_out2,
    .param .u32 p_chunks_per_row
)
{{
    .reg .pred %p<3>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<22>;
    .reg .u32 %pk<2>;
    .reg .s32 %q<4>, %qh<4>, %ql<4>, %qs<2>;
    .reg .u64 %rd<25>;
    .reg .f32 %f<18>;
    .reg .f32 %x<4>;

    ld.param.u64 %rd13, [p_desc];
    mov.u32 %r18, %ctaid.z;
    cvt.u64.u32 %rd14, %r18;
    shl.b64 %rd14, %rd14, 7;
    add.u64 %rd14, %rd13, %rd14;

    mov.u32 %r4, %ctaid.y;
    ld.global.nc.u32 %r19, [%rd14 + 88];
    setp.ge.u32 %p0, %r4, %r19;
    @%p0 bra L_EG1_EX;

    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_out1];
    ld.param.u64 %rd2, [p_out2];
    ld.param.u32 %r0, [p_chunks_per_row];
    ld.global.nc.u64 %rd11, [%rd14 + 8];
    ld.global.nc.u64 %rd12, [%rd14 + 32];
    ld.global.nc.u32 %r1,   [%rd14 + 84];
    ld.global.nc.u32 %r15,  [%rd14 + 92];

    mov.u32 %r5, %ctaid.x;
    mov.u32 %r3, %tid.x;
    and.b32 %r20, %r3, 7;
    setp.eq.u32 %p2, %r20, 0;
    shl.b32 %r16, %r4, 2;
    shr.u32 %r17, %r15, %r16;
    and.b32 %r17, %r17, 15;
    add.u32 %r2, %r1, %r4;

    shl.b32 %r6, %r5, 7;
    shl.b32 %r7, %r3, 2;
    add.u32 %r8, %r6, %r7;

    mul.lo.u32 %r9, %r17, %r0; shl.b32 %r9, %r9, 7; add.u32 %r9, %r9, %r8;
    cvt.u64.u32 %rd3, %r9; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;

    // Row base in packed EXACT-I14 layout (row_stride = K * 4 = chunks * 512)
    mul.lo.u32 %r20, %r2, %r0;
    cvt.u64.u32 %rd8, %r20; shl.b64 %rd8, %rd8, 9;
    add.u64 %rd1, %rd1, %rd8;
    add.u64 %rd2, %rd2, %rd8;
    // K = chunks * 128 (%rd16), k_off = %r8 (%rd15), blk_idx = chunk*4 + (lane>>3)
    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 7;
    cvt.u64.u32 %rd15, %r8;
    add.u64 %rd5, %rd1, %rd15;
    add.u64 %rd18, %rd5, %rd16;
    add.u64 %rd9, %rd2, %rd15;
    add.u64 %rd21, %rd9, %rd16;

    shl.b32 %r21, %r5, 2; shr.u32 %r20, %r3, 3; add.u32 %r21, %r21, %r20;
    cvt.u64.u32 %rd17, %r21; shl.b64 %rd17, %rd17, 2;
    shl.b64 %rd15, %rd16, 1; add.u64 %rd15, %rd15, %rd17;
    add.u64 %rd19, %rd1, %rd15;
    add.u64 %rd22, %rd2, %rd15;
    shr.u64 %rd17, %rd16, 3;
    add.u64 %rd20, %rd19, %rd17;
    add.u64 %rd23, %rd22, %rd17;

    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 1;
    add.u64 %rd7, %rd11, %rd6;
    add.u64 %rd10, %rd12, %rd6;

    ld.global.nc.v4.f32 {{%x0, %x1, %x2, %x3}}, [%rd4];

    ld.global.nc.v2.u32 {{%r10, %r11}}, [%rd7];
    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.rn.f32 %f0, %x0, %f4; mul.rn.f32 %f1, %x1, %f5;
    mul.rn.f32 %f2, %x2, %f6; mul.rn.f32 %f3, %x3, %f7;
{had}{f16}{qst_1}
    ld.global.nc.v2.u32 {{%r10, %r11}}, [%rd10];
    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.rn.f32 %f0, %x0, %f4; mul.rn.f32 %f1, %x1, %f5;
    mul.rn.f32 %f2, %x2, %f6; mul.rn.f32 %f3, %x3, %f7;
{had}{f16}{qst_2}
L_EG1_EX:
    ret;
}}

"#,
        had = had_rn_scaled,
        f16 = f16_r4,
        qst_1 = qst_1,
        qst_2 = qst_2,
    ));

    // 2. dsv41_prefill_had128_gather_pre2_exact_f32 (prefill Step 1 -> writes packed EXACT-I14!)
    s.push_str(&format!(
        r#".visible .entry dsv41_prefill_had128_gather_pre2_exact_f32(
    .param .u64 p_desc,
    .param .u64 p_in,
    .param .u64 p_tok_idx,
    .param .u64 p_out1,
    .param .u64 p_out2,
    .param .u32 p_chunks_per_row
)
{{
    .reg .pred %p<3>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<22>;
    .reg .u32 %pk<2>;
    .reg .s32 %q<4>, %qh<4>, %ql<4>, %qs<2>;
    .reg .u64 %rd<25>;
    .reg .f32 %f<18>;
    .reg .f32 %x<4>;

    ld.param.u64 %rd13, [p_desc];
    mov.u32 %r18, %ctaid.z;
    cvt.u64.u32 %rd14, %r18;
    shl.b64 %rd14, %rd14, 7;
    add.u64 %rd14, %rd13, %rd14;

    mov.u32 %r4, %ctaid.y;
    ld.global.nc.u32 %r19, [%rd14 + 88];
    setp.ge.u32 %p0, %r4, %r19;
    @%p0 bra L_EPFG_EX;

    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd15, [p_tok_idx];
    ld.param.u64 %rd1, [p_out1];
    ld.param.u64 %rd2, [p_out2];
    ld.param.u32 %r0, [p_chunks_per_row];
    ld.global.nc.u64 %rd11, [%rd14 + 8];
    ld.global.nc.u64 %rd12, [%rd14 + 32];
    ld.global.nc.u32 %r1,   [%rd14 + 84];

    add.u32 %r2, %r1, %r4;
    cvt.u64.u32 %rd16, %r2; shl.b64 %rd16, %rd16, 2;
    add.u64 %rd16, %rd15, %rd16;
    ld.global.nc.u32 %r17, [%rd16];

    mov.u32 %r5, %ctaid.x;
    mov.u32 %r3, %tid.x;
    and.b32 %r20, %r3, 7;
    setp.eq.u32 %p2, %r20, 0;
    shl.b32 %r6, %r5, 7;
    shl.b32 %r7, %r3, 2;
    add.u32 %r8, %r6, %r7;

    mul.lo.u32 %r9, %r17, %r0; shl.b32 %r9, %r9, 7; add.u32 %r9, %r9, %r8;
    cvt.u64.u32 %rd3, %r9; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;

    mul.lo.u32 %r20, %r2, %r0;
    cvt.u64.u32 %rd8, %r20; shl.b64 %rd8, %rd8, 9;
    add.u64 %rd1, %rd1, %rd8;
    add.u64 %rd2, %rd2, %rd8;
    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 7;
    cvt.u64.u32 %rd15, %r8;
    add.u64 %rd5, %rd1, %rd15;
    add.u64 %rd18, %rd5, %rd16;
    add.u64 %rd9, %rd2, %rd15;
    add.u64 %rd21, %rd9, %rd16;

    shl.b32 %r21, %r5, 2; shr.u32 %r20, %r3, 3; add.u32 %r21, %r21, %r20;
    cvt.u64.u32 %rd17, %r21; shl.b64 %rd17, %rd17, 2;
    shl.b64 %rd15, %rd16, 1; add.u64 %rd15, %rd15, %rd17;
    add.u64 %rd19, %rd1, %rd15;
    add.u64 %rd22, %rd2, %rd15;
    shr.u64 %rd17, %rd16, 3;
    add.u64 %rd20, %rd19, %rd17;
    add.u64 %rd23, %rd22, %rd17;

    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 1;
    add.u64 %rd7, %rd11, %rd6;
    add.u64 %rd10, %rd12, %rd6;

    ld.global.nc.v4.f32 {{%x0, %x1, %x2, %x3}}, [%rd4];

    ld.global.nc.v2.u32 {{%r10, %r11}}, [%rd7];
    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.rn.f32 %f0, %x0, %f4; mul.rn.f32 %f1, %x1, %f5;
    mul.rn.f32 %f2, %x2, %f6; mul.rn.f32 %f3, %x3, %f7;
{had}{f16}{qst_1}
    ld.global.nc.v2.u32 {{%r10, %r11}}, [%rd10];
    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.rn.f32 %f0, %x0, %f4; mul.rn.f32 %f1, %x1, %f5;
    mul.rn.f32 %f2, %x2, %f6; mul.rn.f32 %f3, %x3, %f7;
{had}{f16}{qst_2}
L_EPFG_EX:
    ret;
}}

"#,
        had = had_rn_scaled,
        f16 = f16_r4,
        qst_1 = qst_1,
        qst_2 = qst_2,
    ));

    // 3a-3h. Dedicated low-reg M == 1 (`EM1` + `EM1_4NB`) + register-direct IMMA M == 2..=8 (`ED8R` + `ED8R_4NB`)
    s.push_str(&emit_exact_m1_kernel(true));
    s.push('\n');
    s.push_str(&emit_exact_m1_kernel(false));
    s.push('\n');
    s.push_str(&emit_exact_m1_4nb_kernel(true));
    s.push('\n');
    s.push_str(&emit_exact_m1_4nb_kernel(false));
    s.push('\n');
    s.push_str(&emit_exact_ed8_reg_kernel(true));
    s.push('\n');
    s.push_str(&emit_exact_ed8_reg_kernel(false));
    s.push('\n');
    s.push_str(&emit_exact_ed8_reg_4nb_kernel(true));
    s.push('\n');
    s.push_str(&emit_exact_ed8_reg_4nb_kernel(false));
    s.push('\n');

    // 4-7. 1-warp (M <= 8, block = 32, 0 bar.sync) + 8-warp IMMA.16832 (M <= 64, block = 256) kernels
    s.push_str(&emit_exact_matmul_kernel(true, false));
    s.push('\n');
    s.push_str(&emit_exact_matmul_kernel(false, false));
    s.push('\n');
    s.push_str(&emit_exact_matmul_kernel(true, true));
    s.push('\n');
    s.push_str(&emit_exact_matmul_kernel(false, true));
    s.push('\n');

    // 8. dsv41_had128_post_swiglu_pre_exact_grouped_f32 (Step 3 -> writes packed EXACT-I14!)
    let sw0 = emit_exact_swiglu_lane(0);
    let sw1 = emit_exact_swiglu_lane(1);
    let sw2 = emit_exact_swiglu_lane(2);
    let sw3 = emit_exact_swiglu_lane(3);
    s.push_str(&format!(
        r#".visible .entry dsv41_had128_post_swiglu_pre_exact_grouped_f32(
    .param .u64 p_desc,
    .param .u64 p_gate_rot,
    .param .u64 p_up_rot,
    .param .u64 p_out_rot,
    .param .u32 p_chunks_per_row,
    .param .f32 p_limit
)
{{
    .reg .pred %p<3>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<22>;
    .reg .u32 %pk<2>;
    .reg .s32 %si0, %q<4>, %qh<4>, %ql<4>, %qs<2>;
    .reg .b32 %sb0;
    .reg .u64 %rd<22>;
    .reg .f32 %f<18>;
    .reg .f32 %g<4>;
    .reg .f32 %u<4>;
    .reg .f32 %lim, %nlim, %t0, %t1, %t2, %t3, %t4;

    ld.param.u64 %rd14, [p_desc];
    mov.u32 %r16, %ctaid.z;
    cvt.u64.u32 %rd15, %r16;
    shl.b64 %rd15, %rd15, 7;
    add.u64 %rd15, %rd14, %rd15;

    mov.u32 %r17, %ctaid.y;
    ld.global.nc.u32 %r18, [%rd15 + 88];
    setp.ge.u32 %p0, %r17, %r18;
    @%p0 bra L_ESW_EX;

    ld.param.u64 %rd0, [p_gate_rot];
    ld.param.u64 %rd1, [p_up_rot];
    ld.param.u64 %rd2, [p_out_rot];
    ld.global.nc.u64 %rd11, [%rd15 + 16];
    ld.global.nc.u64 %rd12, [%rd15 + 40];
    ld.global.nc.u64 %rd13, [%rd15 + 56];
    ld.global.nc.u32 %r19,  [%rd15 + 84];
    ld.param.u32 %r0, [p_chunks_per_row];
    ld.param.f32 %lim, [p_limit];
    neg.f32 %nlim, %lim;

    add.u32 %r4, %r19, %r17;
    mov.u32 %r5, %ctaid.x;
    mov.u32 %r3, %tid.x;
    and.b32 %r20, %r3, 7;
    setp.eq.u32 %p2, %r20, 0;

    shl.b32 %r6, %r5, 7;
    shl.b32 %r7, %r3, 2;
    add.u32 %r8, %r6, %r7;

    mul.lo.u32 %r9, %r4, %r0; shl.b32 %r9, %r9, 7; add.u32 %r9, %r9, %r8;
    cvt.u64.u32 %rd3, %r9; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;

    // Packed output row ptrs in p_out_rot
    mul.lo.u32 %r20, %r4, %r0;
    cvt.u64.u32 %rd16, %r20; shl.b64 %rd16, %rd16, 9;
    add.u64 %rd2, %rd2, %rd16;
    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 7;
    cvt.u64.u32 %rd17, %r8;
    add.u64 %rd6, %rd2, %rd17;
    add.u64 %rd18, %rd6, %rd16;

    shl.b32 %r21, %r5, 2; shr.u32 %r20, %r3, 3; add.u32 %r21, %r21, %r20;
    cvt.u64.u32 %rd17, %r21; shl.b64 %rd17, %rd17, 2;
    shl.b64 %rd21, %rd16, 1; add.u64 %rd21, %rd21, %rd17;
    add.u64 %rd19, %rd2, %rd21;
    shr.u64 %rd17, %rd16, 3;
    add.u64 %rd20, %rd19, %rd17;

    cvt.u64.u32 %rd7, %r8; shl.b64 %rd7, %rd7, 1;
    add.u64 %rd8,  %rd11, %rd7;
    add.u64 %rd9,  %rd12, %rd7;
    add.u64 %rd10, %rd13, %rd7;

    ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd4];
    ld.global.nc.v2.u32 {{%r10, %r11}}, [%rd8];
{had}    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.rn.f32 %g0, %f0, %f4; mul.rn.f32 %g1, %f1, %f5;
    mul.rn.f32 %g2, %f2, %f6; mul.rn.f32 %g3, %f3, %f7;

    ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd5];
    ld.global.nc.v2.u32 {{%r10, %r11}}, [%rd9];
{had}    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.rn.f32 %u0, %f0, %f4; mul.rn.f32 %u1, %f1, %f5;
    mul.rn.f32 %u2, %f2, %f6; mul.rn.f32 %u3, %f3, %f7;

    ld.global.nc.v2.u32 {{%r10, %r11}}, [%rd10];
    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
{sw0}{sw1}{sw2}{sw3}{had}{f16}{qst_sw}
L_ESW_EX:
    ret;
}}
"#,
        had = had_rn_scaled,
        sw0 = sw0,
        sw1 = sw1,
        sw2 = sw2,
        sw3 = sw3,
        f16 = f16_r4,
        qst_sw = qst_sw,
    ));

    let had_rn_unscaled = emit_had128_rn("%f", false);
    // 9. dsv41_had128_scatter_slot_compact_exact_f32 (compact Step 5 with grid_y = max_run_m, 0-ULP == scatter_slot_grouped!)
    s.push_str(&format!(
        r#"
.visible .entry dsv41_had128_scatter_slot_compact_exact_f32(
    .param .u64 p_desc,
    .param .u64 p_ranks,
    .param .u64 p_in_rot,
    .param .u64 p_moe_slots,
    .param .u32 p_chunks_per_row
)
{{
    .reg .pred %p<3>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<26>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<18>;
    .reg .f32 %rw;

    ld.param.u64 %rd10, [p_desc];
    mov.u32 %r19, %ctaid.z;
    cvt.u64.u32 %rd11, %r19;
    shl.b64 %rd11, %rd11, 7;
    add.u64 %rd11, %rd10, %rd11;

    mov.u32 %r4, %ctaid.y;
    ld.global.nc.u32 %r20, [%rd11 + 88];
    setp.ge.u32 %p0, %r4, %r20;
    @%p0 bra L_ECS_EX;

    ld.param.u64 %rd14, [p_ranks];
    ld.param.u64 %rd0,  [p_in_rot];
    ld.param.u64 %rd1,  [p_moe_slots];
    ld.param.u32 %r0,   [p_chunks_per_row];

    ld.global.nc.u32 %r21, [%rd11 + 84];
    ld.global.nc.u32 %r22, [%rd11 + 92];
    cvt.u64.u32 %rd15, %r19; shl.b64 %rd15, %rd15, 2;
    add.u64 %rd15, %rd14, %rd15;
    ld.global.nc.u32 %r23, [%rd15];

    shl.b32 %r16, %r4, 2;
    shr.u32 %r17, %r22, %r16; and.b32 %r17, %r17, 15;
    shr.u32 %r24, %r23, %r16; and.b32 %r24, %r24, 15;
    add.u32 %r2, %r21, %r4;

    cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd12, %rd11, %rd12;
    ld.global.nc.f32 %rw, [%rd12 + 96];

    mov.u32 %r5, %ctaid.x;
    mov.u32 %r3, %tid.x;
    shl.b32 %r6, %r5, 7;
    shl.b32 %r7, %r3, 2;
    add.u32 %r8, %r6, %r7;
    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 1;

    shl.b32 %r25, %r17, 3;
    add.u32 %r25, %r25, %r24;
    mul.lo.u32 %r1, %r25, %r0; shl.b32 %r1, %r1, 7; add.u32 %r1, %r1, %r8;
    cvt.u64.u32 %rd8, %r1; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd5, %rd1, %rd8;

    ld.global.nc.u64 %rd2, [%rd11 + 64];
    mul.lo.u32 %r9, %r2, %r0; shl.b32 %r9, %r9, 7; add.u32 %r9, %r9, %r8;
    cvt.u64.u32 %rd3, %r9; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd7, %rd2, %rd6;

    ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd4];
    ld.global.nc.v2.u32 {{%r10, %r11}}, [%rd7];
{had_unsc}    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.rn.f32 %f16, %rw, {rscale};
    mul.rn.f32 %f4, %f4, %f16; mul.rn.f32 %f5, %f5, %f16;
    mul.rn.f32 %f6, %f6, %f16; mul.rn.f32 %f7, %f7, %f16;
    mul.rn.f32 %f0, %f0, %f4;
    mul.rn.f32 %f1, %f1, %f5;
    mul.rn.f32 %f2, %f2, %f6;
    mul.rn.f32 %f3, %f3, %f7;
    st.global.v4.f32 [%rd5], {{%f0, %f1, %f2, %f3}};
L_ECS_EX:
    ret;
}}
"#,
        had_unsc = had_rn_unscaled,
        rscale = HAD128_RSCALE_HEX,
    ));

    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ptx_dsv41_exact_is_ascii_and_complete() {
        assert_eq!((16256.0f32).to_bits(), 0x467E_0000);
        assert_eq!((1.0f32 / 16256.0f32).to_bits(), 0x3881_0204);
        let ptx = build_dsv41_exact_ptx();
        assert!(ptx.is_ascii(), "PTX must be strictly ASCII");
        for sym in [
            "dsv41_exact_xsum_dual_f32",
            "dsv41_exact_xsum_f32",
            "dsv41_had128_gather_pre2_exact_f32",
            "dsv41_prefill_had128_gather_pre2_exact_f32",
            "dsv41_exl3_exact_dual_m1_grouped_f32",
            "dsv41_exl3_exact_m1_grouped_f32",
            "dsv41_exl3_exact_dual_m1_4nb_grouped_f32",
            "dsv41_exl3_exact_m1_4nb_grouped_f32",
            "dsv41_exl3_exact_dual_m8_reg_grouped_f32",
            "dsv41_exl3_exact_m8_reg_grouped_f32",
            "dsv41_exl3_exact_dual_m8_reg_4nb_grouped_f32",
            "dsv41_exl3_exact_m8_reg_4nb_grouped_f32",
            "dsv41_exl3_exact_dual_grouped_f32",
            "dsv41_exl3_exact_grouped_f32",
            "dsv41_exl3_exact_dual_m32_grouped_f32",
            "dsv41_exl3_exact_m32_grouped_f32",
            "dsv41_had128_post_swiglu_pre_exact_grouped_f32",
            "dsv41_had128_scatter_slot_compact_exact_f32",
        ] {
            assert!(ptx.contains(sym), "missing symbol {sym}");
        }
        // Verify exact i14 split identity for all q in -16256..=16256
        for q in -16256i32..=16256 {
            let qh = (q + 64) >> 7;
            let ql = q - (qh << 7);
            assert!((-127..=127).contains(&qh), "qh out of range at q={q}: {qh}");
            assert!((-64..=63).contains(&ql), "ql out of range at q={q}: {ql}");
            assert_eq!(qh * 128 + ql, q, "split mismatch at q={q}");
        }
        if let Ok(drv) = crate::driver::CudaDriver::load() {
            if let Ok(dev) = drv.device_get(0) {
                if let Ok(ctx) = drv.create_context(dev) {
                    let hdr = ".version 8.0\n.target sm_80\n.address_size 64\n\n";
                    for (name, body) in [
                        ("xsum_dual", emit_xsum_kernel(true)),
                        ("xsum", emit_xsum_kernel(false)),
                        ("m1_dual", emit_exact_m1_kernel(true)),
                        ("m1", emit_exact_m1_kernel(false)),
                        ("m1_4nb_dual", emit_exact_m1_4nb_kernel(true)),
                        ("m1_4nb", emit_exact_m1_4nb_kernel(false)),
                        ("m8r_dual", emit_exact_ed8_reg_kernel(true)),
                        ("m8r", emit_exact_ed8_reg_kernel(false)),
                        ("m8r_4nb_dual", emit_exact_ed8_reg_4nb_kernel(true)),
                        ("m8r_4nb", emit_exact_ed8_reg_4nb_kernel(false)),
                        ("m8_dual", emit_exact_matmul_kernel(true, false)),
                        ("m8", emit_exact_matmul_kernel(false, false)),
                        ("m32_dual", emit_exact_matmul_kernel(true, true)),
                        ("m32", emit_exact_matmul_kernel(false, true)),
                    ] {
                        let k = format!("{hdr}{body}");
                        let r = drv.load_ptx(&k);
                        eprintln!("[jit {name:12}] {:?}", r.as_ref().map(|_| "OK"));
                        if let Ok(m) = r { drv.unload_module(m); }
                    }
                    let res = drv.load_ptx(&ptx);
                    if let Ok(m) = res {
                        drv.unload_module(m);
                    }
                    drv.destroy_context(ctx);
                    res.expect("ptx_dsv41_exact PTX JIT failed on local GPU");
                }
            }
        }
    }

    #[test]
    fn ptx_dsv41_cycle23_ptxas_zero_spills() {
        let ptxas = std::env::var("PTXAS_BIN").unwrap_or_else(|_| "ptxas".to_string());
        if std::process::Command::new(&ptxas).arg("--version").output().is_err() {
            return;
        }
        let modules = [
            ("ptx_dsv41_exact", build_dsv41_exact_ptx()),
            ("ptx_dsv41_halfint", crate::ptx_dsv41_halfint::build_dsv41_halfint_ptx()),
            ("ptx_dsv41_gemm", crate::ptx_dsv41_gemm::build_ptx()),
            ("ptx_dsv41_batch", crate::ptx_dsv41_batch::build_dsv41_batch_ptx()),
        ];
        let tmp = std::env::temp_dir();
        for arch in ["sm_120", "sm_89"] {
            for (mname, src) in &modules {
                let p_ptx = tmp.join(format!("cocoon_{mname}_{arch}.ptx"));
                let p_out = tmp.join(format!("cocoon_{mname}_{arch}.cubin"));
                std::fs::write(&p_ptx, src).unwrap();
                let out = std::process::Command::new(&ptxas)
                    .args([&format!("-arch={arch}"), "-v", "-o"])
                    .arg(&p_out)
                    .arg(&p_ptx)
                    .output()
                    .expect("failed to run ptxas");
                let stderr = String::from_utf8_lossy(&out.stderr);
                let _ = std::fs::remove_file(&p_ptx);
                let _ = std::fs::remove_file(&p_out);
                assert!(out.status.success(), "ptxas failed on {mname} ({arch}):\n{stderr}");
                let mut cur_fn = String::new();
                for line in stderr.lines() {
                    if line.contains("Compiling entry function") {
                        cur_fn = line.to_string();
                    }
                    if line.contains("spill stores") {
                        let is_new = cur_fn.contains("_4nb_")
                            || cur_fn.contains("_m32_")
                            || cur_fn.contains("q8_gemm_4row")
                            || cur_fn.contains("f16_gemm_8row")
                            || cur_fn.contains("splitkv");
                        if is_new {
                            eprintln!("[ptxas {arch}] {cur_fn} => {line}");
                        }
                        assert!(
                            line.contains("0 bytes spill stores, 0 bytes spill loads"),
                            "REGISTER SPILL in {mname} ({arch}) {cur_fn}: {line}"
                        );
                    }
                }
            }
        }
    }
}
