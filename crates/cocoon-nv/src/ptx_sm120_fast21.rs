//! Arena B V21 Coalesced Native Blackwell `mxf4nvf4` Unified Decode & Wide-Batch Verify Suite (`ptx_sm120_fast21.rs`).
//!
//! Solves the GeForce Blackwell (`sm_120`) `104.8 TFLOP/s` half-rate `f16.f32` MMA compute wall at
//! `M = 16..64` by running native `838 TFLOP/s` `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`
//! with 100% coalesced 128-bit (`v4.u32`, 64-byte cache-line) weight & activation loads, in-register
//! 4-shuffle quad transposes, 64-bit (`v2.u32`) paired scale loads, zero K-loop shared memory, zero
//! K-loop `bar.sync`, and unified 4-warp (`SK = 4`, 128 threads) binary-tree reduction `((w0+w1)+(w2+w3))`.
//!
//! 9 kernels (Blackwell `sm_120a` / `sm_121a` ONLY — never loaded on Hopper/Ada/Ampere, zero frozen PTX touched):
//!  1. `sm120_mxf4_coal_dec_bm8_bn16_sk4_f32`     (`BM =  8`, `M = 1..8`)
//!  2. `sm120_mxf4_coal_dec_bm16_bn16_sk4_f32`    (`BM = 16`, `M = 9..16`, 1x weight read)
//!  3. `sm120_mxf4_coal_dec_bm32_bn16_sk4_f32`    (`BM = 32`, `M = 17..64`, 1x weight read)
//!  4. `sm120_mxf4_coal_swiglu_bm8_bn16_sk4_f32`  (`BM =  8`, fused Gate+Up+SwiGLU)
//!  5. `sm120_mxf4_coal_swiglu_bm16_bn16_sk4_f32` (`BM = 16`, fused Gate+Up+SwiGLU)
//!  6. `sm120_mxf4_coal_swiglu_bm32_bn16_sk4_f32` (`BM = 32`, fused Gate+Up+SwiGLU)
//!  7. `sm120_mxf4_coal_multi3_bm8_bn16_sk4_f32`  (`BM =  8`, 1-launch 2/3-matrix fused decode)
//!  8. `sm120_mxf4_coal_multi3_bm16_bn16_sk4_f32` (`BM = 16`, 1-launch 2/3-matrix fused decode)
//!  9. `sm120_mxf4_coal_multi3_bm32_bn16_sk4_f32` (`BM = 32`, 1-launch 2/3-matrix fused decode)
//!
//! All `bm8` / `bm16` / `bm32` variants execute the exact same `m16n8k64` instructions in the exact
//! same K-order per warp with the exact same 4-warp binary tree reduction, guaranteeing `0-ULP`
//! bit-identity across `M = 1..64` (`BI64` invariant, `off == spec_verify == B=8`).

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_fast21.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

/// Emit deterministic 4-warp binary tree reduction `((w0+w1)+(w2+w3))` from `[ptr + w*512]` into `d0..d3`.
fn emit_sk4_tree_reduce(out: &mut String, ptr: &str, d0: &str, d1: &str, d2: &str, d3: &str) {
    let _ = writeln!(
        out,
        "    ld.shared.v4.f32 {{{d0}, {d1}, {d2}, {d3}}}, [{ptr} +    0];\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{ptr} +  512];\n\
         \x20   add.rn.f32 {d0}, {d0}, %fx0; add.rn.f32 {d1}, {d1}, %fx1; add.rn.f32 {d2}, {d2}, %fx2; add.rn.f32 {d3}, {d3}, %fx3;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{ptr} + 1024];\n\
         \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [{ptr} + 1536];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5; add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
         \x20   add.rn.f32 {d0}, {d0}, %fx0; add.rn.f32 {d1}, {d1}, %fx1; add.rn.f32 {d2}, {d2}, %fx2; add.rn.f32 {d3}, {d3}, %fx3;"
    );
}

/// Emit in-register 4x4 warp-quad transpose across lanes `t = lane & 3 in 0..3`:
/// Input: lane `t` holds 4 contiguous `u32`s `v0..v3` at byte offset `t*16` (`64` bytes total = `128` nibbles).
/// Output:
/// - `m0_lo` = `u[t]`,      `m0_hi` = `u[4 + t]`  (first `k64` MMA fragment)
/// - `m1_lo` = `u[8 + t]`,  `m1_hi` = `u[12 + t]` (second `k64` MMA fragment)
fn emit_quad_transpose_4x4(
    out: &mut String,
    v0: &str,
    v1: &str,
    v2: &str,
    v3: &str,
    m0_lo: &str,
    m0_hi: &str,
    m1_lo: &str,
    m1_hi: &str,
) {
    let _ = writeln!(
        out,
        "    selp.b32 %qt0, {v0}, {v1}, %p_odd;\n\
         \x20   shfl.sync.bfly.b32 %qt1, %qt0, 1, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 %qa0, %qt1, {v0}, %p_odd;\n\
         \x20   selp.b32 %qa1, {v1}, %qt1, %p_odd;\n\
         \x20   selp.b32 %qt0, {v2}, {v3}, %p_odd;\n\
         \x20   shfl.sync.bfly.b32 %qt1, %qt0, 1, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 %qa2, %qt1, {v2}, %p_odd;\n\
         \x20   selp.b32 %qa3, {v3}, %qt1, %p_odd;\n\
         \x20   selp.b32 %qt0, %qa0, %qa2, %p_hi;\n\
         \x20   shfl.sync.bfly.b32 %qt1, %qt0, 2, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 {m0_lo}, %qt1, %qa0, %p_hi;\n\
         \x20   selp.b32 {m1_lo}, %qa2, %qt1, %p_hi;\n\
         \x20   selp.b32 %qt0, %qa1, %qa3, %p_hi;\n\
         \x20   shfl.sync.bfly.b32 %qt1, %qt0, 2, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 {m0_hi}, %qt1, %qa1, %p_hi;\n\
         \x20   selp.b32 {m1_hi}, %qa3, %qt1, %p_hi;"
    );
}

/// Emit `sm120_mxf4_coal_dec_bm{bm}_bn16_sk4_f32` (`bm` in `{8, 16, 32}`).
/// `K % 128 == 0`. `0-ULP` identical across `bm in {8, 16, 32}` and `M in 1..64`.
fn emit_dec_kernel(out: &mut String, bm: usize) {
    let tiles = bm / 8;
    let m_shift = match bm {
        8 => 3,
        16 => 4,
        _ => 5,
    };
    let s_red_bytes = tiles * 2048;
    let acc_count = tiles * 4;
    let lbl = format!("MXC21D_{bm}");

    let _ = writeln!(
        out,
        ".visible .entry sm120_mxf4_coal_dec_bm{bm}_bn16_sk4_f32(\n\
         \x20   .param .u64 p_xb,\n\
         \x20   .param .u64 p_xs,\n\
         \x20   .param .u64 p_w,\n\
         \x20   .param .u64 p_ws,\n\
         \x20   .param .f32 p_scale2,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_accum_scale,\n\
         \x20   .param .u32 p_M,\n\
         \x20   .param .u32 p_N,\n\
         \x20   .param .u32 p_K\n\
         )\n\
         {{\n\
         \x20   .shared .align 16 .b8 s_red[{s_red_bytes}];\n\
         \x20   .reg .pred %p<16>, %p_odd, %p_hi, %pr<{tiles}>, %psb<{tiles}>;\n\
         \x20   .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1;\n\
         \x20   .reg .b32  %b0_0, %b1_0, %b0_1, %b1_1, %sfa0, %sfa1, %sfb0, %sfb1;\n\
         \x20   .reg .b32  %v<4>, %qt<2>, %qa<4>;\n\
         \x20   .reg .u32  %r<32>;\n\
         \x20   .reg .u64  %rd<28>, %rd_x8, %rd_xs8;\n\
         \x20   .reg .f32  %c<{acc_count}>, %fx<8>, %fsc2;\n\
         \x20   ld.param.u64 %rd0, [p_xb];\n\
         \x20   ld.param.u64 %rd1, [p_xs];\n\
         \x20   ld.param.u64 %rd2, [p_w];\n\
         \x20   ld.param.u64 %rd3, [p_ws];\n\
         \x20   ld.param.f32 %fsc2, [p_scale2];\n\
         \x20   ld.param.u64 %rd4, [p_out];\n\
         \x20   ld.param.u64 %rd20, [p_accum_scale];\n\
         \x20   ld.param.u32 %r10, [p_M];\n\
         \x20   ld.param.u32 %r11, [p_N];\n\
         \x20   ld.param.u32 %r12, [p_K];\n\
         \x20   mov.u32 %r0, %tid.x;\n\
         \x20   shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
         \x20   shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
         \x20   and.b32 %r26, %r4, 1; setp.ne.u32 %p_odd, %r26, 0;\n\
         \x20   and.b32 %r26, %r4, 2; setp.ne.u32 %p_hi, %r26, 0;\n\
         \x20   mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
         \x20   mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, {m_shift};\n\
         \x20   setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_{lbl}_EXIT;\n\
         \x20   sub.u32 %r19, %r10, %r6; min.u32 %r19, %r19, {bm};\n\
         \x20   add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
         \x20   setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
         \x20   shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
         \x20   mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd2, %rd5;\n\
         \x20   shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;\n\
         \x20   mov.u64 %rd_x8, %rd16;\n\
         \x20   shr.u32 %r13, %r12, 4;\n\
         \x20   shl.b32 %r27, %r13, 3; cvt.u64.u32 %rd_xs8, %r27;\n\
         \x20   setp.eq.u32 %p6, %r4, 0; setp.eq.u32 %p7, %r4, 1;\n\
         \x20   and.pred %p4, %p6, %p9; and.pred %p5, %p7, %p10; or.pred %p11, %p4, %p5;\n\
         \x20   selp.u32 %r16, %r7, %r8, %p6;\n\
         \x20   mul.wide.u32 %rd6, %r16, %r13; add.u64 %rd6, %rd3, %rd6;\n\
         \x20   add.u32 %r17, %r6, %r3;\n\
         \x20   mul.wide.u32 %rd7, %r17, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd0, %rd7;\n\
         \x20   mul.wide.u32 %rd9, %r17, %r13; add.u64 %rd9, %rd1, %rd9;"
    );
    for t in 0..tiles {
        if t == 0 {
            out.push_str("    setp.lt.u32 %pr0, %r3, %r19; and.pred %psb0, %p6, %pr0;\n");
        } else {
            let off = t * 8;
            let _ = writeln!(
                out,
                "    add.u32 %r26, %r3, {off}; setp.lt.u32 %pr{t}, %r26, %r19; and.pred %psb{t}, %p6, %pr{t};"
            );
        }
    }
    out.push_str("    shr.u32 %r15, %r12, 7;\n");
    for i in 0..acc_count {
        let _ = writeln!(out, "    mov.f32 %c{i}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    mov.u32 %r18, %r1;\n\
         L_{lbl}_KB:\n\
         \x20   setp.ge.u32 %p1, %r18, %r15;\n\
         \x20   @%p1 bra L_{lbl}_RED;\n\
         \x20   shl.b32 %r20, %r18, 6; cvt.u64.u32 %rd10, %r20;\n\
         \x20   shl.b32 %r21, %r18, 3; cvt.u64.u32 %rd11, %r21;\n\
         \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
         \x20   add.u64 %rd12, %rd5, %rd10;\n\
         \x20   @%p9 ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd12];"
    );
    emit_quad_transpose_4x4(out, "%v0", "%v1", "%v2", "%v3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
    out.push_str(
        "    mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
         \x20   add.u64 %rd12, %rd12, %rd16;\n\
         \x20   @%p10 ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd12];\n",
    );
    emit_quad_transpose_4x4(out, "%v0", "%v1", "%v2", "%v3", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
    out.push_str(
        "    mov.b32 %sfa0, 0; mov.b32 %sfa1, 0;\n\
         \x20   add.u64 %rd14, %rd6, %rd11;\n\
         \x20   @%p11 ld.global.nc.v2.u32 {%sfa0, %sfa1}, [%rd14];\n\
         \x20   add.u64 %rd13, %rd7, %rd10;\n\
         \x20   add.u64 %rd15, %rd9, %rd11;\n",
    );
    for t in 0..tiles {
        if t > 0 {
            out.push_str("    add.u64 %rd13, %rd13, %rd_x8; add.u64 %rd15, %rd15, %rd_xs8;\n");
        }
        let b = t * 4;
        let _ = writeln!(
            out,
            "    mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
             \x20   @%pr{t} ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd13];"
        );
        emit_quad_transpose_4x4(out, "%v0", "%v1", "%v2", "%v3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
        let _ = writeln!(
            out,
            "    mov.b32 %sfb0, 0; mov.b32 %sfb1, 0;\n\
             \x20   @%psb{t} ld.global.nc.v2.u32 {{%sfb0, %sfb1}}, [%rd15];\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, %sfa0, {{0, 0}}, %sfb0, {{0, 0}};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, %sfa1, {{0, 0}}, %sfb1, {{0, 0}};",
            b0 = b,
            b1 = b + 1,
            b2 = b + 2,
            b3 = b + 3
        );
    }
    let _ = writeln!(
        out,
        "    add.u32 %r18, %r18, 4;\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_RED:\n\
         \x20   mov.u64 %rd17, s_red;\n\
         \x20   shl.b32 %r22, %r1, 9; shl.b32 %r23, %r2, 4; add.u32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;"
    );
    for t in 0..tiles {
        let off = t * 2048;
        let b = t * 4;
        let _ = writeln!(
            out,
            "    st.shared.v4.f32 [%rd18 + {off}], {{%c{}, %c{}, %c{}, %c{}}};",
            b,
            b + 1,
            b + 2,
            b + 3
        );
    }
    let _ = writeln!(
        out,
        "    bar.sync 0;\n\
         \x20   setp.ge.u32 %p2, %r1, {tiles}; @%p2 bra L_{lbl}_EXIT;\n\
         \x20   shl.b32 %r22, %r1, 11; add.u32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;"
    );
    emit_sk4_tree_reduce(out, "%rd18", "%c0", "%c1", "%c2", "%c3");
    let _ = writeln!(
        out,
        "    mul.rn.f32 %c0, %c0, %fsc2; mul.rn.f32 %c1, %c1, %fsc2; mul.rn.f32 %c2, %c2, %fsc2; mul.rn.f32 %c3, %c3, %fsc2;\n\
         \x20   setp.ne.u64 %p12, %rd20, 0;\n\
         \x20   shl.b32 %r24, %r1, 3; shl.b32 %r25, %r4, 1; add.u32 %r24, %r24, %r25;\n\
         \x20   setp.lt.u32 %p3, %r24, %r19; @!%p3 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r25, %r6, %r24;\n\
         \x20   mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd18, %r7; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;\n\
         \x20   @!%p12 bra L_{lbl}_S0;\n\
         \x20   cvt.u64.u32 %rd21, %r25; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd20, %rd21; ld.global.nc.f32 %fx0, [%rd21];\n\
         \x20   @%p9  ld.global.f32 %fx1, [%rd19 +  0]; @%p9  fma.rn.f32 %c0, %c0, %fx0, %fx1;\n\
         \x20   @%p10 ld.global.f32 %fx2, [%rd19 + 32]; @%p10 fma.rn.f32 %c2, %c2, %fx0, %fx2;\n\
         L_{lbl}_S0:\n\
         \x20   @%p9  st.global.f32 [%rd19 +  0], %c0;\n\
         \x20   @%p10 st.global.f32 [%rd19 + 32], %c2;\n\
         \x20   add.u32 %r24, %r24, 1;\n\
         \x20   setp.lt.u32 %p4, %r24, %r19; @!%p4 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r25, %r6, %r24;\n\
         \x20   mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd18, %r7; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;\n\
         \x20   @!%p12 bra L_{lbl}_S1;\n\
         \x20   cvt.u64.u32 %rd21, %r25; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd20, %rd21; ld.global.nc.f32 %fx0, [%rd21];\n\
         \x20   @%p9  ld.global.f32 %fx1, [%rd19 +  0]; @%p9  fma.rn.f32 %c1, %c1, %fx0, %fx1;\n\
         \x20   @%p10 ld.global.f32 %fx2, [%rd19 + 32]; @%p10 fma.rn.f32 %c3, %c3, %fx0, %fx2;\n\
         L_{lbl}_S1:\n\
         \x20   @%p9  st.global.f32 [%rd19 +  0], %c1;\n\
         \x20   @%p10 st.global.f32 [%rd19 + 32], %c3;\n\
         L_{lbl}_EXIT:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emit `sm120_mxf4_coal_swiglu_bm{bm}_bn16_sk4_f32` (`bm` in `{8, 16, 32}`).
/// Loads `X` ONCE per K-step across both Gate and Up projections (`0-ULP` across `M = 1..64`).
fn emit_swiglu_kernel(out: &mut String, bm: usize) {
    let tiles = bm / 8;
    let m_shift = match bm {
        8 => 3,
        16 => 4,
        _ => 5,
    };
    let half_red = tiles * 2048;
    let s_red_bytes = half_red * 2;
    let acc_count = tiles * 4;
    let lbl = format!("MXC21S_{bm}");

    let _ = writeln!(
        out,
        ".visible .entry sm120_mxf4_coal_swiglu_bm{bm}_bn16_sk4_f32(\n\
         \x20   .param .u64 p_xb,\n\
         \x20   .param .u64 p_xs,\n\
         \x20   .param .u64 p_wg,\n\
         \x20   .param .u64 p_wgs,\n\
         \x20   .param .f32 p_s2g,\n\
         \x20   .param .u64 p_wu,\n\
         \x20   .param .u64 p_wus,\n\
         \x20   .param .f32 p_s2u,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u32 p_M,\n\
         \x20   .param .u32 p_I,\n\
         \x20   .param .u32 p_K\n\
         )\n\
         {{\n\
         \x20   .shared .align 16 .b8 s_red[{s_red_bytes}];\n\
         \x20   .reg .pred %p<16>, %p_odd, %p_hi, %pr<{tiles}>, %psb<{tiles}>;\n\
         \x20   .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1, %sfa0, %sfa1;\n\
         \x20   .reg .b32  %xba<{tiles}>, %xbb<{tiles}>, %xbc<{tiles}>, %xbd<{tiles}>, %xsfa<{tiles}>, %xsfb<{tiles}>;\n\
         \x20   .reg .b32  %v<4>, %qt<2>, %qa<4>;\n\
         \x20   .reg .u32  %r<32>;\n\
         \x20   .reg .u64  %rd<28>, %rd_x8, %rd_xs8;\n\
         \x20   .reg .f32  %cg<{acc_count}>, %cu<{acc_count}>, %fx<8>, %ft<4>, %fs2g, %fs2u;\n\
         \x20   ld.param.u64 %rd0, [p_xb];\n\
         \x20   ld.param.u64 %rd1, [p_xs];\n\
         \x20   ld.param.u64 %rd2, [p_wg];\n\
         \x20   ld.param.u64 %rd3, [p_wgs];\n\
         \x20   ld.param.f32 %fs2g, [p_s2g];\n\
         \x20   ld.param.u64 %rd20, [p_wu];\n\
         \x20   ld.param.u64 %rd21, [p_wus];\n\
         \x20   ld.param.f32 %fs2u, [p_s2u];\n\
         \x20   ld.param.u64 %rd4, [p_out];\n\
         \x20   ld.param.u32 %r10, [p_M];\n\
         \x20   ld.param.u32 %r11, [p_I];\n\
         \x20   ld.param.u32 %r12, [p_K];\n\
         \x20   mov.u32 %r0, %tid.x;\n\
         \x20   shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
         \x20   shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
         \x20   and.b32 %r26, %r4, 1; setp.ne.u32 %p_odd, %r26, 0;\n\
         \x20   and.b32 %r26, %r4, 2; setp.ne.u32 %p_hi, %r26, 0;\n\
         \x20   mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
         \x20   mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, {m_shift};\n\
         \x20   setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_{lbl}_EXIT;\n\
         \x20   sub.u32 %r19, %r10, %r6; min.u32 %r19, %r19, {bm};\n\
         \x20   add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
         \x20   setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
         \x20   shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
         \x20   mul.wide.u32 %rd12, %r7, %r14; cvt.u64.u32 %rd13, %r9; add.u64 %rd12, %rd12, %rd13;\n\
         \x20   add.u64 %rd5, %rd2, %rd12; add.u64 %rd22, %rd20, %rd12;\n\
         \x20   shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;\n\
         \x20   mov.u64 %rd_x8, %rd16;\n\
         \x20   shr.u32 %r13, %r12, 4;\n\
         \x20   shl.b32 %r27, %r13, 3; cvt.u64.u32 %rd_xs8, %r27;\n\
         \x20   setp.eq.u32 %p6, %r4, 0; setp.eq.u32 %p7, %r4, 1;\n\
         \x20   and.pred %p4, %p6, %p9; and.pred %p5, %p7, %p10; or.pred %p11, %p4, %p5;\n\
         \x20   selp.u32 %r16, %r7, %r8, %p6;\n\
         \x20   mul.wide.u32 %rd12, %r16, %r13;\n\
         \x20   add.u64 %rd6, %rd3, %rd12; add.u64 %rd23, %rd21, %rd12;\n\
         \x20   add.u32 %r17, %r6, %r3;\n\
         \x20   mul.wide.u32 %rd7, %r17, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd0, %rd7;\n\
         \x20   mul.wide.u32 %rd9, %r17, %r13; add.u64 %rd9, %rd1, %rd9;"
    );
    for t in 0..tiles {
        if t == 0 {
            out.push_str("    setp.lt.u32 %pr0, %r3, %r19; and.pred %psb0, %p6, %pr0;\n");
        } else {
            let off = t * 8;
            let _ = writeln!(
                out,
                "    add.u32 %r26, %r3, {off}; setp.lt.u32 %pr{t}, %r26, %r19; and.pred %psb{t}, %p6, %pr{t};"
            );
        }
    }
    out.push_str("    shr.u32 %r15, %r12, 7;\n");
    for i in 0..acc_count {
        let _ = writeln!(out, "    mov.f32 %cg{i}, 0.0; mov.f32 %cu{i}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    mov.u32 %r18, %r1;\n\
         L_{lbl}_KB:\n\
         \x20   setp.ge.u32 %p1, %r18, %r15;\n\
         \x20   @%p1 bra L_{lbl}_RED;\n\
         \x20   shl.b32 %r20, %r18, 6; cvt.u64.u32 %rd10, %r20;\n\
         \x20   shl.b32 %r21, %r18, 3; cvt.u64.u32 %rd11, %r21;\n\
         \x20   add.u64 %rd13, %rd7, %rd10;\n\
         \x20   add.u64 %rd15, %rd9, %rd11;"
    );
    // Load X once for all tiles (shared between Gate and Up)
    for t in 0..tiles {
        if t > 0 {
            out.push_str("    add.u64 %rd13, %rd13, %rd_x8; add.u64 %rd15, %rd15, %rd_xs8;\n");
        }
        let _ = writeln!(
            out,
            "    mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
             \x20   @%pr{t} ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd13];"
        );
        emit_quad_transpose_4x4(
            out,
            "%v0",
            "%v1",
            "%v2",
            "%v3",
            &format!("%xba{t}"),
            &format!("%xbb{t}"),
            &format!("%xbc{t}"),
            &format!("%xbd{t}"),
        );
        let _ = writeln!(
            out,
            "    mov.b32 %xsfa{t}, 0; mov.b32 %xsfb{t}, 0;\n\
             \x20   @%psb{t} ld.global.nc.v2.u32 {{%xsfa{t}, %xsfb{t}}}, [%rd15];"
        );
    }
    // Gate projection
    out.push_str(
        "    mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
         \x20   add.u64 %rd12, %rd5, %rd10;\n\
         \x20   @%p9 ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd12];\n",
    );
    emit_quad_transpose_4x4(out, "%v0", "%v1", "%v2", "%v3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
    out.push_str(
        "    mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
         \x20   add.u64 %rd12, %rd12, %rd16;\n\
         \x20   @%p10 ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd12];\n",
    );
    emit_quad_transpose_4x4(out, "%v0", "%v1", "%v2", "%v3", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
    out.push_str(
        "    mov.b32 %sfa0, 0; mov.b32 %sfa1, 0;\n\
         \x20   add.u64 %rd14, %rd6, %rd11;\n\
         \x20   @%p11 ld.global.nc.v2.u32 {%sfa0, %sfa1}, [%rd14];\n",
    );
    for t in 0..tiles {
        let b = t * 4;
        let _ = writeln!(
            out,
            "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cg{b0}, %cg{b1}, %cg{b2}, %cg{b3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%xba{t}, %xbb{t}}}, {{%cg{b0}, %cg{b1}, %cg{b2}, %cg{b3}}}, %sfa0, {{0, 0}}, %xsfa{t}, {{0, 0}};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cg{b0}, %cg{b1}, %cg{b2}, %cg{b3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%xbc{t}, %xbd{t}}}, {{%cg{b0}, %cg{b1}, %cg{b2}, %cg{b3}}}, %sfa1, {{0, 0}}, %xsfb{t}, {{0, 0}};",
            b0 = b,
            b1 = b + 1,
            b2 = b + 2,
            b3 = b + 3
        );
    }
    // Up projection
    out.push_str(
        "    mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
         \x20   add.u64 %rd12, %rd22, %rd10;\n\
         \x20   @%p9 ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd12];\n",
    );
    emit_quad_transpose_4x4(out, "%v0", "%v1", "%v2", "%v3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
    out.push_str(
        "    mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
         \x20   add.u64 %rd12, %rd12, %rd16;\n\
         \x20   @%p10 ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd12];\n",
    );
    emit_quad_transpose_4x4(out, "%v0", "%v1", "%v2", "%v3", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
    out.push_str(
        "    mov.b32 %sfa0, 0; mov.b32 %sfa1, 0;\n\
         \x20   add.u64 %rd14, %rd23, %rd11;\n\
         \x20   @%p11 ld.global.nc.v2.u32 {%sfa0, %sfa1}, [%rd14];\n",
    );
    for t in 0..tiles {
        let b = t * 4;
        let _ = writeln!(
            out,
            "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cu{b0}, %cu{b1}, %cu{b2}, %cu{b3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%xba{t}, %xbb{t}}}, {{%cu{b0}, %cu{b1}, %cu{b2}, %cu{b3}}}, %sfa0, {{0, 0}}, %xsfa{t}, {{0, 0}};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cu{b0}, %cu{b1}, %cu{b2}, %cu{b3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%xbc{t}, %xbd{t}}}, {{%cu{b0}, %cu{b1}, %cu{b2}, %cu{b3}}}, %sfa1, {{0, 0}}, %xsfb{t}, {{0, 0}};",
            b0 = b,
            b1 = b + 1,
            b2 = b + 2,
            b3 = b + 3
        );
    }
    let _ = writeln!(
        out,
        "    add.u32 %r18, %r18, 4;\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_RED:\n\
         \x20   mov.u64 %rd17, s_red;\n\
         \x20   shl.b32 %r22, %r1, 9; shl.b32 %r23, %r2, 4; add.u32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;"
    );
    for t in 0..tiles {
        let off_g = t * 2048;
        let off_u = half_red + off_g;
        let b = t * 4;
        let _ = writeln!(
            out,
            "    st.shared.v4.f32 [%rd18 + {off_g}], {{%cg{}, %cg{}, %cg{}, %cg{}}};\n\
             \x20   st.shared.v4.f32 [%rd18 + {off_u}], {{%cu{}, %cu{}, %cu{}, %cu{}}};",
            b,
            b + 1,
            b + 2,
            b + 3,
            b,
            b + 1,
            b + 2,
            b + 3
        );
    }
    let _ = writeln!(
        out,
        "    bar.sync 0;\n\
         \x20   setp.ge.u32 %p2, %r1, {tiles}; @%p2 bra L_{lbl}_EXIT;\n\
         \x20   shl.b32 %r22, %r1, 11; add.u32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;"
    );
    emit_sk4_tree_reduce(out, "%rd18", "%cg0", "%cg1", "%cg2", "%cg3");
    let _ = writeln!(
        out,
        "    mul.rn.f32 %cg0, %cg0, %fs2g; mul.rn.f32 %cg1, %cg1, %fs2g; mul.rn.f32 %cg2, %cg2, %fs2g; mul.rn.f32 %cg3, %cg3, %fs2g;\n\
         \x20   add.u64 %rd18, %rd18, {half_red};"
    );
    emit_sk4_tree_reduce(out, "%rd18", "%cu0", "%cu1", "%cu2", "%cu3");
    let _ = writeln!(
        out,
        "    mul.rn.f32 %cu0, %cu0, %fs2u; mul.rn.f32 %cu1, %cu1, %fs2u; mul.rn.f32 %cu2, %cu2, %fs2u; mul.rn.f32 %cu3, %cu3, %fs2u;\n\
         \x20   mul.rn.f32 %ft0, %cg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0; mul.rn.f32 %cg0, %cg0, %ft0; mul.rn.f32 %cg0, %cg0, %cu0;\n\
         \x20   mul.rn.f32 %ft1, %cg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1; mul.rn.f32 %cg1, %cg1, %ft1; mul.rn.f32 %cg1, %cg1, %cu1;\n\
         \x20   mul.rn.f32 %ft2, %cg2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.rn.f32 %ft2, %ft2; mul.rn.f32 %cg2, %cg2, %ft2; mul.rn.f32 %cg2, %cg2, %cu2;\n\
         \x20   mul.rn.f32 %ft3, %cg3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.rn.f32 %ft3, %ft3; mul.rn.f32 %cg3, %cg3, %ft3; mul.rn.f32 %cg3, %cg3, %cu3;\n\
         \x20   shl.b32 %r24, %r1, 3; shl.b32 %r25, %r4, 1; add.u32 %r24, %r24, %r25;\n\
         \x20   setp.lt.u32 %p3, %r24, %r19; @!%p3 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r25, %r6, %r24;\n\
         \x20   mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd18, %r7; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;\n\
         \x20   @%p9  st.global.f32 [%rd19 +  0], %cg0;\n\
         \x20   @%p10 st.global.f32 [%rd19 + 32], %cg2;\n\
         \x20   add.u32 %r24, %r24, 1;\n\
         \x20   setp.lt.u32 %p4, %r24, %r19; @!%p4 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r25, %r6, %r24;\n\
         \x20   mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd18, %r7; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;\n\
         \x20   @%p9  st.global.f32 [%rd19 +  0], %cg1;\n\
         \x20   @%p10 st.global.f32 [%rd19 + 32], %cg3;\n\
         L_{lbl}_EXIT:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emit `sm120_mxf4_coal_multi3_bm{bm}_bn16_sk4_f32` (`bm` in `{8, 16, 32}`).
/// 1-launch 2- or 3-matrix fused projection sharing pre-quantized `(p_xb, p_xs)`.
fn emit_multi3_kernel(out: &mut String, bm: usize) {
    let tiles = bm / 8;
    let m_shift = match bm {
        8 => 3,
        16 => 4,
        _ => 5,
    };
    let s_red_bytes = tiles * 2048;
    let acc_count = tiles * 4;
    let lbl = format!("MXC21M_{bm}");

    let _ = writeln!(
        out,
        ".visible .entry sm120_mxf4_coal_multi3_bm{bm}_bn16_sk4_f32(\n\
         \x20   .param .u64 p_xb,\n\
         \x20   .param .u64 p_xs,\n\
         \x20   .param .u64 p_w0, .param .u64 p_s0, .param .f32 p_sc0, .param .u64 p_o0, .param .u32 p_n0, .param .u32 p_t0,\n\
         \x20   .param .u64 p_w1, .param .u64 p_s1, .param .f32 p_sc1, .param .u64 p_o1, .param .u32 p_n1, .param .u32 p_t1,\n\
         \x20   .param .u64 p_w2, .param .u64 p_s2, .param .f32 p_sc2, .param .u64 p_o2, .param .u32 p_n2,\n\
         \x20   .param .u32 p_M,\n\
         \x20   .param .u32 p_K\n\
         )\n\
         {{\n\
         \x20   .shared .align 16 .b8 s_red[{s_red_bytes}];\n\
         \x20   .reg .pred %p<16>, %p_odd, %p_hi, %pr<{tiles}>, %psb<{tiles}>;\n\
         \x20   .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1;\n\
         \x20   .reg .b32  %b0_0, %b1_0, %b0_1, %b1_1, %sfa0, %sfa1, %sfb0, %sfb1;\n\
         \x20   .reg .b32  %v<4>, %qt<2>, %qa<4>;\n\
         \x20   .reg .u32  %r<36>;\n\
         \x20   .reg .u64  %rd<28>, %rd_x8, %rd_xs8;\n\
         \x20   .reg .f32  %c<{acc_count}>, %fx<8>, %fsc2;\n\
         \x20   ld.param.u64 %rd0, [p_xb];\n\
         \x20   ld.param.u64 %rd1, [p_xs];\n\
         \x20   ld.param.u32 %r10, [p_M];\n\
         \x20   ld.param.u32 %r12, [p_K];\n\
         \x20   ld.param.u32 %r30, [p_t0];\n\
         \x20   ld.param.u32 %r31, [p_t1];\n\
         \x20   mov.u32 %r32, %ctaid.x;\n\
         \x20   setp.lt.u32 %p0, %r32, %r30;\n\
         \x20   @%p0 bra L_{lbl}_SEL0;\n\
         \x20   sub.u32 %r32, %r32, %r30;\n\
         \x20   setp.lt.u32 %p0, %r32, %r31;\n\
         \x20   @%p0 bra L_{lbl}_SEL1;\n\
         \x20   sub.u32 %r32, %r32, %r31;\n\
         \x20   ld.param.u64 %rd2, [p_w2]; ld.param.u64 %rd3, [p_s2]; ld.param.f32 %fsc2, [p_sc2];\n\
         \x20   ld.param.u64 %rd4, [p_o2]; ld.param.u32 %r11, [p_n2];\n\
         \x20   bra L_{lbl}_SELD;\n\
         L_{lbl}_SEL0:\n\
         \x20   ld.param.u64 %rd2, [p_w0]; ld.param.u64 %rd3, [p_s0]; ld.param.f32 %fsc2, [p_sc0];\n\
         \x20   ld.param.u64 %rd4, [p_o0]; ld.param.u32 %r11, [p_n0];\n\
         \x20   bra L_{lbl}_SELD;\n\
         L_{lbl}_SEL1:\n\
         \x20   ld.param.u64 %rd2, [p_w1]; ld.param.u64 %rd3, [p_s1]; ld.param.f32 %fsc2, [p_sc1];\n\
         \x20   ld.param.u64 %rd4, [p_o1]; ld.param.u32 %r11, [p_n1];\n\
         L_{lbl}_SELD:\n\
         \x20   mov.u32 %r0, %tid.x;\n\
         \x20   shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
         \x20   shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
         \x20   and.b32 %r26, %r4, 1; setp.ne.u32 %p_odd, %r26, 0;\n\
         \x20   and.b32 %r26, %r4, 2; setp.ne.u32 %p_hi, %r26, 0;\n\
         \x20   shl.b32 %r5, %r32, 4;\n\
         \x20   mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, {m_shift};\n\
         \x20   setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_{lbl}_EXIT;\n\
         \x20   sub.u32 %r19, %r10, %r6; min.u32 %r19, %r19, {bm};\n\
         \x20   add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
         \x20   setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
         \x20   shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
         \x20   mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd2, %rd5;\n\
         \x20   shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;\n\
         \x20   mov.u64 %rd_x8, %rd16;\n\
         \x20   shr.u32 %r13, %r12, 4;\n\
         \x20   shl.b32 %r27, %r13, 3; cvt.u64.u32 %rd_xs8, %r27;\n\
         \x20   setp.eq.u32 %p6, %r4, 0; setp.eq.u32 %p7, %r4, 1;\n\
         \x20   and.pred %p4, %p6, %p9; and.pred %p5, %p7, %p10; or.pred %p11, %p4, %p5;\n\
         \x20   selp.u32 %r16, %r7, %r8, %p6;\n\
         \x20   mul.wide.u32 %rd6, %r16, %r13; add.u64 %rd6, %rd3, %rd6;\n\
         \x20   add.u32 %r17, %r6, %r3;\n\
         \x20   mul.wide.u32 %rd7, %r17, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd0, %rd7;\n\
         \x20   mul.wide.u32 %rd9, %r17, %r13; add.u64 %rd9, %rd1, %rd9;"
    );
    for t in 0..tiles {
        if t == 0 {
            out.push_str("    setp.lt.u32 %pr0, %r3, %r19; and.pred %psb0, %p6, %pr0;\n");
        } else {
            let off = t * 8;
            let _ = writeln!(
                out,
                "    add.u32 %r26, %r3, {off}; setp.lt.u32 %pr{t}, %r26, %r19; and.pred %psb{t}, %p6, %pr{t};"
            );
        }
    }
    out.push_str("    shr.u32 %r15, %r12, 7;\n");
    for i in 0..acc_count {
        let _ = writeln!(out, "    mov.f32 %c{i}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    mov.u32 %r18, %r1;\n\
         L_{lbl}_KB:\n\
         \x20   setp.ge.u32 %p1, %r18, %r15;\n\
         \x20   @%p1 bra L_{lbl}_RED;\n\
         \x20   shl.b32 %r20, %r18, 6; cvt.u64.u32 %rd10, %r20;\n\
         \x20   shl.b32 %r21, %r18, 3; cvt.u64.u32 %rd11, %r21;\n\
         \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
         \x20   add.u64 %rd12, %rd5, %rd10;\n\
         \x20   @%p9 ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd12];"
    );
    emit_quad_transpose_4x4(out, "%v0", "%v1", "%v2", "%v3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
    out.push_str(
        "    mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
         \x20   add.u64 %rd12, %rd12, %rd16;\n\
         \x20   @%p10 ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd12];\n",
    );
    emit_quad_transpose_4x4(out, "%v0", "%v1", "%v2", "%v3", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
    out.push_str(
        "    mov.b32 %sfa0, 0; mov.b32 %sfa1, 0;\n\
         \x20   add.u64 %rd14, %rd6, %rd11;\n\
         \x20   @%p11 ld.global.nc.v2.u32 {%sfa0, %sfa1}, [%rd14];\n\
         \x20   add.u64 %rd13, %rd7, %rd10;\n\
         \x20   add.u64 %rd15, %rd9, %rd11;\n",
    );
    for t in 0..tiles {
        if t > 0 {
            out.push_str("    add.u64 %rd13, %rd13, %rd_x8; add.u64 %rd15, %rd15, %rd_xs8;\n");
        }
        let b = t * 4;
        let _ = writeln!(
            out,
            "    mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
             \x20   @%pr{t} ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd13];"
        );
        emit_quad_transpose_4x4(out, "%v0", "%v1", "%v2", "%v3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
        let _ = writeln!(
            out,
            "    mov.b32 %sfb0, 0; mov.b32 %sfb1, 0;\n\
             \x20   @%psb{t} ld.global.nc.v2.u32 {{%sfb0, %sfb1}}, [%rd15];\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, %sfa0, {{0, 0}}, %sfb0, {{0, 0}};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, %sfa1, {{0, 0}}, %sfb1, {{0, 0}};",
            b0 = b,
            b1 = b + 1,
            b2 = b + 2,
            b3 = b + 3
        );
    }
    let _ = writeln!(
        out,
        "    add.u32 %r18, %r18, 4;\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_RED:\n\
         \x20   mov.u64 %rd17, s_red;\n\
         \x20   shl.b32 %r22, %r1, 9; shl.b32 %r23, %r2, 4; add.u32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;"
    );
    for t in 0..tiles {
        let off = t * 2048;
        let b = t * 4;
        let _ = writeln!(
            out,
            "    st.shared.v4.f32 [%rd18 + {off}], {{%c{}, %c{}, %c{}, %c{}}};",
            b,
            b + 1,
            b + 2,
            b + 3
        );
    }
    let _ = writeln!(
        out,
        "    bar.sync 0;\n\
         \x20   setp.ge.u32 %p2, %r1, {tiles}; @%p2 bra L_{lbl}_EXIT;\n\
         \x20   shl.b32 %r22, %r1, 11; add.u32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;"
    );
    emit_sk4_tree_reduce(out, "%rd18", "%c0", "%c1", "%c2", "%c3");
    let _ = writeln!(
        out,
        "    mul.rn.f32 %c0, %c0, %fsc2; mul.rn.f32 %c1, %c1, %fsc2; mul.rn.f32 %c2, %c2, %fsc2; mul.rn.f32 %c3, %c3, %fsc2;\n\
         \x20   shl.b32 %r24, %r1, 3; shl.b32 %r25, %r4, 1; add.u32 %r24, %r24, %r25;\n\
         \x20   setp.lt.u32 %p3, %r24, %r19; @!%p3 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r25, %r6, %r24;\n\
         \x20   mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd18, %r7; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;\n\
         \x20   @%p9  st.global.f32 [%rd19 +  0], %c0;\n\
         \x20   @%p10 st.global.f32 [%rd19 + 32], %c2;\n\
         \x20   add.u32 %r24, %r24, 1;\n\
         \x20   setp.lt.u32 %p4, %r24, %r19; @!%p4 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r25, %r6, %r24;\n\
         \x20   mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd18, %r7; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;\n\
         \x20   @%p9  st.global.f32 [%rd19 +  0], %c1;\n\
         \x20   @%p10 st.global.f32 [%rd19 + 32], %c3;\n\
         L_{lbl}_EXIT:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Build native Blackwell (`sm_120a` / `sm_121a`) PTX 8.7 module containing all 9 `fast21` kernels.
pub fn build_native_blackwell_ptx(arch: &str) -> String {
    let mut out = String::with_capacity(48 * 1024);
    let _ = writeln!(
        out,
        ".version 8.7\n.target {arch}\n.address_size 64\n"
    );
    emit_dec_kernel(&mut out, 8);
    emit_dec_kernel(&mut out, 16);
    emit_dec_kernel(&mut out, 32);
    emit_swiglu_kernel(&mut out, 8);
    emit_swiglu_kernel(&mut out, 16);
    emit_swiglu_kernel(&mut out, 32);
    emit_multi3_kernel(&mut out, 8);
    emit_multi3_kernel(&mut out, 16);
    emit_multi3_kernel(&mut out, 32);
    out
}
