//! Arena B V22 Low-Register Batched-Load Native Blackwell `mxf4nvf4` + Fused NVFP4-g16
//! Norm/SwiGLU Quantization Suite (`ptx_sm120_fast22.rs`).
//!
//! Directly targets the top 5 kernels from our RTX 5090 `Qwen3.8-27B` `M=1` CUDA-event trace
//! (`sm120_mxf4_coal_{swiglu,dec,multi3}` = 77.7%; `sm120_quant_f32_to_nvfp4_g16_boost`
//! n=257 = 6.42%; `sm120_res_add_gemma_rmsnorm_quant_fp8_b128` n=129 = 6.24%):
//!  1-3.  `sm120_mxf4_pipe2_dec_bm{8,16,32}_bn16_sk4_f32`
//!        Low-register batched-in-flight `ld.global.nc` (`W_lo + W_hi + WS + X` issued together
//!        before any `shfl.sync`, eliminating serial load stalls without raising register tier!);
//!        0-ULP bit-identical to `fast21` across `M = 1..64` (`BI64`).
//!  4-6.  `sm120_mxf4_pipe2_swiglu_bm{8,16,32}_bn16_sk4_f32`
//!        Low-register batched-in-flight Gate+Up+X `ld.global.nc` + optional fused NVFP4-g16
//!        `(p_out_xq, p_out_xs)` epilogue (boost=4.0), eliminating 64 quant launches + `d_mlp_mid` HBM
//!        round-trips while staying 0-ULP identical to `fast21 swiglu -> quant_f32_to_nvfp4_g16_boost`.
//!  7-9.  `sm120_mxf4_pipe2_multi3_bm{8,16,32}_bn16_sk4_f32`
//!        Low-register batched-in-flight `ld.global.nc` fused 2/3-matrix decode (0-ULP == `fast21`).
//!  10.   `sm120_res_add_gemma_rmsnorm_quant_nvfp4_g16_boost`
//!        1-pass register-cached (`H <= 5120`, 2-pass fallback) residual add + GemmaRMSNorm + optional
//!        F32 `p_xn` + direct NVFP4-g16 boost quantization (replaces wasted FP8-b128 norm + 129 quant calls).
//!  11.   `sm120_gdn_rmsnorm_gated_silu_quant_nvfp4_g16_boost`
//!        Fused GDN head-128 RMSNorm * SiLU(z) + direct NVFP4-g16 boost quantization (eliminates 48 quant calls).
//!  12-14. `sm120_mxf4_sk8_{dec,swiglu,multi3}_bm8_bn16_f32`
//!        256-thread (8-warp Split-K) low-register `ld.global.nc` decode kernels targeting 170-SM RTX 5090
//!        where `N=5120` has only 320 CTAs (`1.88` CTAs/SM -> `SK=8` doubles in-flight warps/SM to 15!).
//!
//! Blackwell `sm_120a` / `sm_121a` ONLY (never loaded on Hopper/Ada/Ampere; zero frozen PTX touched).

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_fast22.rs")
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

/// Emit deterministic 8-warp binary tree reduction `(((w0+w1)+(w2+w3))+((w4+w5)+(w6+w7)))` from `[ptr + w*512]` into `d0..d3`.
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

/// Emit in-register 4x4 warp-quad transpose across lanes `t = lane & 3 in 0..3`.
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

/// Exact E2M1 nibble quantizer matching `ptx_sm120_fast3::emit_quant_e2m1_nibble` bit-for-bit.
fn emit_quant_e2m1_nibble(out: &mut String, val_reg: &str, out_reg: &str) {
    let _ = writeln!(
        out,
        "    abs.f32 %fa, {val_reg};\n\
         \x20   setp.ge.f32 %pq, %fa, 0.25; selp.u32 {out_reg}, 1, 0, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa, 0.75; selp.u32 {out_reg}, 2, {out_reg}, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa, 1.25; selp.u32 {out_reg}, 3, {out_reg}, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa, 1.75; selp.u32 {out_reg}, 4, {out_reg}, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa, 2.50; selp.u32 {out_reg}, 5, {out_reg}, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa, 3.50; selp.u32 {out_reg}, 6, {out_reg}, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa, 5.00; selp.u32 {out_reg}, 7, {out_reg}, %pq;\n\
         \x20   mov.b32 %rsb, {val_reg}; shr.u32 %rsb, %rsb, 28; and.b32 %rsb, %rsb, 8;\n\
         \x20   or.b32 {out_reg}, {out_reg}, %rsb;"
    );
}

/// Emit low-register batched-in-flight `ld.global.nc` decode kernel (`sk` in `{4, 8}`, `bm` in `{8, 16, 32}`).
fn emit_dec_kernel(out: &mut String, sym: &str, lbl: &str, bm: usize, sk: usize) {
    let tiles = bm / 8;
    let m_shift = match bm {
        8 => 3,
        16 => 4,
        _ => 5,
    };
    let tile_red_bytes = sk * 512;
    let s_red_bytes = tiles * tile_red_bytes;
    let tile_red_shift = if sk == 8 { 12 } else { 11 };
    let acc_count = tiles * 4;

    let _ = writeln!(
        out,
        ".visible .entry {sym}(\n\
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
         \x20   @%p9  ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd12];"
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
             \x20   mov.b32 %sfb0, 0; mov.b32 %sfb1, 0;\n\
             \x20   @%pr{t} ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd13];\n\
             \x20   @%psb{t} ld.global.nc.v2.u32 {{%sfb0, %sfb1}}, [%rd15];"
        );
        emit_quad_transpose_4x4(out, "%v0", "%v1", "%v2", "%v3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
        let _ = writeln!(
            out,
            "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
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
        "    add.u32 %r18, %r18, {sk};\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_RED:\n\
         \x20   mov.u64 %rd17, s_red;\n\
         \x20   shl.b32 %r22, %r1, 9; shl.b32 %r23, %r2, 4; add.u32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;"
    );
    for t in 0..tiles {
        let off = t * tile_red_bytes;
        let b = t * 4;
        let _ = writeln!(
            out,
            "    st.shared.v4.f32 [%rd18 + {off}], {{%c{}, %c{}, %c{}, %c{}}};",
            b, b + 1, b + 2, b + 3
        );
    }
    let _ = writeln!(
        out,
        "    bar.sync 0;\n\
         \x20   setp.ge.u32 %p2, %r1, {tiles}; @%p2 bra L_{lbl}_EXIT;\n\
         \x20   shl.b32 %r22, %r1, {tile_red_shift}; add.u32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;"
    );
    if sk == 8 {
        emit_sk8_tree_reduce(out, "%rd18", "%c0", "%c1", "%c2", "%c3");
    } else {
        emit_sk4_tree_reduce(out, "%rd18", "%c0", "%c1", "%c2", "%c3");
    }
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

/// Emit fused NVFP4-g16 epilogue helper for one row held across the 8 threads `%r3 = 0..7`.
fn emit_swiglu_row_quant_g16(out: &mut String, val_lo: &str, val_hi: &str, row_reg: &str) {
    let _ = writeln!(
        out,
        "    mul.rn.f32 {val_lo}, {val_lo}, 4.0; mul.rn.f32 {val_hi}, {val_hi}, 4.0;\n\
         \x20   abs.f32 %fmax, {val_lo}; abs.f32 %ftq, {val_hi}; max.f32 %fmax, %fmax, %ftq;\n\
         \x20   shfl.sync.bfly.b32 %ftq, %fmax, 16, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ftq;\n\
         \x20   shfl.sync.bfly.b32 %ftq, %fmax,  8, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ftq;\n\
         \x20   shfl.sync.bfly.b32 %ftq, %fmax,  4, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ftq;\n\
         \x20   mul.rn.f32 %fsc, %fmax, 0f3E2AAAAB;\n\
         \x20   mov.f32 %fzero, 0.0;\n\
         \x20   cvt.rn.satfinite.e4m3x2.f32 %he0, %fzero, %fsc;\n\
         \x20   cvt.rn.f16x2.e4m3x2 %hf0, %he0;\n\
         \x20   mov.b32 {{%hs0, %hs1}}, %hf0;\n\
         \x20   cvt.f32.f16 %fsq, %hs0;\n\
         \x20   setp.gt.f32 %p_nz, %fsq, 0.0;\n\
         \x20   rcp.rn.f32 %finv, %fsq;\n\
         \x20   selp.f32 %finv, %finv, 0.0, %p_nz;\n\
         \x20   mul.rn.f32 {val_lo}, {val_lo}, %finv; mul.rn.f32 {val_hi}, {val_hi}, %finv;"
    );
    emit_quant_e2m1_nibble(out, val_lo, "%qn0");
    emit_quant_e2m1_nibble(out, val_hi, "%qn1");
    let _ = writeln!(
        out,
        "    shfl.sync.down.b32 %qnt, %qn0,  4, 0x1f, 0xffffffff; shl.b32 %qnt, %qnt,  4; or.b32 %qn0, %qn0, %qnt;\n\
         \x20   shfl.sync.down.b32 %qnt, %qn1,  4, 0x1f, 0xffffffff; shl.b32 %qnt, %qnt,  4; or.b32 %qn1, %qn1, %qnt;\n\
         \x20   shfl.sync.down.b32 %qnt, %qn0,  8, 0x1f, 0xffffffff; shl.b32 %qnt, %qnt,  8; or.b32 %qn0, %qn0, %qnt;\n\
         \x20   shfl.sync.down.b32 %qnt, %qn1,  8, 0x1f, 0xffffffff; shl.b32 %qnt, %qnt,  8; or.b32 %qn1, %qn1, %qnt;\n\
         \x20   shfl.sync.down.b32 %qnt, %qn0, 16, 0x1f, 0xffffffff; shl.b32 %qnt, %qnt, 16; or.b32 %qn0, %qn0, %qnt;\n\
         \x20   shfl.sync.down.b32 %qnt, %qn1, 16, 0x1f, 0xffffffff; shl.b32 %qnt, %qnt, 16; or.b32 %qn1, %qn1, %qnt;\n\
         \x20   shr.u32 %r31, %r11, 1; mul.wide.u32 %rd19, {row_reg}, %r31;\n\
         \x20   shr.u32 %r32, %r5, 1; cvt.u64.u32 %rd18, %r32; add.u64 %rd19, %rd19, %rd18; add.u64 %rd19, %rd_oxq, %rd19;\n\
         \x20   @%p_r30 st.global.v2.u32 [%rd19], {{%qn0, %qn1}};\n\
         \x20   shr.u32 %r31, %r11, 4; mul.wide.u32 %rd19, {row_reg}, %r31;\n\
         \x20   shr.u32 %r32, %r5, 4; cvt.u64.u32 %rd18, %r32; add.u64 %rd19, %rd19, %rd18; add.u64 %rd19, %rd_oxs, %rd19;\n\
         \x20   cvt.u32.u16 %r33, %he0;\n\
         \x20   @%p_r30 st.global.u8 [%rd19], %r33;"
    );
}

/// Emit low-register batched-in-flight `ld.global.nc` SwiGLU kernel (`sk` in `{4, 8}`, `bm` in `{8, 16, 32}`)
/// with optional fused NVFP4-g16 epilogue `(p_out_xq, p_out_xs)`.
fn emit_swiglu_kernel(out: &mut String, sym: &str, lbl: &str, bm: usize, sk: usize) {
    let tiles = bm / 8;
    let m_shift = match bm {
        8 => 3,
        16 => 4,
        _ => 5,
    };
    let tile_red_bytes = sk * 512;
    let half_red = tiles * tile_red_bytes;
    let s_red_bytes = half_red * 2;
    let tile_red_shift = if sk == 8 { 12 } else { 11 };
    let acc_count = tiles * 4;

    let _ = writeln!(
        out,
        ".visible .entry {sym}(\n\
         \x20   .param .u64 p_xb,\n\
         \x20   .param .u64 p_xs,\n\
         \x20   .param .u64 p_wg,\n\
         \x20   .param .u64 p_wgs,\n\
         \x20   .param .f32 p_s2g,\n\
         \x20   .param .u64 p_wu,\n\
         \x20   .param .u64 p_wus,\n\
         \x20   .param .f32 p_s2u,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_out_xq,\n\
         \x20   .param .u64 p_out_xs,\n\
         \x20   .param .u32 p_M,\n\
         \x20   .param .u32 p_I,\n\
         \x20   .param .u32 p_K\n\
         )\n\
         {{\n\
         \x20   .shared .align 16 .b8 s_red[{s_red_bytes}];\n\
         \x20   .reg .pred %p<16>, %p_odd, %p_hi, %p_oxq, %p_r30, %p_nz, %pq, %pr<{tiles}>, %psb<{tiles}>;\n\
         \x20   .reg .b16  %he0, %hs0, %hs1;\n\
         \x20   .reg .b32  %hf0;\n\
         \x20   .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1;\n\
         \x20   .reg .b32  %sfa0, %sfa1;\n\
         \x20   .reg .b32  %xba<{tiles}>, %xbb<{tiles}>, %xbc<{tiles}>, %xbd<{tiles}>, %xsfa<{tiles}>, %xsfb<{tiles}>;\n\
         \x20   .reg .b32  %v<4>, %qt<2>, %qa<4>;\n\
         \x20   .reg .u32  %r<36>, %qn0, %qn1, %qnt, %rsb;\n\
         \x20   .reg .u64  %rd<28>, %rd_x8, %rd_xs8, %rd_oxq, %rd_oxs;\n\
         \x20   .reg .f32  %cg<{acc_count}>, %cu<{acc_count}>, %fx<8>, %ft<4>, %fs2g, %fs2u;\n\
         \x20   .reg .f32  %fmax, %ftq, %fa, %fsc, %fsq, %finv, %fzero;\n\
         \x20   ld.param.u64 %rd0, [p_xb];\n\
         \x20   ld.param.u64 %rd1, [p_xs];\n\
         \x20   ld.param.u64 %rd2, [p_wg];\n\
         \x20   ld.param.u64 %rd3, [p_wgs];\n\
         \x20   ld.param.f32 %fs2g, [p_s2g];\n\
         \x20   ld.param.u64 %rd20, [p_wu];\n\
         \x20   ld.param.u64 %rd21, [p_wus];\n\
         \x20   ld.param.f32 %fs2u, [p_s2u];\n\
         \x20   ld.param.u64 %rd4, [p_out];\n\
         \x20   ld.param.u64 %rd_oxq, [p_out_xq];\n\
         \x20   ld.param.u64 %rd_oxs, [p_out_xs];\n\
         \x20   ld.param.u32 %r10, [p_M];\n\
         \x20   ld.param.u32 %r11, [p_I];\n\
         \x20   ld.param.u32 %r12, [p_K];\n\
         \x20   setp.ne.u64 %p_oxq, %rd_oxq, 0;\n\
         \x20   mov.u32 %r0, %tid.x;\n\
         \x20   shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
         \x20   shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
         \x20   setp.eq.u32 %p_r30, %r3, 0;\n\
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
    for t in 0..tiles {
        if t > 0 {
            out.push_str("    add.u64 %rd13, %rd13, %rd_x8; add.u64 %rd15, %rd15, %rd_xs8;\n");
        }
        let _ = writeln!(
            out,
            "    mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
             \x20   mov.b32 %xsfa{t}, 0; mov.b32 %xsfb{t}, 0;\n\
             \x20   @%pr{t} ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd13];\n\
             \x20   @%psb{t} ld.global.nc.v2.u32 {{%xsfa{t}, %xsfb{t}}}, [%rd15];"
        );
        emit_quad_transpose_4x4(
            out,
            "%v0", "%v1", "%v2", "%v3",
            &format!("%xba{t}"), &format!("%xbb{t}"), &format!("%xbc{t}"), &format!("%xbd{t}"),
        );
    }
    // Gate load + transpose (exact low-register fast21 pattern)
    out.push_str(
        "    mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
         \x20   add.u64 %rd12, %rd5, %rd10;\n\
         \x20   @%p9  ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd12];\n",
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
            b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
        );
    }
    // Up load + transpose (exact low-register fast21 pattern)
    out.push_str(
        "    mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
         \x20   add.u64 %rd12, %rd22, %rd10;\n\
         \x20   @%p9  ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd12];\n",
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
            b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
        );
    }
    let _ = writeln!(
        out,
        "    add.u32 %r18, %r18, {sk};\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_RED:\n\
         \x20   mov.u64 %rd17, s_red;\n\
         \x20   shl.b32 %r22, %r1, 9; shl.b32 %r23, %r2, 4; add.u32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;"
    );
    for t in 0..tiles {
        let off_g = t * tile_red_bytes;
        let off_u = half_red + off_g;
        let b = t * 4;
        let _ = writeln!(
            out,
            "    st.shared.v4.f32 [%rd18 + {off_g}], {{%cg{}, %cg{}, %cg{}, %cg{}}};\n\
             \x20   st.shared.v4.f32 [%rd18 + {off_u}], {{%cu{}, %cu{}, %cu{}, %cu{}}};",
            b, b + 1, b + 2, b + 3, b, b + 1, b + 2, b + 3
        );
    }
    let _ = writeln!(
        out,
        "    bar.sync 0;\n\
         \x20   setp.ge.u32 %p2, %r1, {tiles}; @%p2 bra L_{lbl}_EXIT;\n\
         \x20   shl.b32 %r22, %r1, {tile_red_shift}; add.u32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;"
    );
    if sk == 8 {
        emit_sk8_tree_reduce(out, "%rd18", "%cg0", "%cg1", "%cg2", "%cg3");
    } else {
        emit_sk4_tree_reduce(out, "%rd18", "%cg0", "%cg1", "%cg2", "%cg3");
    }
    let _ = writeln!(
        out,
        "    mul.rn.f32 %cg0, %cg0, %fs2g; mul.rn.f32 %cg1, %cg1, %fs2g; mul.rn.f32 %cg2, %cg2, %fs2g; mul.rn.f32 %cg3, %cg3, %fs2g;\n\
         \x20   add.u64 %rd18, %rd18, {half_red};"
    );
    if sk == 8 {
        emit_sk8_tree_reduce(out, "%rd18", "%cu0", "%cu1", "%cu2", "%cu3");
    } else {
        emit_sk4_tree_reduce(out, "%rd18", "%cu0", "%cu1", "%cu2", "%cu3");
    }
    let _ = writeln!(
        out,
        "    mul.rn.f32 %cu0, %cu0, %fs2u; mul.rn.f32 %cu1, %cu1, %fs2u; mul.rn.f32 %cu2, %cu2, %fs2u; mul.rn.f32 %cu3, %cu3, %fs2u;\n\
         \x20   mul.rn.f32 %ft0, %cg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0; mul.rn.f32 %cg0, %cg0, %ft0; mul.rn.f32 %cg0, %cg0, %cu0;\n\
         \x20   mul.rn.f32 %ft1, %cg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1; mul.rn.f32 %cg1, %cg1, %ft1; mul.rn.f32 %cg1, %cg1, %cu1;\n\
         \x20   mul.rn.f32 %ft2, %cg2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.rn.f32 %ft2, %ft2; mul.rn.f32 %cg2, %cg2, %ft2; mul.rn.f32 %cg2, %cg2, %cu2;\n\
         \x20   mul.rn.f32 %ft3, %cg3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.rn.f32 %ft3, %ft3; mul.rn.f32 %cg3, %cg3, %ft3; mul.rn.f32 %cg3, %cg3, %cu3;\n\
         \x20   shl.b32 %r24, %r1, 3; shl.b32 %r25, %r4, 1; add.u32 %r24, %r24, %r25;\n\
         \x20   @%p_oxq bra L_{lbl}_QOUT;\n\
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
         \x20   bra L_{lbl}_EXIT;\n\
         L_{lbl}_QOUT:\n\
         \x20   setp.lt.u32 %p3, %r24, %r19;\n\
         \x20   add.u32 %r25, %r6, %r24;\n\
         \x20   and.pred %p_r30, %p_r30, %p3;\n\
         \x20   setp.eq.u32 %p13, %r3, 0;"
    );
    emit_swiglu_row_quant_g16(out, "%cg0", "%cg2", "%r25");
    let _ = writeln!(
        out,
        "    add.u32 %r24, %r24, 1;\n\
         \x20   setp.lt.u32 %p4, %r24, %r19;\n\
         \x20   add.u32 %r25, %r6, %r24;\n\
         \x20   and.pred %p_r30, %p13, %p4;"
    );
    emit_swiglu_row_quant_g16(out, "%cg1", "%cg3", "%r25");
    let _ = writeln!(
        out,
        "L_{lbl}_EXIT:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emit low-register batched-in-flight `ld.global.nc` multi3 kernel (`sk` in `{4, 8}`, `bm` in `{8, 16, 32}`).
fn emit_multi3_kernel(out: &mut String, sym: &str, lbl: &str, bm: usize, sk: usize) {
    let tiles = bm / 8;
    let m_shift = match bm {
        8 => 3,
        16 => 4,
        _ => 5,
    };
    let tile_red_bytes = sk * 512;
    let s_red_bytes = tiles * tile_red_bytes;
    let tile_red_shift = if sk == 8 { 12 } else { 11 };
    let acc_count = tiles * 4;

    let _ = writeln!(
        out,
        ".visible .entry {sym}(\n\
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
         \x20   @%p9  ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd12];"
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
             \x20   mov.b32 %sfb0, 0; mov.b32 %sfb1, 0;\n\
             \x20   @%pr{t} ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd13];\n\
             \x20   @%psb{t} ld.global.nc.v2.u32 {{%sfb0, %sfb1}}, [%rd15];"
        );
        emit_quad_transpose_4x4(out, "%v0", "%v1", "%v2", "%v3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
        let _ = writeln!(
            out,
            "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, %sfa0, {{0, 0}}, %sfb0, {{0, 0}};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, %sfa1, {{0, 0}}, %sfb1, {{0, 0}};",
            b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
        );
    }
    let _ = writeln!(
        out,
        "    add.u32 %r18, %r18, {sk};\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_RED:\n\
         \x20   mov.u64 %rd17, s_red;\n\
         \x20   shl.b32 %r22, %r1, 9; shl.b32 %r23, %r2, 4; add.u32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;"
    );
    for t in 0..tiles {
        let off = t * tile_red_bytes;
        let b = t * 4;
        let _ = writeln!(
            out,
            "    st.shared.v4.f32 [%rd18 + {off}], {{%c{}, %c{}, %c{}, %c{}}};",
            b, b + 1, b + 2, b + 3
        );
    }
    let _ = writeln!(
        out,
        "    bar.sync 0;\n\
         \x20   setp.ge.u32 %p2, %r1, {tiles}; @%p2 bra L_{lbl}_EXIT;\n\
         \x20   shl.b32 %r22, %r1, {tile_red_shift}; add.u32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;"
    );
    if sk == 8 {
        emit_sk8_tree_reduce(out, "%rd18", "%c0", "%c1", "%c2", "%c3");
    } else {
        emit_sk4_tree_reduce(out, "%rd18", "%c0", "%c1", "%c2", "%c3");
    }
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

/// Emit `sm120_res_add_gemma_rmsnorm_quant_nvfp4_g16_boost`.
/// Grid = (M, 1, 1), Block = (256, 1, 1). H % 128 == 0.
/// 1-pass reg-cached (`H <= 5120`) + 2-pass fallback (`H > 5120`).
/// 0-ULP bit-identical to `sm120_res_add_gemma_rmsnorm_quant_fp8_b128` followed by `sm120_quant_f32_to_nvfp4_g16_boost`.
fn emit_res_norm_quant_nvfp4_kernel(out: &mut String) {
    out.push_str(
        ".visible .entry sm120_res_add_gemma_rmsnorm_quant_nvfp4_g16_boost(\n\
         \x20   .param .u64 p_h, .param .u64 p_blk, .param .u64 p_w_bf16,\n\
         \x20   .param .u64 p_xn, .param .u64 p_xq, .param .u64 p_xs,\n\
         \x20   .param .u32 p_H, .param .f32 p_eps, .param .f32 p_boost\n\
         )\n\
         .maxntid 256, 1, 1\n\
         {\n\
         \x20   .shared .align 16 .f32 s_warp[8];\n\
         \x20   .reg .pred %p<6>, %pblk, %pxn, %p1p, %p_s0, %p_nz, %pq, %ps<5>;\n\
         \x20   .reg .b16  %he0, %hs0, %hs1, %hu_out;\n\
         \x20   .reg .b32  %hf0;\n\
         \x20   .reg .u32  %tx, %m, %H, %bk, %warp, %lane, %g4, %kb, %el, %u0, %u1, %bf, %q<4>, %rsb, %r9;\n\
         \x20   .reg .u64  %ph, %pblk_p, %pw, %pxn_p, %pxq, %pxs, %row4, %rowq, %rows, %off, %addr;\n\
         \x20   .reg .f32  %eps, %fboost, %ss, %o, %inv, %hf, %v0, %v1, %v2, %v3, %b0, %b1, %b2, %b3;\n\
         \x20   .reg .f32  %w0, %w1, %w2, %w3, %t0, %t1, %c<20>;\n\
         \x20   .reg .f32  %fmax, %ft, %fa, %fsc, %fsq, %finv, %fzero;\n\
         \x20   ld.param.u64 %ph, [p_h]; ld.param.u64 %pblk_p, [p_blk]; ld.param.u64 %pw, [p_w_bf16];\n\
         \x20   ld.param.u64 %pxn_p, [p_xn]; ld.param.u64 %pxq, [p_xq]; ld.param.u64 %pxs, [p_xs];\n\
         \x20   ld.param.u32 %H, [p_H]; ld.param.f32 %eps, [p_eps]; ld.param.f32 %fboost, [p_boost];\n\
         \x20   setp.ne.u64 %pblk, %pblk_p, 0; setp.ne.u64 %pxn, %pxn_p, 0;\n\
         \x20   mov.u32 %tx, %tid.x; mov.u32 %m, %ctaid.x; shr.u32 %warp, %tx, 5; and.b32 %lane, %tx, 31;\n\
         \x20   and.b32 %g4, %lane, 3; setp.eq.u32 %p_s0, %g4, 0;\n\
         \x20   shr.u32 %bk, %H, 7;\n\
         \x20   mul.wide.u32 %row4, %m, %H; shl.b64 %row4, %row4, 2;\n\
         \x20   shr.u32 %u0, %H, 1; mul.wide.u32 %rowq, %m, %u0;\n\
         \x20   shr.u32 %u0, %H, 4; mul.wide.u32 %rows, %m, %u0;\n\
         \x20   add.u64 %ph, %ph, %row4; add.u64 %pblk_p, %pblk_p, %row4; add.u64 %pxn_p, %pxn_p, %row4;\n\
         \x20   add.u64 %pxq, %pxq, %rowq; add.u64 %pxs, %pxs, %rows;\n\
         \x20   mov.f32 %ss, 0.0; mov.f32 %fzero, 0.0; setp.eq.u32 %p1, %lane, 0;\n\
         \x20   setp.le.u32 %p1p, %bk, 40; @!%p1p bra L_RNQ4_2P;\n\
         \x20   setp.lt.u32 %ps0, 1, 0; setp.lt.u32 %ps1, 1, 0; setp.lt.u32 %ps2, 1, 0; setp.lt.u32 %ps3, 1, 0; setp.lt.u32 %ps4, 1, 0;\n",
    );
    for s in 0..5usize {
        let base = s * 8;
        let c = s * 4;
        let _ = writeln!(
            out,
            "    add.u32 %kb, %warp, {base}; setp.lt.u32 %ps{s}, %kb, %bk; @!%ps{s} bra L_RNQ4_1PRED;\n\
             \x20   shl.b32 %el, %kb, 7; shl.b32 %u0, %lane, 2; add.u32 %el, %el, %u0;\n\
             \x20   mul.wide.u32 %off, %el, 4; add.u64 %addr, %ph, %off;\n\
             \x20   ld.global.v4.f32 {{%c{c0}, %c{c1}, %c{c2}, %c{c3}}}, [%addr];\n\
             \x20   @!%pblk bra L_RNQ4_1SQ{s};\n\
             \x20   add.u64 %addr, %pblk_p, %off; ld.global.nc.v4.f32 {{%b0, %b1, %b2, %b3}}, [%addr];\n\
             \x20   add.rn.f32 %c{c0}, %c{c0}, %b0; add.rn.f32 %c{c1}, %c{c1}, %b1;\n\
             \x20   add.rn.f32 %c{c2}, %c{c2}, %b2; add.rn.f32 %c{c3}, %c{c3}, %b3;\n\
             \x20   add.u64 %addr, %ph, %off; st.global.v4.f32 [%addr], {{%c{c0}, %c{c1}, %c{c2}, %c{c3}}};\n\
             L_RNQ4_1SQ{s}:\n\
             \x20   fma.rn.f32 %ss, %c{c0}, %c{c0}, %ss; fma.rn.f32 %ss, %c{c1}, %c{c1}, %ss;\n\
             \x20   fma.rn.f32 %ss, %c{c2}, %c{c2}, %ss; fma.rn.f32 %ss, %c{c3}, %c{c3}, %ss;",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str(
        "L_RNQ4_1PRED:\n\
         \x20   shfl.sync.bfly.b32 %o, %ss, 16, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
         \x20   shfl.sync.bfly.b32 %o, %ss,  8, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
         \x20   shfl.sync.bfly.b32 %o, %ss,  4, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
         \x20   shfl.sync.bfly.b32 %o, %ss,  2, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
         \x20   shfl.sync.bfly.b32 %o, %ss,  1, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
         \x20   mov.u64 %addr, s_warp; cvt.u64.u32 %off, %warp; shl.b64 %off, %off, 2; add.u64 %addr, %addr, %off;\n\
         \x20   @%p1 st.shared.f32 [%addr], %ss; bar.sync 0;\n\
         \x20   ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [s_warp +  0]; ld.shared.v4.f32 {%b0, %b1, %b2, %b3}, [s_warp + 16];\n\
         \x20   add.rn.f32 %ss, %v0, %v1; add.rn.f32 %t0, %v2, %v3; add.rn.f32 %ss, %ss, %t0;\n\
         \x20   add.rn.f32 %t0, %b0, %b1; add.rn.f32 %t1, %b2, %b3; add.rn.f32 %t0, %t0, %t1; add.rn.f32 %ss, %ss, %t0;\n\
         \x20   cvt.rn.f32.u32 %hf, %H; div.rn.f32 %ss, %ss, %hf; add.rn.f32 %ss, %ss, %eps; rsqrt.approx.f32 %inv, %ss;\n",
    );
    for s in 0..5usize {
        let base = s * 8;
        let c = s * 4;
        let _ = writeln!(
            out,
            "    @!%ps{s} bra L_RNQ4_EXIT;\n\
             \x20   add.u32 %kb, %warp, {base}; shl.b32 %el, %kb, 7; shl.b32 %u0, %lane, 2; add.u32 %el, %el, %u0;\n\
             \x20   mul.wide.u32 %off, %el, 2; add.u64 %addr, %pw, %off; ld.global.nc.v2.u32 {{%u0, %u1}}, [%addr];\n\
             \x20   shl.b32 %bf, %u0, 16; mov.b32 %w0, %bf; add.rn.f32 %w0, %w0, 1.0;\n\
             \x20   and.b32 %bf, %u0, 0xFFFF0000; mov.b32 %w1, %bf; add.rn.f32 %w1, %w1, 1.0;\n\
             \x20   shl.b32 %bf, %u1, 16; mov.b32 %w2, %bf; add.rn.f32 %w2, %w2, 1.0;\n\
             \x20   and.b32 %bf, %u1, 0xFFFF0000; mov.b32 %w3, %bf; add.rn.f32 %w3, %w3, 1.0;\n\
             \x20   mul.rn.f32 %v0, %c{c0}, %inv; mul.rn.f32 %v0, %v0, %w0;\n\
             \x20   mul.rn.f32 %v1, %c{c1}, %inv; mul.rn.f32 %v1, %v1, %w1;\n\
             \x20   mul.rn.f32 %v2, %c{c2}, %inv; mul.rn.f32 %v2, %v2, %w2;\n\
             \x20   mul.rn.f32 %v3, %c{c3}, %inv; mul.rn.f32 %v3, %v3, %w3;\n\
             \x20   @!%pxn bra L_RNQ4_1Q{s};\n\
             \x20   mul.wide.u32 %off, %el, 4; add.u64 %addr, %pxn_p, %off; st.global.v4.f32 [%addr], {{%v0, %v1, %v2, %v3}};\n\
             L_RNQ4_1Q{s}:\n\
             \x20   mul.rn.f32 %v0, %v0, %fboost; mul.rn.f32 %v1, %v1, %fboost;\n\
             \x20   mul.rn.f32 %v2, %v2, %fboost; mul.rn.f32 %v3, %v3, %fboost;\n\
             \x20   abs.f32 %fmax, %v0; abs.f32 %ft, %v1; max.f32 %fmax, %fmax, %ft;\n\
             \x20   abs.f32 %ft, %v2; max.f32 %fmax, %fmax, %ft;\n\
             \x20   abs.f32 %ft, %v3; max.f32 %fmax, %fmax, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %fmax, 2, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %fmax, 1, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
             \x20   mul.rn.f32 %fsc, %fmax, 0f3E2AAAAB;\n\
             \x20   cvt.rn.satfinite.e4m3x2.f32 %he0, %fzero, %fsc;\n\
             \x20   cvt.rn.f16x2.e4m3x2 %hf0, %he0;\n\
             \x20   mov.b32 {{%hs0, %hs1}}, %hf0;\n\
             \x20   cvt.f32.f16 %fsq, %hs0;\n\
             \x20   setp.gt.f32 %p_nz, %fsq, 0.0;\n\
             \x20   rcp.rn.f32 %finv, %fsq;\n\
             \x20   selp.f32 %finv, %finv, 0.0, %p_nz;\n\
             \x20   mul.rn.f32 %v0, %v0, %finv; mul.rn.f32 %v1, %v1, %finv;\n\
             \x20   mul.rn.f32 %v2, %v2, %finv; mul.rn.f32 %v3, %v3, %finv;",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
        emit_quant_e2m1_nibble(out, "%v0", "%q0");
        emit_quant_e2m1_nibble(out, "%v1", "%q1");
        emit_quant_e2m1_nibble(out, "%v2", "%q2");
        emit_quant_e2m1_nibble(out, "%v3", "%q3");
        out.push_str(
            "    shl.b32 %q1, %q1, 4; or.b32 %q0, %q0, %q1;\n\
             \x20   shl.b32 %q2, %q2, 8; or.b32 %q0, %q0, %q2;\n\
             \x20   shl.b32 %q3, %q3, 12; or.b32 %q0, %q0, %q3;\n\
             \x20   cvt.u16.u32 %hu_out, %q0;\n\
             \x20   shr.u32 %u0, %el, 1; cvt.u64.u32 %off, %u0; add.u64 %addr, %pxq, %off;\n\
             \x20   st.global.u16 [%addr], %hu_out;\n\
             \x20   cvt.u32.u16 %r9, %he0;\n\
             \x20   shr.u32 %u0, %el, 4; cvt.u64.u32 %off, %u0; add.u64 %addr, %pxs, %off;\n\
             \x20   @%p_s0 st.global.u8 [%addr], %r9;\n",
        );
    }
    out.push_str(
        "    bra L_RNQ4_EXIT;\n\
         L_RNQ4_2P:\n\
         \x20   mov.u32 %kb, %warp;\n\
         L_RNQ4_2P_SUM:\n\
         \x20   setp.ge.u32 %p0, %kb, %bk; @%p0 bra L_RNQ4_2P_RED;\n\
         \x20   shl.b32 %el, %kb, 7; shl.b32 %u0, %lane, 2; add.u32 %el, %el, %u0;\n\
         \x20   mul.wide.u32 %off, %el, 4; add.u64 %addr, %ph, %off;\n\
         \x20   ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];\n\
         \x20   @!%pblk bra L_RNQ4_2P_SQ;\n\
         \x20   add.u64 %addr, %pblk_p, %off; ld.global.nc.v4.f32 {%b0, %b1, %b2, %b3}, [%addr];\n\
         \x20   add.rn.f32 %v0, %v0, %b0; add.rn.f32 %v1, %v1, %b1;\n\
         \x20   add.rn.f32 %v2, %v2, %b2; add.rn.f32 %v3, %v3, %b3;\n\
         \x20   add.u64 %addr, %ph, %off; st.global.v4.f32 [%addr], {%v0, %v1, %v2, %v3};\n\
         L_RNQ4_2P_SQ:\n\
         \x20   fma.rn.f32 %ss, %v0, %v0, %ss; fma.rn.f32 %ss, %v1, %v1, %ss;\n\
         \x20   fma.rn.f32 %ss, %v2, %v2, %ss; fma.rn.f32 %ss, %v3, %v3, %ss;\n\
         \x20   add.u32 %kb, %kb, 8; bra L_RNQ4_2P_SUM;\n\
         L_RNQ4_2P_RED:\n\
         \x20   shfl.sync.bfly.b32 %o, %ss, 16, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
         \x20   shfl.sync.bfly.b32 %o, %ss,  8, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
         \x20   shfl.sync.bfly.b32 %o, %ss,  4, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
         \x20   shfl.sync.bfly.b32 %o, %ss,  2, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
         \x20   shfl.sync.bfly.b32 %o, %ss,  1, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
         \x20   mov.u64 %addr, s_warp; cvt.u64.u32 %off, %warp; shl.b64 %off, %off, 2; add.u64 %addr, %addr, %off;\n\
         \x20   @%p1 st.shared.f32 [%addr], %ss; bar.sync 0;\n\
         \x20   ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [s_warp +  0]; ld.shared.v4.f32 {%b0, %b1, %b2, %b3}, [s_warp + 16];\n\
         \x20   add.rn.f32 %ss, %v0, %v1; add.rn.f32 %t0, %v2, %v3; add.rn.f32 %ss, %ss, %t0;\n\
         \x20   add.rn.f32 %t0, %b0, %b1; add.rn.f32 %t1, %b2, %b3; add.rn.f32 %t0, %t0, %t1; add.rn.f32 %ss, %ss, %t0;\n\
         \x20   cvt.rn.f32.u32 %hf, %H; div.rn.f32 %ss, %ss, %hf; add.rn.f32 %ss, %ss, %eps; rsqrt.approx.f32 %inv, %ss;\n\
         \x20   mov.u32 %kb, %warp;\n\
         L_RNQ4_2P_OUT:\n\
         \x20   setp.ge.u32 %p0, %kb, %bk; @%p0 bra L_RNQ4_EXIT;\n\
         \x20   shl.b32 %el, %kb, 7; shl.b32 %u0, %lane, 2; add.u32 %el, %el, %u0;\n\
         \x20   mul.wide.u32 %off, %el, 4; add.u64 %addr, %ph, %off; ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];\n\
         \x20   mul.wide.u32 %off, %el, 2; add.u64 %addr, %pw, %off; ld.global.nc.v2.u32 {%u0, %u1}, [%addr];\n\
         \x20   shl.b32 %bf, %u0, 16; mov.b32 %w0, %bf; add.rn.f32 %w0, %w0, 1.0;\n\
         \x20   and.b32 %bf, %u0, 0xFFFF0000; mov.b32 %w1, %bf; add.rn.f32 %w1, %w1, 1.0;\n\
         \x20   shl.b32 %bf, %u1, 16; mov.b32 %w2, %bf; add.rn.f32 %w2, %w2, 1.0;\n\
         \x20   and.b32 %bf, %u1, 0xFFFF0000; mov.b32 %w3, %bf; add.rn.f32 %w3, %w3, 1.0;\n\
         \x20   mul.rn.f32 %v0, %v0, %inv; mul.rn.f32 %v0, %v0, %w0;\n\
         \x20   mul.rn.f32 %v1, %v1, %inv; mul.rn.f32 %v1, %v1, %w1;\n\
         \x20   mul.rn.f32 %v2, %v2, %inv; mul.rn.f32 %v2, %v2, %w2;\n\
         \x20   mul.rn.f32 %v3, %v3, %inv; mul.rn.f32 %v3, %v3, %w3;\n\
         \x20   @!%pxn bra L_RNQ4_2PQ;\n\
         \x20   mul.wide.u32 %off, %el, 4; add.u64 %addr, %pxn_p, %off; st.global.v4.f32 [%addr], {%v0, %v1, %v2, %v3};\n\
         L_RNQ4_2PQ:\n\
         \x20   mul.rn.f32 %v0, %v0, %fboost; mul.rn.f32 %v1, %v1, %fboost;\n\
         \x20   mul.rn.f32 %v2, %v2, %fboost; mul.rn.f32 %v3, %v3, %fboost;\n\
         \x20   abs.f32 %fmax, %v0; abs.f32 %ft, %v1; max.f32 %fmax, %fmax, %ft;\n\
         \x20   abs.f32 %ft, %v2; max.f32 %fmax, %fmax, %ft;\n\
         \x20   abs.f32 %ft, %v3; max.f32 %fmax, %fmax, %ft;\n\
         \x20   shfl.sync.bfly.b32 %ft, %fmax, 2, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
         \x20   shfl.sync.bfly.b32 %ft, %fmax, 1, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
         \x20   mul.rn.f32 %fsc, %fmax, 0f3E2AAAAB;\n\
         \x20   cvt.rn.satfinite.e4m3x2.f32 %he0, %fzero, %fsc;\n\
         \x20   cvt.rn.f16x2.e4m3x2 %hf0, %he0;\n\
         \x20   mov.b32 {%hs0, %hs1}, %hf0;\n\
         \x20   cvt.f32.f16 %fsq, %hs0;\n\
         \x20   setp.gt.f32 %p_nz, %fsq, 0.0;\n\
         \x20   rcp.rn.f32 %finv, %fsq;\n\
         \x20   selp.f32 %finv, %finv, 0.0, %p_nz;\n\
         \x20   mul.rn.f32 %v0, %v0, %finv; mul.rn.f32 %v1, %v1, %finv;\n\
         \x20   mul.rn.f32 %v2, %v2, %finv; mul.rn.f32 %v3, %v3, %finv;\n",
    );
    emit_quant_e2m1_nibble(out, "%v0", "%q0");
    emit_quant_e2m1_nibble(out, "%v1", "%q1");
    emit_quant_e2m1_nibble(out, "%v2", "%q2");
    emit_quant_e2m1_nibble(out, "%v3", "%q3");
    out.push_str(
        "    shl.b32 %q1, %q1, 4; or.b32 %q0, %q0, %q1;\n\
         \x20   shl.b32 %q2, %q2, 8; or.b32 %q0, %q0, %q2;\n\
         \x20   shl.b32 %q3, %q3, 12; or.b32 %q0, %q0, %q3;\n\
         \x20   cvt.u16.u32 %hu_out, %q0;\n\
         \x20   shr.u32 %u0, %el, 1; cvt.u64.u32 %off, %u0; add.u64 %addr, %pxq, %off;\n\
         \x20   st.global.u16 [%addr], %hu_out;\n\
         \x20   cvt.u32.u16 %r9, %he0;\n\
         \x20   shr.u32 %u0, %el, 4; cvt.u64.u32 %off, %u0; add.u64 %addr, %pxs, %off;\n\
         \x20   @%p_s0 st.global.u8 [%addr], %r9;\n\
         \x20   add.u32 %kb, %kb, 8; bra L_RNQ4_2P_OUT;\n\
         L_RNQ4_EXIT:\n\
         \x20   ret;\n\
         }\n",
    );
}

/// Emit `sm120_gdn_rmsnorm_gated_silu_quant_nvfp4_g16_boost`.
/// Grid = (n_rows, 1, 1) where `n_rows = M * nv_h`, Block = (128, 1, 1) (head_dim = 128).
/// 0-ULP bit-identical to `q38_rmsnorm_gated_silu_f32` followed by `sm120_quant_f32_to_nvfp4_g16_boost`.
fn emit_gdn_norm_quant_nvfp4_kernel(out: &mut String) {
    out.push_str(
        ".visible .entry sm120_gdn_rmsnorm_gated_silu_quant_nvfp4_g16_boost(\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_z,\n\
         \x20   .param .u64 p_w_bf16,\n\
         \x20   .param .u64 p_xq,\n\
         \x20   .param .u64 p_xs,\n\
         \x20   .param .f32 p_eps,\n\
         \x20   .param .f32 p_boost\n\
         )\n\
         {\n\
         \x20   .shared .align 4 .f32 s_warp[4];\n\
         \x20   .reg .pred %p0, %p_even, %p_g0, %p_nz, %pq;\n\
         \x20   .reg .b16  %he0, %hs0, %hs1;\n\
         \x20   .reg .b32  %hf0;\n\
         \x20   .reg .u32  %r<12>, %q0, %qt, %rsb;\n\
         \x20   .reg .u64  %rd<12>;\n\
         \x20   .reg .f32  %f<12>, %fboost, %fmax, %ft, %fa, %fsc, %fsq, %finv, %fzero;\n\
         \x20   ld.param.u64 %rd0, [p_x];\n\
         \x20   ld.param.u64 %rd1, [p_z];\n\
         \x20   ld.param.u64 %rd2, [p_w_bf16];\n\
         \x20   ld.param.u64 %rd3, [p_xq];\n\
         \x20   ld.param.u64 %rd10, [p_xs];\n\
         \x20   ld.param.f32 %f9,  [p_eps];\n\
         \x20   ld.param.f32 %fboost, [p_boost];\n\
         \x20   mov.u32 %r0, %ctaid.x;\n\
         \x20   mov.u32 %r1, %tid.x;\n\
         \x20   shr.u32 %r2, %r1, 5;\n\
         \x20   and.b32 %r3, %r1, 31;\n\
         \x20   shl.b32 %r4, %r0, 7; add.u32 %r4, %r4, %r1;\n\
         \x20   cvt.u64.u32 %rd4, %r4; shl.b64 %rd4, %rd4, 2;\n\
         \x20   add.u64 %rd5, %rd0, %rd4; ld.global.nc.f32 %f0, [%rd5];\n\
         \x20   add.u64 %rd6, %rd1, %rd4; ld.global.nc.f32 %f1, [%rd6];\n\
         \x20   mul.f32 %f2, %f0, %f0;\n\
         \x20   shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;\n\
         \x20   shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;\n\
         \x20   shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;\n\
         \x20   shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;\n\
         \x20   shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;\n\
         \x20   setp.eq.u32 %p0, %r3, 0;\n\
         \x20   mov.u64 %rd7, s_warp; cvt.u64.u32 %rd8, %r2; shl.b64 %rd8, %rd8, 2; add.u64 %rd7, %rd7, %rd8;\n\
         \x20   @%p0 st.shared.f32 [%rd7], %f2;\n\
         \x20   bar.sync 0;\n\
         \x20   ld.shared.f32 %f3, [s_warp]; ld.shared.f32 %f4, [s_warp+4]; ld.shared.f32 %f5, [s_warp+8]; ld.shared.f32 %f6, [s_warp+12];\n\
         \x20   add.f32 %f3, %f3, %f4; add.f32 %f5, %f5, %f6; add.f32 %f3, %f3, %f5;\n\
         \x20   mul.f32 %f3, %f3, 0f3C000000; add.f32 %f3, %f3, %f9; rsqrt.approx.f32 %f3, %f3;\n\
         \x20   cvt.u64.u32 %rd9, %r1; shl.b64 %rd9, %rd9, 1; add.u64 %rd9, %rd2, %rd9;\n\
         \x20   ld.global.nc.u16 %r5, [%rd9]; shl.b32 %r5, %r5, 16; mov.b32 %f4, %r5;\n\
         \x20   mul.f32 %f5, %f1, 0fBFB8AA3B; ex2.approx.f32 %f5, %f5; add.f32 %f5, %f5, 1.0; rcp.approx.f32 %f5, %f5;\n\
         \x20   mul.f32 %f5, %f1, %f5;\n\
         \x20   mul.f32 %f0, %f0, %f3; mul.f32 %f0, %f0, %f4; mul.f32 %f0, %f0, %f5;\n\
         \x20   mul.rn.f32 %f0, %f0, %fboost;\n\
         \x20   abs.f32 %fmax, %f0;\n\
         \x20   shfl.sync.bfly.b32 %ft, %fmax, 8, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
         \x20   shfl.sync.bfly.b32 %ft, %fmax, 4, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
         \x20   shfl.sync.bfly.b32 %ft, %fmax, 2, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
         \x20   shfl.sync.bfly.b32 %ft, %fmax, 1, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
         \x20   mul.rn.f32 %fsc, %fmax, 0f3E2AAAAB;\n\
         \x20   mov.f32 %fzero, 0.0;\n\
         \x20   cvt.rn.satfinite.e4m3x2.f32 %he0, %fzero, %fsc;\n\
         \x20   cvt.rn.f16x2.e4m3x2 %hf0, %he0;\n\
         \x20   mov.b32 {%hs0, %hs1}, %hf0;\n\
         \x20   cvt.f32.f16 %fsq, %hs0;\n\
         \x20   setp.gt.f32 %p_nz, %fsq, 0.0;\n\
         \x20   rcp.rn.f32 %finv, %fsq;\n\
         \x20   selp.f32 %finv, %finv, 0.0, %p_nz;\n\
         \x20   mul.rn.f32 %f0, %f0, %finv;\n",
    );
    emit_quant_e2m1_nibble(out, "%f0", "%q0");
    out.push_str(
        "    shfl.sync.down.b32 %qt, %q0, 1, 0x1f, 0xffffffff;\n\
         \x20   shl.b32 %qt, %qt, 4; or.b32 %q0, %q0, %qt;\n\
         \x20   and.b32 %r6, %r1, 1; setp.eq.u32 %p_even, %r6, 0;\n\
         \x20   shr.u32 %r7, %r4, 1; cvt.u64.u32 %rd7, %r7; add.u64 %rd7, %rd3, %rd7;\n\
         \x20   @%p_even st.global.u8 [%rd7], %q0;\n\
         \x20   and.b32 %r8, %r1, 15; setp.eq.u32 %p_g0, %r8, 0;\n\
         \x20   shr.u32 %r9, %r4, 4; cvt.u64.u32 %rd8, %r9; add.u64 %rd8, %rd10, %rd8;\n\
         \x20   cvt.u32.u16 %r10, %he0;\n\
         \x20   @%p_g0 st.global.u8 [%rd8], %r10;\n\
         \x20   ret;\n\
         }\n",
    );
}

/// Build native Blackwell (`sm_120a` / `sm_121a`) PTX 8.7 module containing all `fast22` kernels.
pub fn build_native_blackwell_ptx(arch: &str) -> String {
    let mut out = String::with_capacity(80 * 1024);
    let _ = writeln!(out, ".version 8.7\n.target {arch}\n.address_size 64\n");
    for bm in [8usize, 16, 32] {
        emit_dec_kernel(&mut out, &format!("sm120_mxf4_pipe2_dec_bm{bm}_bn16_sk4_f32"), &format!("MX22D4_{bm}"), bm, 4);
    }
    for bm in [8usize, 16, 32] {
        emit_swiglu_kernel(&mut out, &format!("sm120_mxf4_pipe2_swiglu_bm{bm}_bn16_sk4_f32"), &format!("MX22S4_{bm}"), bm, 4);
    }
    for bm in [8usize, 16, 32] {
        emit_multi3_kernel(&mut out, &format!("sm120_mxf4_pipe2_multi3_bm{bm}_bn16_sk4_f32"), &format!("MX22M4_{bm}"), bm, 4);
    }
    // 8-warp Split-K (`SK=8`, 256 threads/CTA) variants for 170-SM RTX 5090 saturation!
    for bm in [8usize, 16, 32] {
        emit_dec_kernel(&mut out, &format!("sm120_mxf4_sk8_dec_bm{bm}_bn16_f32"), &format!("MX22D8_{bm}"), bm, 8);
    }
    for bm in [8usize, 16, 32] {
        emit_swiglu_kernel(&mut out, &format!("sm120_mxf4_sk8_swiglu_bm{bm}_bn16_f32"), &format!("MX22S8_{bm}"), bm, 8);
    }
    for bm in [8usize, 16, 32] {
        emit_multi3_kernel(&mut out, &format!("sm120_mxf4_sk8_multi3_bm{bm}_bn16_f32"), &format!("MX22M8_{bm}"), bm, 8);
    }
    emit_res_norm_quant_nvfp4_kernel(&mut out);
    emit_gdn_norm_quant_nvfp4_kernel(&mut out);
    out
}
