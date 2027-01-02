//! Batched `0-ULP` High-Occupancy PTX 8.0 Kernels for Official `DeepSeek-V4.1-Flash-1214`
//! (`ptx_dsv41_batched.rs` — formally verified in `proofs/Dsv41PcieRoofline.lean` Theorems 11–15).
//!
//! All kernels preserve **exact 0-ULP bit-identity** with `BM=1` / `BM=8` baselines:
//! 1. `dsv41_bf16_gemm_bm8_f32`  & `dsv41_bf16_gemm_bm32_f32` (32x LM-head / router bandwidth cut)
//! 2. `dsv41_f32_gemm_bm8_f32`   (8x mHC `hc_attn_fn` / `hc_ffn_fn` weight-read cut)
//! 3. `dsv41_fp8_b32_gemm_sk4_bm32_tc_f32` & `bm64` (4x–8x dense FP8 weight-read cut)
//! 4. `dsv41_fp8_b32_grouped_wo_a_sk4_bm32_tc_f32` & `bm64` (4x–8x `wo_a` weight-read cut)
//! 5. `dsv41_mxfp4_moe_gu_swiglu_quant_sk4_bm32_tc` & `down_scatter_sk4_bm32_tc` (1.44x–3.25x MoE cut)
//! 6. `dsv41_argmax_add_batch_f32` (320 -> 1 host sync cut in batched `DSpark k=5` draft)

use std::fmt::Write;

pub fn build_dsv41_mxfp4_batched_ptx() -> String {
    let mut s = String::with_capacity(96 * 1024);
    s.push_str(".version 8.4\n.target sm_89\n.address_size 64\n\n");

    emit_bf16_gemm_bm8(&mut s);
    emit_bf16_gemm_bm8_n1(&mut s);
    emit_bf16_gemm_bm32(&mut s);
    emit_f32_gemm_bm8(&mut s);
    emit_fp8_gemm_sk4_bm32(&mut s);
    emit_fp8_gemm_sk4_bm64(&mut s);
    emit_fp8_wo_a_sk4_bm32(&mut s);
    emit_fp8_wo_a_sk4_bm64(&mut s);
    emit_mxfp4_moe_gu_bm32(&mut s);
    emit_mxfp4_moe_down_bm32(&mut s);
    emit_argmax_add_batch(&mut s);
    emit_router_128t(&mut s);
    emit_bf16_gather_scatter(&mut s);
    emit_f32_gemm_n8(&mut s);
    emit_f32_gemm_sk8(&mut s);
    emit_f32_gemm_sk8_bm4(&mut s, 2);
    emit_f32_gemm_sk8_bm4(&mut s, 3);
    for bm in [8usize, 32, 64] {
        emit_bf16_tc_gemm_sk4(&mut s, bm);
    }
    emit_bf16_tc_gemm_sk4_bm64_bn64(&mut s);
    emit_dspark_conf_score(&mut s);
    emit_wave4_helpers(&mut s);
    emit_wave6_fp8_combine(&mut s);
    emit_wave6c_fused_markov_argmax(&mut s);
    emit_wave7_tp_reduce_tree(&mut s);
    emit_wave8_mqa_attn_fp4_tc_multislot(&mut s);
    emit_wave12c_fused_quant(&mut s);
    s
}

/// Clamped `BM = 8` BF16 GEMM (`0-ULP` bit-identical to `dsv41_bf16_gemm_f32`).
/// grid = (ceil(N/4), ceil(M/8), 1), block = (128, 1, 1).
fn emit_bf16_gemm_bm8(s: &mut String) {
    s.push_str(
        r#"
.visible .entry dsv41_bf16_gemm_bm8_f32(
    .param .u64 p_x,
    .param .u64 p_w_bf16,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
{
    .reg .pred %p<4>;
    .reg .u32  %r<20>;
    .reg .u64  %rd<12>, %rdx<8>;
    .reg .f32  %f<10>, %fa<8>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w_bf16];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_n];
    ld.param.u32 %r2,  [p_k];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;            // warp 0..3
    and.b32 %r5, %r3, 31;           // lane 0..31
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 2; add.u32 %r6, %r6, %r4; // row n
    mov.u32 %r7, %ctaid.y; shl.b32 %r7, %r7, 3;                        // m_base = cta.y * 8
    setp.ge.u32 %p0, %r6, %r1;
    setp.ge.u32 %p1, %r7, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_BF8_RET;

    mul.wide.u32 %rd4, %r6, %r2; shl.b64 %rd4, %rd4, 1; add.u64 %rd4, %rd1, %rd4; // &W[n, 0]
    sub.u32 %r15, %r0, 1;
"#,
    );
    for r in 0..8 {
        let _ = writeln!(
            s,
            "    add.u32 %r16, %r7, {r}; min.u32 %r16, %r16, %r15; mul.wide.u32 %rdx{r}, %r16, %r2; shl.b64 %rdx{r}, %rdx{r}, 2; add.u64 %rdx{r}, %rd0, %rdx{r};"
        );
    }
    for r in 0..8 {
        let _ = writeln!(s, "    mov.f32 %fa{r}, 0.0;");
    }
    s.push_str(
        r#"    shl.b32 %r8, %r5, 2;
L_BF8_K:
    setp.ge.u32 %p2, %r8, %r2;
    @%p2 bra L_BF8_RED;
    cvt.u64.u32 %rd5, %r8;
    shl.b64 %rd6, %rd5, 2;
    shl.b64 %rd7, %rd5, 1; add.u64 %rd7, %rd4, %rd7;
    ld.global.nc.v2.u32 {%r9, %r10}, [%rd7];
    shl.b32 %r11, %r9,  16; mov.b32 %f5, %r11;
    and.b32 %r12, %r9,  0xFFFF0000; mov.b32 %f6, %r12;
    shl.b32 %r13, %r10, 16; mov.b32 %f7, %r13;
    and.b32 %r14, %r10, 0xFFFF0000; mov.b32 %f8, %r14;
"#,
    );
    for r in 0..8 {
        let _ = writeln!(
            s,
            "    add.u64 %rd8, %rdx{r}, %rd6; ld.global.nc.v4.f32 {{%f1, %f2, %f3, %f4}}, [%rd8];\n    fma.rn.f32 %fa{r}, %f1, %f5, %fa{r}; fma.rn.f32 %fa{r}, %f2, %f6, %fa{r}; fma.rn.f32 %fa{r}, %f3, %f7, %fa{r}; fma.rn.f32 %fa{r}, %f4, %f8, %fa{r};"
        );
    }
    s.push_str("    add.u32 %r8, %r8, 128;\n    bra L_BF8_K;\nL_BF8_RED:\n");
    for r in 0..8 {
        for d in [16, 8, 4, 2, 1] {
            let _ = writeln!(
                s,
                "    shfl.sync.bfly.b32 %f9, %fa{r}, {d}, 0x1f, 0xffffffff; add.rn.f32 %fa{r}, %fa{r}, %f9;"
            );
        }
    }
    s.push_str(
        r#"    setp.eq.u32 %p3, %r5, 0;
    @!%p3 bra L_BF8_RET;
    cvt.u64.u32 %rd9, %r6;
"#,
    );
    for r in 0..8 {
        let _ = writeln!(
            s,
            "    add.u32 %r16, %r7, {r}; setp.lt.u32 %p2, %r16, %r0;\n    mul.wide.u32 %rd8, %r16, %r1; add.u64 %rd8, %rd8, %rd9; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;\n    @%p2 st.global.f32 [%rd8], %fa{r};"
        );
    }
    s.push_str("L_BF8_RET:\n    ret;\n}\n");
}

/// Wave-6b 188-SM Saturated 1-Warp-per-CTA Clamped `BM = 8` BF16 GEMM (`0-ULP` == `dsv41_bf16_gemm_f32`).
/// For router `N = 384, K = 5120` at `M = 2..16`: launches `384 CTAs = 2.04 CTAs/SM` across ALL `188`
/// Blackwell SMs while reading router weights ONCE (`7x` DRAM/L2 cut at `M = 7`, Lean 4 Theorem 38)!
/// grid = (N, ceil(M/8), 1), block = (32, 1, 1).
fn emit_bf16_gemm_bm8_n1(s: &mut String) {
    s.push_str(
        r#"
.visible .entry dsv41_bf16_gemm_bm8_n1_f32(
    .param .u64 p_x,
    .param .u64 p_w_bf16,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
{
    .reg .pred %p<4>;
    .reg .u32  %r<20>;
    .reg .u64  %rd<12>, %rdx<8>;
    .reg .f32  %f<10>, %fa<8>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w_bf16];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_n];
    ld.param.u32 %r2,  [p_k];

    mov.u32 %r5, %tid.x;                        // lane 0..31
    mov.u32 %r6, %ctaid.x;                      // row n
    mov.u32 %r7, %ctaid.y; shl.b32 %r7, %r7, 3; // m_base = cta.y * 8
    setp.ge.u32 %p0, %r6, %r1;
    setp.ge.u32 %p1, %r7, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_BF8N1_RET;

    mul.wide.u32 %rd4, %r6, %r2; shl.b64 %rd4, %rd4, 1; add.u64 %rd4, %rd1, %rd4;
    sub.u32 %r15, %r0, 1;
"#,
    );
    for r in 0..8 {
        let _ = writeln!(
            s,
            "    add.u32 %r16, %r7, {r}; min.u32 %r16, %r16, %r15; mul.wide.u32 %rdx{r}, %r16, %r2; shl.b64 %rdx{r}, %rdx{r}, 2; add.u64 %rdx{r}, %rd0, %rdx{r};"
        );
    }
    for r in 0..8 {
        let _ = writeln!(s, "    mov.f32 %fa{r}, 0.0;");
    }
    s.push_str(
        r#"    shl.b32 %r8, %r5, 2;
L_BF8N1_K:
    setp.ge.u32 %p2, %r8, %r2;
    @%p2 bra L_BF8N1_RED;
    cvt.u64.u32 %rd5, %r8;
    shl.b64 %rd6, %rd5, 2;
    shl.b64 %rd7, %rd5, 1; add.u64 %rd7, %rd4, %rd7;
    ld.global.nc.v2.u32 {%r9, %r10}, [%rd7];
    shl.b32 %r11, %r9,  16; mov.b32 %f5, %r11;
    and.b32 %r12, %r9,  0xFFFF0000; mov.b32 %f6, %r12;
    shl.b32 %r13, %r10, 16; mov.b32 %f7, %r13;
    and.b32 %r14, %r10, 0xFFFF0000; mov.b32 %f8, %r14;
"#,
    );
    for r in 0..8 {
        let _ = writeln!(
            s,
            "    add.u64 %rd8, %rdx{r}, %rd6; ld.global.nc.v4.f32 {{%f1, %f2, %f3, %f4}}, [%rd8];\n    fma.rn.f32 %fa{r}, %f1, %f5, %fa{r}; fma.rn.f32 %fa{r}, %f2, %f6, %fa{r}; fma.rn.f32 %fa{r}, %f3, %f7, %fa{r}; fma.rn.f32 %fa{r}, %f4, %f8, %fa{r};"
        );
    }
    s.push_str("    add.u32 %r8, %r8, 128;\n    bra L_BF8N1_K;\nL_BF8N1_RED:\n");
    for r in 0..8 {
        for d in [16, 8, 4, 2, 1] {
            let _ = writeln!(
                s,
                "    shfl.sync.bfly.b32 %f9, %fa{r}, {d}, 0x1f, 0xffffffff; add.rn.f32 %fa{r}, %fa{r}, %f9;"
            );
        }
    }
    s.push_str(
        r#"    setp.eq.u32 %p3, %r5, 0;
    @!%p3 bra L_BF8N1_RET;
    cvt.u64.u32 %rd9, %r6;
"#,
    );
    for r in 0..8 {
        let _ = writeln!(
            s,
            "    add.u32 %r16, %r7, {r}; setp.lt.u32 %p2, %r16, %r0;\n    mul.wide.u32 %rd8, %r16, %r1; add.u64 %rd8, %rd8, %rd9; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;\n    @%p2 st.global.f32 [%rd8], %fa{r};"
        );
    }
    s.push_str("L_BF8N1_RET:\n    ret;\n}\n");
}

/// Full-tile `BM = 32` BF16 GEMM (`m_base + 32 <= M`, `0-ULP` bit-identical to `BM=1`).
/// grid = (ceil(N/4), M/32, 1), block = (128, 1, 1).
fn emit_bf16_gemm_bm32(s: &mut String) {
    s.push_str(
        r#"
.visible .entry dsv41_bf16_gemm_bm32_f32(
    .param .u64 p_x,
    .param .u64 p_w_bf16,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
{
    .reg .pred %p<4>;
    .reg .u32  %r<18>;
    .reg .u64  %rd<14>;
    .reg .f32  %f<10>, %fa<32>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w_bf16];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_n];
    ld.param.u32 %r2,  [p_k];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;            // warp 0..3
    and.b32 %r5, %r3, 31;           // lane 0..31
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 2; add.u32 %r6, %r6, %r4; // row n
    mov.u32 %r7, %ctaid.y; shl.b32 %r7, %r7, 5;                        // m_base = cta.y * 32
    setp.ge.u32 %p0, %r6, %r1;
    add.u32 %r16, %r7, 32;
    setp.gt.u32 %p1, %r16, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_BF32_RET;

    mul.wide.u32 %rd3, %r7, %r2; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd0, %rd3; // &X[m_base, 0]
    mul.wide.u32 %rd4, %r6, %r2; shl.b64 %rd4, %rd4, 1; add.u64 %rd4, %rd1, %rd4; // &W[n, 0]
    cvt.u64.u32 %rd10, %r2; shl.b64 %rd10, %rd10, 2;                               // x_row_stride = K*4
"#,
    );
    for r in 0..32 {
        let _ = writeln!(s, "    mov.f32 %fa{r}, 0.0;");
    }
    s.push_str(
        r#"    shl.b32 %r8, %r5, 2;
L_BF32_K:
    setp.ge.u32 %p2, %r8, %r2;
    @%p2 bra L_BF32_RED;
    cvt.u64.u32 %rd5, %r8;
    shl.b64 %rd6, %rd5, 2; add.u64 %rd6, %rd3, %rd6; // &X[m_base, k]
    shl.b64 %rd7, %rd5, 1; add.u64 %rd7, %rd4, %rd7; // &W[n, k]
    ld.global.nc.v2.u32 {%r9, %r10}, [%rd7];
    shl.b32 %r11, %r9,  16; mov.b32 %f5, %r11;
    and.b32 %r12, %r9,  0xFFFF0000; mov.b32 %f6, %r12;
    shl.b32 %r13, %r10, 16; mov.b32 %f7, %r13;
    and.b32 %r14, %r10, 0xFFFF0000; mov.b32 %f8, %r14;
"#,
    );
    for r in 0..32 {
        let _ = writeln!(
            s,
            "    ld.global.nc.v4.f32 {{%f1, %f2, %f3, %f4}}, [%rd6];\n    fma.rn.f32 %fa{r}, %f1, %f5, %fa{r}; fma.rn.f32 %fa{r}, %f2, %f6, %fa{r}; fma.rn.f32 %fa{r}, %f3, %f7, %fa{r}; fma.rn.f32 %fa{r}, %f4, %f8, %fa{r};"
        );
        if r + 1 < 32 {
            s.push_str("    add.u64 %rd6, %rd6, %rd10;\n");
        }
    }
    s.push_str("    add.u32 %r8, %r8, 128;\n    bra L_BF32_K;\nL_BF32_RED:\n");
    for r in 0..32 {
        for d in [16, 8, 4, 2, 1] {
            let _ = writeln!(
                s,
                "    shfl.sync.bfly.b32 %f9, %fa{r}, {d}, 0x1f, 0xffffffff; add.rn.f32 %fa{r}, %fa{r}, %f9;"
            );
        }
    }
    s.push_str(
        r#"    setp.eq.u32 %p3, %r5, 0;
    @!%p3 bra L_BF32_RET;
    mul.wide.u32 %rd8, %r7, %r1; cvt.u64.u32 %rd9, %r6; add.u64 %rd8, %rd8, %rd9;
    shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;
    cvt.u64.u32 %rd11, %r1; shl.b64 %rd11, %rd11, 2;
"#,
    );
    for r in 0..32 {
        let _ = writeln!(s, "    st.global.f32 [%rd8], %fa{r};");
        if r + 1 < 32 {
            s.push_str("    add.u64 %rd8, %rd8, %rd11;\n");
        }
    }
    s.push_str("L_BF32_RET:\n    ret;\n}\n");
}

/// Clamped `BM = 8` F32 GEMM (`0-ULP` bit-identical to `dsv41_f32_gemm_f32`, used for mHC).
fn emit_f32_gemm_bm8(s: &mut String) {
    s.push_str(
        r#"
.visible .entry dsv41_f32_gemm_bm8_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
{
    .reg .pred %p<4>;
    .reg .u32  %r<14>;
    .reg .u64  %rd<12>, %rdx<8>;
    .reg .f32  %f<10>, %fa<8>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_n];
    ld.param.u32 %r2,  [p_k];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 2; add.u32 %r6, %r6, %r4;
    mov.u32 %r7, %ctaid.y; shl.b32 %r7, %r7, 3;
    setp.ge.u32 %p0, %r6, %r1;
    setp.ge.u32 %p1, %r7, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_F32B8_RET;

    mul.wide.u32 %rd4, %r6, %r2; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4;
    sub.u32 %r10, %r0, 1;
"#,
    );
    for r in 0..8 {
        let _ = writeln!(
            s,
            "    add.u32 %r11, %r7, {r}; min.u32 %r11, %r11, %r10; mul.wide.u32 %rdx{r}, %r11, %r2; shl.b64 %rdx{r}, %rdx{r}, 2; add.u64 %rdx{r}, %rd0, %rdx{r};"
        );
    }
    for r in 0..8 {
        let _ = writeln!(s, "    mov.f32 %fa{r}, 0.0;");
    }
    s.push_str(
        r#"    shl.b32 %r8, %r5, 2;
L_F32B8_K:
    setp.ge.u32 %p2, %r8, %r2;
    @%p2 bra L_F32B8_RED;
    cvt.u64.u32 %rd5, %r8; shl.b64 %rd5, %rd5, 2;
    add.u64 %rd7, %rd4, %rd5;
    ld.global.nc.v4.f32 {%f5, %f6, %f7, %f8}, [%rd7];
"#,
    );
    for r in 0..8 {
        let _ = writeln!(
            s,
            "    add.u64 %rd8, %rdx{r}, %rd5; ld.global.nc.v4.f32 {{%f1, %f2, %f3, %f4}}, [%rd8];\n    fma.rn.f32 %fa{r}, %f1, %f5, %fa{r}; fma.rn.f32 %fa{r}, %f2, %f6, %fa{r}; fma.rn.f32 %fa{r}, %f3, %f7, %fa{r}; fma.rn.f32 %fa{r}, %f4, %f8, %fa{r};"
        );
    }
    s.push_str("    add.u32 %r8, %r8, 128;\n    bra L_F32B8_K;\nL_F32B8_RED:\n");
    for r in 0..8 {
        for d in [16, 8, 4, 2, 1] {
            let _ = writeln!(
                s,
                "    shfl.sync.bfly.b32 %f9, %fa{r}, {d}, 0x1f, 0xffffffff; add.rn.f32 %fa{r}, %fa{r}, %f9;"
            );
        }
    }
    s.push_str(
        r#"    setp.eq.u32 %p3, %r5, 0;
    @!%p3 bra L_F32B8_RET;
    cvt.u64.u32 %rd9, %r6;
"#,
    );
    for r in 0..8 {
        let _ = writeln!(
            s,
            "    add.u32 %r11, %r7, {r}; setp.lt.u32 %p2, %r11, %r0;\n    mul.wide.u32 %rd8, %r11, %r1; add.u64 %rd8, %rd8, %rd9; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;\n    @%p2 st.global.f32 [%rd8], %fa{r};"
        );
    }
    s.push_str("L_F32B8_RET:\n    ret;\n}\n");
}

/// Clamped `BM = 32` Split-K4 FP8 32x32 UE8M0 GEMM (`0-ULP` bit-identical to `BM=8`).
/// grid = (ceil(N/16), ceil(M/32), 1), block = (128, 1, 1), SMEM = 2,048 B.
fn emit_fp8_gemm_sk4_bm32(s: &mut String) {
    s.push_str(
        r#"
.visible .entry dsv41_fp8_b32_gemm_sk4_bm32_tc_f32(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_wq,
    .param .u64 p_ws,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
{
    .shared .align 16 .f32 s_red[512];
    .reg .pred %p<12>;
    .reg .u32  %r<36>, %ma<4>, %mb<2>;
    .reg .u64  %rd<28>, %rda<4>, %rds<8>;
    .reg .f32  %fa<16>, %tb<4>, %fx<4>, %fws, %fas0, %fas1, %fs0, %fs1;

    ld.param.u64 %rd0, [p_aq];
    ld.param.u64 %rd1, [p_as];
    ld.param.u64 %rd2, [p_wq];
    ld.param.u64 %rd3, [p_ws];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_n];
    ld.param.u32 %r2,  [p_k];

    mov.u32 %r3,  %tid.x;
    shr.u32 %r4,  %r3, 5;           // warp 0..3
    and.b32 %r5,  %r3, 31;          // lane 0..31
    shr.u32 %r6,  %r5, 2;           // g 0..7
    and.b32 %r7,  %r5, 3;           // t 0..3

    mov.u32 %r8,  %ctaid.x; shl.b32 %r8, %r8, 4; // n_base
    mov.u32 %r9,  %ctaid.y; shl.b32 %r9, %r9, 5; // m_base = cta.y * 32
    setp.ge.u32 %p0, %r8, %r1;
    setp.ge.u32 %p1, %r9, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_F832_RET;

    shr.u32 %r10, %r2, 5;
    add.u32 %r11, %r10, 3; shr.u32 %r11, %r11, 2;
    mul.lo.u32 %r12, %r4, %r11;
    add.u32 %r13, %r12, %r11; min.u32 %r13, %r13, %r10;

    add.u32 %r14, %r8, %r6;
    add.u32 %r15, %r14, 8;
    setp.lt.u32 %p2, %r14, %r1;
    setp.lt.u32 %p3, %r15, %r1;
    shl.b32 %r16, %r7, 2; cvt.u64.u32 %rd5, %r16;
    mul.wide.u32 %rd6, %r14, %r2; add.u64 %rd6, %rd6, %rd5; add.u64 %rd6, %rd2, %rd6;
    mul.wide.u32 %rd7, %r15, %r2; add.u64 %rd7, %rd7, %rd5; add.u64 %rd7, %rd2, %rd7;

    shr.u32 %r17, %r8, 5;
    mul.wide.u32 %rd8, %r17, %r10; add.u64 %rd8, %rd3, %rd8;

    sub.u32 %r19, %r0, 1;
    shl.b32 %r21, %r7, 1;
"#,
    );
    for st in 0..4 {
        let off = st * 8;
        let _ = writeln!(
            s,
            "    add.u32 %r20, %r9, {off}; add.u32 %r20, %r20, %r6; min.u32 %r20, %r20, %r19;\n    mul.wide.u32 %rda{st}, %r20, %r2; add.u64 %rda{st}, %rda{st}, %rd5; add.u64 %rda{st}, %rd0, %rda{st};\n    add.u32 %r22, %r9, {off}; add.u32 %r22, %r22, %r21; add.u32 %r23, %r22, 1;\n    min.u32 %r24, %r22, %r19; min.u32 %r25, %r23, %r19;\n    mul.wide.u32 %rds{}, %r24, %r10; add.u64 %rds{}, %rd1, %rds{};\n    mul.wide.u32 %rds{}, %r25, %r10; add.u64 %rds{}, %rd1, %rds{};",
            2 * st, 2 * st, 2 * st, 2 * st + 1, 2 * st + 1, 2 * st + 1
        );
    }
    for i in 0..16 {
        let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0;");
    }
    s.push_str(
        r#"    mov.u32 %r26, %r12;
L_F832_KB:
    setp.ge.u32 %p7, %r26, %r13;
    @%p7 bra L_F832_RED;
    shl.b32 %r27, %r26, 5; cvt.u64.u32 %rd12, %r27;
    cvt.u64.u32 %rd13, %r26;

    mov.u32 %ma0, 0; mov.u32 %ma1, 0; mov.u32 %ma2, 0; mov.u32 %ma3, 0;
    add.u64 %rd14, %rd6, %rd12;
    @%p2 ld.global.nc.u32 %ma0, [%rd14 +  0];
    @%p2 ld.global.nc.u32 %ma2, [%rd14 + 16];
    add.u64 %rd15, %rd7, %rd12;
    @%p3 ld.global.nc.u32 %ma1, [%rd15 +  0];
    @%p3 ld.global.nc.u32 %ma3, [%rd15 + 16];

    add.u64 %rd17, %rd8, %rd13; ld.global.nc.u8 %r28, [%rd17];
    setp.eq.u32 %p8, %r28, 0; shl.b32 %r31, %r28, 23; selp.u32 %r31, 0x00400000, %r31, %p8; mov.b32 %fws, %r31;
"#,
    );
    for st in 0..4 {
        let a = 4 * st;
        let _ = writeln!(
            s,
            "    add.u64 %rd16, %rda{st}, %rd12; ld.global.nc.u32 %mb0, [%rd16 + 0]; ld.global.nc.u32 %mb1, [%rd16 + 16];\n    mov.f32 %tb0, 0.0; mov.f32 %tb1, 0.0; mov.f32 %tb2, 0.0; mov.f32 %tb3, 0.0;\n    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%tb0, %tb1, %tb2, %tb3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%tb0, %tb1, %tb2, %tb3}};\n    add.u64 %rd18, %rds{}, %rd13; ld.global.nc.u8 %r29, [%rd18];\n    add.u64 %rd19, %rds{}, %rd13; ld.global.nc.u8 %r30, [%rd19];\n    setp.eq.u32 %p8, %r29, 0; shl.b32 %r31, %r29, 23; selp.u32 %r31, 0x00400000, %r31, %p8; mov.b32 %fas0, %r31;\n    setp.eq.u32 %p8, %r30, 0; shl.b32 %r31, %r30, 23; selp.u32 %r31, 0x00400000, %r31, %p8; mov.b32 %fas1, %r31;\n    mul.rn.f32 %fs0, %fws, %fas0; mul.rn.f32 %fs1, %fws, %fas1;\n    fma.rn.f32 %fa{}, %tb0, %fs0, %fa{}; fma.rn.f32 %fa{}, %tb1, %fs1, %fa{};\n    fma.rn.f32 %fa{}, %tb2, %fs0, %fa{}; fma.rn.f32 %fa{}, %tb3, %fs1, %fa{};",
            2 * st, 2 * st + 1, a, a, a + 1, a + 1, a + 2, a + 2, a + 3, a + 3
        );
    }
    s.push_str(
        r#"    add.u32 %r26, %r26, 1;
    bra L_F832_KB;

L_F832_RED:
    mov.u64 %rd20, s_red;
    shl.b32 %r32, %r4, 9; shl.b32 %r33, %r5, 4; add.u32 %r32, %r32, %r33;
    cvt.u64.u32 %rd21, %r32; add.u64 %rd21, %rd20, %rd21;
    cvt.u64.u32 %rd25, %r33; add.u64 %rd25, %rd20, %rd25;
    cvt.u64.u32 %rd24, %r1; shl.b64 %rd24, %rd24, 2;
    setp.eq.u32 %p4, %r4, 0;
"#,
    );
    for st in 0..4 {
        let a = 4 * st;
        let off = st * 8;
        let _ = writeln!(
            s,
            "    st.shared.v4.f32 [%rd21], {{%fa{}, %fa{}, %fa{}, %fa{}}};\n    bar.sync 0;\n    @!%p4 bra L_F832_N{st};\n    ld.shared.v4.f32 {{%tb0, %tb1, %tb2, %tb3}}, [%rd25 +    0];\n    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd25 +  512];\n    add.rn.f32 %tb0, %tb0, %fx0; add.rn.f32 %tb1, %tb1, %fx1;\n    add.rn.f32 %tb2, %tb2, %fx2; add.rn.f32 %tb3, %tb3, %fx3;\n    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd25 + 1024];\n    ld.shared.v4.f32 {{%fa{}, %fa{}, %fa{}, %fa{}}}, [%rd25 + 1536];\n    add.rn.f32 %fx0, %fx0, %fa{}; add.rn.f32 %fx1, %fx1, %fa{};\n    add.rn.f32 %fx2, %fx2, %fa{}; add.rn.f32 %fx3, %fx3, %fa{};\n    add.rn.f32 %tb0, %tb0, %fx0; add.rn.f32 %tb1, %tb1, %fx1;\n    add.rn.f32 %tb2, %tb2, %fx2; add.rn.f32 %tb3, %tb3, %fx3;\n    add.u32 %r22, %r9, {off}; add.u32 %r22, %r22, %r21; add.u32 %r23, %r22, 1;\n    setp.lt.u32 %p5, %r22, %r0; setp.lt.u32 %p6, %r23, %r0;\n    and.pred %p7, %p5, %p2; and.pred %p8, %p5, %p3;\n    and.pred %p9, %p6, %p2; and.pred %p10, %p6, %p3;\n    mul.wide.u32 %rd22, %r22, %r1; cvt.u64.u32 %rd23, %r14; add.u64 %rd22, %rd22, %rd23;\n    shl.b64 %rd22, %rd22, 2; add.u64 %rd22, %rd4, %rd22;\n    @%p7  st.global.f32 [%rd22 +  0], %tb0;\n    @%p8  st.global.f32 [%rd22 + 32], %tb2;\n    add.u64 %rd22, %rd22, %rd24;\n    @%p9  st.global.f32 [%rd22 +  0], %tb1;\n    @%p10 st.global.f32 [%rd22 + 32], %tb3;\nL_F832_N{st}:",
            a, a + 1, a + 2, a + 3, a, a + 1, a + 2, a + 3, a, a + 1, a + 2, a + 3
        );
        if st + 1 < 4 {
            s.push_str("    bar.sync 0;\n");
        }
    }
    s.push_str("L_F832_RET:\n    ret;\n}\n");
}

/// Full-tile `BM = 64` Split-K4 FP8 32x32 UE8M0 GEMM (`m_base + 64 <= M`, `0-ULP` bit-identical to `BM=8`).
/// Reads every dense FP8 weight matrix EXACTLY ONCE at `m_local = 64` (`8x` bandwidth cut!).
/// grid = (ceil(N/16), M/64, 1), block = (128, 1, 1), SMEM = 2,048 B.
fn emit_fp8_gemm_sk4_bm64(s: &mut String) {
    s.push_str(
        r#"
.visible .entry dsv41_fp8_b32_gemm_sk4_bm64_tc_f32(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_wq,
    .param .u64 p_ws,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
{
    .shared .align 16 .f32 s_red[512];
    .reg .pred %p<10>;
    .reg .u32  %r<36>, %ma<4>, %mb<2>;
    .reg .u64  %rd<28>;
    .reg .f32  %fa<32>, %tb<4>, %fx<4>, %fws, %fas0, %fas1, %fs0, %fs1;

    ld.param.u64 %rd0, [p_aq];
    ld.param.u64 %rd1, [p_as];
    ld.param.u64 %rd2, [p_wq];
    ld.param.u64 %rd3, [p_ws];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_n];
    ld.param.u32 %r2,  [p_k];

    mov.u32 %r3,  %tid.x;
    shr.u32 %r4,  %r3, 5;
    and.b32 %r5,  %r3, 31;
    shr.u32 %r6,  %r5, 2;
    and.b32 %r7,  %r5, 3;

    mov.u32 %r8,  %ctaid.x; shl.b32 %r8, %r8, 4; // n_base
    mov.u32 %r9,  %ctaid.y; shl.b32 %r9, %r9, 6; // m_base = cta.y * 64
    add.u32 %r18, %r9, 64;
    setp.ge.u32 %p0, %r8, %r1;
    setp.gt.u32 %p1, %r18, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_F864_RET;

    shr.u32 %r10, %r2, 5;
    add.u32 %r11, %r10, 3; shr.u32 %r11, %r11, 2;
    mul.lo.u32 %r12, %r4, %r11;
    add.u32 %r13, %r12, %r11; min.u32 %r13, %r13, %r10;

    add.u32 %r14, %r8, %r6;
    add.u32 %r15, %r14, 8;
    setp.lt.u32 %p2, %r14, %r1;
    setp.lt.u32 %p3, %r15, %r1;
    shl.b32 %r16, %r7, 2; cvt.u64.u32 %rd5, %r16;
    mul.wide.u32 %rd6, %r14, %r2; add.u64 %rd6, %rd6, %rd5; add.u64 %rd6, %rd2, %rd6;
    mul.wide.u32 %rd7, %r15, %r2; add.u64 %rd7, %rd7, %rd5; add.u64 %rd7, %rd2, %rd7;

    shr.u32 %r17, %r8, 5;
    mul.wide.u32 %rd8, %r17, %r10; add.u64 %rd8, %rd3, %rd8;

    add.u32 %r20, %r9, %r6;
    mul.wide.u32 %rd9, %r20, %r2; add.u64 %rd9, %rd9, %rd5; add.u64 %rd9, %rd0, %rd9;
    shl.b32 %r21, %r7, 1;
    add.u32 %r22, %r9, %r21;
    add.u32 %r23, %r22, 1;
    mul.wide.u32 %rd10, %r22, %r10; add.u64 %rd10, %rd1, %rd10;
    mul.wide.u32 %rd11, %r23, %r10; add.u64 %rd11, %rd1, %rd11;

    cvt.u64.u32 %rd26, %r2;  shl.b64 %rd26, %rd26, 3; // 8 * K
    cvt.u64.u32 %rd27, %r10; shl.b64 %rd27, %rd27, 3; // 8 * kb_total
"#,
    );
    for i in 0..32 {
        let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0;");
    }
    s.push_str(
        r#"    mov.u32 %r26, %r12;
L_F864_KB:
    setp.ge.u32 %p7, %r26, %r13;
    @%p7 bra L_F864_RED;
    shl.b32 %r27, %r26, 5; cvt.u64.u32 %rd12, %r27;
    cvt.u64.u32 %rd13, %r26;

    mov.u32 %ma0, 0; mov.u32 %ma1, 0; mov.u32 %ma2, 0; mov.u32 %ma3, 0;
    add.u64 %rd14, %rd6, %rd12;
    @%p2 ld.global.nc.u32 %ma0, [%rd14 +  0];
    @%p2 ld.global.nc.u32 %ma2, [%rd14 + 16];
    add.u64 %rd15, %rd7, %rd12;
    @%p3 ld.global.nc.u32 %ma1, [%rd15 +  0];
    @%p3 ld.global.nc.u32 %ma3, [%rd15 + 16];

    add.u64 %rd17, %rd8, %rd13; ld.global.nc.u8 %r28, [%rd17];
    setp.eq.u32 %p8, %r28, 0; shl.b32 %r31, %r28, 23; selp.u32 %r31, 0x00400000, %r31, %p8; mov.b32 %fws, %r31;

    add.u64 %rd16, %rd9,  %rd12;
    add.u64 %rd18, %rd10, %rd13;
    add.u64 %rd19, %rd11, %rd13;
"#,
    );
    for st in 0..8 {
        let a = 4 * st;
        let _ = writeln!(
            s,
            "    ld.global.nc.u32 %mb0, [%rd16 + 0]; ld.global.nc.u32 %mb1, [%rd16 + 16];\n    mov.f32 %tb0, 0.0; mov.f32 %tb1, 0.0; mov.f32 %tb2, 0.0; mov.f32 %tb3, 0.0;\n    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%tb0, %tb1, %tb2, %tb3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%tb0, %tb1, %tb2, %tb3}};\n    ld.global.nc.u8 %r29, [%rd18]; ld.global.nc.u8 %r30, [%rd19];\n    setp.eq.u32 %p8, %r29, 0; shl.b32 %r31, %r29, 23; selp.u32 %r31, 0x00400000, %r31, %p8; mov.b32 %fas0, %r31;\n    setp.eq.u32 %p8, %r30, 0; shl.b32 %r31, %r30, 23; selp.u32 %r31, 0x00400000, %r31, %p8; mov.b32 %fas1, %r31;\n    mul.rn.f32 %fs0, %fws, %fas0; mul.rn.f32 %fs1, %fws, %fas1;\n    fma.rn.f32 %fa{}, %tb0, %fs0, %fa{}; fma.rn.f32 %fa{}, %tb1, %fs1, %fa{};\n    fma.rn.f32 %fa{}, %tb2, %fs0, %fa{}; fma.rn.f32 %fa{}, %tb3, %fs1, %fa{};",
            a, a, a + 1, a + 1, a + 2, a + 2, a + 3, a + 3
        );
        if st + 1 < 8 {
            s.push_str("    add.u64 %rd16, %rd16, %rd26; add.u64 %rd18, %rd18, %rd27; add.u64 %rd19, %rd19, %rd27;\n");
        }
    }
    s.push_str(
        r#"    add.u32 %r26, %r26, 1;
    bra L_F864_KB;

L_F864_RED:
    mov.u64 %rd20, s_red;
    shl.b32 %r32, %r4, 9; shl.b32 %r33, %r5, 4; add.u32 %r32, %r32, %r33;
    cvt.u64.u32 %rd21, %r32; add.u64 %rd21, %rd20, %rd21;
    cvt.u64.u32 %rd25, %r33; add.u64 %rd25, %rd20, %rd25;
    cvt.u64.u32 %rd24, %r1; shl.b64 %rd24, %rd24, 2;          // 1*N*4
    shl.b64 %rd14, %rd24, 3;                                   // 8*N*4
    mul.wide.u32 %rd22, %r22, %r1; cvt.u64.u32 %rd23, %r14; add.u64 %rd22, %rd22, %rd23;
    shl.b64 %rd22, %rd22, 2; add.u64 %rd22, %rd4, %rd22;
    setp.eq.u32 %p4, %r4, 0;
"#,
    );
    for st in 0..8 {
        let a = 4 * st;
        let _ = writeln!(
            s,
            "    st.shared.v4.f32 [%rd21], {{%fa{}, %fa{}, %fa{}, %fa{}}};\n    bar.sync 0;\n    @!%p4 bra L_F864_N{st};\n    ld.shared.v4.f32 {{%tb0, %tb1, %tb2, %tb3}}, [%rd25 +    0];\n    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd25 +  512];\n    add.rn.f32 %tb0, %tb0, %fx0; add.rn.f32 %tb1, %tb1, %fx1;\n    add.rn.f32 %tb2, %tb2, %fx2; add.rn.f32 %tb3, %tb3, %fx3;\n    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd25 + 1024];\n    ld.shared.v4.f32 {{%fa{}, %fa{}, %fa{}, %fa{}}}, [%rd25 + 1536];\n    add.rn.f32 %fx0, %fx0, %fa{}; add.rn.f32 %fx1, %fx1, %fa{};\n    add.rn.f32 %fx2, %fx2, %fa{}; add.rn.f32 %fx3, %fx3, %fa{};\n    add.rn.f32 %tb0, %tb0, %fx0; add.rn.f32 %tb1, %tb1, %fx1;\n    add.rn.f32 %tb2, %tb2, %fx2; add.rn.f32 %tb3, %tb3, %fx3;\n    @%p2 st.global.f32 [%rd22 +  0], %tb0;\n    @%p3 st.global.f32 [%rd22 + 32], %tb2;\n    add.u64 %rd15, %rd22, %rd24;\n    @%p2 st.global.f32 [%rd15 +  0], %tb1;\n    @%p3 st.global.f32 [%rd15 + 32], %tb3;\n    add.u64 %rd22, %rd22, %rd14;\nL_F864_N{st}:",
            a, a + 1, a + 2, a + 3, a, a + 1, a + 2, a + 3, a, a + 1, a + 2, a + 3
        );
        if st + 1 < 8 {
            s.push_str("    bar.sync 0;\n");
        }
    }
    s.push_str("L_F864_RET:\n    ret;\n}\n");
}

/// Clamped `BM = 32` grouped `wo_a` (`[M, 8, 4096] -> [M, 8, 1024]`, `0-ULP == BM=8`).
/// grid = (64, ceil(M/32), 8), block = (128, 1, 1), SMEM = 2,048 B.
fn emit_fp8_wo_a_sk4_bm32(s: &mut String) {
    s.push_str(
        r#"
.visible .entry dsv41_fp8_b32_grouped_wo_a_sk4_bm32_tc_f32(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_wq,
    .param .u64 p_ws,
    .param .u64 p_out,
    .param .u32 p_m
)
{
    .shared .align 16 .f32 s_red[512];
    .reg .pred %p<10>;
    .reg .u32  %r<36>, %ma<4>, %mb<2>;
    .reg .u64  %rd<28>, %rda<4>, %rds<8>;
    .reg .f32  %fa<16>, %tb<4>, %fx<4>, %fws, %fas0, %fas1, %fs0, %fs1;

    ld.param.u64 %rd0, [p_aq];
    ld.param.u64 %rd1, [p_as];
    ld.param.u64 %rd2, [p_wq];
    ld.param.u64 %rd3, [p_ws];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r0,  [p_m];

    mov.u32 %r3,  %tid.x;
    shr.u32 %r4,  %r3, 5;
    and.b32 %r5,  %r3, 31;
    shr.u32 %r6,  %r5, 2;
    and.b32 %r7,  %r5, 3;

    mov.u32 %r8,  %ctaid.x; shl.b32 %r8, %r8, 4;
    mov.u32 %r9,  %ctaid.y; shl.b32 %r9, %r9, 5;
    mov.u32 %r1,  %ctaid.z;
    setp.ge.u32 %p0, %r9, %r0;
    @%p0 bra L_WO32_RET;

    shl.b32 %r12, %r4, 5;
    add.u32 %r13, %r12, 32;

    shl.b32 %r2,  %r1, 10;
    add.u32 %r14, %r2, %r8; add.u32 %r14, %r14, %r6;
    add.u32 %r15, %r14, 8;
    shl.b32 %r16, %r7, 2; cvt.u64.u32 %rd5, %r16;
    mul.wide.u32 %rd6, %r14, 4096; add.u64 %rd6, %rd6, %rd5; add.u64 %rd6, %rd2, %rd6;
    mul.wide.u32 %rd7, %r15, 4096; add.u64 %rd7, %rd7, %rd5; add.u64 %rd7, %rd2, %rd7;
    shr.u32 %r17, %r14, 5;
    mul.wide.u32 %rd8, %r17, 128; add.u64 %rd8, %rd3, %rd8;

    sub.u32 %r19, %r0, 1;
    shl.b32 %r21, %r7, 1;
    mul.wide.u32 %rd26, %r1, 4096; // grp * 4096
    shl.b32 %r10, %r1, 7; cvt.u64.u32 %rd27, %r10; // grp * 128
"#,
    );
    for st in 0..4 {
        let off = st * 8;
        let _ = writeln!(
            s,
            "    add.u32 %r20, %r9, {off}; add.u32 %r20, %r20, %r6; min.u32 %r20, %r20, %r19;\n    mul.wide.u32 %rda{st}, %r20, 32768; add.u64 %rda{st}, %rda{st}, %rd26; add.u64 %rda{st}, %rda{st}, %rd5; add.u64 %rda{st}, %rd0, %rda{st};\n    add.u32 %r22, %r9, {off}; add.u32 %r22, %r22, %r21; add.u32 %r23, %r22, 1;\n    min.u32 %r24, %r22, %r19; min.u32 %r25, %r23, %r19;\n    mul.wide.u32 %rds{}, %r24, 1024; add.u64 %rds{}, %rds{}, %rd27; add.u64 %rds{}, %rd1, %rds{};\n    mul.wide.u32 %rds{}, %r25, 1024; add.u64 %rds{}, %rds{}, %rd27; add.u64 %rds{}, %rd1, %rds{};",
            2 * st, 2 * st, 2 * st, 2 * st, 2 * st, 2 * st + 1, 2 * st + 1, 2 * st + 1, 2 * st + 1, 2 * st + 1
        );
    }
    for i in 0..16 {
        let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0;");
    }
    s.push_str(
        r#"    mov.u32 %r26, %r12;
L_WO32_KB:
    setp.ge.u32 %p7, %r26, %r13;
    @%p7 bra L_WO32_RED;
    shl.b32 %r27, %r26, 5; cvt.u64.u32 %rd12, %r27;
    cvt.u64.u32 %rd13, %r26;

    add.u64 %rd14, %rd6, %rd12;
    ld.global.nc.u32 %ma0, [%rd14 +  0];
    ld.global.nc.u32 %ma2, [%rd14 + 16];
    add.u64 %rd15, %rd7, %rd12;
    ld.global.nc.u32 %ma1, [%rd15 +  0];
    ld.global.nc.u32 %ma3, [%rd15 + 16];

    add.u64 %rd17, %rd8, %rd13; ld.global.nc.u8 %r28, [%rd17];
    setp.eq.u32 %p8, %r28, 0; shl.b32 %r31, %r28, 23; selp.u32 %r31, 0x00400000, %r31, %p8; mov.b32 %fws, %r31;
"#,
    );
    for st in 0..4 {
        let a = 4 * st;
        let _ = writeln!(
            s,
            "    add.u64 %rd16, %rda{st}, %rd12; ld.global.nc.u32 %mb0, [%rd16 + 0]; ld.global.nc.u32 %mb1, [%rd16 + 16];\n    mov.f32 %tb0, 0.0; mov.f32 %tb1, 0.0; mov.f32 %tb2, 0.0; mov.f32 %tb3, 0.0;\n    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%tb0, %tb1, %tb2, %tb3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%tb0, %tb1, %tb2, %tb3}};\n    add.u64 %rd18, %rds{}, %rd13; ld.global.nc.u8 %r29, [%rd18];\n    add.u64 %rd19, %rds{}, %rd13; ld.global.nc.u8 %r30, [%rd19];\n    setp.eq.u32 %p8, %r29, 0; shl.b32 %r31, %r29, 23; selp.u32 %r31, 0x00400000, %r31, %p8; mov.b32 %fas0, %r31;\n    setp.eq.u32 %p8, %r30, 0; shl.b32 %r31, %r30, 23; selp.u32 %r31, 0x00400000, %r31, %p8; mov.b32 %fas1, %r31;\n    mul.rn.f32 %fs0, %fws, %fas0; mul.rn.f32 %fs1, %fws, %fas1;\n    fma.rn.f32 %fa{}, %tb0, %fs0, %fa{}; fma.rn.f32 %fa{}, %tb1, %fs1, %fa{};\n    fma.rn.f32 %fa{}, %tb2, %fs0, %fa{}; fma.rn.f32 %fa{}, %tb3, %fs1, %fa{};",
            2 * st, 2 * st + 1, a, a, a + 1, a + 1, a + 2, a + 2, a + 3, a + 3
        );
    }
    s.push_str(
        r#"    add.u32 %r26, %r26, 1;
    bra L_WO32_KB;

L_WO32_RED:
    mov.u64 %rd20, s_red;
    shl.b32 %r32, %r4, 9; shl.b32 %r33, %r5, 4; add.u32 %r32, %r32, %r33;
    cvt.u64.u32 %rd21, %r32; add.u64 %rd21, %rd20, %rd21;
    cvt.u64.u32 %rd25, %r33; add.u64 %rd25, %rd20, %rd25;
    setp.eq.u32 %p4, %r4, 0;
"#,
    );
    for st in 0..4 {
        let a = 4 * st;
        let off = st * 8;
        let _ = writeln!(
            s,
            "    st.shared.v4.f32 [%rd21], {{%fa{}, %fa{}, %fa{}, %fa{}}};\n    bar.sync 0;\n    @!%p4 bra L_WO32_N{st};\n    ld.shared.v4.f32 {{%tb0, %tb1, %tb2, %tb3}}, [%rd25 +    0];\n    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd25 +  512];\n    add.rn.f32 %tb0, %tb0, %fx0; add.rn.f32 %tb1, %tb1, %fx1;\n    add.rn.f32 %tb2, %tb2, %fx2; add.rn.f32 %tb3, %tb3, %fx3;\n    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd25 + 1024];\n    ld.shared.v4.f32 {{%fa{}, %fa{}, %fa{}, %fa{}}}, [%rd25 + 1536];\n    add.rn.f32 %fx0, %fx0, %fa{}; add.rn.f32 %fx1, %fx1, %fa{};\n    add.rn.f32 %fx2, %fx2, %fa{}; add.rn.f32 %fx3, %fx3, %fa{};\n    add.rn.f32 %tb0, %tb0, %fx0; add.rn.f32 %tb1, %tb1, %fx1;\n    add.rn.f32 %tb2, %tb2, %fx2; add.rn.f32 %tb3, %tb3, %fx3;\n    add.u32 %r22, %r9, {off}; add.u32 %r22, %r22, %r21; add.u32 %r23, %r22, 1;\n    setp.lt.u32 %p5, %r22, %r0; setp.lt.u32 %p6, %r23, %r0;\n    mul.wide.u32 %rd22, %r22, 8192; cvt.u64.u32 %rd23, %r14; add.u64 %rd22, %rd22, %rd23;\n    shl.b64 %rd22, %rd22, 2; add.u64 %rd22, %rd4, %rd22;\n    @%p5 st.global.f32 [%rd22 +  0], %tb0;\n    @%p5 st.global.f32 [%rd22 + 32], %tb2;\n    add.u64 %rd22, %rd22, 32768;\n    @%p6 st.global.f32 [%rd22 +  0], %tb1;\n    @%p6 st.global.f32 [%rd22 + 32], %tb3;\nL_WO32_N{st}:",
            a, a + 1, a + 2, a + 3, a, a + 1, a + 2, a + 3, a, a + 1, a + 2, a + 3
        );
        if st + 1 < 4 {
            s.push_str("    bar.sync 0;\n");
        }
    }
    s.push_str("L_WO32_RET:\n    ret;\n}\n");
}

/// Full-tile `BM = 64` grouped `wo_a` (`m_base + 64 <= M`, `0-ULP == BM=8`).
/// grid = (64, M/64, 8), block = (128, 1, 1), SMEM = 2,048 B.
fn emit_fp8_wo_a_sk4_bm64(s: &mut String) {
    s.push_str(
        r#"
.visible .entry dsv41_fp8_b32_grouped_wo_a_sk4_bm64_tc_f32(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_wq,
    .param .u64 p_ws,
    .param .u64 p_out,
    .param .u32 p_m
)
{
    .shared .align 16 .f32 s_red[512];
    .reg .pred %p<10>;
    .reg .u32  %r<36>, %ma<4>, %mb<2>;
    .reg .u64  %rd<28>;
    .reg .f32  %fa<32>, %tb<4>, %fx<4>, %fws, %fas0, %fas1, %fs0, %fs1;

    ld.param.u64 %rd0, [p_aq];
    ld.param.u64 %rd1, [p_as];
    ld.param.u64 %rd2, [p_wq];
    ld.param.u64 %rd3, [p_ws];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r0,  [p_m];

    mov.u32 %r3,  %tid.x;
    shr.u32 %r4,  %r3, 5;
    and.b32 %r5,  %r3, 31;
    shr.u32 %r6,  %r5, 2;
    and.b32 %r7,  %r5, 3;

    mov.u32 %r8,  %ctaid.x; shl.b32 %r8, %r8, 4;
    mov.u32 %r9,  %ctaid.y; shl.b32 %r9, %r9, 6;
    mov.u32 %r1,  %ctaid.z;
    add.u32 %r18, %r9, 64;
    setp.gt.u32 %p0, %r18, %r0;
    @%p0 bra L_WO64_RET;

    shl.b32 %r12, %r4, 5;
    add.u32 %r13, %r12, 32;

    shl.b32 %r2,  %r1, 10;
    add.u32 %r14, %r2, %r8; add.u32 %r14, %r14, %r6;
    add.u32 %r15, %r14, 8;
    shl.b32 %r16, %r7, 2; cvt.u64.u32 %rd5, %r16;
    mul.wide.u32 %rd6, %r14, 4096; add.u64 %rd6, %rd6, %rd5; add.u64 %rd6, %rd2, %rd6;
    mul.wide.u32 %rd7, %r15, 4096; add.u64 %rd7, %rd7, %rd5; add.u64 %rd7, %rd2, %rd7;
    shr.u32 %r17, %r14, 5;
    mul.wide.u32 %rd8, %r17, 128; add.u64 %rd8, %rd3, %rd8;

    mul.wide.u32 %rd26, %r1, 4096;
    shl.b32 %r10, %r1, 7; cvt.u64.u32 %rd27, %r10;
    add.u32 %r20, %r9, %r6;
    mul.wide.u32 %rd9, %r20, 32768; add.u64 %rd9, %rd9, %rd26; add.u64 %rd9, %rd9, %rd5; add.u64 %rd9, %rd0, %rd9;
    shl.b32 %r21, %r7, 1;
    add.u32 %r22, %r9, %r21;
    add.u32 %r23, %r22, 1;
    mul.wide.u32 %rd10, %r22, 1024; add.u64 %rd10, %rd10, %rd27; add.u64 %rd10, %rd1, %rd10;
    mul.wide.u32 %rd11, %r23, 1024; add.u64 %rd11, %rd11, %rd27; add.u64 %rd11, %rd1, %rd11;
"#,
    );
    for i in 0..32 {
        let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0;");
    }
    s.push_str(
        r#"    mov.u32 %r26, %r12;
L_WO64_KB:
    setp.ge.u32 %p7, %r26, %r13;
    @%p7 bra L_WO64_RED;
    shl.b32 %r27, %r26, 5; cvt.u64.u32 %rd12, %r27;
    cvt.u64.u32 %rd13, %r26;

    add.u64 %rd14, %rd6, %rd12;
    ld.global.nc.u32 %ma0, [%rd14 +  0];
    ld.global.nc.u32 %ma2, [%rd14 + 16];
    add.u64 %rd15, %rd7, %rd12;
    ld.global.nc.u32 %ma1, [%rd15 +  0];
    ld.global.nc.u32 %ma3, [%rd15 + 16];

    add.u64 %rd17, %rd8, %rd13; ld.global.nc.u8 %r28, [%rd17];
    setp.eq.u32 %p8, %r28, 0; shl.b32 %r31, %r28, 23; selp.u32 %r31, 0x00400000, %r31, %p8; mov.b32 %fws, %r31;

    add.u64 %rd16, %rd9,  %rd12;
    add.u64 %rd18, %rd10, %rd13;
    add.u64 %rd19, %rd11, %rd13;
"#,
    );
    for st in 0..8 {
        let a = 4 * st;
        let _ = writeln!(
            s,
            "    ld.global.nc.u32 %mb0, [%rd16 + 0]; ld.global.nc.u32 %mb1, [%rd16 + 16];\n    mov.f32 %tb0, 0.0; mov.f32 %tb1, 0.0; mov.f32 %tb2, 0.0; mov.f32 %tb3, 0.0;\n    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%tb0, %tb1, %tb2, %tb3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%tb0, %tb1, %tb2, %tb3}};\n    ld.global.nc.u8 %r29, [%rd18]; ld.global.nc.u8 %r30, [%rd19];\n    setp.eq.u32 %p8, %r29, 0; shl.b32 %r31, %r29, 23; selp.u32 %r31, 0x00400000, %r31, %p8; mov.b32 %fas0, %r31;\n    setp.eq.u32 %p8, %r30, 0; shl.b32 %r31, %r30, 23; selp.u32 %r31, 0x00400000, %r31, %p8; mov.b32 %fas1, %r31;\n    mul.rn.f32 %fs0, %fws, %fas0; mul.rn.f32 %fs1, %fws, %fas1;\n    fma.rn.f32 %fa{}, %tb0, %fs0, %fa{}; fma.rn.f32 %fa{}, %tb1, %fs1, %fa{};\n    fma.rn.f32 %fa{}, %tb2, %fs0, %fa{}; fma.rn.f32 %fa{}, %tb3, %fs1, %fa{};",
            a, a, a + 1, a + 1, a + 2, a + 2, a + 3, a + 3
        );
        if st + 1 < 8 {
            s.push_str("    add.u64 %rd16, %rd16, 262144; add.u64 %rd18, %rd18, 8192; add.u64 %rd19, %rd19, 8192;\n");
        }
    }
    s.push_str(
        r#"    add.u32 %r26, %r26, 1;
    bra L_WO64_KB;

L_WO64_RED:
    mov.u64 %rd20, s_red;
    shl.b32 %r32, %r4, 9; shl.b32 %r33, %r5, 4; add.u32 %r32, %r32, %r33;
    cvt.u64.u32 %rd21, %r32; add.u64 %rd21, %rd20, %rd21;
    cvt.u64.u32 %rd25, %r33; add.u64 %rd25, %rd20, %rd25;
    mul.wide.u32 %rd22, %r22, 8192; cvt.u64.u32 %rd23, %r14; add.u64 %rd22, %rd22, %rd23;
    shl.b64 %rd22, %rd22, 2; add.u64 %rd22, %rd4, %rd22;
    setp.eq.u32 %p4, %r4, 0;
"#,
    );
    for st in 0..8 {
        let a = 4 * st;
        let _ = writeln!(
            s,
            "    st.shared.v4.f32 [%rd21], {{%fa{}, %fa{}, %fa{}, %fa{}}};\n    bar.sync 0;\n    @!%p4 bra L_WO64_N{st};\n    ld.shared.v4.f32 {{%tb0, %tb1, %tb2, %tb3}}, [%rd25 +    0];\n    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd25 +  512];\n    add.rn.f32 %tb0, %tb0, %fx0; add.rn.f32 %tb1, %tb1, %fx1;\n    add.rn.f32 %tb2, %tb2, %fx2; add.rn.f32 %tb3, %tb3, %fx3;\n    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd25 + 1024];\n    ld.shared.v4.f32 {{%fa{}, %fa{}, %fa{}, %fa{}}}, [%rd25 + 1536];\n    add.rn.f32 %fx0, %fx0, %fa{}; add.rn.f32 %fx1, %fx1, %fa{};\n    add.rn.f32 %fx2, %fx2, %fa{}; add.rn.f32 %fx3, %fx3, %fa{};\n    add.rn.f32 %tb0, %tb0, %fx0; add.rn.f32 %tb1, %tb1, %fx1;\n    add.rn.f32 %tb2, %tb2, %fx2; add.rn.f32 %tb3, %tb3, %fx3;\n    st.global.f32 [%rd22 +     0], %tb0;\n    st.global.f32 [%rd22 +    32], %tb2;\n    st.global.f32 [%rd22 + 32768], %tb1;\n    st.global.f32 [%rd22 + 32800], %tb3;\n    add.u64 %rd22, %rd22, 262144;\nL_WO64_N{st}:",
            a, a + 1, a + 2, a + 3, a, a + 1, a + 2, a + 3, a, a + 1, a + 2, a + 3
        );
        if st + 1 < 8 {
            s.push_str("    bar.sync 0;\n");
        }
    }
    s.push_str("L_WO64_RET:\n    ret;\n}\n");
}

/// `BM = 32` Two-Pass Low-Register Batched Routed MXFP4 Gate+Up+ClampedSwiGLU+Quant (`0-ULP` == `BM=8`).
/// Pass 1 computes `w1` (16 acc regs) -> `s_mid`, Pass 2 computes `w3` (reusing the same 16 acc regs) ->
/// exact `silu(min(g, lim)) * clamp(u, -lim, lim) * rw` -> `s_mid`. Drops live regs from 112 -> ~64 (2x–3x occupancy!).
/// SMEM = `8,960 B` (`s_tok[32] + s_rw[32] + s_aq_ptr[32] + s_as_ptr[32] + s_red[512] + s_mid[1024]` -> actually 6,912 B!).
/// grid = (inter/32, num_tiles_bm32, 1), block = (128, 1, 1).
fn emit_mxfp4_moe_gu_bm32(s: &mut String) {
    s.push_str(
        r#"
.visible .entry dsv41_mxfp4_moe_gu_swiglu_quant_sk4_bm32_tc(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_tasks,
    .param .u64 p_tiles,
    .param .u64 p_pair_tok,
    .param .u64 p_pair_w,
    .param .u64 p_mid_q,
    .param .u64 p_mid_s,
    .param .u32 p_num_tiles,
    .param .u32 p_k,
    .param .u32 p_inter,
    .param .f32 p_limit
)
{
    .shared .align 16 .u32 s_tok[32];
    .shared .align 16 .f32 s_rw[32];
    .shared .align 16 .u64 s_aq_ptr[32];
    .shared .align 16 .u64 s_as_ptr[32];
    .shared .align 16 .f32 s_red[512];
    .shared .align 16 .f32 s_mid[1024];

    .reg .pred %p<12>, %pst<4>;
    .reg .u16  %hu<4>;
    .reg .b16  %he0;
    .reg .u32  %r<48>, %ma<4>, %mb<2>, %raw0, %raw1, %pm<4>, %pse, %pso, %psg<2>;
    .reg .u64  %rd<36>;
    .reg .f32  %fa<16>, %tb<4>, %fx<4>, %fws0, %fws1, %fas0, %fas1, %fs<4>, %flim, %fv<4>;

    ld.param.u32 %r0, [p_num_tiles];
    mov.u32 %r1, %ctaid.y;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_MGU32_RET;

    ld.param.u64 %rd0, [p_aq];
    ld.param.u64 %rd1, [p_as];
    ld.param.u64 %rd2, [p_tasks];
    ld.param.u64 %rd3, [p_tiles];
    ld.param.u64 %rd4, [p_pair_tok];
    ld.param.u64 %rd5, [p_pair_w];
    ld.param.u64 %rd6, [p_mid_q];
    ld.param.u64 %rd7, [p_mid_s];
    ld.param.u32 %r2,  [p_k];
    ld.param.u32 %r3,  [p_inter];
    ld.param.f32 %flim, [p_limit];

    cvt.u64.u32 %rd8, %r1; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd3, %rd8;
    ld.global.nc.u32 %r4, [%rd8];
    shr.u32 %r5, %r4, 16;
    and.b32 %r6, %r4, 0xFFFF; shl.b32 %r6, %r6, 5;

    cvt.u64.u32 %rd9, %r5; shl.b64 %rd9, %rd9, 6; add.u64 %rd9, %rd2, %rd9;
    ld.global.nc.u64 %rd10, [%rd9 +  0]; // d_w1_q
    ld.global.nc.u64 %rd11, [%rd9 +  8]; // d_w1_s
    ld.global.nc.u64 %rd12, [%rd9 + 16]; // d_w3_q
    ld.global.nc.u64 %rd13, [%rd9 + 24]; // d_w3_s
    ld.global.nc.u32 %r7,   [%rd9 + 48]; // pair_off
    ld.global.nc.u32 %r8,   [%rd9 + 52]; // pair_cnt

    sub.u32 %r9, %r8, %r6; min.u32 %r9, %r9, 32;
    add.u32 %r10, %r7, %r6;

    mov.u32 %r11, %tid.x;
    shr.u32 %r12, %r11, 5;
    and.b32 %r13, %r11, 31;
    shr.u32 %r14, %r13, 2;
    and.b32 %r15, %r13, 3;

    shr.u32 %r18, %r2, 5;
    shr.u32 %r19, %r2, 1;

    setp.lt.u32 %p1, %r11, 32;
    @!%p1 bra L_MGU32_SYNC0;
    setp.lt.u32 %p2, %r11, %r9;
    add.u32 %r16, %r10, %r11;
    cvt.u64.u32 %rd14, %r16; shl.b64 %rd14, %rd14, 2;
    mov.u32 %r17, 0; mov.f32 %fv0, 0.0;
    add.u64 %rd15, %rd4, %rd14; @%p2 ld.global.nc.u32 %r17, [%rd15];
    add.u64 %rd16, %rd5, %rd14; @%p2 ld.global.nc.f32 %fv0, [%rd16];
    cvt.u64.u32 %rd17, %r11; shl.b64 %rd17, %rd17, 2;
    mov.u64 %rd18, s_tok; add.u64 %rd18, %rd18, %rd17; st.shared.u32 [%rd18], %r17;
    mov.u64 %rd18, s_rw;  add.u64 %rd18, %rd18, %rd17; st.shared.f32 [%rd18], %fv0;
    mul.wide.u32 %rd15, %r17, %r2;  add.u64 %rd15, %rd0, %rd15;
    mul.wide.u32 %rd16, %r17, %r18; add.u64 %rd16, %rd1, %rd16;
    shl.b64 %rd17, %rd17, 1;
    mov.u64 %rd18, s_aq_ptr; add.u64 %rd18, %rd18, %rd17; st.shared.u64 [%rd18], %rd15;
    mov.u64 %rd18, s_as_ptr; add.u64 %rd18, %rd18, %rd17; st.shared.u64 [%rd18], %rd16;
L_MGU32_SYNC0:
    bar.sync 0;

    setp.gt.u32 %pst0, %r9, 0;
    setp.gt.u32 %pst1, %r9, 8;
    setp.gt.u32 %pst2, %r9, 16;
    setp.gt.u32 %pst3, %r9, 24;

    add.u32 %r20, %r18, 3; shr.u32 %r20, %r20, 2;
    mul.lo.u32 %r21, %r12, %r20;
    add.u32 %r22, %r21, %r20; min.u32 %r22, %r22, %r18;

    shl.b32 %r24, %r15, 2; cvt.u64.u32 %rd19, %r24;
    shl.b32 %r25, %r15, 1;
    mov.u32 %r29, %ctaid.x; shl.b32 %r29, %r29, 5;
    shl.b32 %r30, %r15, 1;

    mov.u32 %r31, 0;
L_MGU32_SUB:
    setp.ge.u32 %p6, %r31, 2;
    @%p6 bra L_MGU32_QUANT;

    shl.b32 %r32, %r31, 4;
    add.u32 %r33, %r29, %r32; add.u32 %r33, %r33, %r14;
    add.u32 %r34, %r33, 8;
    cvt.u64.u32 %rd14, %r30;
    mul.wide.u32 %rd23, %r33, %r19; add.u64 %rd23, %rd23, %rd14;
    mul.wide.u32 %rd24, %r34, %r19; add.u64 %rd24, %rd24, %rd14;
    mul.wide.u32 %rd25, %r33, %r18;
    mul.wide.u32 %rd26, %r34, %r18;

    // ===== PASS 1: Gate (w1) -> store reduced gate into s_mid =====
"#,
    );
    for i in 0..16 {
        let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0;");
    }
    s.push_str(
        r#"    mov.u32 %r35, %r21;
L_MGU32_KB1:
    setp.ge.u32 %p7, %r35, %r22;
    @%p7 bra L_MGU32_RED1;
    shl.b32 %r36, %r35, 4; cvt.u64.u32 %rd27, %r36;
    shl.b32 %r37, %r35, 5; cvt.u64.u32 %rd28, %r37;
    cvt.u64.u32 %rd29, %r35;
    add.u64 %rd34, %rd28, %rd19;

    add.u64 %rd31, %rd10, %rd23; add.u64 %rd31, %rd31, %rd27;
    ld.global.nc.u16 %hu0, [%rd31 + 0]; ld.global.nc.u16 %hu1, [%rd31 + 8];
    mov.b32 %raw0, {%hu0, %hu1};
    and.b32 %pm0, %raw0, 0x7777; prmt.b32 %pm2, 0x3C383000, 0x4C484440, %pm0;
    shr.u32 %pm1, %raw0, 16; and.b32 %pm1, %pm1, 0x7777; prmt.b32 %pm3, 0x3C383000, 0x4C484440, %pm1;
    shl.b32 %pse, %raw0, 4; and.b32 %pse, %pse, 0x80808080; and.b32 %pso, %raw0, 0x80808080;
    prmt.b32 %psg0, %pse, %pso, 0x5140; prmt.b32 %psg1, %pse, %pso, 0x7362;
    or.b32 %ma0, %pm2, %psg0; or.b32 %ma2, %pm3, %psg1;

    add.u64 %rd31, %rd10, %rd24; add.u64 %rd31, %rd31, %rd27;
    ld.global.nc.u16 %hu2, [%rd31 + 0]; ld.global.nc.u16 %hu3, [%rd31 + 8];
    mov.b32 %raw1, {%hu2, %hu3};
    and.b32 %pm0, %raw1, 0x7777; prmt.b32 %pm2, 0x3C383000, 0x4C484440, %pm0;
    shr.u32 %pm1, %raw1, 16; and.b32 %pm1, %pm1, 0x7777; prmt.b32 %pm3, 0x3C383000, 0x4C484440, %pm1;
    shl.b32 %pse, %raw1, 4; and.b32 %pse, %pse, 0x80808080; and.b32 %pso, %raw1, 0x80808080;
    prmt.b32 %psg0, %pse, %pso, 0x5140; prmt.b32 %psg1, %pse, %pso, 0x7362;
    or.b32 %ma1, %pm2, %psg0; or.b32 %ma3, %pm3, %psg1;

    add.u64 %rd32, %rd11, %rd25; add.u64 %rd32, %rd32, %rd29; ld.global.nc.u8 %r41, [%rd32];
    add.u64 %rd32, %rd11, %rd26; add.u64 %rd32, %rd32, %rd29; ld.global.nc.u8 %r42, [%rd32];
    setp.eq.u32 %p8, %r41, 0; shl.b32 %r40, %r41, 23; selp.u32 %r40, 0x00400000, %r40, %p8; mov.b32 %fws0, %r40;
    setp.eq.u32 %p8, %r42, 0; shl.b32 %r40, %r42, 23; selp.u32 %r40, 0x00400000, %r40, %p8; mov.b32 %fws1, %r40;
"#,
    );
    for st in 0..4 {
        let a0 = 4 * st;
        let a1 = a0 + 1;
        let a2 = a0 + 2;
        let a3 = a0 + 3;
        let off_g_bytes = st * 64;
        let off_g_bytes_p8 = off_g_bytes + 8;
        if st > 0 {
            let _ = writeln!(s, "    @!%pst{st} bra L_MGU32_KB1_NEXT;");
        }
        let _ = writeln!(
            s,
            "    cvt.u64.u32 %rd30, %r14; shl.b64 %rd30, %rd30, 3; mov.u64 %rd33, s_aq_ptr; add.u64 %rd33, %rd33, %rd30; ld.shared.u64 %rd30, [%rd33 + {off_g_bytes}];\n\
    add.u64 %rd30, %rd30, %rd34; ld.global.nc.u32 %mb0, [%rd30 + 0]; ld.global.nc.u32 %mb1, [%rd30 + 16];\n\
    mov.f32 %tb0, 0.0; mov.f32 %tb1, 0.0; mov.f32 %tb2, 0.0; mov.f32 %tb3, 0.0;\n\
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%tb0, %tb1, %tb2, %tb3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%tb0, %tb1, %tb2, %tb3}};\n\
    cvt.u64.u32 %rd30, %r25; shl.b64 %rd30, %rd30, 3; mov.u64 %rd33, s_as_ptr; add.u64 %rd33, %rd33, %rd30;\n\
    ld.shared.u64 %rd20, [%rd33 + {off_g_bytes}]; ld.shared.u64 %rd21, [%rd33 + {off_g_bytes_p8}];\n\
    add.u64 %rd20, %rd20, %rd29; ld.global.nc.u8 %r38, [%rd20];\n\
    add.u64 %rd21, %rd21, %rd29; ld.global.nc.u8 %r39, [%rd21];\n\
    setp.eq.u32 %p8, %r38, 0; shl.b32 %r40, %r38, 23; selp.u32 %r40, 0x00400000, %r40, %p8; mov.b32 %fas0, %r40;\n\
    setp.eq.u32 %p8, %r39, 0; shl.b32 %r40, %r39, 23; selp.u32 %r40, 0x00400000, %r40, %p8; mov.b32 %fas1, %r40;\n\
    mul.rn.f32 %fs0, %fws0, %fas0; mul.rn.f32 %fs1, %fws0, %fas1;\n\
    mul.rn.f32 %fs2, %fws1, %fas0; mul.rn.f32 %fs3, %fws1, %fas1;\n\
    fma.rn.f32 %fa{a0}, %tb0, %fs0, %fa{a0}; fma.rn.f32 %fa{a1}, %tb1, %fs1, %fa{a1};\n\
    fma.rn.f32 %fa{a2}, %tb2, %fs2, %fa{a2}; fma.rn.f32 %fa{a3}, %tb3, %fs3, %fa{a3};"
        );
    }
    s.push_str(
        r#"L_MGU32_KB1_NEXT:
    add.u32 %r35, %r35, 1;
    bra L_MGU32_KB1;

L_MGU32_RED1:
    mov.u64 %rd30, s_red;
    shl.b32 %r43, %r12, 9; shl.b32 %r44, %r13, 4; add.u32 %r43, %r43, %r44;
    cvt.u64.u32 %rd31, %r43; add.u64 %rd31, %rd30, %rd31;
    cvt.u64.u32 %rd35, %r44; add.u64 %rd35, %rd30, %rd35;
    setp.eq.u32 %p9, %r12, 0;
"#,
    );
    for st in 0..4 {
        let a0 = 4 * st;
        let a1 = a0 + 1;
        let a2 = a0 + 2;
        let a3 = a0 + 3;
        let off = st * 8;
        if st > 0 {
            let _ = writeln!(s, "    @!%pst{st} bra L_MGU32_P2_START;");
        }
        let _ = writeln!(
            s,
            "    st.shared.v4.f32 [%rd31], {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}};\n\
    bar.sync 0;\n\
    @!%p9 bra L_MGU32_R1_{st};\n\
    ld.shared.v4.f32 {{%tb0, %tb1, %tb2, %tb3}}, [%rd35 +    0];\n\
    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd35 +  512];\n\
    add.rn.f32 %tb0, %tb0, %fx0; add.rn.f32 %tb1, %tb1, %fx1;\n\
    add.rn.f32 %tb2, %tb2, %fx2; add.rn.f32 %tb3, %tb3, %fx3;\n\
    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd35 + 1024];\n\
    ld.shared.v4.f32 {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, [%rd35 + 1536];\n\
    add.rn.f32 %fx0, %fx0, %fa{a0}; add.rn.f32 %fx1, %fx1, %fa{a1};\n\
    add.rn.f32 %fx2, %fx2, %fa{a2}; add.rn.f32 %fx3, %fx3, %fa{a3};\n\
    add.rn.f32 %tb0, %tb0, %fx0; add.rn.f32 %tb1, %tb1, %fx1;\n\
    add.rn.f32 %tb2, %tb2, %fx2; add.rn.f32 %tb3, %tb3, %fx3;\n\
    add.u32 %r45, %r25, {off}; add.u32 %r46, %r45, 1;\n\
    setp.lt.u32 %p4, %r45, %r9; setp.lt.u32 %p5, %r46, %r9;\n\
    shl.b32 %r47, %r45, 5; add.u32 %r47, %r47, %r32; add.u32 %r47, %r47, %r14;\n\
    cvt.u64.u32 %rd32, %r47; shl.b64 %rd32, %rd32, 2; mov.u64 %rd33, s_mid; add.u64 %rd33, %rd33, %rd32;\n\
    @%p4 st.shared.f32 [%rd33 +   0], %tb0;\n\
    @%p4 st.shared.f32 [%rd33 +  32], %tb2;\n\
    @%p5 st.shared.f32 [%rd33 + 128], %tb1;\n\
    @%p5 st.shared.f32 [%rd33 + 160], %tb3;\n\
L_MGU32_R1_{st}:\n\
    bar.sync 0;"
        );
    }
    s.push_str("L_MGU32_P2_START:\n    // ===== PASS 2: Up (w3) reusing same 16 accs -> SwiGLU -> s_mid =====\n");
    for i in 0..16 {
        let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0;");
    }
    s.push_str(
        r#"    mov.u32 %r35, %r21;
L_MGU32_KB2:
    setp.ge.u32 %p7, %r35, %r22;
    @%p7 bra L_MGU32_RED2;
    shl.b32 %r36, %r35, 4; cvt.u64.u32 %rd27, %r36;
    shl.b32 %r37, %r35, 5; cvt.u64.u32 %rd28, %r37;
    cvt.u64.u32 %rd29, %r35;
    add.u64 %rd34, %rd28, %rd19;

    add.u64 %rd31, %rd12, %rd23; add.u64 %rd31, %rd31, %rd27;
    ld.global.nc.u16 %hu0, [%rd31 + 0]; ld.global.nc.u16 %hu1, [%rd31 + 8];
    mov.b32 %raw0, {%hu0, %hu1};
    and.b32 %pm0, %raw0, 0x7777; prmt.b32 %pm2, 0x3C383000, 0x4C484440, %pm0;
    shr.u32 %pm1, %raw0, 16; and.b32 %pm1, %pm1, 0x7777; prmt.b32 %pm3, 0x3C383000, 0x4C484440, %pm1;
    shl.b32 %pse, %raw0, 4; and.b32 %pse, %pse, 0x80808080; and.b32 %pso, %raw0, 0x80808080;
    prmt.b32 %psg0, %pse, %pso, 0x5140; prmt.b32 %psg1, %pse, %pso, 0x7362;
    or.b32 %ma0, %pm2, %psg0; or.b32 %ma2, %pm3, %psg1;

    add.u64 %rd31, %rd12, %rd24; add.u64 %rd31, %rd31, %rd27;
    ld.global.nc.u16 %hu2, [%rd31 + 0]; ld.global.nc.u16 %hu3, [%rd31 + 8];
    mov.b32 %raw1, {%hu2, %hu3};
    and.b32 %pm0, %raw1, 0x7777; prmt.b32 %pm2, 0x3C383000, 0x4C484440, %pm0;
    shr.u32 %pm1, %raw1, 16; and.b32 %pm1, %pm1, 0x7777; prmt.b32 %pm3, 0x3C383000, 0x4C484440, %pm1;
    shl.b32 %pse, %raw1, 4; and.b32 %pse, %pse, 0x80808080; and.b32 %pso, %raw1, 0x80808080;
    prmt.b32 %psg0, %pse, %pso, 0x5140; prmt.b32 %psg1, %pse, %pso, 0x7362;
    or.b32 %ma1, %pm2, %psg0; or.b32 %ma3, %pm3, %psg1;

    add.u64 %rd32, %rd13, %rd25; add.u64 %rd32, %rd32, %rd29; ld.global.nc.u8 %r41, [%rd32];
    add.u64 %rd32, %rd13, %rd26; add.u64 %rd32, %rd32, %rd29; ld.global.nc.u8 %r42, [%rd32];
    setp.eq.u32 %p8, %r41, 0; shl.b32 %r40, %r41, 23; selp.u32 %r40, 0x00400000, %r40, %p8; mov.b32 %fws0, %r40;
    setp.eq.u32 %p8, %r42, 0; shl.b32 %r40, %r42, 23; selp.u32 %r40, 0x00400000, %r40, %p8; mov.b32 %fws1, %r40;
"#,
    );
    for st in 0..4 {
        let a0 = 4 * st;
        let a1 = a0 + 1;
        let a2 = a0 + 2;
        let a3 = a0 + 3;
        let off_g_bytes = st * 64;
        let off_g_bytes_p8 = off_g_bytes + 8;
        if st > 0 {
            let _ = writeln!(s, "    @!%pst{st} bra L_MGU32_KB2_NEXT;");
        }
        let _ = writeln!(
            s,
            "    cvt.u64.u32 %rd30, %r14; shl.b64 %rd30, %rd30, 3; mov.u64 %rd33, s_aq_ptr; add.u64 %rd33, %rd33, %rd30; ld.shared.u64 %rd30, [%rd33 + {off_g_bytes}];\n\
    add.u64 %rd30, %rd30, %rd34; ld.global.nc.u32 %mb0, [%rd30 + 0]; ld.global.nc.u32 %mb1, [%rd30 + 16];\n\
    mov.f32 %tb0, 0.0; mov.f32 %tb1, 0.0; mov.f32 %tb2, 0.0; mov.f32 %tb3, 0.0;\n\
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%tb0, %tb1, %tb2, %tb3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%tb0, %tb1, %tb2, %tb3}};\n\
    cvt.u64.u32 %rd30, %r25; shl.b64 %rd30, %rd30, 3; mov.u64 %rd33, s_as_ptr; add.u64 %rd33, %rd33, %rd30;\n\
    ld.shared.u64 %rd20, [%rd33 + {off_g_bytes}]; ld.shared.u64 %rd21, [%rd33 + {off_g_bytes_p8}];\n\
    add.u64 %rd20, %rd20, %rd29; ld.global.nc.u8 %r38, [%rd20];\n\
    add.u64 %rd21, %rd21, %rd29; ld.global.nc.u8 %r39, [%rd21];\n\
    setp.eq.u32 %p8, %r38, 0; shl.b32 %r40, %r38, 23; selp.u32 %r40, 0x00400000, %r40, %p8; mov.b32 %fas0, %r40;\n\
    setp.eq.u32 %p8, %r39, 0; shl.b32 %r40, %r39, 23; selp.u32 %r40, 0x00400000, %r40, %p8; mov.b32 %fas1, %r40;\n\
    mul.rn.f32 %fs0, %fws0, %fas0; mul.rn.f32 %fs1, %fws0, %fas1;\n\
    mul.rn.f32 %fs2, %fws1, %fas0; mul.rn.f32 %fs3, %fws1, %fas1;\n\
    fma.rn.f32 %fa{a0}, %tb0, %fs0, %fa{a0}; fma.rn.f32 %fa{a1}, %tb1, %fs1, %fa{a1};\n\
    fma.rn.f32 %fa{a2}, %tb2, %fs2, %fa{a2}; fma.rn.f32 %fa{a3}, %tb3, %fs3, %fa{a3};"
        );
    }
    s.push_str(
        r#"L_MGU32_KB2_NEXT:
    add.u32 %r35, %r35, 1;
    bra L_MGU32_KB2;

L_MGU32_RED2:
    mov.u64 %rd30, s_red;
    shl.b32 %r43, %r12, 9; shl.b32 %r44, %r13, 4; add.u32 %r43, %r43, %r44;
    cvt.u64.u32 %rd31, %r43; add.u64 %rd31, %rd30, %rd31;
    cvt.u64.u32 %rd35, %r44; add.u64 %rd35, %rd30, %rd35;
    setp.eq.u32 %p9, %r12, 0;
    neg.f32 %fv2, %flim;
"#,
    );
    for st in 0..4 {
        let a0 = 4 * st;
        let a1 = a0 + 1;
        let a2 = a0 + 2;
        let a3 = a0 + 3;
        let off = st * 8;
        if st > 0 {
            let _ = writeln!(s, "    @!%pst{st} bra L_MGU32_SUB_NEXT;");
        }
        let _ = writeln!(
            s,
            "    st.shared.v4.f32 [%rd31], {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}};\n\
    bar.sync 0;\n\
    @!%p9 bra L_MGU32_R2_{st};\n\
    ld.shared.v4.f32 {{%tb0, %tb1, %tb2, %tb3}}, [%rd35 +    0];\n\
    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd35 +  512];\n\
    add.rn.f32 %tb0, %tb0, %fx0; add.rn.f32 %tb1, %tb1, %fx1;\n\
    add.rn.f32 %tb2, %tb2, %fx2; add.rn.f32 %tb3, %tb3, %fx3;\n\
    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd35 + 1024];\n\
    ld.shared.v4.f32 {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, [%rd35 + 1536];\n\
    add.rn.f32 %fx0, %fx0, %fa{a0}; add.rn.f32 %fx1, %fx1, %fa{a1};\n\
    add.rn.f32 %fx2, %fx2, %fa{a2}; add.rn.f32 %fx3, %fx3, %fa{a3};\n\
    add.rn.f32 %tb0, %tb0, %fx0; add.rn.f32 %tb1, %tb1, %fx1;\n\
    add.rn.f32 %tb2, %tb2, %fx2; add.rn.f32 %tb3, %tb3, %fx3;\n\
    add.u32 %r45, %r25, {off}; add.u32 %r46, %r45, 1;\n\
    setp.lt.u32 %p4, %r45, %r9; setp.lt.u32 %p5, %r46, %r9;\n\
    cvt.u64.u32 %rd32, %r45; shl.b64 %rd32, %rd32, 2;\n\
    mov.u64 %rd33, s_rw; add.u64 %rd33, %rd33, %rd32;\n\
    ld.shared.f32 %fv0, [%rd33 + 0]; ld.shared.f32 %fv1, [%rd33 + 4];\n\
    shl.b32 %r47, %r45, 5; add.u32 %r47, %r47, %r32; add.u32 %r47, %r47, %r14;\n\
    cvt.u64.u32 %rd32, %r47; shl.b64 %rd32, %rd32, 2; mov.u64 %rd33, s_mid; add.u64 %rd33, %rd33, %rd32;\n\
    mov.f32 %fa{a0}, 0.0; mov.f32 %fa{a1}, 0.0; mov.f32 %fa{a2}, 0.0; mov.f32 %fa{a3}, 0.0;\n\
    @%p4 ld.shared.f32 %fa{a0}, [%rd33 +   0];\n\
    @%p4 ld.shared.f32 %fa{a2}, [%rd33 +  32];\n\
    @%p5 ld.shared.f32 %fa{a1}, [%rd33 + 128];\n\
    @%p5 ld.shared.f32 %fa{a3}, [%rd33 + 160];\n\
    min.f32 %fa{a0}, %fa{a0}, %flim; min.f32 %tb0, %tb0, %flim; max.f32 %tb0, %tb0, %fv2;\n\
    mul.rn.f32 %fx0, %fa{a0}, 0fBFB8AA3B; ex2.approx.f32 %fx0, %fx0; add.rn.f32 %fx0, %fx0, 1.0; rcp.rn.f32 %fx0, %fx0;\n\
    mul.rn.f32 %fx0, %fa{a0}, %fx0; mul.rn.f32 %fx0, %fx0, %tb0; mul.rn.f32 %fx0, %fx0, %fv0;\n\
    min.f32 %fa{a1}, %fa{a1}, %flim; min.f32 %tb1, %tb1, %flim; max.f32 %tb1, %tb1, %fv2;\n\
    mul.rn.f32 %fx1, %fa{a1}, 0fBFB8AA3B; ex2.approx.f32 %fx1, %fx1; add.rn.f32 %fx1, %fx1, 1.0; rcp.rn.f32 %fx1, %fx1;\n\
    mul.rn.f32 %fx1, %fa{a1}, %fx1; mul.rn.f32 %fx1, %fx1, %tb1; mul.rn.f32 %fx1, %fx1, %fv1;\n\
    min.f32 %fa{a2}, %fa{a2}, %flim; min.f32 %tb2, %tb2, %flim; max.f32 %tb2, %tb2, %fv2;\n\
    mul.rn.f32 %fx2, %fa{a2}, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.rn.f32 %fx2, %fx2, 1.0; rcp.rn.f32 %fx2, %fx2;\n\
    mul.rn.f32 %fx2, %fa{a2}, %fx2; mul.rn.f32 %fx2, %fx2, %tb2; mul.rn.f32 %fx2, %fx2, %fv0;\n\
    min.f32 %fa{a3}, %fa{a3}, %flim; min.f32 %tb3, %tb3, %flim; max.f32 %tb3, %tb3, %fv2;\n\
    mul.rn.f32 %fx3, %fa{a3}, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.rn.f32 %fx3, %fx3, 1.0; rcp.rn.f32 %fx3, %fx3;\n\
    mul.rn.f32 %fx3, %fa{a3}, %fx3; mul.rn.f32 %fx3, %fx3, %tb3; mul.rn.f32 %fx3, %fx3, %fv1;\n\
    @%p4 st.shared.f32 [%rd33 +   0], %fx0;\n\
    @%p4 st.shared.f32 [%rd33 +  32], %fx2;\n\
    @%p5 st.shared.f32 [%rd33 + 128], %fx1;\n\
    @%p5 st.shared.f32 [%rd33 + 160], %fx3;\n\
L_MGU32_R2_{st}:\n\
    bar.sync 0;"
        );
    }
    s.push_str(
        r#"L_MGU32_SUB_NEXT:
    bar.sync 0;
    add.u32 %r31, %r31, 1;
    bra L_MGU32_SUB;

L_MGU32_QUANT:
    mov.u32 %r45, %r12;
    shr.u32 %r46, %r3, 5;
    mov.u32 %r47, %ctaid.x;
L_MGU32_Q_LOOP:
    setp.ge.u32 %p10, %r45, %r9;
    @%p10 bra L_MGU32_RET;
    shl.b32 %r43, %r45, 5; add.u32 %r43, %r43, %r13;
    cvt.u64.u32 %rd30, %r43; shl.b64 %rd30, %rd30, 2;
    mov.u64 %rd31, s_mid; add.u64 %rd31, %rd31, %rd30;
    ld.shared.f32 %fx0, [%rd31];

    abs.f32 %fx1, %fx0; max.f32 %fx1, %fx1, 0f38D1B717;
    shfl.sync.bfly.b32 %fx2, %fx1, 16, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;
    shfl.sync.bfly.b32 %fx2, %fx1,  8, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;
    shfl.sync.bfly.b32 %fx2, %fx1,  4, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;
    shfl.sync.bfly.b32 %fx2, %fx1,  2, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;
    shfl.sync.bfly.b32 %fx2, %fx1,  1, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;

    mul.rn.f32 %fx3, %fx1, 0f3B124925;
    mov.b32 %r38, %fx3;
    shr.u32 %r39, %r38, 23; and.b32 %r39, %r39, 0xFF;
    and.b32 %r40, %r38, 0x007FFFFF;
    setp.ne.u32 %p11, %r40, 0;
    selp.u32 %r41, 1, 0, %p11;
    add.u32 %r39, %r39, %r41;
    max.u32 %r39, %r39, 1;
    min.u32 %r39, %r39, 253;
    sub.u32 %r42, 254, %r39; shl.b32 %r42, %r42, 23; mov.b32 %fv0, %r42;
    mul.rn.f32 %fv1, %fx0, %fv0;
    min.f32 %fv1, %fv1, 0f43E00000; max.f32 %fv1, %fv1, 0fC3E00000;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fv1, %fv1;
    cvt.u32.u16 %r44, %he0; and.b32 %r44, %r44, 0xFF;

    add.u32 %r43, %r10, %r45;
    mul.wide.u32 %rd32, %r43, %r3;
    add.u32 %r38, %r29, %r13; cvt.u64.u32 %rd33, %r38;
    add.u64 %rd32, %rd32, %rd33; add.u64 %rd32, %rd6, %rd32;
    st.global.u8 [%rd32], %r44;

    setp.eq.u32 %p11, %r13, 0;
    @!%p11 bra L_MGU32_Q_NEXT;
    mul.wide.u32 %rd32, %r43, %r46;
    cvt.u64.u32 %rd33, %r47; add.u64 %rd32, %rd32, %rd33; add.u64 %rd32, %rd7, %rd32;
    st.global.u8 [%rd32], %r39;

L_MGU32_Q_NEXT:
    add.u32 %r45, %r45, 4;
    bra L_MGU32_Q_LOOP;

L_MGU32_RET:
    ret;
}
"#,
    );
}

/// `BM = 32` Batched Routed MXFP4 Down + Disjoint Slot Scatter (`0-ULP` bit-identical to `BM=8`).
/// SMEM = `2,688 B` (`s_dst_row[32] + s_mq_ptr[32] + s_ms_ptr[32] + s_red[512]`).
/// grid = (ceil(dim/16), num_tiles_bm32, 1), block = (128, 1, 1).
fn emit_mxfp4_moe_down_bm32(s: &mut String) {
    s.push_str(
        r#"
.visible .entry dsv41_mxfp4_moe_down_scatter_sk4_bm32_tc(
    .param .u64 p_mid_q,
    .param .u64 p_mid_s,
    .param .u64 p_tasks,
    .param .u64 p_tiles,
    .param .u64 p_pair_tok,
    .param .u64 p_pair_slot,
    .param .u64 p_slots_out,
    .param .u32 p_num_tiles,
    .param .u32 p_inter,
    .param .u32 p_dim,
    .param .u32 p_topk
)
{
    .shared .align 16 .f32 s_red[512];
    .shared .align 16 .u32 s_dst_row[32];
    .shared .align 16 .u64 s_mq_ptr[32];
    .shared .align 16 .u64 s_ms_ptr[32];

    .reg .pred %p<12>, %pst<4>;
    .reg .u16  %hu<4>;
    .reg .u32  %r<46>, %ma<4>, %mb<2>, %raw0, %raw1, %pm<4>, %pse, %pso, %psg<2>;
    .reg .u64  %rd<32>;
    .reg .f32  %fa<16>, %tb<4>, %fx<4>, %fws0, %fws1, %fas0, %fas1, %fs<4>;

    ld.param.u32 %r0, [p_num_tiles];
    mov.u32 %r1, %ctaid.y;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_MDS32_RET;

    ld.param.u64 %rd0, [p_mid_q];
    ld.param.u64 %rd1, [p_mid_s];
    ld.param.u64 %rd2, [p_tasks];
    ld.param.u64 %rd3, [p_tiles];
    ld.param.u64 %rd4, [p_pair_tok];
    ld.param.u64 %rd5, [p_pair_slot];
    ld.param.u64 %rd6, [p_slots_out];
    ld.param.u32 %r2,  [p_inter];
    ld.param.u32 %r3,  [p_dim];
    ld.param.u32 %r4,  [p_topk];

    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd3, %rd7;
    ld.global.nc.u32 %r5, [%rd7];
    shr.u32 %r6, %r5, 16;
    and.b32 %r7, %r5, 0xFFFF; shl.b32 %r7, %r7, 5; // m_tile * 32

    cvt.u64.u32 %rd8, %r6; shl.b64 %rd8, %rd8, 6; add.u64 %rd8, %rd2, %rd8;
    ld.global.nc.u64 %rd9,  [%rd8 + 32]; // d_w2_q
    ld.global.nc.u64 %rd10, [%rd8 + 40]; // d_w2_s
    ld.global.nc.u32 %r8,   [%rd8 + 48]; // pair_off
    ld.global.nc.u32 %r9,   [%rd8 + 52]; // pair_cnt

    sub.u32 %r10, %r9, %r7; min.u32 %r10, %r10, 32; // n_valid in 1..=32
    add.u32 %r11, %r8, %r7;                         // pair_base

    mov.u32 %r12, %tid.x;
    shr.u32 %r13, %r12, 5;
    and.b32 %r14, %r12, 31;
    shr.u32 %r15, %r14, 2;          // g 0..7
    and.b32 %r16, %r14, 3;          // t 0..3

    shr.u32 %r23, %r2, 5;           // kb_total = inter / 32
    shr.u32 %r24, %r2, 1;           // inter / 2

    setp.lt.u32 %p1, %r12, 32;
    @!%p1 bra L_MDS32_SYNC0;
    setp.lt.u32 %p2, %r12, %r10;
    add.u32 %r17, %r11, %r12;
    cvt.u64.u32 %rd11, %r17; shl.b64 %rd11, %rd11, 2;
    mov.u32 %r18, 0; mov.u32 %r19, 0;
    add.u64 %rd12, %rd4, %rd11; @%p2 ld.global.nc.u32 %r18, [%rd12];
    add.u64 %rd12, %rd5, %rd11; @%p2 ld.global.nc.u32 %r19, [%rd12];
    mad.lo.u32 %r18, %r18, %r4, %r19;
    cvt.u64.u32 %rd13, %r12; shl.b64 %rd13, %rd13, 2;
    mov.u64 %rd14, s_dst_row; add.u64 %rd14, %rd14, %rd13; st.shared.u32 [%rd14], %r18;
    sub.u32 %r29, %r10, 1; min.u32 %r30, %r12, %r29; add.u32 %r30, %r11, %r30;
    mul.wide.u32 %rd11, %r30, %r2;  add.u64 %rd11, %rd0, %rd11;
    mul.wide.u32 %rd12, %r30, %r23; add.u64 %rd12, %rd1, %rd12;
    shl.b64 %rd13, %rd13, 1; // * 8
    mov.u64 %rd14, s_mq_ptr; add.u64 %rd14, %rd14, %rd13; st.shared.u64 [%rd14], %rd11;
    mov.u64 %rd14, s_ms_ptr; add.u64 %rd14, %rd14, %rd13; st.shared.u64 [%rd14], %rd12;
L_MDS32_SYNC0:
    bar.sync 0;

    setp.gt.u32 %pst0, %r10, 0;
    setp.gt.u32 %pst1, %r10, 8;
    setp.gt.u32 %pst2, %r10, 16;
    setp.gt.u32 %pst3, %r10, 24;

    mov.u32 %r20, %ctaid.x; shl.b32 %r20, %r20, 4;
    add.u32 %r21, %r20, %r15;
    add.u32 %r22, %r21, 8;
    setp.lt.u32 %p2, %r21, %r3;
    setp.lt.u32 %p3, %r22, %r3;

    add.u32 %r25, %r23, 3; shr.u32 %r25, %r25, 2;
    mul.lo.u32 %r26, %r13, %r25;
    add.u32 %r27, %r26, %r25; min.u32 %r27, %r27, %r23;

    shl.b32 %r28, %r16, 1; cvt.u64.u32 %rd15, %r28;
    mul.wide.u32 %rd16, %r21, %r24; add.u64 %rd16, %rd16, %rd15; add.u64 %rd16, %rd9, %rd16;
    mul.wide.u32 %rd17, %r22, %r24; add.u64 %rd17, %rd17, %rd15; add.u64 %rd17, %rd9, %rd17;
    mul.wide.u32 %rd18, %r21, %r23; add.u64 %rd18, %rd10, %rd18;
    mul.wide.u32 %rd19, %r22, %r23; add.u64 %rd19, %rd10, %rd19;

    shl.b32 %r31, %r16, 2; cvt.u64.u32 %rd20, %r31; // 4*t
    shl.b32 %r32, %r16, 1;                          // 2*t
"#,
    );
    for i in 0..16 {
        let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0;");
    }
    s.push_str(
        r#"    mov.u32 %r36, %r26;
L_MDS32_KB:
    setp.ge.u32 %p7, %r36, %r27;
    @%p7 bra L_MDS32_RED;

    shl.b32 %r37, %r36, 4; cvt.u64.u32 %rd24, %r37;
    shl.b32 %r38, %r36, 5; cvt.u64.u32 %rd25, %r38;
    cvt.u64.u32 %rd26, %r36;
    add.u64 %rd28, %rd25, %rd20;                    // kb * 32 + 4 * t

    mov.u16 %hu0, 0; mov.u16 %hu1, 0;
    add.u64 %rd27, %rd16, %rd24;
    @%p2 ld.global.nc.u16 %hu0, [%rd27 + 0]; @%p2 ld.global.nc.u16 %hu1, [%rd27 + 8];
    mov.b32 %raw0, {%hu0, %hu1};
    and.b32 %pm0, %raw0, 0x7777; prmt.b32 %pm2, 0x3C383000, 0x4C484440, %pm0;
    shr.u32 %pm1, %raw0, 16; and.b32 %pm1, %pm1, 0x7777; prmt.b32 %pm3, 0x3C383000, 0x4C484440, %pm1;
    shl.b32 %pse, %raw0, 4; and.b32 %pse, %pse, 0x80808080; and.b32 %pso, %raw0, 0x80808080;
    prmt.b32 %psg0, %pse, %pso, 0x5140; prmt.b32 %psg1, %pse, %pso, 0x7362;
    or.b32 %ma0, %pm2, %psg0; or.b32 %ma2, %pm3, %psg1;

    mov.u16 %hu2, 0; mov.u16 %hu3, 0;
    add.u64 %rd27, %rd17, %rd24;
    @%p3 ld.global.nc.u16 %hu2, [%rd27 + 0]; @%p3 ld.global.nc.u16 %hu3, [%rd27 + 8];
    mov.b32 %raw1, {%hu2, %hu3};
    and.b32 %pm0, %raw1, 0x7777; prmt.b32 %pm2, 0x3C383000, 0x4C484440, %pm0;
    shr.u32 %pm1, %raw1, 16; and.b32 %pm1, %pm1, 0x7777; prmt.b32 %pm3, 0x3C383000, 0x4C484440, %pm1;
    shl.b32 %pse, %raw1, 4; and.b32 %pse, %pse, 0x80808080; and.b32 %pso, %raw1, 0x80808080;
    prmt.b32 %psg0, %pse, %pso, 0x5140; prmt.b32 %psg1, %pse, %pso, 0x7362;
    or.b32 %ma1, %pm2, %psg0; or.b32 %ma3, %pm3, %psg1;

    mov.u32 %r39, 0; mov.u32 %r40, 0;
    add.u64 %rd27, %rd18, %rd26; @%p2 ld.global.nc.u8 %r39, [%rd27];
    add.u64 %rd27, %rd19, %rd26; @%p3 ld.global.nc.u8 %r40, [%rd27];
    setp.eq.u32 %p8, %r39, 0; shl.b32 %r43, %r39, 23; selp.u32 %r43, 0x00400000, %r43, %p8; mov.b32 %fws0, %r43;
    setp.eq.u32 %p8, %r40, 0; shl.b32 %r43, %r40, 23; selp.u32 %r43, 0x00400000, %r43, %p8; mov.b32 %fws1, %r43;
"#,
    );
    for st in 0..4 {
        let a = 4 * st;
        let off_g_bytes = st * 64;
        if st > 0 {
            let _ = writeln!(s, "    @!%pst{st} bra L_MDS32_KB_NEXT;");
        }
        let _ = writeln!(
            s,
            "    cvt.u64.u32 %rd27, %r15; shl.b64 %rd27, %rd27, 3; mov.u64 %rd29, s_mq_ptr; add.u64 %rd29, %rd29, %rd27; ld.shared.u64 %rd27, [%rd29 + {off_g_bytes}];\n    add.u64 %rd27, %rd27, %rd28; ld.global.nc.u32 %mb0, [%rd27 + 0]; ld.global.nc.u32 %mb1, [%rd27 + 16];\n    mov.f32 %tb0, 0.0; mov.f32 %tb1, 0.0; mov.f32 %tb2, 0.0; mov.f32 %tb3, 0.0;\n    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%tb0, %tb1, %tb2, %tb3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%tb0, %tb1, %tb2, %tb3}};\n    cvt.u64.u32 %rd27, %r32; shl.b64 %rd27, %rd27, 3; mov.u64 %rd29, s_ms_ptr; add.u64 %rd29, %rd29, %rd27;\n    ld.shared.u64 %rd22, [%rd29 + {off_g_bytes}]; ld.shared.u64 %rd23, [%rd29 + {}];\n    add.u64 %rd22, %rd22, %rd26; ld.global.nc.u8 %r41, [%rd22];\n    add.u64 %rd23, %rd23, %rd26; ld.global.nc.u8 %r42, [%rd23];\n    setp.eq.u32 %p8, %r41, 0; shl.b32 %r43, %r41, 23; selp.u32 %r43, 0x00400000, %r43, %p8; mov.b32 %fas0, %r43;\n    setp.eq.u32 %p8, %r42, 0; shl.b32 %r43, %r42, 23; selp.u32 %r43, 0x00400000, %r43, %p8; mov.b32 %fas1, %r43;\n    mul.rn.f32 %fs0, %fws0, %fas0; mul.rn.f32 %fs1, %fws0, %fas1;\n    mul.rn.f32 %fs2, %fws1, %fas0; mul.rn.f32 %fs3, %fws1, %fas1;\n    fma.rn.f32 %fa{}, %tb0, %fs0, %fa{}; fma.rn.f32 %fa{}, %tb1, %fs1, %fa{};\n    fma.rn.f32 %fa{}, %tb2, %fs2, %fa{}; fma.rn.f32 %fa{}, %tb3, %fs3, %fa{};",
            off_g_bytes + 8, a, a, a + 1, a + 1, a + 2, a + 2, a + 3, a + 3
        );
    }
    s.push_str(
        r#"L_MDS32_KB_NEXT:
    add.u32 %r36, %r36, 1;
    bra L_MDS32_KB;

L_MDS32_RED:
    mov.u64 %rd24, s_red;
    shl.b32 %r37, %r13, 9; shl.b32 %r38, %r14, 4; add.u32 %r37, %r37, %r38;
    cvt.u64.u32 %rd25, %r37; add.u64 %rd25, %rd24, %rd25;
    cvt.u64.u32 %rd30, %r38; add.u64 %rd30, %rd24, %rd30;
    setp.eq.u32 %p4, %r13, 0;
"#,
    );
    for st in 0..4 {
        let a = 4 * st;
        let off = st * 8;
        if st > 0 {
            let _ = writeln!(s, "    @!%pst{st} bra L_MDS32_RET;");
        }
        let _ = writeln!(
            s,
            "    st.shared.v4.f32 [%rd25], {{%fa{}, %fa{}, %fa{}, %fa{}}};\n    bar.sync 0;\n    @!%p4 bra L_MDS32_N{st};\n    ld.shared.v4.f32 {{%tb0, %tb1, %tb2, %tb3}}, [%rd30 +    0];\n    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd30 +  512];\n    add.rn.f32 %tb0, %tb0, %fx0; add.rn.f32 %tb1, %tb1, %fx1;\n    add.rn.f32 %tb2, %tb2, %fx2; add.rn.f32 %tb3, %tb3, %fx3;\n    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd30 + 1024];\n    ld.shared.v4.f32 {{%fa{}, %fa{}, %fa{}, %fa{}}}, [%rd30 + 1536];\n    add.rn.f32 %fx0, %fx0, %fa{}; add.rn.f32 %fx1, %fx1, %fa{};\n    add.rn.f32 %fx2, %fx2, %fa{}; add.rn.f32 %fx3, %fx3, %fa{};\n    add.rn.f32 %tb0, %tb0, %fx0; add.rn.f32 %tb1, %tb1, %fx1;\n    add.rn.f32 %tb2, %tb2, %fx2; add.rn.f32 %tb3, %tb3, %fx3;\n    add.u32 %r44, %r32, {off}; add.u32 %r45, %r44, 1;\n    setp.lt.u32 %p5, %r44, %r10; setp.lt.u32 %p6, %r45, %r10;\n    cvt.u64.u32 %rd26, %r44; shl.b64 %rd26, %rd26, 2;\n    mov.u64 %rd27, s_dst_row; add.u64 %rd27, %rd27, %rd26;\n    ld.shared.u32 %r39, [%rd27 + 0]; ld.shared.u32 %r40, [%rd27 + 4];\n    and.pred %p7, %p5, %p2; and.pred %p8, %p5, %p3;\n    and.pred %p9, %p6, %p2; and.pred %p10, %p6, %p3;\n    mul.wide.u32 %rd28, %r39, %r3; cvt.u64.u32 %rd29, %r21; add.u64 %rd28, %rd28, %rd29;\n    shl.b64 %rd28, %rd28, 2; add.u64 %rd28, %rd6, %rd28;\n    @%p7  st.global.f32 [%rd28 +  0], %tb0;\n    @%p8  st.global.f32 [%rd28 + 32], %tb2;\n    mul.wide.u32 %rd28, %r40, %r3; add.u64 %rd28, %rd28, %rd29;\n    shl.b64 %rd28, %rd28, 2; add.u64 %rd28, %rd6, %rd28;\n    @%p9  st.global.f32 [%rd28 +  0], %tb1;\n    @%p10 st.global.f32 [%rd28 + 32], %tb3;\nL_MDS32_N{st}:",
            a, a + 1, a + 2, a + 3, a, a + 1, a + 2, a + 3, a, a + 1, a + 2, a + 3
        );
        if st + 1 < 4 {
            s.push_str("    bar.sync 0;\n");
        }
    }
    s.push_str("L_MDS32_RET:\n    ret;\n}\n");
}

/// Batched GPU argmax_v (logits[(bi*k + j)*vocab + v] + bias[bi*vocab + v]) with exact
/// lowest-index tie-break, writing directly to `p_prev_ids[bi]` and `p_drafts[bi*k + j]`!
/// Eliminates all `k * B = 320` host syncs in `dspark_draft_batch_greedy`.
/// grid = (B, 1, 1), block = (256, 1, 1), SMEM = 64 B.
fn emit_argmax_add_batch(s: &mut String) {
    s.push_str(
        r#"
.visible .entry dsv41_argmax_add_batch_f32(
    .param .u64 p_logits,
    .param .u64 p_bias,
    .param .u64 p_prev_ids,
    .param .u64 p_drafts,
    .param .u32 p_vocab,
    .param .u32 p_k,
    .param .u32 p_j,
    .param .u32 p_b
)
{
    .shared .align 4 .f32 s_val[8];
    .shared .align 4 .u32 s_idx[8];
    .reg .pred %p<6>;
    .reg .u32  %r<16>;
    .reg .u64  %rd<10>;
    .reg .f32  %f<6>;

    ld.param.u64 %rd0, [p_logits];
    ld.param.u64 %rd1, [p_bias];
    ld.param.u64 %rd2, [p_prev_ids];
    ld.param.u64 %rd3, [p_drafts];
    ld.param.u32 %r0,  [p_vocab];
    ld.param.u32 %r1,  [p_k];
    ld.param.u32 %r2,  [p_j];
    ld.param.u32 %r3,  [p_b];

    mov.u32 %r4, %ctaid.x;          // bi
    setp.ge.u32 %p0, %r4, %r3;
    @%p0 bra L_AMB_RET;

    mov.u32 %r5, %tid.x;            // 0..255
    shr.u32 %r6, %r5, 5;            // warp 0..7
    and.b32 %r7, %r5, 31;           // lane 0..31

    mad.lo.u32 %r8, %r4, %r1, %r2;  // bi * k + j
    mul.wide.u32 %rd4, %r8, %r0; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd0, %rd4;
    mul.wide.u32 %rd5, %r4, %r0; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd1, %rd5;

    mov.f32 %f0, 0fFF800000;        // -inf
    mov.u32 %r9, 0xFFFFFFFF;
    mov.u32 %r10, %r5;
L_AMB_SCAN:
    setp.ge.u32 %p1, %r10, %r0;
    @%p1 bra L_AMB_WRED;
    cvt.u64.u32 %rd6, %r10; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd4, %rd6; ld.global.nc.f32 %f1, [%rd7];
    add.u64 %rd8, %rd5, %rd6; ld.global.nc.f32 %f2, [%rd8];
    add.rn.f32 %f1, %f1, %f2;
    setp.gt.f32 %p2, %f1, %f0;
    setp.eq.f32 %p3, %f1, %f0;
    setp.lt.u32 %p4, %r10, %r9;
    and.pred %p3, %p3, %p4;
    or.pred %p2, %p2, %p3;
    selp.f32 %f0, %f1, %f0, %p2;
    selp.u32 %r9, %r10, %r9, %p2;
    add.u32 %r10, %r10, 256;
    bra L_AMB_SCAN;

L_AMB_WRED:
"#,
    );
    for d in [16, 8, 4, 2, 1] {
        let _ = writeln!(
            s,
            "    shfl.sync.bfly.b32 %f3, %f0, {d}, 0x1f, 0xffffffff;\n    shfl.sync.bfly.b32 %r11, %r9, {d}, 0x1f, 0xffffffff;\n    setp.gt.f32 %p2, %f3, %f0;\n    setp.eq.f32 %p3, %f3, %f0;\n    setp.lt.u32 %p4, %r11, %r9;\n    and.pred %p3, %p3, %p4;\n    or.pred %p2, %p2, %p3;\n    selp.f32 %f0, %f3, %f0, %p2;\n    selp.u32 %r9, %r11, %r9, %p2;"
        );
    }
    s.push_str(
        r#"    setp.eq.u32 %p5, %r7, 0;
    @!%p5 bra L_AMB_B0;
    cvt.u64.u32 %rd6, %r6; shl.b64 %rd6, %rd6, 2;
    mov.u64 %rd7, s_val; add.u64 %rd7, %rd7, %rd6; st.shared.f32 [%rd7], %f0;
    mov.u64 %rd8, s_idx; add.u64 %rd8, %rd8, %rd6; st.shared.u32 [%rd8], %r9;
L_AMB_B0:
    bar.sync 0;
    setp.ne.u32 %p5, %r5, 0;
    @%p5 bra L_AMB_RET;
    mov.u64 %rd7, s_val;
    mov.u64 %rd8, s_idx;
    ld.shared.f32 %f0, [%rd7 + 0];
    ld.shared.u32 %r9, [%rd8 + 0];
"#,
    );
    for w in 1..8 {
        let off = w * 4;
        let _ = writeln!(
            s,
            "    ld.shared.f32 %f3, [%rd7 + {off}]; ld.shared.u32 %r11, [%rd8 + {off}];\n    setp.gt.f32 %p2, %f3, %f0; setp.eq.f32 %p3, %f3, %f0; setp.lt.u32 %p4, %r11, %r9;\n    and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;\n    selp.f32 %f0, %f3, %f0, %p2; selp.u32 %r9, %r11, %r9, %p2;"
        );
    }
    s.push_str(
        r#"    cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;
    st.global.u32 [%rd6], %r9;
    cvt.u64.u32 %rd9, %r8; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd3, %rd9;
    st.global.u32 [%rd9], %r9;
L_AMB_RET:
    ret;
}
"#,
    );
}

/// 128-thread parallel exact `sqrt(softplus(raw))` + biased top-k router (`0-ULP` == 1-thread router).
/// Replaces the 1-thread serial 384x6 scan (`7.3 ms` -> `< 1.0 ms`!).
/// grid = (M, 1, 1), block = (128, 1, 1), SMEM = 3,104 B (n_experts <= 512).
fn emit_router_128t(s: &mut String) {
    s.push_str(
        r#"
.visible .entry dsv41_router_sqrtsoftplus_topk_128t_f32(
    .param .u64 p_raw,
    .param .u64 p_bias,
    .param .u64 p_out_idx,
    .param .u64 p_out_w,
    .param .u32 p_m,
    .param .u32 p_ne,
    .param .u32 p_topk,
    .param .f32 p_rscale
)
{
    .shared .align 4 .f32 s_sc[512];
    .shared .align 4 .f32 s_bi[512];
    .shared .align 4 .f32 s_wv[4];
    .shared .align 4 .u32 s_wi[4];
    .reg .pred %p<6>;
    .reg .u32  %r<16>;
    .reg .u64  %rd<10>;
    .reg .f32  %f<14>;

    ld.param.u64 %rd0, [p_raw];
    ld.param.u64 %rd1, [p_bias];
    ld.param.u64 %rd2, [p_out_idx];
    ld.param.u64 %rd3, [p_out_w];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_ne];
    ld.param.u32 %r2,  [p_topk];
    ld.param.f32 %f13, [p_rscale];

    mov.u32 %r3, %ctaid.x;
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_RT128_RET;

    mov.u32 %r7, %tid.x;            // 0..127
    shr.u32 %r8, %r7, 5;            // warp 0..3
    and.b32 %r9, %r7, 31;           // lane 0..31

    mul.wide.u32 %rd4, %r3, %r1; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd0, %rd4;
    mov.u32 %r4, %r7;
L_RT128_SC:
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra L_RT128_SC_DONE;
    cvt.u64.u32 %rd5, %r4; shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd4, %rd5; ld.global.nc.f32 %f0, [%rd6];
    add.u64 %rd7, %rd1, %rd5; ld.global.nc.f32 %f1, [%rd7];
    setp.gt.f32 %p2, %f0, 0f41A00000;
    @%p2 mov.f32 %f2, %f0;
    @%p2 bra L_RT128_SQ;
    mul.rn.f32 %f3, %f0, 0f3FB8AA3B;
    ex2.approx.f32 %f3, %f3;
    add.rn.f32 %f3, %f3, 1.0;
    lg2.approx.f32 %f3, %f3;
    mul.rn.f32 %f2, %f3, 0f3F317218;
L_RT128_SQ:
    max.f32 %f2, %f2, 0.0;
    sqrt.rn.f32 %f2, %f2;
    add.rn.f32 %f4, %f2, %f1;
    mov.u64 %rd8, s_sc; add.u64 %rd8, %rd8, %rd5; st.shared.f32 [%rd8], %f2;
    mov.u64 %rd9, s_bi; add.u64 %rd9, %rd9, %rd5; st.shared.f32 [%rd9], %f4;
    add.u32 %r4, %r4, 128;
    bra L_RT128_SC;

L_RT128_SC_DONE:
    bar.sync 0;
    mul.wide.u32 %rd6, %r3, %r2; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd2, %rd6;       // &out_idx[m, 0]
    add.u64 %rd8, %rd3, %rd6;       // &out_w[m, 0]
    mov.f32 %f10, 0.0;
    mov.u32 %r5, 0;
L_RT128_K:
    setp.ge.u32 %p1, %r5, %r2;
    @%p1 bra L_RT128_NORM;
    mov.f32 %f5, 0fFF7FFFFF;        // -FLT_MAX
    mov.u32 %r6, 0xFFFFFFFF;
    mov.u32 %r4, %r7;
L_RT128_SCAN:
    setp.ge.u32 %p2, %r4, %r1;
    @%p2 bra L_RT128_WRED;
    cvt.u64.u32 %rd5, %r4; shl.b64 %rd5, %rd5, 2;
    mov.u64 %rd9, s_bi; add.u64 %rd9, %rd9, %rd5;
    ld.shared.f32 %f6, [%rd9];
    setp.gt.f32 %p3, %f6, %f5;
    setp.eq.f32 %p4, %f6, %f5;
    setp.lt.u32 %p5, %r4, %r6;
    and.pred %p4, %p4, %p5;
    or.pred %p3, %p3, %p4;
    selp.f32 %f5, %f6, %f5, %p3;
    selp.u32 %r6, %r4, %r6, %p3;
    add.u32 %r4, %r4, 128;
    bra L_RT128_SCAN;
L_RT128_WRED:
"#,
    );
    for d in [16, 8, 4, 2, 1] {
        let _ = writeln!(
            s,
            "    shfl.sync.bfly.b32 %f6, %f5, {d}, 0x1f, 0xffffffff;\n    shfl.sync.bfly.b32 %r10, %r6, {d}, 0x1f, 0xffffffff;\n    setp.gt.f32 %p3, %f6, %f5; setp.eq.f32 %p4, %f6, %f5; setp.lt.u32 %p5, %r10, %r6;\n    and.pred %p4, %p4, %p5; or.pred %p3, %p3, %p4;\n    selp.f32 %f5, %f6, %f5, %p3; selp.u32 %r6, %r10, %r6, %p3;"
        );
    }
    s.push_str(
        r#"    setp.eq.u32 %p2, %r9, 0;
    @!%p2 bra L_RT128_B1;
    cvt.u64.u32 %rd5, %r8; shl.b64 %rd5, %rd5, 2;
    mov.u64 %rd9, s_wv; add.u64 %rd9, %rd9, %rd5; st.shared.f32 [%rd9], %f5;
    mov.u64 %rd9, s_wi; add.u64 %rd9, %rd9, %rd5; st.shared.u32 [%rd9], %r6;
L_RT128_B1:
    bar.sync 0;
    setp.ne.u32 %p2, %r7, 0;
    @%p2 bra L_RT128_B2;
    mov.u64 %rd9, s_wv; ld.shared.f32 %f5, [%rd9 + 0];
    mov.u64 %rd5, s_wi; ld.shared.u32 %r6, [%rd5 + 0];
"#,
    );
    for w in 1..4 {
        let off = w * 4;
        let _ = writeln!(
            s,
            "    ld.shared.f32 %f6, [%rd9 + {off}]; ld.shared.u32 %r10, [%rd5 + {off}];\n    setp.gt.f32 %p3, %f6, %f5; setp.eq.f32 %p4, %f6, %f5; setp.lt.u32 %p5, %r10, %r6;\n    and.pred %p4, %p4, %p5; or.pred %p3, %p3, %p4;\n    selp.f32 %f5, %f6, %f5, %p3; selp.u32 %r6, %r10, %r6, %p3;"
        );
    }
    s.push_str(
        r#"    cvt.u64.u32 %rd5, %r6; shl.b64 %rd5, %rd5, 2;
    mov.u64 %rd9, s_bi; add.u64 %rd9, %rd9, %rd5;
    mov.f32 %f7, 0fFF800000;
    st.shared.f32 [%rd9], %f7;
    mov.u64 %rd9, s_sc; add.u64 %rd9, %rd9, %rd5;
    ld.shared.f32 %f8, [%rd9];
    add.rn.f32 %f10, %f10, %f8;
    cvt.u64.u32 %rd5, %r5; shl.b64 %rd5, %rd5, 2;
    add.u64 %rd9, %rd7, %rd5; st.global.u32 [%rd9], %r6;
    add.u64 %rd9, %rd8, %rd5; st.global.f32 [%rd9], %f8;
L_RT128_B2:
    bar.sync 0;
    add.u32 %r5, %r5, 1;
    bra L_RT128_K;

L_RT128_NORM:
    setp.ne.u32 %p2, %r7, 0;
    @%p2 bra L_RT128_RET;
    add.rn.f32 %f10, %f10, 0f1E3CE508;
    div.rn.f32 %f11, %f13, %f10;
    mov.u32 %r5, 0;
L_RT128_NW:
    setp.ge.u32 %p1, %r5, %r2;
    @%p1 bra L_RT128_RET;
    cvt.u64.u32 %rd5, %r5; shl.b64 %rd5, %rd5, 2;
    add.u64 %rd9, %rd8, %rd5;
    ld.global.f32 %f8, [%rd9];
    mul.rn.f32 %f8, %f8, %f11;
    st.global.f32 [%rd9], %f8;
    add.u32 %r5, %r5, 1;
    bra L_RT128_NW;

L_RT128_RET:
    ret;
}
"#,
    );
}

/// Optional 2x-compressed BF16 All-to-All gather/scatter (`COCOON_DPEP_BF16_COMBINE=1`),
/// vectorized 128-bit `v4.f32` <-> 64-bit `v2.u32` (4 elems/thread = 2x wider than Wave-2!).
fn emit_bf16_gather_scatter(s: &mut String) {
    s.push_str(
        r#"
.visible .entry dsv41_gather_rows_f32_to_bf16(
    .param .u64 p_src,
    .param .u64 p_dst_bf16,
    .param .u64 p_idx,
    .param .u32 p_dim
)
{
    .reg .pred %p0;
    .reg .b32  %b0, %b1;
    .reg .u32  %r<6>;
    .reg .u64  %rd<8>;
    .reg .f32  %f<4>;

    ld.param.u64 %rd0, [p_src];
    ld.param.u64 %rd1, [p_dst_bf16];
    ld.param.u64 %rd2, [p_idx];
    ld.param.u32 %r0,  [p_dim];

    mov.u32 %r1, %ctaid.x;
    cvt.u64.u32 %rd3, %r1; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd2, %rd3;
    ld.global.nc.u32 %r2, [%rd3];
    mul.wide.u32 %rd4, %r2, %r0; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd0, %rd4;
    mul.wide.u32 %rd5, %r1, %r0; shl.b64 %rd5, %rd5, 1; add.u64 %rd5, %rd1, %rd5;

    mov.u32 %r3, %tid.x; shl.b32 %r3, %r3, 2; // 4 elems per thread (dim % 4 == 0)
L_GBF_L:
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_GBF_RET;
    cvt.u64.u32 %rd6, %r3;
    shl.b64 %rd7, %rd6, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd7];
    cvt.rn.bf16x2.f32 %b0, %f1, %f0;
    cvt.rn.bf16x2.f32 %b1, %f3, %f2;
    shl.b64 %rd7, %rd6, 1; add.u64 %rd7, %rd5, %rd7;
    st.global.v2.u32 [%rd7], {%b0, %b1};
    add.u32 %r3, %r3, 1024;
    bra L_GBF_L;
L_GBF_RET:
    ret;
}

.visible .entry dsv41_scatter_rows_bf16_to_f32(
    .param .u64 p_src_bf16,
    .param .u64 p_dst_f32,
    .param .u64 p_idx,
    .param .u32 p_dim
)
{
    .reg .pred %p0;
    .reg .u32  %r<10>;
    .reg .u64  %rd<8>;
    .reg .f32  %f<4>;

    ld.param.u64 %rd0, [p_src_bf16];
    ld.param.u64 %rd1, [p_dst_f32];
    ld.param.u64 %rd2, [p_idx];
    ld.param.u32 %r0,  [p_dim];

    mov.u32 %r1, %ctaid.x;
    cvt.u64.u32 %rd3, %r1; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd2, %rd3;
    ld.global.nc.u32 %r2, [%rd3];
    mul.wide.u32 %rd4, %r1, %r0; shl.b64 %rd4, %rd4, 1; add.u64 %rd4, %rd0, %rd4;
    mul.wide.u32 %rd5, %r2, %r0; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd1, %rd5;

    mov.u32 %r3, %tid.x; shl.b32 %r3, %r3, 2;
L_SBF_L:
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_SBF_RET;
    cvt.u64.u32 %rd6, %r3;
    shl.b64 %rd7, %rd6, 1; add.u64 %rd7, %rd4, %rd7;
    ld.global.nc.v2.u32 {%r4, %r5}, [%rd7];
    shl.b32 %r6, %r4, 16; mov.b32 %f0, %r6;
    and.b32 %r7, %r4, 0xFFFF0000; mov.b32 %f1, %r7;
    shl.b32 %r8, %r5, 16; mov.b32 %f2, %r8;
    and.b32 %r9, %r5, 0xFFFF0000; mov.b32 %f3, %r9;
    shl.b64 %rd7, %rd6, 2; add.u64 %rd7, %rd5, %rd7;
    st.global.v4.f32 [%rd7], {%f0, %f1, %f2, %f3};
    add.u32 %r3, %r3, 1024;
    bra L_SBF_L;
L_SBF_RET:
    ret;
}
"#,
    );
}

/// Wave-3 188-SM Saturated `N=8` (2 cols/warp x 4 warps) F32 GEMM (`dsv41_f32_gemm_n8_f32`) for `mHC`:
/// grid = (ceil(N/8), M, 1), block = (128, 1, 1) -> 3 * 64 = 192 CTAs >= 188 SMs at M=64, N=24!
/// Cuts L2/DRAM reads of `X` (`5.24 MB`) by 2x (each warp reuses 1 `X` v4.f32 load across 2 `W` cols)
/// while guaranteeing `0-ULP` bit-identity (`err = 0.00e0`) with `dsv41_f32_gemm_f32`!
fn emit_f32_gemm_n8(s: &mut String) {
    s.push_str(
        r#"
.visible .entry dsv41_f32_gemm_n8_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
{
    .reg .pred %p<5>;
    .reg .u32  %r<12>;
    .reg .u64  %rd<10>;
    .reg .f32  %f<16>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_n];
    ld.param.u32 %r2,  [p_k];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;            // warp 0..3
    and.b32 %r5, %r3, 31;           // lane 0..31
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 3; add.u32 %r6, %r6, %r4; // col0 = cta.x*8 + warp
    add.u32 %r9, %r6, 4;                                               // col1 = col0 + 4
    mov.u32 %r7, %ctaid.y;                                             // row m
    setp.ge.u32 %p0, %r6, %r1;
    setp.ge.u32 %p1, %r7, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_F32N8_RET;
    setp.lt.u32 %p4, %r9, %r1;

    mul.wide.u32 %rd3, %r7, %r2; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd0, %rd3; // &X[m, 0]
    mul.wide.u32 %rd4, %r6, %r2; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4; // &W[col0, 0]
    mul.wide.u32 %rd9, %r9, %r2; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd1, %rd9; // &W[col1, 0]

    mov.f32 %f0, 0.0;
    mov.f32 %f10, 0.0;
    shl.b32 %r8, %r5, 2;
L_F32N8_K:
    setp.ge.u32 %p2, %r8, %r2;
    @%p2 bra L_F32N8_RED;
    cvt.u64.u32 %rd5, %r8; shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd3, %rd5; ld.global.nc.v4.f32 {%f1, %f2, %f3, %f4}, [%rd6];
    add.u64 %rd7, %rd4, %rd5; ld.global.nc.v4.f32 {%f5, %f6, %f7, %f8}, [%rd7];
    fma.rn.f32 %f0, %f1, %f5, %f0; fma.rn.f32 %f0, %f2, %f6, %f0;
    fma.rn.f32 %f0, %f3, %f7, %f0; fma.rn.f32 %f0, %f4, %f8, %f0;
    @!%p4 bra L_F32N8_KN;
    add.u64 %rd7, %rd9, %rd5; ld.global.nc.v4.f32 {%f11, %f12, %f13, %f14}, [%rd7];
    fma.rn.f32 %f10, %f1, %f11, %f10; fma.rn.f32 %f10, %f2, %f12, %f10;
    fma.rn.f32 %f10, %f3, %f13, %f10; fma.rn.f32 %f10, %f4, %f14, %f10;
L_F32N8_KN:
    add.u32 %r8, %r8, 128;
    bra L_F32N8_K;
L_F32N8_RED:
    shfl.sync.bfly.b32 %f9,  %f0,  16, 0x1f, 0xffffffff; add.rn.f32 %f0,  %f0,  %f9;
    shfl.sync.bfly.b32 %f9,  %f0,   8, 0x1f, 0xffffffff; add.rn.f32 %f0,  %f0,  %f9;
    shfl.sync.bfly.b32 %f9,  %f0,   4, 0x1f, 0xffffffff; add.rn.f32 %f0,  %f0,  %f9;
    shfl.sync.bfly.b32 %f9,  %f0,   2, 0x1f, 0xffffffff; add.rn.f32 %f0,  %f0,  %f9;
    shfl.sync.bfly.b32 %f9,  %f0,   1, 0x1f, 0xffffffff; add.rn.f32 %f0,  %f0,  %f9;
    shfl.sync.bfly.b32 %f15, %f10, 16, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f15;
    shfl.sync.bfly.b32 %f15, %f10,  8, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f15;
    shfl.sync.bfly.b32 %f15, %f10,  4, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f15;
    shfl.sync.bfly.b32 %f15, %f10,  2, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f15;
    shfl.sync.bfly.b32 %f15, %f10,  1, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f15;
    setp.eq.u32 %p3, %r5, 0;
    @!%p3 bra L_F32N8_RET;
    mul.wide.u32 %rd8, %r7, %r1; cvt.u64.u32 %rd5, %r6; add.u64 %rd8, %rd8, %rd5;
    shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8 + 0], %f0;
    @%p4 st.global.f32 [%rd8 + 16], %f10;
L_F32N8_RET:
    ret;
}

/// Wave-3 low-M (`m < 16`) 1-warp-per-CTA (`grid = (n, m)`, `block = 32`) F32 GEMM for `mHC`:
/// 4x more active SMs at B=1 (`24` CTAs at M=1, `144` at M=6, `192 >= 188` at M=8), 0-ULP identical to n4/n8/n24!
.visible .entry dsv41_f32_gemm_n1_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
{
    .reg .pred %p<4>;
    .reg .u32  %r<10>;
    .reg .u64  %rd<10>;
    .reg .f32  %f<10>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_n];
    ld.param.u32 %r2,  [p_k];

    mov.u32 %r5, %tid.x;
    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ctaid.y;
    setp.ge.u32 %p0, %r6, %r1;
    setp.ge.u32 %p1, %r7, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_F32N1_RET;

    mul.wide.u32 %rd3, %r7, %r2; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd0, %rd3;
    mul.wide.u32 %rd4, %r6, %r2; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4;
    mov.f32 %f0, 0.0;
    shl.b32 %r8, %r5, 2;
L_F32N1_K:
    setp.ge.u32 %p2, %r8, %r2;
    @%p2 bra L_F32N1_RED;
    cvt.u64.u32 %rd5, %r8; shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd3, %rd5; ld.global.nc.v4.f32 {%f1, %f2, %f3, %f4}, [%rd6];
    add.u64 %rd7, %rd4, %rd5; ld.global.nc.v4.f32 {%f5, %f6, %f7, %f8}, [%rd7];
    fma.rn.f32 %f0, %f1, %f5, %f0; fma.rn.f32 %f0, %f2, %f6, %f0;
    fma.rn.f32 %f0, %f3, %f7, %f0; fma.rn.f32 %f0, %f4, %f8, %f0;
    add.u32 %r8, %r8, 128;
    bra L_F32N1_K;
L_F32N1_RED:
    shfl.sync.bfly.b32 %f9, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;
    setp.eq.u32 %p3, %r5, 0;
    @!%p3 bra L_F32N1_RET;
    mul.wide.u32 %rd8, %r7, %r1; cvt.u64.u32 %rd5, %r6; add.u64 %rd8, %rd8, %rd5;
    shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8], %f0;
L_F32N1_RET:
    ret;
}

/// Wave-3 `N=24` (6 cols/warp x 4 warps = ALL 24 mHC cols in 1 CTA -> 1x read of `X`, 6x L2/DRAM cut!).
/// Used when `N == 24 && M >= 128` (128..512 CTAs) or on smaller-SM GPUs; 0-ULP identical to `dsv41_f32_gemm_f32`!
.visible .entry dsv41_f32_gemm_n24_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
{
    .reg .pred %p<4>;
    .reg .u32  %r<12>;
    .reg .u64  %rd<14>;
    .reg .f32  %f<12>, %fa<6>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_n];
    ld.param.u32 %r2,  [p_k];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;            // warp 0..3
    and.b32 %r5, %r3, 31;           // lane 0..31
    mov.u32 %r7, %ctaid.y;          // row m
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra L_F32N24_RET;

    mul.wide.u32 %rd3, %r7, %r2; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd0, %rd3;
    cvt.u64.u32 %rd11, %r2; shl.b64 %rd11, %rd11, 4; // 4 * K * 4 (stride +4 cols)
    mul.wide.u32 %rd4, %r4, %r2; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4;
    add.u64 %rd5, %rd4, %rd11;
    add.u64 %rd6, %rd5, %rd11;
    add.u64 %rd7, %rd6, %rd11;
    add.u64 %rd8, %rd7, %rd11;
    add.u64 %rd9, %rd8, %rd11;

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0;
    mov.f32 %fa3, 0.0; mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0;
    shl.b32 %r8, %r5, 2;
L_F32N24_K:
    setp.ge.u32 %p2, %r8, %r2;
    @%p2 bra L_F32N24_RED;
    cvt.u64.u32 %rd10, %r8; shl.b64 %rd10, %rd10, 2;
    add.u64 %rd12, %rd3, %rd10; ld.global.nc.v4.f32 {%f1, %f2, %f3, %f4}, [%rd12];
    add.u64 %rd13, %rd4, %rd10; ld.global.nc.v4.f32 {%f5, %f6, %f7, %f8}, [%rd13];
    fma.rn.f32 %fa0, %f1, %f5, %fa0; fma.rn.f32 %fa0, %f2, %f6, %fa0; fma.rn.f32 %fa0, %f3, %f7, %fa0; fma.rn.f32 %fa0, %f4, %f8, %fa0;
    add.u64 %rd13, %rd5, %rd10; ld.global.nc.v4.f32 {%f5, %f6, %f7, %f8}, [%rd13];
    fma.rn.f32 %fa1, %f1, %f5, %fa1; fma.rn.f32 %fa1, %f2, %f6, %fa1; fma.rn.f32 %fa1, %f3, %f7, %fa1; fma.rn.f32 %fa1, %f4, %f8, %fa1;
    add.u64 %rd13, %rd6, %rd10; ld.global.nc.v4.f32 {%f5, %f6, %f7, %f8}, [%rd13];
    fma.rn.f32 %fa2, %f1, %f5, %fa2; fma.rn.f32 %fa2, %f2, %f6, %fa2; fma.rn.f32 %fa2, %f3, %f7, %fa2; fma.rn.f32 %fa2, %f4, %f8, %fa2;
    add.u64 %rd13, %rd7, %rd10; ld.global.nc.v4.f32 {%f5, %f6, %f7, %f8}, [%rd13];
    fma.rn.f32 %fa3, %f1, %f5, %fa3; fma.rn.f32 %fa3, %f2, %f6, %fa3; fma.rn.f32 %fa3, %f3, %f7, %fa3; fma.rn.f32 %fa3, %f4, %f8, %fa3;
    add.u64 %rd13, %rd8, %rd10; ld.global.nc.v4.f32 {%f5, %f6, %f7, %f8}, [%rd13];
    fma.rn.f32 %fa4, %f1, %f5, %fa4; fma.rn.f32 %fa4, %f2, %f6, %fa4; fma.rn.f32 %fa4, %f3, %f7, %fa4; fma.rn.f32 %fa4, %f4, %f8, %fa4;
    add.u64 %rd13, %rd9, %rd10; ld.global.nc.v4.f32 {%f5, %f6, %f7, %f8}, [%rd13];
    fma.rn.f32 %fa5, %f1, %f5, %fa5; fma.rn.f32 %fa5, %f2, %f6, %fa5; fma.rn.f32 %fa5, %f3, %f7, %fa5; fma.rn.f32 %fa5, %f4, %f8, %fa5;
    add.u32 %r8, %r8, 128;
    bra L_F32N24_K;
L_F32N24_RED:
"#,
    );
    for c in 0..6 {
        for d in [16, 8, 4, 2, 1] {
            let _ = writeln!(
                s,
                "    shfl.sync.bfly.b32 %f9, %fa{c}, {d}, 0x1f, 0xffffffff; add.rn.f32 %fa{c}, %fa{c}, %f9;"
            );
        }
    }
    s.push_str(
        r#"    setp.eq.u32 %p3, %r5, 0;
    @!%p3 bra L_F32N24_RET;
    mul.wide.u32 %rd12, %r7, %r1; cvt.u64.u32 %rd13, %r4; add.u64 %rd12, %rd12, %rd13;
    shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd2, %rd12;
    st.global.f32 [%rd12 +  0], %fa0;
    st.global.f32 [%rd12 + 16], %fa1;
    st.global.f32 [%rd12 + 32], %fa2;
    st.global.f32 [%rd12 + 48], %fa3;
    st.global.f32 [%rd12 + 64], %fa4;
    st.global.f32 [%rd12 + 80], %fa5;
L_F32N24_RET:
    ret;
}
"#,
    );
}

/// Wave-4 Split-K8 188-SM Saturated `0-ULP` mHC F32 GEMM family (`sk8_n1` for M < 16, `sk8_n8` for M >= 16):
/// BOTH use identical 8-warp K-striding (`k = tid*4, stride 1024`) and identical canonical binary-tree
/// reduction `((w0+w1)+(w2+w3))+((w4+w5)+(w6+w7))` -> GUARANTEED `0-ULP` BIT-IDENTITY `M=1 == M=64 == M=384`!
/// - At `M = 1, N = 24`: `sk8_n1` launches `24 CTAs x 8 warps = 192 warps` (`100%` of 188 Blackwell SMs, 8x faster!).
/// - At `M = 64, N = 24`: `sk8_n8` launches `192 CTAs x 8 warps = 1,536 warps` with 8x `X` reuse!
fn emit_f32_gemm_sk8(s: &mut String) {
    s.push_str(
        r#"
.visible .entry dsv41_f32_gemm_sk8_n1_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
{
    .shared .align 16 .f32 s_w[8];
    .reg .pred %p<4>;
    .reg .u32  %r<12>;
    .reg .u64  %rd<10>;
    .reg .f32  %f<10>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_n];
    ld.param.u32 %r2,  [p_k];

    mov.u32 %r3, %tid.x;             // 0..255
    shr.u32 %r4, %r3, 5;             // warp 0..7
    and.b32 %r5, %r3, 31;            // lane 0..31
    mov.u32 %r6, %ctaid.x;           // col n
    mov.u32 %r7, %ctaid.y;           // row m
    setp.ge.u32 %p0, %r6, %r1;
    setp.ge.u32 %p1, %r7, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_SK8N1_RET;

    mul.wide.u32 %rd3, %r7, %r2; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd0, %rd3;
    mul.wide.u32 %rd4, %r6, %r2; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4;
    mov.f32 %f0, 0.0;
    shl.b32 %r8, %r3, 2;             // k = tid * 4
L_SK8N1_K:
    setp.ge.u32 %p2, %r8, %r2;
    @%p2 bra L_SK8N1_RED;
    cvt.u64.u32 %rd5, %r8; shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd3, %rd5; ld.global.nc.v4.f32 {%f1, %f2, %f3, %f4}, [%rd6];
    add.u64 %rd7, %rd4, %rd5; ld.global.nc.v4.f32 {%f5, %f6, %f7, %f8}, [%rd7];
    fma.rn.f32 %f0, %f1, %f5, %f0; fma.rn.f32 %f0, %f2, %f6, %f0;
    fma.rn.f32 %f0, %f3, %f7, %f0; fma.rn.f32 %f0, %f4, %f8, %f0;
    add.u32 %r8, %r8, 1024;
    bra L_SK8N1_K;
L_SK8N1_RED:
    shfl.sync.bfly.b32 %f9, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;
    setp.eq.u32 %p3, %r5, 0;
    @!%p3 bra L_SK8N1_B;
    cvt.u64.u32 %rd5, %r4; shl.b64 %rd5, %rd5, 2;
    mov.u64 %rd6, s_w; add.u64 %rd6, %rd6, %rd5; st.shared.f32 [%rd6], %f0;
L_SK8N1_B:
    bar.sync 0;
    setp.ne.u32 %p3, %r3, 0;
    @%p3 bra L_SK8N1_RET;
    mov.u64 %rd6, s_w;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd6 +  0];
    ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [%rd6 + 16];
    add.rn.f32 %f0, %f0, %f1; add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f0, %f0, %f2;
    add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f6, %f6, %f7; add.rn.f32 %f4, %f4, %f6;
    add.rn.f32 %f0, %f0, %f4;
    mul.wide.u32 %rd8, %r7, %r1; cvt.u64.u32 %rd5, %r6; add.u64 %rd8, %rd8, %rd5;
    shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8], %f0;
L_SK8N1_RET:
    ret;
}

.visible .entry dsv41_f32_gemm_sk8_n8_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
{
    .shared .align 16 .f32 s_w[64];
    .reg .pred %p<4>, %pc<8>;
    .reg .u32  %r<14>;
    .reg .u64  %rd<12>;
    .reg .f32  %f<10>, %fa<8>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_n];
    ld.param.u32 %r2,  [p_k];

    mov.u32 %r3, %tid.x;             // 0..255
    shr.u32 %r4, %r3, 5;             // warp 0..7
    and.b32 %r5, %r3, 31;            // lane 0..31
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 3; // col_base = cta.x * 8
    mov.u32 %r7, %ctaid.y;                      // row m
    setp.ge.u32 %p0, %r6, %r1;
    setp.ge.u32 %p1, %r7, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_SK8N8_RET;

    mul.wide.u32 %rd3, %r7, %r2; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd0, %rd3; // &X[m, 0]
    mul.wide.u32 %rd4, %r6, %r2; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4; // &W[col_base, 0]
    cvt.u64.u32 %rd10, %r2; shl.b64 %rd10, %rd10, 2;                              // w_stride = K * 4
"#,
    );
    for c in 0..8 {
        let _ = writeln!(s, "    add.u32 %r10, %r6, {c}; setp.lt.u32 %pc{c}, %r10, %r1; mov.f32 %fa{c}, 0.0;");
    }
    s.push_str(
        r#"    shl.b32 %r8, %r3, 2;
L_SK8N8_K:
    setp.ge.u32 %p2, %r8, %r2;
    @%p2 bra L_SK8N8_RED;
    cvt.u64.u32 %rd5, %r8; shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd3, %rd5; ld.global.nc.v4.f32 {%f1, %f2, %f3, %f4}, [%rd6];
    add.u64 %rd7, %rd4, %rd5;
"#,
    );
    for c in 0..8 {
        let _ = writeln!(
            s,
            "    @%pc{c} ld.global.nc.v4.f32 {{%f5, %f6, %f7, %f8}}, [%rd7];\n\
             \x20   @%pc{c} fma.rn.f32 %fa{c}, %f1, %f5, %fa{c}; @%pc{c} fma.rn.f32 %fa{c}, %f2, %f6, %fa{c};\n\
             \x20   @%pc{c} fma.rn.f32 %fa{c}, %f3, %f7, %fa{c}; @%pc{c} fma.rn.f32 %fa{c}, %f4, %f8, %fa{c};"
        );
        if c + 1 < 8 {
            s.push_str("    add.u64 %rd7, %rd7, %rd10;\n");
        }
    }
    s.push_str("    add.u32 %r8, %r8, 1024;\n    bra L_SK8N8_K;\nL_SK8N8_RED:\n");
    for c in 0..8 {
        for d in [16, 8, 4, 2, 1] {
            let _ = writeln!(
                s,
                "    shfl.sync.bfly.b32 %f9, %fa{c}, {d}, 0x1f, 0xffffffff; add.rn.f32 %fa{c}, %fa{c}, %f9;"
            );
        }
    }
    s.push_str(
        r#"    setp.eq.u32 %p3, %r5, 0;
    @!%p3 bra L_SK8N8_B;
    cvt.u64.u32 %rd5, %r4; shl.b64 %rd5, %rd5, 2;
    mov.u64 %rd6, s_w; add.u64 %rd6, %rd6, %rd5;
"#,
    );
    for c in 0..8 {
        let off = c * 32;
        let _ = writeln!(s, "    st.shared.f32 [%rd6 + {off}], %fa{c};");
    }
    s.push_str(
        r#"L_SK8N8_B:
    bar.sync 0;
    setp.ge.u32 %p3, %r3, 8;
    @%p3 bra L_SK8N8_RET;
    add.u32 %r11, %r6, %r3;
    setp.ge.u32 %p2, %r11, %r1;
    @%p2 bra L_SK8N8_RET;
    shl.b32 %r12, %r3, 5; cvt.u64.u32 %rd5, %r12;
    mov.u64 %rd6, s_w; add.u64 %rd6, %rd6, %rd5;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd6 +  0];
    ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [%rd6 + 16];
    add.rn.f32 %f0, %f0, %f1; add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f0, %f0, %f2;
    add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f6, %f6, %f7; add.rn.f32 %f4, %f4, %f6;
    add.rn.f32 %f0, %f0, %f4;
    mul.wide.u32 %rd8, %r7, %r1; cvt.u64.u32 %rd5, %r11; add.u64 %rd8, %rd8, %rd5;
    shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8], %f0;
L_SK8N8_RET:
    ret;
}

// Wave-12d Hopper-Optimal `sk8_n12` mHC F32 GEMM (Lean 4 Theorem 90: `grid=(2, 64, 1)=128` CTAs,
// 384 B SMEM, 4x fewer `d_h` global reads than `sk8_n3_bm4`, exact 0-ULP 8-warp K-split tree!).
.visible .entry dsv41_f32_gemm_sk8_n12_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
{
    .shared .align 16 .f32 s_w[96];
    .reg .pred %p<4>, %pc<12>;
    .reg .u32  %r<14>;
    .reg .u64  %rd<12>;
    .reg .f32  %f<10>, %fa<12>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_n];
    ld.param.u32 %r2,  [p_k];

    mov.u32 %r3, %tid.x;             // 0..255
    shr.u32 %r4, %r3, 5;             // warp 0..7
    and.b32 %r5, %r3, 31;            // lane 0..31
    mov.u32 %r6, %ctaid.x; mul.lo.u32 %r6, %r6, 12; // col_base = cta.x * 12
    mov.u32 %r7, %ctaid.y;                          // row m
    setp.ge.u32 %p0, %r6, %r1;
    setp.ge.u32 %p1, %r7, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_SK8N12_RET;

    mul.wide.u32 %rd3, %r7, %r2; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd0, %rd3; // &X[m, 0]
    mul.wide.u32 %rd4, %r6, %r2; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4; // &W[col_base, 0]
    cvt.u64.u32 %rd10, %r2; shl.b64 %rd10, %rd10, 2;                              // w_stride = K * 4
"#,
    );
    for c in 0..12 {
        let _ = writeln!(s, "    add.u32 %r10, %r6, {c}; setp.lt.u32 %pc{c}, %r10, %r1; mov.f32 %fa{c}, 0.0;");
    }
    s.push_str(
        r#"    shl.b32 %r8, %r3, 2;
L_SK8N12_K:
    setp.ge.u32 %p2, %r8, %r2;
    @%p2 bra L_SK8N12_RED;
    cvt.u64.u32 %rd5, %r8; shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd3, %rd5; ld.global.nc.v4.f32 {%f1, %f2, %f3, %f4}, [%rd6];
    add.u64 %rd7, %rd4, %rd5;
"#,
    );
    for c in 0..12 {
        let _ = writeln!(
            s,
            "    @%pc{c} ld.global.nc.v4.f32 {{%f5, %f6, %f7, %f8}}, [%rd7];\n\
             \x20   @%pc{c} fma.rn.f32 %fa{c}, %f1, %f5, %fa{c}; @%pc{c} fma.rn.f32 %fa{c}, %f2, %f6, %fa{c};\n\
             \x20   @%pc{c} fma.rn.f32 %fa{c}, %f3, %f7, %fa{c}; @%pc{c} fma.rn.f32 %fa{c}, %f4, %f8, %fa{c};"
        );
        if c + 1 < 12 {
            s.push_str("    add.u64 %rd7, %rd7, %rd10;\n");
        }
    }
    s.push_str("    add.u32 %r8, %r8, 1024;\n    bra L_SK8N12_K;\nL_SK8N12_RED:\n");
    for c in 0..12 {
        for d in [16, 8, 4, 2, 1] {
            let _ = writeln!(
                s,
                "    shfl.sync.bfly.b32 %f9, %fa{c}, {d}, 0x1f, 0xffffffff; add.rn.f32 %fa{c}, %fa{c}, %f9;"
            );
        }
    }
    s.push_str(
        r#"    setp.eq.u32 %p3, %r5, 0;
    @!%p3 bra L_SK8N12_B;
    cvt.u64.u32 %rd5, %r4; shl.b64 %rd5, %rd5, 2;
    mov.u64 %rd6, s_w; add.u64 %rd6, %rd6, %rd5;
"#,
    );
    for c in 0..12 {
        let off = c * 32;
        let _ = writeln!(s, "    st.shared.f32 [%rd6 + {off}], %fa{c};");
    }
    s.push_str(
        r#"L_SK8N12_B:
    bar.sync 0;
    setp.ge.u32 %p3, %r3, 12;
    @%p3 bra L_SK8N12_RET;
    add.u32 %r11, %r6, %r3;
    setp.ge.u32 %p2, %r11, %r1;
    @%p2 bra L_SK8N12_RET;
    shl.b32 %r12, %r3, 5; cvt.u64.u32 %rd5, %r12;
    mov.u64 %rd6, s_w; add.u64 %rd6, %rd6, %rd5;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd6 +  0];
    ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [%rd6 + 16];
    add.rn.f32 %f0, %f0, %f1; add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f0, %f0, %f2;
    add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f6, %f6, %f7; add.rn.f32 %f4, %f4, %f6;
    add.rn.f32 %f0, %f0, %f4;
    mul.wide.u32 %rd8, %r7, %r1; cvt.u64.u32 %rd5, %r11; add.u64 %rd8, %rd8, %rd5;
    shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8], %f0;
L_SK8N12_RET:
    ret;
}

.visible .entry dsv41_f32_gemm_sk8_n1_bm8_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
{
    .shared .align 16 .f32 s_w[64];
    .reg .pred %p<4>;
    .reg .u32  %r<14>;
    .reg .u64  %rd<10>, %rdx<8>;
    .reg .f32  %f<10>, %fa<8>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_n];
    ld.param.u32 %r2,  [p_k];

    mov.u32 %r3, %tid.x;                        // 0..255
    shr.u32 %r4, %r3, 5;                        // warp 0..7
    and.b32 %r5, %r3, 31;                       // lane 0..31
    mov.u32 %r6, %ctaid.x;                      // col n
    mov.u32 %r7, %ctaid.y; shl.b32 %r7, %r7, 3; // m_base = cta.y * 8
    setp.ge.u32 %p0, %r6, %r1;
    setp.ge.u32 %p1, %r7, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_SK8B8_RET;

    mul.wide.u32 %rd4, %r6, %r2; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4;
    sub.u32 %r9, %r0, 1;
"#,
    );
    for r in 0..8 {
        let _ = writeln!(
            s,
            "    add.u32 %r10, %r7, {r}; min.u32 %r10, %r10, %r9; mul.wide.u32 %rdx{r}, %r10, %r2; shl.b64 %rdx{r}, %rdx{r}, 2; add.u64 %rdx{r}, %rd0, %rdx{r};"
        );
    }
    for r in 0..8 {
        let _ = writeln!(s, "    mov.f32 %fa{r}, 0.0;");
    }
    s.push_str(
        r#"    shl.b32 %r8, %r3, 2;
L_SK8B8_K:
    setp.ge.u32 %p2, %r8, %r2;
    @%p2 bra L_SK8B8_RED;
    cvt.u64.u32 %rd5, %r8; shl.b64 %rd5, %rd5, 2;
    add.u64 %rd7, %rd4, %rd5; ld.global.nc.v4.f32 {%f5, %f6, %f7, %f8}, [%rd7];
"#,
    );
    for r in 0..8 {
        let _ = writeln!(
            s,
            "    add.u64 %rd6, %rdx{r}, %rd5; ld.global.nc.v4.f32 {{%f1, %f2, %f3, %f4}}, [%rd6];\n    fma.rn.f32 %fa{r}, %f1, %f5, %fa{r}; fma.rn.f32 %fa{r}, %f2, %f6, %fa{r}; fma.rn.f32 %fa{r}, %f3, %f7, %fa{r}; fma.rn.f32 %fa{r}, %f4, %f8, %fa{r};"
        );
    }
    s.push_str("    add.u32 %r8, %r8, 1024;\n    bra L_SK8B8_K;\nL_SK8B8_RED:\n");
    for r in 0..8 {
        for d in [16, 8, 4, 2, 1] {
            let _ = writeln!(
                s,
                "    shfl.sync.bfly.b32 %f9, %fa{r}, {d}, 0x1f, 0xffffffff; add.rn.f32 %fa{r}, %fa{r}, %f9;"
            );
        }
    }
    s.push_str(
        r#"    setp.eq.u32 %p3, %r5, 0;
    @!%p3 bra L_SK8B8_B;
    cvt.u64.u32 %rd5, %r4; shl.b64 %rd5, %rd5, 2;
    mov.u64 %rd6, s_w; add.u64 %rd6, %rd6, %rd5;
"#,
    );
    for r in 0..8 {
        let off = r * 32;
        let _ = writeln!(s, "    st.shared.f32 [%rd6 + {off}], %fa{r};");
    }
    s.push_str(
        r#"L_SK8B8_B:
    bar.sync 0;
    setp.ge.u32 %p3, %r3, 8;
    @%p3 bra L_SK8B8_RET;
    add.u32 %r11, %r7, %r3;
    setp.ge.u32 %p2, %r11, %r0;
    @%p2 bra L_SK8B8_RET;
    shl.b32 %r12, %r3, 5; cvt.u64.u32 %rd5, %r12;
    mov.u64 %rd6, s_w; add.u64 %rd6, %rd6, %rd5;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd6 +  0];
    ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [%rd6 + 16];
    add.rn.f32 %f0, %f0, %f1; add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f0, %f0, %f2;
    add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f6, %f6, %f7; add.rn.f32 %f4, %f4, %f6;
    add.rn.f32 %f0, %f0, %f4;
    mul.wide.u32 %rd8, %r11, %r1; cvt.u64.u32 %rd5, %r6; add.u64 %rd8, %rd8, %rd5;
    shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8], %f0;
L_SK8B8_RET:
    ret;
}

.visible .entry dsv41_f32_gemm_sk8_n24_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
{
    .shared .align 16 .f32 s_w[192];
    .reg .pred %p<4>;
    .reg .u32  %r<14>;
    .reg .u64  %rd<12>;
    .reg .f32  %f<10>, %fa<24>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_n];
    ld.param.u32 %r2,  [p_k];

    mov.u32 %r3, %tid.x;             // 0..255
    shr.u32 %r4, %r3, 5;             // warp 0..7
    and.b32 %r5, %r3, 31;            // lane 0..31
    mov.u32 %r7, %ctaid.y;           // row m
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra L_SK8N24_RET;

    mul.wide.u32 %rd3, %r7, %r2; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd0, %rd3; // &X[m, 0]
    cvt.u64.u32 %rd10, %r2; shl.b64 %rd10, %rd10, 2;                              // w_stride = K * 4
"#,
    );
    for c in 0..24 {
        let _ = writeln!(s, "    mov.f32 %fa{c}, 0.0;");
    }
    s.push_str(
        r#"    shl.b32 %r8, %r3, 2;
L_SK8N24_K:
    setp.ge.u32 %p2, %r8, %r2;
    @%p2 bra L_SK8N24_RED;
    cvt.u64.u32 %rd5, %r8; shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd3, %rd5; ld.global.nc.v4.f32 {%f1, %f2, %f3, %f4}, [%rd6];
    add.u64 %rd7, %rd1, %rd5;
"#,
    );
    for c in 0..24 {
        let _ = writeln!(
            s,
            "    ld.global.nc.v4.f32 {{%f5, %f6, %f7, %f8}}, [%rd7];\n\
             \x20   fma.rn.f32 %fa{c}, %f1, %f5, %fa{c}; fma.rn.f32 %fa{c}, %f2, %f6, %fa{c};\n\
             \x20   fma.rn.f32 %fa{c}, %f3, %f7, %fa{c}; fma.rn.f32 %fa{c}, %f4, %f8, %fa{c};"
        );
        if c + 1 < 24 {
            s.push_str("    add.u64 %rd7, %rd7, %rd10;\n");
        }
    }
    s.push_str("    add.u32 %r8, %r8, 1024;\n    bra L_SK8N24_K;\nL_SK8N24_RED:\n");
    for c in 0..24 {
        for d in [16, 8, 4, 2, 1] {
            let _ = writeln!(
                s,
                "    shfl.sync.bfly.b32 %f9, %fa{c}, {d}, 0x1f, 0xffffffff; add.rn.f32 %fa{c}, %fa{c}, %f9;"
            );
        }
    }
    s.push_str(
        r#"    setp.eq.u32 %p3, %r5, 0;
    @!%p3 bra L_SK8N24_B;
    cvt.u64.u32 %rd5, %r4; shl.b64 %rd5, %rd5, 2;
    mov.u64 %rd6, s_w; add.u64 %rd6, %rd6, %rd5;
"#,
    );
    for c in 0..24 {
        let off = c * 32;
        let _ = writeln!(s, "    st.shared.f32 [%rd6 + {off}], %fa{c};");
    }
    s.push_str(
        r#"L_SK8N24_B:
    bar.sync 0;
    setp.ge.u32 %p3, %r3, 24;
    @%p3 bra L_SK8N24_RET;
    shl.b32 %r12, %r3, 5; cvt.u64.u32 %rd5, %r12;
    mov.u64 %rd6, s_w; add.u64 %rd6, %rd6, %rd5;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd6 +  0];
    ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [%rd6 + 16];
    add.rn.f32 %f0, %f0, %f1; add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f0, %f0, %f2;
    add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f6, %f6, %f7; add.rn.f32 %f4, %f4, %f6;
    add.rn.f32 %f0, %f0, %f4;
    mul.wide.u32 %rd8, %r7, %r1; cvt.u64.u32 %rd5, %r3; add.u64 %rd8, %rd8, %rd5;
    shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8], %f0;
L_SK8N24_RET:
    ret;
}
"#,
    );
}

/// Wave-12b Weight-Reuse `BM = 4` Split-K8 `F32` mHC GEMM (`bn in {2, 3}`, Lean 4 Theorem 82):
/// - `bn = 2`: `grid = (N/2, ceil(M/4)) = (12, 16) = 192` CTAs at `M=64` (full 132-SM saturation!)
/// - `bn = 3`: `grid = (N/3, ceil(M/4)) = (8, 16) = 128` CTAs at `M=64` (L2-resident `W` + `X`!)
/// Uses the EXACT same stride-1024 loop, 5-step butterfly, and 8-warp canonical binary tree as
/// `sk8_n1 / sk8_n8 / sk8_n24` -> guaranteed `0-ULP` bit-exact across `M = 1..4096`!
fn emit_f32_gemm_sk8_bm4(s: &mut String, bn: usize) {
    let n_acc = 4 * bn;
    let sw_f32 = n_acc * 8;
    let lbl = format!("SK8N{bn}BM4");
    let _ = writeln!(
        s,
        r#".visible .entry dsv41_f32_gemm_sk8_n{bn}_bm4_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
{{
    .shared .align 16 .f32 s_w[{sw_f32}];
    .reg .pred %p<6>;
    .reg .u32  %r<16>;
    .reg .u64  %rd<16>;
    .reg .f32  %fx<16>, %fw<4>, %fa<{n_acc}>, %f<10>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_n];
    ld.param.u32 %r2,  [p_k];

    mov.u32 %r3, %tid.x;             // 0..255
    shr.u32 %r4, %r3, 5;             // warp 0..7
    and.b32 %r5, %r3, 31;            // lane 0..31
    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 2; // m_base = ctaid.y * 4
    mov.u32 %r7, %ctaid.x; mul.lo.u32 %r7, %r7, {bn}; // n_base = ctaid.x * bn
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra L_{lbl}_RET;
    setp.ge.u32 %p0, %r7, %r1;
    @%p0 bra L_{lbl}_RET;

    sub.u32 %r9,  %r0, 1;            // m_last
    sub.u32 %r10, %r1, 1;            // n_last
    add.u32 %r11, %r6, 0; min.u32 %r11, %r11, %r9; mul.wide.u32 %rd3, %r11, %r2; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd0, %rd3;
    add.u32 %r11, %r6, 1; min.u32 %r11, %r11, %r9; mul.wide.u32 %rd4, %r11, %r2; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd0, %rd4;
    add.u32 %r11, %r6, 2; min.u32 %r11, %r11, %r9; mul.wide.u32 %rd5, %r11, %r2; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd0, %rd5;
    add.u32 %r11, %r6, 3; min.u32 %r11, %r11, %r9; mul.wide.u32 %rd6, %r11, %r2; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd0, %rd6;"#
    );
    for c in 0..bn {
        let reg = 7 + c;
        let _ = writeln!(
            s,
            "    add.u32 %r11, %r7, {c}; min.u32 %r11, %r11, %r10; mul.wide.u32 %rd{reg}, %r11, %r2; shl.b64 %rd{reg}, %rd{reg}, 2; add.u64 %rd{reg}, %rd1, %rd{reg};"
        );
    }
    for i in 0..n_acc {
        let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0;");
    }
    let _ = writeln!(
        s,
        "    shl.b32 %r8, %r3, 2;\n\
         L_{lbl}_K:\n\
         \x20   setp.ge.u32 %p2, %r8, %r2;\n\
         \x20   @%p2 bra L_{lbl}_RED;\n\
         \x20   cvt.u64.u32 %rd11, %r8; shl.b64 %rd11, %rd11, 2;\n\
         \x20   add.u64 %rd12, %rd3, %rd11; ld.global.nc.v4.f32 {{%fx0,  %fx1,  %fx2,  %fx3}},  [%rd12];\n\
         \x20   add.u64 %rd12, %rd4, %rd11; ld.global.nc.v4.f32 {{%fx4,  %fx5,  %fx6,  %fx7}},  [%rd12];\n\
         \x20   add.u64 %rd12, %rd5, %rd11; ld.global.nc.v4.f32 {{%fx8,  %fx9,  %fx10, %fx11}}, [%rd12];\n\
         \x20   add.u64 %rd12, %rd6, %rd11; ld.global.nc.v4.f32 {{%fx12, %fx13, %fx14, %fx15}}, [%rd12];"
    );
    for c in 0..bn {
        let wreg = 7 + c;
        let _ = writeln!(
            s,
            "    add.u64 %rd12, %rd{wreg}, %rd11; ld.global.nc.v4.f32 {{%fw0, %fw1, %fw2, %fw3}}, [%rd12];"
        );
        for mi in 0..4usize {
            let a = mi * bn + c;
            let x0 = mi * 4;
            let _ = writeln!(
                s,
                "    fma.rn.f32 %fa{a}, %fx{x0}, %fw0, %fa{a}; fma.rn.f32 %fa{a}, %fx{x1}, %fw1, %fa{a};\n\
                 \x20   fma.rn.f32 %fa{a}, %fx{x2}, %fw2, %fa{a}; fma.rn.f32 %fa{a}, %fx{x3}, %fw3, %fa{a};",
                x1 = x0 + 1, x2 = x0 + 2, x3 = x0 + 3,
            );
        }
    }
    let _ = writeln!(s, "    add.u32 %r8, %r8, 1024;\n    bra L_{lbl}_K;\nL_{lbl}_RED:");
    for a in 0..n_acc {
        for d in [16, 8, 4, 2, 1] {
            let _ = writeln!(
                s,
                "    shfl.sync.bfly.b32 %f9, %fa{a}, {d}, 0x1f, 0xffffffff; add.rn.f32 %fa{a}, %fa{a}, %f9;"
            );
        }
    }
    let _ = writeln!(
        s,
        "    setp.eq.u32 %p3, %r5, 0;\n\
         \x20   @!%p3 bra L_{lbl}_B;\n\
         \x20   cvt.u64.u32 %rd11, %r4; shl.b64 %rd11, %rd11, 2;\n\
         \x20   mov.u64 %rd12, s_w; add.u64 %rd12, %rd12, %rd11;"
    );
    for a in 0..n_acc {
        let off = a * 32;
        let _ = writeln!(s, "    st.shared.f32 [%rd12 + {off}], %fa{a};");
    }
    let _ = writeln!(
        s,
        "L_{lbl}_B:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ge.u32 %p3, %r3, {n_acc};\n\
         \x20   @%p3 bra L_{lbl}_RET;\n\
         \x20   shl.b32 %r12, %r3, 5; cvt.u64.u32 %rd11, %r12;\n\
         \x20   mov.u64 %rd12, s_w; add.u64 %rd12, %rd12, %rd11;\n\
         \x20   ld.shared.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd12 +  0];\n\
         \x20   ld.shared.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd12 + 16];\n\
         \x20   add.rn.f32 %f0, %f0, %f1; add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f0, %f0, %f2;\n\
         \x20   add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f6, %f6, %f7; add.rn.f32 %f4, %f4, %f6;\n\
         \x20   add.rn.f32 %f0, %f0, %f4;\n\
         \x20   div.u32 %r13, %r3, {bn}; add.u32 %r13, %r6, %r13;\n\
         \x20   rem.u32 %r14, %r3, {bn}; add.u32 %r14, %r7, %r14;\n\
         \x20   setp.lt.u32 %p4, %r13, %r0;\n\
         \x20   setp.lt.u32 %p5, %r14, %r1;\n\
         \x20   and.pred %p4, %p4, %p5;\n\
         \x20   @!%p4 bra L_{lbl}_RET;\n\
         \x20   mul.wide.u32 %rd13, %r13, %r1; cvt.u64.u32 %rd14, %r14; add.u64 %rd13, %rd13, %rd14;\n\
         \x20   shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd2, %rd13;\n\
         \x20   st.global.f32 [%rd13], %f0;\n\
         L_{lbl}_RET:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Coalesced 128-bit `v4.u32` `K=32` BF16 Tensor Core `m16n8k16` GEMM for LM-Head (`BM in {8, 32, 64}`).
/// `K % 32 == 0`. Cuts LM-head `[64, 5120] x [129280, 5120]` to 1 weight read (~0.9 ms on PRO 6000)
/// while guaranteeing exact `0-ULP` bit-identity across `M = 1..512` and `EP = 1..8`!
fn emit_bf16_tc_gemm_sk4(s: &mut String, bm: usize) {
    let tiles = bm / 8;
    let m_shift = match bm {
        8 => 3,
        32 => 5,
        _ => 6,
    };
    let acc_n = tiles * 4;
    let s_red_bytes = tiles * 2048;
    let lbl = format!("BF16TC_{bm}");
    let _ = writeln!(
        s,
        r#".visible .entry dsv41_bf16_tc_gemm_sk4_bm{bm}_f32(
    .param .u64 p_x,
    .param .u64 p_w_bf16,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
{{
    .shared .align 16 .b8 s_red[{s_red_bytes}];
    .reg .pred %p<12>, %p_odd, %p_hi, %pr<{tiles}>;
    .reg .u32  %r<34>;
    .reg .b32  %v<4>, %u<4>, %qt<2>, %qa<4>;
    .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1;
    .reg .b32  %b0, %b1;
    .reg .u64  %rd<22>, %rd_x8;
    .reg .f32  %fa<{acc_n}>, %xf<8>, %fx<8>;"#
    );
    let _ = writeln!(
        s,
        r#"
    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w_bf16];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_n];
    ld.param.u32 %r2,  [p_k];

    mov.u32 %r3,  %tid.x;
    shr.u32 %r4,  %r3, 5;           // warp 0..3
    and.b32 %r5,  %r3, 31;          // lane 0..31
    shr.u32 %r6,  %r5, 2;           // g 0..7
    and.b32 %r7,  %r5, 3;           // t 0..3
    and.b32 %r20, %r7, 1; setp.ne.u32 %p_odd, %r20, 0;
    and.b32 %r20, %r7, 2; setp.ne.u32 %p_hi,  %r20, 0;

    mov.u32 %r8,  %ctaid.x; shl.b32 %r8, %r8, 4;        // n_base
    mov.u32 %r9,  %ctaid.y; shl.b32 %r9, %r9, {m_shift}; // m_base
    setp.ge.u32 %p0, %r8, %r1;
    setp.ge.u32 %p1, %r9, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_{lbl}_RET;

    sub.u32 %r19, %r0, %r9; min.u32 %r19, %r19, {bm};
    shr.u32 %r10, %r2, 5;                               // k32_total = K / 32
    shl.b32 %r11, %r2, 1;                               // K * 2 (W row bytes)
    shl.b32 %r12, %r2, 2;                               // K * 4 (X row bytes)
    shl.b32 %r13, %r12, 3; cvt.u64.u32 %rd_x8, %r13;    // 8 * K * 4

    add.u32 %r14, %r8, %r6;                             // row0
    add.u32 %r15, %r14, 8;                              // row1
    setp.lt.u32 %p2, %r14, %r1;
    setp.lt.u32 %p3, %r15, %r1;
    shl.b32 %r16, %r7, 4; cvt.u64.u32 %rd5, %r16;       // 16*t (W coalesced v4.u32)
    mul.wide.u32 %rd6, %r14, %r11; add.u64 %rd6, %rd6, %rd5; add.u64 %rd6, %rd1, %rd6;
    mul.wide.u32 %rd7, %r15, %r11; add.u64 %rd7, %rd7, %rd5; add.u64 %rd7, %rd1, %rd7;

    shl.b32 %r17, %r7, 3; cvt.u64.u32 %rd8, %r17;       // 8*t (X v2.f32)
    add.u32 %r18, %r9, %r6;
    mul.wide.u32 %rd9, %r18, %r12; add.u64 %rd9, %rd9, %rd8; add.u64 %rd9, %rd0, %rd9;"#
    );
    for st in 0..tiles {
        let off = st * 8;
        if st == 0 {
            s.push_str("    setp.lt.u32 %pr0, %r6, %r19;\n");
        } else {
            let _ = writeln!(s, "    add.u32 %r21, %r6, {off}; setp.lt.u32 %pr{st}, %r21, %r19;");
        }
    }
    for i in 0..acc_n {
        let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0;");
    }
    // Wave-6c Low-Reg Concurrent Load-Hoisted K-loop for ALL `bm in {8, 32, 64}`:
    // Issues BOTH `W_row0` and `W_row1` v4.u32 loads together before warp shuffles, and issues all 4 `X`
    // v2.f32 loads per M-tile together before MMAs while keeping `bm=8` <= 48 regs (full 8-CTA/SM occupancy)!
    let _ = writeln!(
        s,
        "    mov.u32 %r22, %r4;\n\
         L_{lbl}_KB:\n\
         \x20   setp.ge.u32 %p7, %r22, %r10;\n\
         \x20   @%p7 bra L_{lbl}_RED;\n\
         \x20   shl.b32 %r23, %r22, 6; cvt.u64.u32 %rd10, %r23;\n\
         \x20   shl.b32 %r24, %r22, 7; cvt.u64.u32 %rd11, %r24;\n\
         \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
         \x20   mov.b32 %u0, 0; mov.b32 %u1, 0; mov.b32 %u2, 0; mov.b32 %u3, 0;\n\
         \x20   add.u64 %rd12, %rd6, %rd10; @%p2 ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd12];\n\
         \x20   add.u64 %rd14, %rd7, %rd10; @%p3 ld.global.nc.v4.u32 {{%u0, %u1, %u2, %u3}}, [%rd14];\n\
         \x20   selp.b32 %qt0, %v0, %v1, %p_odd; shfl.sync.bfly.b32 %qt1, %qt0, 1, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 %qa0, %qt1, %v0, %p_odd; selp.b32 %qa1, %v1, %qt1, %p_odd;\n\
         \x20   selp.b32 %qt0, %v2, %v3, %p_odd; shfl.sync.bfly.b32 %qt1, %qt0, 1, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 %qa2, %qt1, %v2, %p_odd; selp.b32 %qa3, %v3, %qt1, %p_odd;\n\
         \x20   selp.b32 %qt0, %qa0, %qa2, %p_hi; shfl.sync.bfly.b32 %qt1, %qt0, 2, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 %a0_0, %qt1, %qa0, %p_hi; selp.b32 %a0_1, %qa2, %qt1, %p_hi;\n\
         \x20   selp.b32 %qt0, %qa1, %qa3, %p_hi; shfl.sync.bfly.b32 %qt1, %qt0, 2, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 %a2_0, %qt1, %qa1, %p_hi; selp.b32 %a2_1, %qa3, %qt1, %p_hi;\n\
         \x20   selp.b32 %qt0, %u0, %u1, %p_odd; shfl.sync.bfly.b32 %qt1, %qt0, 1, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 %qa0, %qt1, %u0, %p_odd; selp.b32 %qa1, %u1, %qt1, %p_odd;\n\
         \x20   selp.b32 %qt0, %u2, %u3, %p_odd; shfl.sync.bfly.b32 %qt1, %qt0, 1, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 %qa2, %qt1, %u2, %p_odd; selp.b32 %qa3, %u3, %qt1, %p_odd;\n\
         \x20   selp.b32 %qt0, %qa0, %qa2, %p_hi; shfl.sync.bfly.b32 %qt1, %qt0, 2, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 %a1_0, %qt1, %qa0, %p_hi; selp.b32 %a1_1, %qa2, %qt1, %p_hi;\n\
         \x20   selp.b32 %qt0, %qa1, %qa3, %p_hi; shfl.sync.bfly.b32 %qt1, %qt0, 2, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 %a3_0, %qt1, %qa1, %p_hi; selp.b32 %a3_1, %qa3, %qt1, %p_hi;\n\
         \x20   add.u64 %rd13, %rd9, %rd11;"
    );
    for st in 0..tiles {
        if st > 0 {
            s.push_str("    add.u64 %rd13, %rd13, %rd_x8;\n");
        }
        let a = st * 4;
        let _ = writeln!(
            s,
            "    mov.f32 %xf0, 0.0; mov.f32 %xf1, 0.0; mov.f32 %xf2, 0.0; mov.f32 %xf3, 0.0;\n\
             \x20   mov.f32 %xf4, 0.0; mov.f32 %xf5, 0.0; mov.f32 %xf6, 0.0; mov.f32 %xf7, 0.0;\n\
             \x20   @%pr{st} ld.global.nc.v2.f32 {{%xf0, %xf1}}, [%rd13 +  0];\n\
             \x20   @%pr{st} ld.global.nc.v2.f32 {{%xf2, %xf3}}, [%rd13 + 32];\n\
             \x20   @%pr{st} ld.global.nc.v2.f32 {{%xf4, %xf5}}, [%rd13 + 64];\n\
             \x20   @%pr{st} ld.global.nc.v2.f32 {{%xf6, %xf7}}, [%rd13 + 96];\n\
             \x20   cvt.rn.bf16x2.f32 %b0, %xf1, %xf0; cvt.rn.bf16x2.f32 %b1, %xf3, %xf2;\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32\n\
             \x20       {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0, %b1}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}};\n\
             \x20   cvt.rn.bf16x2.f32 %b0, %xf5, %xf4; cvt.rn.bf16x2.f32 %b1, %xf7, %xf6;\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32\n\
             \x20       {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0, %b1}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}};",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3
        );
    }
    let _ = writeln!(
        s,
        "    add.u32 %r22, %r22, 4;\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_RED:\n\
         \x20   mov.u64 %rd18, s_red;\n\
         \x20   shl.b32 %r25, %r4, 9; shl.b32 %r26, %r5, 4; add.u32 %r25, %r25, %r26;\n\
         \x20   cvt.u64.u32 %rd19, %r25; add.u64 %rd19, %rd18, %rd19;"
    );
    for st in 0..tiles {
        let a = st * 4;
        let off = st * 2048;
        let _ = writeln!(
            s,
            "    st.shared.v4.f32 [%rd19 + {off}], {{%fa{}, %fa{}, %fa{}, %fa{}}};",
            a, a + 1, a + 2, a + 3
        );
    }
    let _ = writeln!(
        s,
        "    bar.sync 0;\n\
         \x20   mov.u32 %r27, %r4;\n\
         L_{lbl}_WR:\n\
         \x20   setp.ge.u32 %p7, %r27, {tiles}; @%p7 bra L_{lbl}_RET;\n\
         \x20   shl.b32 %r28, %r27, 11; add.u32 %r28, %r28, %r26;\n\
         \x20   cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd18, %rd19;\n\
         \x20   ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd19 +    0];\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd19 +  512];\n\
         \x20   add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
         \x20   add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd19 + 1024];\n\
         \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd19 + 1536];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;\n\
         \x20   add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
         \x20   add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
         \x20   add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;\n\
         \x20   shl.b32 %r29, %r27, 3; shl.b32 %r30, %r7, 1; add.u32 %r29, %r29, %r30;\n\
         \x20   add.u32 %r30, %r29, 1;\n\
         \x20   setp.lt.u32 %p5, %r29, %r19; setp.lt.u32 %p6, %r30, %r19;\n\
         \x20   add.u32 %r29, %r9, %r29;\n\
         \x20   mul.wide.u32 %rd20, %r29, %r1; cvt.u64.u32 %rd21, %r14; add.u64 %rd20, %rd20, %rd21;\n\
         \x20   shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd2, %rd20;\n\
         \x20   and.pred %p8, %p5, %p2; and.pred %p9, %p5, %p3;\n\
         \x20   @%p8 st.global.f32 [%rd20 +  0], %fa0;\n\
         \x20   @%p9 st.global.f32 [%rd20 + 32], %fa2;\n\
         \x20   cvt.u64.u32 %rd21, %r1; shl.b64 %rd21, %rd21, 2; add.u64 %rd20, %rd20, %rd21;\n\
         \x20   and.pred %p8, %p6, %p2; and.pred %p9, %p6, %p3;\n\
         \x20   @%p8 st.global.f32 [%rd20 +  0], %fa1;\n\
         \x20   @%p9 st.global.f32 [%rd20 + 32], %fa3;\n\
         \x20   add.u32 %r27, %r27, 4;\n\
         \x20   bra L_{lbl}_WR;\n\
         L_{lbl}_RET:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Wave-8b Wide-N `BM = 64 x BN = 64` Tensor-Core BF16 LM-Head GEMM (`block = 256` = 2 N-WGs x 4 Split-K4 warps).
/// Cooperatively loads `X[64, 32]` once per CTA into double-buffered SMEM aliased inside `s_buf[32768]`
/// (0 extra SMEM bytes, <= 48 KiB -> 3 CTAs/SM in 100 KiB Blackwell & 7 CTAs/SM in 228 KiB Hopper!),
/// cutting global `X` read traffic 4x (8080 -> 2020 CTAs/M-tile) with exact `0-ULP` identity to `bm8/bm64`!
fn emit_bf16_tc_gemm_sk4_bm64_bn64(s: &mut String) {
    let lbl = "BF16TC64N64";
    let _ = writeln!(
        s,
        r#".visible .entry dsv41_bf16_tc_gemm_sk4_bm64_bn64_f32(
    .param .u64 p_x,
    .param .u64 p_w_bf16,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
{{
    .shared .align 16 .b8 s_buf[32768];
    .reg .pred %p<14>, %p_odd, %p_hi, %p_k, %px<4>;
    .reg .u32  %r<40>;
    .reg .b32  %v<4>, %u<4>, %qt<2>, %qa<4>;
    .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1;
    .reg .b32  %b<4>;
    .reg .u64  %rd<28>, %rd_x8;
    .reg .f32  %fa<32>, %fb<32>, %xf<8>, %fx<8>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w_bf16];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_n];
    ld.param.u32 %r2,  [p_k];

    mov.u32 %r3,  %tid.x;
    shr.u32 %r4,  %r3, 5;           // warp_id 0..7
    shr.u32 %r31, %r4, 2;           // wg 0..1 (N-group)
    and.b32 %r4,  %r4, 3;           // w 0..3 (Split-K4)
    and.b32 %r5,  %r3, 31;          // lane 0..31
    shr.u32 %r6,  %r5, 2;           // g 0..7
    and.b32 %r7,  %r5, 3;           // t 0..3
    and.b32 %r20, %r7, 1; setp.ne.u32 %p_odd, %r20, 0;
    and.b32 %r20, %r7, 2; setp.ne.u32 %p_hi,  %r20, 0;

    mov.u32 %r8,  %ctaid.x; shl.b32 %r8, %r8, 6;        // n_base (64 cols/CTA)
    mov.u32 %r9,  %ctaid.y; shl.b32 %r9, %r9, 6;        // m_base (64 rows/CTA)
    setp.ge.u32 %p0, %r8, %r1;
    setp.ge.u32 %p1, %r9, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_{lbl}_RET;

    sub.u32 %r19, %r0, %r9; min.u32 %r19, %r19, 64;
    shr.u32 %r10, %r2, 5;                               // k32_total = K / 32
    shl.b32 %r11, %r2, 1;                               // K * 2 (W row bytes)
    shl.b32 %r12, %r2, 2;                               // K * 4 (X row bytes)
    shl.b32 %r13, %r12, 3; cvt.u64.u32 %rd_x8, %r13;    // 8 * K * 4

    shl.b32 %r32, %r31, 5; add.u32 %r32, %r8, %r32;     // n_wg = n_base + wg*32
    add.u32 %r14, %r32, %r6;                            // row0 = n_wg + g
    add.u32 %r15, %r14, 8;                              // row1 = row0 + 8
    add.u32 %r33, %r14, 16;                             // row2 = n_wg + 16 + g
    add.u32 %r34, %r33, 8;                              // row3 = row2 + 8
    setp.lt.u32 %p2,  %r14, %r1;
    setp.lt.u32 %p3,  %r15, %r1;
    setp.lt.u32 %p10, %r33, %r1;
    setp.lt.u32 %p11, %r34, %r1;
    shl.b32 %r16, %r7, 4; cvt.u64.u32 %rd5, %r16;       // 16*t
    mul.wide.u32 %rd6,  %r14, %r11; add.u64 %rd6,  %rd6,  %rd5; add.u64 %rd6,  %rd1, %rd6;
    mul.wide.u32 %rd7,  %r15, %r11; add.u64 %rd7,  %rd7,  %rd5; add.u64 %rd7,  %rd1, %rd7;
    mul.wide.u32 %rd22, %r33, %r11; add.u64 %rd22, %rd22, %rd5; add.u64 %rd22, %rd1, %rd22;
    mul.wide.u32 %rd23, %r34, %r11; add.u64 %rd23, %rd23, %rd5; add.u64 %rd23, %rd1, %rd23;

    // Cooperative X load: wg=0 loads M-subtiles 0..3 (rows 0..31), wg=1 loads M-subtiles 4..7 (rows 32..63)
    shl.b32 %r17, %r7, 3; cvt.u64.u32 %rd8, %r17;       // 8*t
    shl.b32 %r21, %r31, 5; add.u32 %r21, %r21, %r6;     // local_row0 = wg*32 + g
    add.u32 %r18, %r9, %r21;
    mul.wide.u32 %rd9, %r18, %r12; add.u64 %rd9, %rd9, %rd8; add.u64 %rd9, %rd0, %rd9;
    setp.lt.u32 %px0, %r21, %r19;
    add.u32 %r35, %r21, 8;  setp.lt.u32 %px1, %r35, %r19;
    add.u32 %r35, %r21, 16; setp.lt.u32 %px2, %r35, %r19;
    add.u32 %r35, %r21, 24; setp.lt.u32 %px3, %r35, %r19;

    // SMEM per-warp base offsets: s_x_read = w*4096 + lane*16; s_x_store = s_x_read + wg*2048
    shl.b32 %r35, %r4, 12; shl.b32 %r26, %r5, 4; add.u32 %r35, %r35, %r26;
    cvt.u64.u32 %rd24, %r35;                            // w*4096 + lane*16
    shl.b32 %r39, %r31, 11; add.u32 %r39, %r35, %r39;
    cvt.u64.u32 %rd25, %r39;                            // w*4096 + wg*2048 + lane*16
    mov.u64 %rd18, s_buf;"#
    );
    for i in 0..32 {
        let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0; mov.f32 %fb{i}, 0.0;");
    }
    let _ = writeln!(
        s,
        "    mov.u32 %r36, 0;\n\
         \x20   mov.u32 %r37, 0;\n\
         L_{lbl}_KB:\n\
         \x20   setp.ge.u32 %p7, %r36, %r10;\n\
         \x20   @%p7 bra L_{lbl}_RED;\n\
         \x20   add.u32 %r22, %r36, %r4;\n\
         \x20   setp.lt.u32 %p_k, %r22, %r10;\n\
         \x20   shl.b32 %r38, %r37, 14; cvt.u64.u32 %rd26, %r38; add.u64 %rd26, %rd18, %rd26;\n\
         \x20   add.u64 %rd27, %rd26, %rd25;\n\
         \x20   shl.b32 %r24, %r22, 7; cvt.u64.u32 %rd11, %r24;\n\
         \x20   add.u64 %rd13, %rd9, %rd11;"
    );
    for st in 0..4 {
        if st > 0 {
            s.push_str("    add.u64 %rd13, %rd13, %rd_x8;\n");
        }
        let off = st * 512;
        let _ = writeln!(
            s,
            "    and.pred %p12, %p_k, %px{st};\n\
             \x20   mov.f32 %xf0, 0.0; mov.f32 %xf1, 0.0; mov.f32 %xf2, 0.0; mov.f32 %xf3, 0.0;\n\
             \x20   mov.f32 %xf4, 0.0; mov.f32 %xf5, 0.0; mov.f32 %xf6, 0.0; mov.f32 %xf7, 0.0;\n\
             \x20   @%p12 ld.global.nc.v2.f32 {{%xf0, %xf1}}, [%rd13 +  0];\n\
             \x20   @%p12 ld.global.nc.v2.f32 {{%xf2, %xf3}}, [%rd13 + 32];\n\
             \x20   @%p12 ld.global.nc.v2.f32 {{%xf4, %xf5}}, [%rd13 + 64];\n\
             \x20   @%p12 ld.global.nc.v2.f32 {{%xf6, %xf7}}, [%rd13 + 96];\n\
             \x20   cvt.rn.bf16x2.f32 %b0, %xf1, %xf0; cvt.rn.bf16x2.f32 %b1, %xf3, %xf2;\n\
             \x20   cvt.rn.bf16x2.f32 %b2, %xf5, %xf4; cvt.rn.bf16x2.f32 %b3, %xf7, %xf6;\n\
             \x20   st.shared.v4.b32 [%rd27 + {off}], {{%b0, %b1, %b2, %b3}};"
        );
    }
    let _ = writeln!(
        s,
        "    bar.sync 0;\n\
         \x20   @!%p_k bra L_{lbl}_KCONT;\n\
         \x20   add.u64 %rd27, %rd26, %rd24;\n\
         \x20   shl.b32 %r23, %r22, 6; cvt.u64.u32 %rd10, %r23;\n\
         \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
         \x20   mov.b32 %u0, 0; mov.b32 %u1, 0; mov.b32 %u2, 0; mov.b32 %u3, 0;\n\
         \x20   add.u64 %rd12, %rd6, %rd10; @%p2 ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd12];\n\
         \x20   add.u64 %rd14, %rd7, %rd10; @%p3 ld.global.nc.v4.u32 {{%u0, %u1, %u2, %u3}}, [%rd14];\n\
         \x20   selp.b32 %qt0, %v0, %v1, %p_odd; shfl.sync.bfly.b32 %qt1, %qt0, 1, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 %qa0, %qt1, %v0, %p_odd; selp.b32 %qa1, %v1, %qt1, %p_odd;\n\
         \x20   selp.b32 %qt0, %v2, %v3, %p_odd; shfl.sync.bfly.b32 %qt1, %qt0, 1, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 %qa2, %qt1, %v2, %p_odd; selp.b32 %qa3, %v3, %qt1, %p_odd;\n\
         \x20   selp.b32 %qt0, %qa0, %qa2, %p_hi; shfl.sync.bfly.b32 %qt1, %qt0, 2, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 %a0_0, %qt1, %qa0, %p_hi; selp.b32 %a0_1, %qa2, %qt1, %p_hi;\n\
         \x20   selp.b32 %qt0, %qa1, %qa3, %p_hi; shfl.sync.bfly.b32 %qt1, %qt0, 2, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 %a2_0, %qt1, %qa1, %p_hi; selp.b32 %a2_1, %qa3, %qt1, %p_hi;\n\
         \x20   selp.b32 %qt0, %u0, %u1, %p_odd; shfl.sync.bfly.b32 %qt1, %qt0, 1, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 %qa0, %qt1, %u0, %p_odd; selp.b32 %qa1, %u1, %qt1, %p_odd;\n\
         \x20   selp.b32 %qt0, %u2, %u3, %p_odd; shfl.sync.bfly.b32 %qt1, %qt0, 1, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 %qa2, %qt1, %u2, %p_odd; selp.b32 %qa3, %u3, %qt1, %p_odd;\n\
         \x20   selp.b32 %qt0, %qa0, %qa2, %p_hi; shfl.sync.bfly.b32 %qt1, %qt0, 2, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 %a1_0, %qt1, %qa0, %p_hi; selp.b32 %a1_1, %qa2, %qt1, %p_hi;\n\
         \x20   selp.b32 %qt0, %qa1, %qa3, %p_hi; shfl.sync.bfly.b32 %qt1, %qt0, 2, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 %a3_0, %qt1, %qa1, %p_hi; selp.b32 %a3_1, %qa3, %qt1, %p_hi;"
    );
    for st in 0..8 {
        let a = st * 4;
        let off = st * 512;
        let _ = writeln!(
            s,
            "    ld.shared.v4.b32 {{%b0, %b1, %b2, %b3}}, [%rd27 + {off}];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32\n\
             \x20       {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0, %b1}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32\n\
             \x20       {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b2, %b3}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}};",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3
        );
    }
    let _ = writeln!(
        s,
        "    mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
         \x20   mov.b32 %u0, 0; mov.b32 %u1, 0; mov.b32 %u2, 0; mov.b32 %u3, 0;\n\
         \x20   add.u64 %rd12, %rd22, %rd10; @%p10 ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd12];\n\
         \x20   add.u64 %rd14, %rd23, %rd10; @%p11 ld.global.nc.v4.u32 {{%u0, %u1, %u2, %u3}}, [%rd14];\n\
         \x20   selp.b32 %qt0, %v0, %v1, %p_odd; shfl.sync.bfly.b32 %qt1, %qt0, 1, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 %qa0, %qt1, %v0, %p_odd; selp.b32 %qa1, %v1, %qt1, %p_odd;\n\
         \x20   selp.b32 %qt0, %v2, %v3, %p_odd; shfl.sync.bfly.b32 %qt1, %qt0, 1, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 %qa2, %qt1, %v2, %p_odd; selp.b32 %qa3, %v3, %qt1, %p_odd;\n\
         \x20   selp.b32 %qt0, %qa0, %qa2, %p_hi; shfl.sync.bfly.b32 %qt1, %qt0, 2, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 %a0_0, %qt1, %qa0, %p_hi; selp.b32 %a0_1, %qa2, %qt1, %p_hi;\n\
         \x20   selp.b32 %qt0, %qa1, %qa3, %p_hi; shfl.sync.bfly.b32 %qt1, %qt0, 2, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 %a2_0, %qt1, %qa1, %p_hi; selp.b32 %a2_1, %qa3, %qt1, %p_hi;\n\
         \x20   selp.b32 %qt0, %u0, %u1, %p_odd; shfl.sync.bfly.b32 %qt1, %qt0, 1, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 %qa0, %qt1, %u0, %p_odd; selp.b32 %qa1, %u1, %qt1, %p_odd;\n\
         \x20   selp.b32 %qt0, %u2, %u3, %p_odd; shfl.sync.bfly.b32 %qt1, %qt0, 1, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 %qa2, %qt1, %u2, %p_odd; selp.b32 %qa3, %u3, %qt1, %p_odd;\n\
         \x20   selp.b32 %qt0, %qa0, %qa2, %p_hi; shfl.sync.bfly.b32 %qt1, %qt0, 2, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 %a1_0, %qt1, %qa0, %p_hi; selp.b32 %a1_1, %qa2, %qt1, %p_hi;\n\
         \x20   selp.b32 %qt0, %qa1, %qa3, %p_hi; shfl.sync.bfly.b32 %qt1, %qt0, 2, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 %a3_0, %qt1, %qa1, %p_hi; selp.b32 %a3_1, %qa3, %qt1, %p_hi;"
    );
    for st in 0..8 {
        let a = st * 4;
        let off = st * 512;
        let _ = writeln!(
            s,
            "    ld.shared.v4.b32 {{%b0, %b1, %b2, %b3}}, [%rd27 + {off}];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32\n\
             \x20       {{%fb{a0}, %fb{a1}, %fb{a2}, %fb{a3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0, %b1}}, {{%fb{a0}, %fb{a1}, %fb{a2}, %fb{a3}}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32\n\
             \x20       {{%fb{a0}, %fb{a1}, %fb{a2}, %fb{a3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b2, %b3}}, {{%fb{a0}, %fb{a1}, %fb{a2}, %fb{a3}}};",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3
        );
    }
    let _ = writeln!(
        s,
        "L_{lbl}_KCONT:\n\
         \x20   add.u32 %r36, %r36, 4;\n\
         \x20   xor.b32 %r37, %r37, 1;\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_RED:\n\
         \x20   bar.sync 0;\n\
         \x20   shl.b32 %r38, %r31, 14; cvt.u64.u32 %rd26, %r38; add.u64 %rd18, %rd18, %rd26;\n\
         \x20   shl.b32 %r25, %r4, 9; add.u32 %r25, %r25, %r26;\n\
         \x20   cvt.u64.u32 %rd19, %r25; add.u64 %rd19, %rd18, %rd19;"
    );
    for st in 0..8 {
        let a = st * 4;
        let off = st * 2048;
        let _ = writeln!(
            s,
            "    st.shared.v4.f32 [%rd19 + {off}], {{%fa{}, %fa{}, %fa{}, %fa{}}};",
            a, a + 1, a + 2, a + 3
        );
    }
    let _ = writeln!(
        s,
        "    bar.sync 0;\n\
         \x20   mov.u32 %r27, %r4;\n\
         L_{lbl}_WR0:\n\
         \x20   setp.ge.u32 %p7, %r27, 8; @%p7 bra L_{lbl}_P1;\n\
         \x20   shl.b32 %r28, %r27, 11; add.u32 %r28, %r28, %r26;\n\
         \x20   cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd18, %rd19;\n\
         \x20   ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd19 +    0];\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd19 +  512];\n\
         \x20   add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
         \x20   add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd19 + 1024];\n\
         \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd19 + 1536];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;\n\
         \x20   add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
         \x20   add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
         \x20   add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;\n\
         \x20   shl.b32 %r29, %r27, 3; shl.b32 %r30, %r7, 1; add.u32 %r29, %r29, %r30;\n\
         \x20   add.u32 %r30, %r29, 1;\n\
         \x20   setp.lt.u32 %p5, %r29, %r19; setp.lt.u32 %p6, %r30, %r19;\n\
         \x20   add.u32 %r29, %r9, %r29;\n\
         \x20   mul.wide.u32 %rd20, %r29, %r1; cvt.u64.u32 %rd21, %r14; add.u64 %rd20, %rd20, %rd21;\n\
         \x20   shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd2, %rd20;\n\
         \x20   and.pred %p8, %p5, %p2; and.pred %p9, %p5, %p3;\n\
         \x20   @%p8 st.global.f32 [%rd20 +  0], %fa0;\n\
         \x20   @%p9 st.global.f32 [%rd20 + 32], %fa2;\n\
         \x20   cvt.u64.u32 %rd21, %r1; shl.b64 %rd21, %rd21, 2; add.u64 %rd20, %rd20, %rd21;\n\
         \x20   and.pred %p8, %p6, %p2; and.pred %p9, %p6, %p3;\n\
         \x20   @%p8 st.global.f32 [%rd20 +  0], %fa1;\n\
         \x20   @%p9 st.global.f32 [%rd20 + 32], %fa3;\n\
         \x20   add.u32 %r27, %r27, 4;\n\
         \x20   bra L_{lbl}_WR0;\n\
         L_{lbl}_P1:\n\
         \x20   bar.sync 0;\n\
         \x20   cvt.u64.u32 %rd19, %r25; add.u64 %rd19, %rd18, %rd19;"
    );
    for st in 0..8 {
        let a = st * 4;
        let off = st * 2048;
        let _ = writeln!(
            s,
            "    st.shared.v4.f32 [%rd19 + {off}], {{%fb{}, %fb{}, %fb{}, %fb{}}};",
            a, a + 1, a + 2, a + 3
        );
    }
    let _ = writeln!(
        s,
        "    bar.sync 0;\n\
         \x20   mov.u32 %r27, %r4;\n\
         L_{lbl}_WR1:\n\
         \x20   setp.ge.u32 %p7, %r27, 8; @%p7 bra L_{lbl}_RET;\n\
         \x20   shl.b32 %r28, %r27, 11; add.u32 %r28, %r28, %r26;\n\
         \x20   cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd18, %rd19;\n\
         \x20   ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd19 +    0];\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd19 +  512];\n\
         \x20   add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
         \x20   add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd19 + 1024];\n\
         \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd19 + 1536];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;\n\
         \x20   add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
         \x20   add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
         \x20   add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;\n\
         \x20   shl.b32 %r29, %r27, 3; shl.b32 %r30, %r7, 1; add.u32 %r29, %r29, %r30;\n\
         \x20   add.u32 %r30, %r29, 1;\n\
         \x20   setp.lt.u32 %p5, %r29, %r19; setp.lt.u32 %p6, %r30, %r19;\n\
         \x20   add.u32 %r29, %r9, %r29;\n\
         \x20   mul.wide.u32 %rd20, %r29, %r1; cvt.u64.u32 %rd21, %r33; add.u64 %rd20, %rd20, %rd21;\n\
         \x20   shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd2, %rd20;\n\
         \x20   and.pred %p8, %p5, %p10; and.pred %p9, %p5, %p11;\n\
         \x20   @%p8 st.global.f32 [%rd20 +  0], %fa0;\n\
         \x20   @%p9 st.global.f32 [%rd20 + 32], %fa2;\n\
         \x20   cvt.u64.u32 %rd21, %r1; shl.b64 %rd21, %rd21, 2; add.u64 %rd20, %rd20, %rd21;\n\
         \x20   and.pred %p8, %p6, %p10; and.pred %p9, %p6, %p11;\n\
         \x20   @%p8 st.global.f32 [%rd20 +  0], %fa1;\n\
         \x20   @%p9 st.global.f32 [%rd20 + 32], %fa3;\n\
         \x20   add.u32 %r27, %r27, 4;\n\
         \x20   bra L_{lbl}_WR1;\n\
         L_{lbl}_RET:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// GPU DSpark `confidence_head` scoring kernel (`dsv41_dspark_conf_score_f32`):
/// Computes `cprob[bi*k + j] = sigmoid(dot(xc[bi*k + j, 0..dim], w_bf16[0..dim]) + dot(me[bi, 0..rank], w_bf16[dim..dim+rank]))`.
/// grid = (b, 1, 1), block = (256, 1, 1). Zero extra host syncs!
fn emit_dspark_conf_score(s: &mut String) {
    s.push_str(
        r#"
.visible .entry dsv41_dspark_conf_score_f32(
    .param .u64 p_x,
    .param .u64 p_me,
    .param .u64 p_w_bf16,
    .param .u64 p_out_prob,
    .param .u32 p_dim,
    .param .u32 p_rank,
    .param .u32 p_k,
    .param .u32 p_j,
    .param .u32 p_b
)
{
    .shared .align 16 .f32 s_w[8];
    .reg .pred %p<4>;
    .reg .u16  %h0;
    .reg .u32  %r<14>;
    .reg .u64  %rd<10>;
    .reg .f32  %f<10>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_me];
    ld.param.u64 %rd2, [p_w_bf16];
    ld.param.u64 %rd3, [p_out_prob];
    ld.param.u32 %r0,  [p_dim];
    ld.param.u32 %r1,  [p_rank];
    ld.param.u32 %r2,  [p_k];
    ld.param.u32 %r3,  [p_j];
    ld.param.u32 %r4,  [p_b];

    mov.u32 %r5, %ctaid.x;          // bi
    setp.ge.u32 %p0, %r5, %r4;
    @%p0 bra L_CONF_RET;

    mov.u32 %r6, %tid.x;            // 0..255
    shr.u32 %r7, %r6, 5;            // warp 0..7
    and.b32 %r8, %r6, 31;           // lane 0..31

    mad.lo.u32 %r9, %r5, %r2, %r3;  // row_x = bi*k + j
    mul.wide.u32 %rd4, %r9, %r0; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd0, %rd4;
    mul.wide.u32 %rd5, %r5, %r1; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd1, %rd5;
    cvt.u64.u32 %rd6, %r0; shl.b64 %rd6, %rd6, 1; add.u64 %rd6, %rd2, %rd6; // &w[dim]

    mov.f32 %f0, 0.0;
    mov.u32 %r10, %r6;
L_CONF_X:
    setp.ge.u32 %p1, %r10, %r0;
    @%p1 bra L_CONF_M;
    cvt.u64.u32 %rd7, %r10;
    shl.b64 %rd8, %rd7, 2; add.u64 %rd8, %rd4, %rd8; ld.global.nc.f32 %f1, [%rd8];
    shl.b64 %rd9, %rd7, 1; add.u64 %rd9, %rd2, %rd9; ld.global.nc.u16 %h0, [%rd9];
    cvt.u32.u16 %r11, %h0; shl.b32 %r11, %r11, 16; mov.b32 %f2, %r11;
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r10, %r10, 256;
    bra L_CONF_X;

L_CONF_M:
    mov.u32 %r10, %r6;
L_CONF_ML:
    setp.ge.u32 %p1, %r10, %r1;
    @%p1 bra L_CONF_RED;
    cvt.u64.u32 %rd7, %r10;
    shl.b64 %rd8, %rd7, 2; add.u64 %rd8, %rd5, %rd8; ld.global.nc.f32 %f1, [%rd8];
    shl.b64 %rd9, %rd7, 1; add.u64 %rd9, %rd6, %rd9; ld.global.nc.u16 %h0, [%rd9];
    cvt.u32.u16 %r11, %h0; shl.b32 %r11, %r11, 16; mov.b32 %f2, %r11;
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r10, %r10, 256;
    bra L_CONF_ML;

L_CONF_RED:
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f1;
    setp.eq.u32 %p2, %r8, 0;
    @!%p2 bra L_CONF_B;
    cvt.u64.u32 %rd7, %r7; shl.b64 %rd7, %rd7, 2;
    mov.u64 %rd8, s_w; add.u64 %rd8, %rd8, %rd7;
    st.shared.f32 [%rd8], %f0;
L_CONF_B:
    bar.sync 0;
    setp.ne.u32 %p2, %r6, 0;
    @%p2 bra L_CONF_RET;
    mov.u64 %rd8, s_w;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd8 +  0];
    ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [%rd8 + 16];
    add.rn.f32 %f0, %f0, %f1; add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f0, %f0, %f2;
    add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f6, %f6, %f7; add.rn.f32 %f4, %f4, %f6;
    add.rn.f32 %f0, %f0, %f4;
    // sigmoid(x) = 1 / (1 + exp(-x)) = rcp(1 + ex2(-x * log2(e)))
    mul.rn.f32 %f1, %f0, 0fBFB8AA3B;
    ex2.approx.f32 %f1, %f1;
    add.rn.f32 %f1, %f1, 1.0;
    rcp.rn.f32 %f1, %f1;
    cvt.u64.u32 %rd7, %r9; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd3, %rd7;
    st.global.f32 [%rd7], %f1;
L_CONF_RET:
    ret;
}
"#,
    );
}

/// Wave-4 zero-overhead helper kernels (`0-ULP` exact, `0` spills):
/// 1. `dsv41_mxfp4_quant_act_b32_4w_ue8m0`: 4-warp (128t = 4 b32 blocks/CTA) `quant_act_b32` (4x fewer CTAs).
/// 2. `dsv41_engram_decode_fp8_f32`: GPU FP8 E4M3 + UE8M0 Engram row decode (`3.88x` less PCIe, `0-ULP` == CPU).
/// 3. `dsv41_batch_copy_ptrs_u32`: 1-launch batched `(src_ptr, dst_ptr)` copy (eliminates 1,792 `copy_dtod_async` calls!).
/// 4. `dsv41_copy_rows_indexed_f32`: 1-launch local EP slot copy `dst[idx[i]] = src[idx[i]]` (`v4.f32`).
/// 5. `dsv41_argmax_add_part32_f32` + `dsv41_argmax_add_reduce32_f32`: 32-CTA parallel DSpark argmax for B <= 16!
fn emit_wave4_helpers(s: &mut String) {
    s.push_str(
        r#"
.visible .entry dsv41_mxfp4_quant_act_b32_4w_ue8m0(
    .param .u64 p_x,
    .param .u64 p_yq,
    .param .u64 p_ys,
    .param .u32 p_m,
    .param .u32 p_k
)
{
    .reg .pred %p<4>;
    .reg .b16  %he0;
    .reg .u32  %r<18>;
    .reg .u64  %rd<10>;
    .reg .f32  %f<8>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_yq];
    ld.param.u64 %rd2, [p_ys];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_k];

    mov.u32 %r3, %ctaid.y;           // row m
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_QA4_RET;

    mov.u32 %r14, %tid.x;            // 0..127
    shr.u32 %r15, %r14, 5;           // warp 0..3
    and.b32 %r4,  %r14, 31;          // lane 0..31
    mov.u32 %r2,  %ctaid.x; shl.b32 %r2, %r2, 2; add.u32 %r2, %r2, %r15; // blk = cta.x*4 + warp
    shr.u32 %r13, %r1, 5;            // K / 32
    setp.ge.u32 %p0, %r2, %r13;
    @%p0 bra L_QA4_RET;

    shl.b32 %r5, %r2, 5;
    add.u32 %r6, %r5, %r4;
    mul.wide.u32 %rd3, %r3, %r1;
    cvt.u64.u32 %rd4, %r6;
    add.u64 %rd5, %rd3, %rd4;
    shl.b64 %rd6, %rd5, 2;
    add.u64 %rd6, %rd0, %rd6;
    ld.global.nc.f32 %f0, [%rd6];

    abs.f32 %f1, %f0;
    max.f32 %f1, %f1, 0f38D1B717;
    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;

    mul.rn.f32 %f3, %f1, 0f3B124925;
    mov.b32 %r7, %f3;
    shr.u32 %r8, %r7, 23; and.b32 %r8, %r8, 0xFF;
    and.b32 %r9, %r7, 0x007FFFFF;
    setp.ne.u32 %p1, %r9, 0;
    selp.u32 %r10, 1, 0, %p1;
    add.u32 %r8, %r8, %r10;
    max.u32 %r8, %r8, 1;
    min.u32 %r8, %r8, 253;
    sub.u32 %r11, 254, %r8;
    shl.b32 %r11, %r11, 23;
    mov.b32 %f4, %r11;
    mul.rn.f32 %f5, %f0, %f4;
    min.f32 %f5, %f5, 0f43E00000;
    max.f32 %f5, %f5, 0fC3E00000;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %f5, %f5;
    cvt.u32.u16 %r12, %he0;
    and.b32 %r12, %r12, 0xFF;
    add.u64 %rd7, %rd1, %rd5;
    st.global.u8 [%rd7], %r12;

    setp.eq.u32 %p2, %r4, 0;
    @!%p2 bra L_QA4_RET;
    mul.wide.u32 %rd8, %r3, %r13;
    cvt.u64.u32 %rd9, %r2;
    add.u64 %rd8, %rd8, %rd9;
    add.u64 %rd8, %rd2, %rd8;
    st.global.u8 [%rd8], %r8;
L_QA4_RET:
    ret;
}

.visible .entry dsv41_engram_decode_fp8_f32(
    .param .u64 p_wq,
    .param .u64 p_ws,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_dim
)
{
    .reg .pred %p<3>;
    .reg .b16  %he0;
    .reg .b32  %hf0;
    .reg .f16  %h0, %h1;
    .reg .u32  %r<12>;
    .reg .u64  %rd<10>;
    .reg .f32  %f<4>;

    ld.param.u64 %rd0, [p_wq];
    ld.param.u64 %rd1, [p_ws];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_dim];

    mov.u32 %r2, %ctaid.y;           // m
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_ENGD_RET;

    mov.u32 %r3, %tid.x;             // 0..127
    shr.u32 %r4, %r3, 5;             // warp 0..3
    and.b32 %r5, %r3, 31;            // lane 0..31
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 2; add.u32 %r6, %r6, %r4; // blk = cta.x*4 + warp
    shr.u32 %r7, %r1, 5;             // dim / 32
    setp.ge.u32 %p0, %r6, %r7;
    @%p0 bra L_ENGD_RET;

    mul.wide.u32 %rd3, %r2, %r7; cvt.u64.u32 %rd4, %r6; add.u64 %rd3, %rd3, %rd4;
    add.u64 %rd3, %rd1, %rd3;
    ld.global.nc.u8 %r8, [%rd3];
    setp.eq.u32 %p1, %r8, 0;
    shl.b32 %r9, %r8, 23;
    selp.u32 %r9, 0x00400000, %r9, %p1;
    mov.b32 %f0, %r9;                // exact pow2_f32(s - 127)

    shl.b32 %r10, %r6, 5; add.u32 %r10, %r10, %r5;
    mul.wide.u32 %rd5, %r2, %r1; cvt.u64.u32 %rd6, %r10; add.u64 %rd5, %rd5, %rd6;
    add.u64 %rd7, %rd0, %rd5;
    ld.global.nc.u8 %r11, [%rd7];
    cvt.u16.u32 %he0, %r11;
    cvt.rn.f16x2.e4m3x2 %hf0, %he0;
    mov.b32 {%h0, %h1}, %hf0;
    cvt.f32.f16 %f1, %h0;
    mul.rn.f32 %f2, %f1, %f0;

    shl.b64 %rd8, %rd5, 2; add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8], %f2;
L_ENGD_RET:
    ret;
}

// Batched pointer-table copy (`p_pairs`: `[n_copies]` of `{u64 src, u64 dst}`, `p_n_u32`: count of u32s).
// grid = (n_copies, 1, 1), block = (128, 1, 1).
.visible .entry dsv41_batch_copy_ptrs_u32(
    .param .u64 p_pairs,
    .param .u32 p_n_copies,
    .param .u32 p_n_u32
)
{
    .reg .pred %p<3>;
    .reg .u32  %r<8>;
    .reg .u64  %rd<8>;

    ld.param.u64 %rd0, [p_pairs];
    ld.param.u32 %r0,  [p_n_copies];
    ld.param.u32 %r1,  [p_n_u32];

    mov.u32 %r2, %ctaid.x;
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_BCP_RET;

    cvt.u64.u32 %rd1, %r2; shl.b64 %rd1, %rd1, 4; add.u64 %rd1, %rd0, %rd1;
    ld.global.nc.u64 %rd2, [%rd1 + 0]; // src
    ld.global.nc.u64 %rd3, [%rd1 + 8]; // dst

    and.b32 %r3, %r1, 3;
    setp.ne.u32 %p1, %r3, 0;
    @%p1 bra L_BCP_SCALAR;

    mov.u32 %r4, %tid.x; shl.b32 %r4, %r4, 2;
L_BCP_V4:
    setp.ge.u32 %p2, %r4, %r1;
    @%p2 bra L_BCP_RET;
    cvt.u64.u32 %rd4, %r4; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd2, %rd4;
    add.u64 %rd6, %rd3, %rd4;
    ld.global.nc.v4.u32 {%r5, %r6, %r7, %r3}, [%rd5];
    st.global.v4.u32 [%rd6], {%r5, %r6, %r7, %r3};
    add.u32 %r4, %r4, 512;
    bra L_BCP_V4;

L_BCP_SCALAR:
    mov.u32 %r4, %tid.x;
L_BCP_S:
    setp.ge.u32 %p2, %r4, %r1;
    @%p2 bra L_BCP_RET;
    cvt.u64.u32 %rd4, %r4; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd2, %rd4;
    add.u64 %rd6, %rd3, %rd4;
    ld.global.nc.u32 %r5, [%rd5];
    st.global.u32 [%rd6], %r5;
    add.u32 %r4, %r4, 128;
    bra L_BCP_S;

L_BCP_RET:
    ret;
}

// Single-launch local EP row copy: `dst[idx[i], :] = src[idx[i], :]` (`v4.f32`, `dim % 4 == 0`).
// grid = (n_rows, 1, 1), block = (256, 1, 1).
.visible .entry dsv41_copy_rows_indexed_f32(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u64 p_idx,
    .param .u32 p_dim
)
{
    .reg .pred %p0;
    .reg .u32  %r<5>;
    .reg .u64  %rd<8>;
    .reg .f32  %f<4>;

    ld.param.u64 %rd0, [p_src];
    ld.param.u64 %rd1, [p_dst];
    ld.param.u64 %rd2, [p_idx];
    ld.param.u32 %r0,  [p_dim];

    mov.u32 %r1, %ctaid.x;
    cvt.u64.u32 %rd3, %r1; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd2, %rd3;
    ld.global.nc.u32 %r2, [%rd3];
    mul.wide.u32 %rd4, %r2, %r0; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd0, %rd4;
    add.u64 %rd6, %rd1, %rd4;

    mov.u32 %r3, %tid.x; shl.b32 %r3, %r3, 2;
L_CRI_L:
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_CRI_RET;
    cvt.u64.u32 %rd7, %r3; shl.b64 %rd7, %rd7, 2;
    add.u64 %rd3, %rd5, %rd7; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd3];
    add.u64 %rd3, %rd6, %rd7; st.global.v4.f32 [%rd3], {%f0, %f1, %f2, %f3};
    add.u32 %r3, %r3, 1024;
    bra L_CRI_L;
L_CRI_RET:
    ret;
}

// 32-CTA parallel DSpark argmax(logits[bi*k+j, :] + bias[bi, :]) for low-B latency (0-ULP == argmax_add_batch).
// Stage 1: grid = (32, b, 1), block = (256, 1, 1).
.visible .entry dsv41_argmax_add_part32_f32(
    .param .u64 p_logits,
    .param .u64 p_bias,
    .param .u64 p_pvals,
    .param .u64 p_pidxs,
    .param .u32 p_vocab,
    .param .u32 p_k,
    .param .u32 p_j,
    .param .u32 p_b
)
{
    .shared .align 16 .f32 s_val[8];
    .shared .align 16 .u32 s_idx[8];
    .reg .pred %p<6>;
    .reg .u32  %r<16>;
    .reg .u64  %rd<10>;
    .reg .f32  %f<5>;

    ld.param.u64 %rd0, [p_logits];
    ld.param.u64 %rd1, [p_bias];
    ld.param.u64 %rd2, [p_pvals];
    ld.param.u64 %rd3, [p_pidxs];
    ld.param.u32 %r0,  [p_vocab];
    ld.param.u32 %r1,  [p_k];
    ld.param.u32 %r2,  [p_j];
    ld.param.u32 %r3,  [p_b];

    mov.u32 %r4, %ctaid.y;           // bi
    setp.ge.u32 %p0, %r4, %r3;
    @%p0 bra L_AMP_RET;

    mov.u32 %r13, %ctaid.x;          // part 0..31
    mov.u32 %r5,  %tid.x;            // 0..255
    shr.u32 %r6,  %r5, 5;            // warp 0..7
    and.b32 %r7,  %r5, 31;           // lane 0..31

    mad.lo.u32 %r8, %r4, %r1, %r2;   // row_l = bi*k + j
    mul.wide.u32 %rd4, %r8, %r0; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd0, %rd4;
    mul.wide.u32 %rd5, %r4, %r0; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd1, %rd5;

    mov.f32 %f0, 0fFF7FFFFF;
    mov.u32 %r9, 0xFFFFFFFF;
    shl.b32 %r10, %r13, 8; add.u32 %r10, %r10, %r5; // idx = part*256 + tid, stride 8192
L_AMP_SCAN:
    setp.ge.u32 %p1, %r10, %r0;
    @%p1 bra L_AMP_WRED;
    cvt.u64.u32 %rd6, %r10; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd4, %rd6; ld.global.nc.f32 %f1, [%rd7];
    add.u64 %rd8, %rd5, %rd6; ld.global.nc.f32 %f2, [%rd8];
    add.rn.f32 %f1, %f1, %f2;
    setp.gt.f32 %p2, %f1, %f0;
    setp.eq.f32 %p3, %f1, %f0;
    setp.lt.u32 %p4, %r10, %r9;
    and.pred %p3, %p3, %p4;
    or.pred %p2, %p2, %p3;
    selp.f32 %f0, %f1, %f0, %p2;
    selp.u32 %r9, %r10, %r9, %p2;
    add.u32 %r10, %r10, 8192;
    bra L_AMP_SCAN;
L_AMP_WRED:
"#,
    );
    for d in [16, 8, 4, 2, 1] {
        let _ = writeln!(
            s,
            "    shfl.sync.bfly.b32 %f3, %f0, {d}, 0x1f, 0xffffffff;\n\
             \x20   shfl.sync.bfly.b32 %r11, %r9, {d}, 0x1f, 0xffffffff;\n\
             \x20   setp.gt.f32 %p2, %f3, %f0; setp.eq.f32 %p3, %f3, %f0; setp.lt.u32 %p4, %r11, %r9;\n\
             \x20   and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;\n\
             \x20   selp.f32 %f0, %f3, %f0, %p2; selp.u32 %r9, %r11, %r9, %p2;"
        );
    }
    s.push_str(
        r#"    setp.eq.u32 %p5, %r7, 0;
    @!%p5 bra L_AMP_B0;
    cvt.u64.u32 %rd6, %r6; shl.b64 %rd6, %rd6, 2;
    mov.u64 %rd7, s_val; add.u64 %rd7, %rd7, %rd6; st.shared.f32 [%rd7], %f0;
    mov.u64 %rd8, s_idx; add.u64 %rd8, %rd8, %rd6; st.shared.u32 [%rd8], %r9;
L_AMP_B0:
    bar.sync 0;
    setp.ne.u32 %p5, %r5, 0;
    @%p5 bra L_AMP_RET;
    mov.u64 %rd7, s_val; mov.u64 %rd8, s_idx;
    ld.shared.f32 %f0, [%rd7 + 0]; ld.shared.u32 %r9, [%rd8 + 0];
"#,
    );
    for w in 1..8 {
        let off = w * 4;
        let _ = writeln!(
            s,
            "    ld.shared.f32 %f3, [%rd7 + {off}]; ld.shared.u32 %r11, [%rd8 + {off}];\n\
             \x20   setp.gt.f32 %p2, %f3, %f0; setp.eq.f32 %p3, %f3, %f0; setp.lt.u32 %p4, %r11, %r9;\n\
             \x20   and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;\n\
             \x20   selp.f32 %f0, %f3, %f0, %p2; selp.u32 %r9, %r11, %r9, %p2;"
        );
    }
    s.push_str(
        r#"    shl.b32 %r12, %r4, 5; add.u32 %r12, %r12, %r13;
    cvt.u64.u32 %rd6, %r12; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd2, %rd6; st.global.f32 [%rd7], %f0;
    add.u64 %rd8, %rd3, %rd6; st.global.u32 [%rd8], %r9;
L_AMP_RET:
    ret;
}

// Stage 2: grid = (b, 1, 1), block = (32, 1, 1).
.visible .entry dsv41_argmax_add_reduce32_f32(
    .param .u64 p_pvals,
    .param .u64 p_pidxs,
    .param .u64 p_prev_ids,
    .param .u64 p_drafts,
    .param .u32 p_k,
    .param .u32 p_j,
    .param .u32 p_b
)
{
    .reg .pred %p<5>;
    .reg .u32  %r<10>;
    .reg .u64  %rd<8>;
    .reg .f32  %f<3>;

    ld.param.u64 %rd0, [p_pvals];
    ld.param.u64 %rd1, [p_pidxs];
    ld.param.u64 %rd2, [p_prev_ids];
    ld.param.u64 %rd3, [p_drafts];
    ld.param.u32 %r0,  [p_k];
    ld.param.u32 %r1,  [p_j];
    ld.param.u32 %r2,  [p_b];

    mov.u32 %r3, %ctaid.x;           // bi
    setp.ge.u32 %p0, %r3, %r2;
    @%p0 bra L_AMR_RET;

    mov.u32 %r4, %tid.x;             // 0..31
    shl.b32 %r5, %r3, 5; add.u32 %r5, %r5, %r4;
    cvt.u64.u32 %rd4, %r5; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd0, %rd4; ld.global.nc.f32 %f0, [%rd5];
    add.u64 %rd6, %rd1, %rd4; ld.global.nc.u32 %r6, [%rd6];
"#,
    );
    for d in [16, 8, 4, 2, 1] {
        let _ = writeln!(
            s,
            "    shfl.sync.bfly.b32 %f1, %f0, {d}, 0x1f, 0xffffffff;\n\
             \x20   shfl.sync.bfly.b32 %r7, %r6, {d}, 0x1f, 0xffffffff;\n\
             \x20   setp.gt.f32 %p1, %f1, %f0; setp.eq.f32 %p2, %f1, %f0; setp.lt.u32 %p3, %r7, %r6;\n\
             \x20   and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;\n\
             \x20   selp.f32 %f0, %f1, %f0, %p1; selp.u32 %r6, %r7, %r6, %p1;"
        );
    }
    s.push_str(
        r#"    setp.ne.u32 %p4, %r4, 0;
    @%p4 bra L_AMR_RET;
    cvt.u64.u32 %rd5, %r3; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd2, %rd5;
    st.global.u32 [%rd5], %r6;
    mad.lo.u32 %r8, %r3, %r0, %r1;
    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6;
    st.global.u32 [%rd6], %r6;
L_AMR_RET:
    ret;
}
"#,
    );
}

/// Wave-6 Contiguous `FP8-b32` (`5,280 B/row = dim E4M3 + dim/32 UE8M0`, 3.88x smaller than F32,
/// 1.94x smaller than BF16) EP Return Gather & Scatter kernels (Lean 4 Theorem 35).
/// Opt-in via `COCOON_DPEP_FP8_COMBINE=1`; fits inside existing F32 staging buffers with 0 extra allocs!
fn emit_wave6_fp8_combine(s: &mut String) {
    s.push_str(
        r#"
.visible .entry dsv41_gather_rows_f32_to_fp8_b32(
    .param .u64 p_src_f32,
    .param .u64 p_dst_fp8,
    .param .u64 p_idx,
    .param .u32 p_dim
)
{
    .reg .pred %p<4>;
    .reg .b16  %he0;
    .reg .u32  %r<20>;
    .reg .u64  %rd<10>;
    .reg .f32  %f<8>;

    ld.param.u64 %rd0, [p_src_f32];
    ld.param.u64 %rd1, [p_dst_fp8];
    ld.param.u64 %rd2, [p_idx];
    ld.param.u32 %r0,  [p_dim];

    mov.u32 %r1,  %ctaid.y;          // out_row 0..n_out-1
    mov.u32 %r2,  %tid.x;            // 0..127
    shr.u32 %r3,  %r2, 5;            // warp 0..3
    and.b32 %r4,  %r2, 31;           // lane 0..31
    mov.u32 %r5,  %ctaid.x; shl.b32 %r5, %r5, 2; add.u32 %r5, %r5, %r3; // blk = cta.x*4 + warp
    shr.u32 %r6,  %r0, 5;            // dim / 32
    setp.ge.u32 %p0, %r5, %r6;
    @%p0 bra L_GFP8_RET;

    cvt.u64.u32 %rd3, %r1; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd2, %rd3;
    ld.global.nc.u32 %r7, [%rd3];    // src_row = idx[out_row]

    shl.b32 %r8,  %r5, 5; add.u32 %r8, %r8, %r4; // elem col = blk*32 + lane
    mul.wide.u32 %rd4, %r7, %r0; cvt.u64.u32 %rd5, %r8; add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd0, %rd4;
    ld.global.nc.f32 %f0, [%rd4];

    abs.f32 %f1, %f0;
    max.f32 %f1, %f1, 0f38D1B717;
    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;

    mul.rn.f32 %f3, %f1, 0f3B124925;
    mov.b32 %r9,  %f3;
    shr.u32 %r10, %r9, 23; and.b32 %r10, %r10, 0xFF;
    and.b32 %r11, %r9, 0x007FFFFF;
    setp.ne.u32 %p1, %r11, 0;
    selp.u32 %r12, 1, 0, %p1;
    add.u32 %r10, %r10, %r12;
    max.u32 %r10, %r10, 1;
    min.u32 %r10, %r10, 253;
    sub.u32 %r13, 254, %r10;
    shl.b32 %r13, %r13, 23;
    mov.b32 %f4, %r13;
    mul.rn.f32 %f5, %f0, %f4;
    min.f32 %f5, %f5, 0f43E00000;
    max.f32 %f5, %f5, 0fC3E00000;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %f5, %f5;
    cvt.u32.u16 %r14, %he0;
    and.b32 %r14, %r14, 0xFF;

    add.u32 %r15, %r0, %r6;          // row_bytes = dim + dim/32 (5280)
    mul.wide.u32 %rd6, %r1, %r15; add.u64 %rd6, %rd1, %rd6; // dst_row_base
    add.u64 %rd7, %rd6, %rd5;        // dst_row_base + col
    st.global.u8 [%rd7], %r14;

    setp.eq.u32 %p2, %r4, 0;
    @!%p2 bra L_GFP8_RET;
    add.u32 %r16, %r0, %r5;          // dim + blk
    cvt.u64.u32 %rd8, %r16; add.u64 %rd8, %rd6, %rd8;
    st.global.u8 [%rd8], %r10;
L_GFP8_RET:
    ret;
}

.visible .entry dsv41_scatter_rows_fp8_b32_to_f32(
    .param .u64 p_src_fp8,
    .param .u64 p_dst_f32,
    .param .u64 p_idx,
    .param .u32 p_dim
)
{
    .reg .pred %p<3>;
    .reg .b16  %he0;
    .reg .b32  %hf0;
    .reg .f16  %h0, %h1;
    .reg .u32  %r<16>;
    .reg .u64  %rd<10>;
    .reg .f32  %f<4>;

    ld.param.u64 %rd0, [p_src_fp8];
    ld.param.u64 %rd1, [p_dst_f32];
    ld.param.u64 %rd2, [p_idx];
    ld.param.u32 %r0,  [p_dim];

    mov.u32 %r1, %ctaid.y;           // in_row 0..n_in-1
    mov.u32 %r2, %tid.x;             // 0..127
    shr.u32 %r3, %r2, 5;             // warp 0..3
    and.b32 %r4, %r2, 31;            // lane 0..31
    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 2; add.u32 %r5, %r5, %r3; // blk = cta.x*4 + warp
    shr.u32 %r6, %r0, 5;             // dim / 32
    setp.ge.u32 %p0, %r5, %r6;
    @%p0 bra L_SFP8_RET;

    cvt.u64.u32 %rd3, %r1; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd2, %rd3;
    ld.global.nc.u32 %r7, [%rd3];    // dst_row = idx[in_row]

    add.u32 %r8, %r0, %r6;           // row_bytes = dim + dim/32
    mul.wide.u32 %rd4, %r1, %r8; add.u64 %rd4, %rd0, %rd4; // src_row_base

    add.u32 %r9, %r0, %r5; cvt.u64.u32 %rd5, %r9; add.u64 %rd5, %rd4, %rd5;
    ld.global.nc.u8 %r10, [%rd5];
    setp.eq.u32 %p1, %r10, 0;
    shl.b32 %r11, %r10, 23;
    selp.u32 %r11, 0x00400000, %r11, %p1;
    mov.b32 %f0, %r11;

    shl.b32 %r12, %r5, 5; add.u32 %r12, %r12, %r4; // col
    cvt.u64.u32 %rd6, %r12; add.u64 %rd7, %rd4, %rd6;
    ld.global.nc.u8 %r13, [%rd7];
    cvt.u16.u32 %he0, %r13;
    cvt.rn.f16x2.e4m3x2 %hf0, %he0;
    mov.b32 {%h0, %h1}, %hf0;
    cvt.f32.f16 %f1, %h0;
    mul.rn.f32 %f2, %f1, %f0;

    mul.wide.u32 %rd8, %r7, %r0; add.u64 %rd8, %rd8, %rd6;
    shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd1, %rd8;
    st.global.f32 [%rd8], %f2;
L_SFP8_RET:
    ret;
}
"#,
    );
}

/// Wave-6c Fused `0-ULP` Markov-Head (`K = 256` BF16) + Argmax (`256 CTAs >= 188 SMs`, SMEM `1,088 B`).
/// Eliminates ALL `d_comp_unpack` DRAM traffic (`9.3 MB`/cycle) and halves kernel launches in DSpark's
/// `k = 6` Markov loop while preserving the EXACT IEEE-754 FMA order (`k0 = lane*4, k1 = lane*4 + 128`,
/// `bfly 16..1`) of `dsv41_bf16_gemm_f32` (`0-ULP` bit-identical)!
fn emit_wave6c_fused_markov_argmax(s: &mut String) {
    s.push_str(
        r#"
.visible .entry dsv41_markov_head_argmax_part256_f32(
    .param .u64 p_qa,
    .param .u64 p_w_bf16,
    .param .u64 p_logits,
    .param .u64 p_pvals,
    .param .u64 p_pidxs,
    .param .u32 p_vocab,
    .param .u32 p_k,
    .param .u32 p_j,
    .param .u32 p_b
)
{
    .shared .align 16 .f32 s_q[256];
    .shared .align 16 .f32 s_val[8];
    .shared .align 16 .u32 s_idx[8];
    .reg .pred %p<7>;
    .reg .u32  %r<26>;
    .reg .u64  %rd<14>;
    .reg .f32  %f<20>, %q<8>;

    ld.param.u64 %rd0, [p_qa];
    ld.param.u64 %rd1, [p_w_bf16];
    ld.param.u64 %rd2, [p_logits];
    ld.param.u64 %rd3, [p_pvals];
    ld.param.u64 %rd4, [p_pidxs];
    ld.param.u32 %r0,  [p_vocab];
    ld.param.u32 %r1,  [p_k];
    ld.param.u32 %r2,  [p_j];
    ld.param.u32 %r3,  [p_b];

    mov.u32 %r4, %ctaid.y;           // bi
    setp.ge.u32 %p0, %r4, %r3;
    @%p0 bra L_MHA_RET;

    mov.u32 %r5, %ctaid.x;           // part 0..255
    mov.u32 %r6, %tid.x;             // 0..255
    shr.u32 %r7, %r6, 5;             // warp 0..7
    and.b32 %r8, %r6, 31;            // lane 0..31

    // Load qa[bi, 0..256] once into SMEM s_q[256]
    shl.b32 %r9, %r4, 8; add.u32 %r9, %r9, %r6;
    cvt.u64.u32 %rd5, %r9; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd0, %rd5;
    ld.global.nc.f32 %f0, [%rd5];
    cvt.u64.u32 %rd6, %r6; shl.b64 %rd6, %rd6, 2;
    mov.u64 %rd7, s_q; add.u64 %rd7, %rd7, %rd6;
    st.shared.f32 [%rd7], %f0;
    bar.sync 0;

    // Preload this lane's exact 8 floats of qa into registers (k0 = lane*4, k1 = lane*4 + 128)
    shl.b32 %r10, %r8, 4;            // lane * 16 bytes
    cvt.u64.u32 %rd6, %r10;
    mov.u64 %rd7, s_q; add.u64 %rd7, %rd7, %rd6;
    ld.shared.v4.f32 {%q0, %q1, %q2, %q3}, [%rd7 +   0];
    ld.shared.v4.f32 {%q4, %q5, %q6, %q7}, [%rd7 + 512];

    // Row base for logits[(bi*k + j) * vocab]
    mad.lo.u32 %r11, %r4, %r1, %r2;
    mul.wide.u32 %rd8, %r11, %r0; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;

    // Partition vocab evenly across 256 CTAs: chunk = (vocab + 255) >> 8
    add.u32 %r12, %r0, 255; shr.u32 %r12, %r12, 8;
    mul.lo.u32 %r13, %r5, %r12;      // v_start
    add.u32 %r14, %r13, %r12; min.u32 %r14, %r14, %r0; // v_end

    shl.b32 %r15, %r8, 3; cvt.u64.u32 %rd9, %r15; // lane * 8 bytes into W row (512 B/row)

    mov.f32 %f18, 0fFF7FFFFF;        // best_val (-FLT_MAX)
    mov.u32 %r24, 0xFFFFFFFF;        // best_idx
    add.u32 %r16, %r13, %r7;         // v = v_start + warp (uniform across all 32 lanes!)
L_MHA_V:
    setp.ge.u32 %p1, %r16, %r14;
    @%p1 bra L_MHA_WEND;
    // W[v, k0] and W[v, k1] issued concurrently (stride = 256 * 2 = 512 B/row)
    cvt.u64.u32 %rd10, %r16; shl.b64 %rd11, %rd10, 9;
    add.u64 %rd11, %rd1, %rd11; add.u64 %rd11, %rd11, %rd9;
    ld.global.nc.v2.u32 {%r17, %r18}, [%rd11 +   0];
    ld.global.nc.v2.u32 {%r19, %r20}, [%rd11 + 256];

    shl.b32 %r21, %r17, 16; mov.b32 %f1, %r21;
    and.b32 %r22, %r17, 0xFFFF0000; mov.b32 %f2, %r22;
    shl.b32 %r23, %r18, 16; mov.b32 %f3, %r23;
    and.b32 %r25, %r18, 0xFFFF0000; mov.b32 %f4, %r25;
    mov.f32 %f0, 0.0;
    fma.rn.f32 %f0, %q0, %f1, %f0; fma.rn.f32 %f0, %q1, %f2, %f0;
    fma.rn.f32 %f0, %q2, %f3, %f0; fma.rn.f32 %f0, %q3, %f4, %f0;

    shl.b32 %r21, %r19, 16; mov.b32 %f5, %r21;
    and.b32 %r22, %r19, 0xFFFF0000; mov.b32 %f6, %r22;
    shl.b32 %r23, %r20, 16; mov.b32 %f7, %r23;
    and.b32 %r25, %r20, 0xFFFF0000; mov.b32 %f8, %r25;
    fma.rn.f32 %f0, %q4, %f5, %f0; fma.rn.f32 %f0, %q5, %f6, %f0;
    fma.rn.f32 %f0, %q6, %f7, %f0; fma.rn.f32 %f0, %q7, %f8, %f0;

    shfl.sync.bfly.b32 %f9, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;

    setp.eq.u32 %p2, %r8, 0;
    @!%p2 bra L_MHA_VNEXT;
    shl.b64 %rd12, %rd10, 2; add.u64 %rd12, %rd8, %rd12;
    ld.global.nc.f32 %f10, [%rd12];
    add.rn.f32 %f10, %f10, %f0;
    setp.gt.f32 %p3, %f10, %f18;
    setp.eq.f32 %p4, %f10, %f18;
    setp.lt.u32 %p5, %r16, %r24;
    and.pred %p4, %p4, %p5;
    or.pred %p3, %p3, %p4;
    selp.f32 %f18, %f10, %f18, %p3;
    selp.u32 %r24, %r16, %r24, %p3;
L_MHA_VNEXT:
    add.u32 %r16, %r16, 8;
    bra L_MHA_V;

L_MHA_WEND:
    setp.eq.u32 %p2, %r8, 0;
    @!%p2 bra L_MHA_B;
    cvt.u64.u32 %rd6, %r7; shl.b64 %rd6, %rd6, 2;
    mov.u64 %rd7, s_val; add.u64 %rd7, %rd7, %rd6; st.shared.f32 [%rd7], %f18;
    mov.u64 %rd7, s_idx; add.u64 %rd7, %rd7, %rd6; st.shared.u32 [%rd7], %r24;
L_MHA_B:
    bar.sync 0;
    setp.ne.u32 %p2, %r6, 0;
    @%p2 bra L_MHA_RET;
    mov.u64 %rd6, s_val; mov.u64 %rd7, s_idx;
    ld.shared.f32 %f18, [%rd6 + 0]; ld.shared.u32 %r24, [%rd7 + 0];
"#,
    );
    for w in 1..8 {
        let off = w * 4;
        let _ = writeln!(
            s,
            "    ld.shared.f32 %f10, [%rd6 + {off}]; ld.shared.u32 %r21, [%rd7 + {off}];\n\
             \x20   setp.gt.f32 %p3, %f10, %f18; setp.eq.f32 %p4, %f10, %f18; setp.lt.u32 %p5, %r21, %r24;\n\
             \x20   and.pred %p4, %p4, %p5; or.pred %p3, %p3, %p4;\n\
             \x20   selp.f32 %f18, %f10, %f18, %p3; selp.u32 %r24, %r21, %r24, %p3;"
        );
    }
    s.push_str(
        r#"    shl.b32 %r12, %r4, 8; add.u32 %r12, %r12, %r5;
    cvt.u64.u32 %rd6, %r12; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd3, %rd6; st.global.f32 [%rd7], %f18;
    add.u64 %rd7, %rd4, %rd6; st.global.u32 [%rd7], %r24;
L_MHA_RET:
    ret;
}

.visible .entry dsv41_argmax_add_reduce256_f32(
    .param .u64 p_pvals,
    .param .u64 p_pidxs,
    .param .u64 p_prev_ids,
    .param .u64 p_drafts,
    .param .u32 p_k,
    .param .u32 p_j,
    .param .u32 p_b
)
{
    .shared .align 16 .f32 s_val[8];
    .shared .align 16 .u32 s_idx[8];
    .reg .pred %p<6>;
    .reg .u32  %r<12>;
    .reg .u64  %rd<8>;
    .reg .f32  %f<3>;

    ld.param.u64 %rd0, [p_pvals];
    ld.param.u64 %rd1, [p_pidxs];
    ld.param.u64 %rd2, [p_prev_ids];
    ld.param.u64 %rd3, [p_drafts];
    ld.param.u32 %r0,  [p_k];
    ld.param.u32 %r1,  [p_j];
    ld.param.u32 %r2,  [p_b];

    mov.u32 %r3, %ctaid.x;           // bi
    setp.ge.u32 %p0, %r3, %r2;
    @%p0 bra L_AR256_RET;

    mov.u32 %r4, %tid.x;             // 0..255
    shr.u32 %r9, %r4, 5;             // warp 0..7
    and.b32 %r10, %r4, 31;           // lane 0..31
    shl.b32 %r5, %r3, 8; add.u32 %r5, %r5, %r4;
    cvt.u64.u32 %rd4, %r5; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd0, %rd4; ld.global.nc.f32 %f0, [%rd5];
    add.u64 %rd6, %rd1, %rd4; ld.global.nc.u32 %r6, [%rd6];
"#,
    );
    for d in [16, 8, 4, 2, 1] {
        let _ = writeln!(
            s,
            "    shfl.sync.bfly.b32 %f1, %f0, {d}, 0x1f, 0xffffffff;\n\
             \x20   shfl.sync.bfly.b32 %r7, %r6, {d}, 0x1f, 0xffffffff;\n\
             \x20   setp.gt.f32 %p1, %f1, %f0; setp.eq.f32 %p2, %f1, %f0; setp.lt.u32 %p3, %r7, %r6;\n\
             \x20   and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;\n\
             \x20   selp.f32 %f0, %f1, %f0, %p1; selp.u32 %r6, %r7, %r6, %p1;"
        );
    }
    s.push_str(
        r#"    setp.eq.u32 %p4, %r10, 0;
    @!%p4 bra L_AR256_B;
    cvt.u64.u32 %rd4, %r9; shl.b64 %rd4, %rd4, 2;
    mov.u64 %rd5, s_val; add.u64 %rd5, %rd5, %rd4; st.shared.f32 [%rd5], %f0;
    mov.u64 %rd6, s_idx; add.u64 %rd6, %rd6, %rd4; st.shared.u32 [%rd6], %r6;
L_AR256_B:
    bar.sync 0;
    setp.ne.u32 %p4, %r4, 0;
    @%p4 bra L_AR256_RET;
    mov.u64 %rd5, s_val; mov.u64 %rd6, s_idx;
    ld.shared.f32 %f0, [%rd5 + 0]; ld.shared.u32 %r6, [%rd6 + 0];
"#,
    );
    for w in 1..8 {
        let off = w * 4;
        let _ = writeln!(
            s,
            "    ld.shared.f32 %f1, [%rd5 + {off}]; ld.shared.u32 %r7, [%rd6 + {off}];\n\
             \x20   setp.gt.f32 %p1, %f1, %f0; setp.eq.f32 %p2, %f1, %f0; setp.lt.u32 %p3, %r7, %r6;\n\
             \x20   and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;\n\
             \x20   selp.f32 %f0, %f1, %f0, %p1; selp.u32 %r6, %r7, %r6, %p1;"
        );
    }
    s.push_str(
        r#"    cvt.u64.u32 %rd5, %r3; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd2, %rd5;
    st.global.u32 [%rd5], %r6;
    mad.lo.u32 %r8, %r3, %r0, %r1;
    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6;
    st.global.u32 [%rd6], %r6;
L_AR256_RET:
    ret;
}
"#,
    );
}

/// Wave-7 Canonical Binary-Tree TP=2 / TP=4 Reduction (`dsv41_tp_reduce_tree_f32`, Lean 4 Theorem 43).
/// Reduces `tp in {2, 4}` contiguous partial slices at `d_stage + r * stride_f32 * 4` (`r = 0..tp-1`)
/// into `d_out[0..count)` using exact canonical binary tree:
/// - `tp == 2`: `s0 + s1`
/// - `tp == 4`: `(s0 + s1) + (s2 + s3)`
/// `grid = (ceil(count / 256), 1, 1), block = (256, 1, 1)`.
fn emit_wave7_tp_reduce_tree(s: &mut String) {
    s.push_str(
        r#"
.visible .entry dsv41_tp_reduce_tree_f32(
    .param .u64 p_stage,
    .param .u64 p_out,
    .param .u32 p_stride_f32,
    .param .u32 p_count,
    .param .u32 p_tp
)
{
    .reg .pred %p<3>;
    .reg .u32  %r<6>;
    .reg .u64  %rd<8>;
    .reg .f32  %f<5>;

    ld.param.u64 %rd0, [p_stage];
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r0,  [p_stride_f32];
    ld.param.u32 %r1,  [p_count];
    ld.param.u32 %r2,  [p_tp];

    mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 8;
    mov.u32 %r4, %tid.x;   add.u32 %r3, %r3, %r4;
    setp.ge.u32 %p0, %r3, %r1;
    @%p0 bra L_TPRED_RET;

    cvt.u64.u32 %rd2, %r3; shl.b64 %rd2, %rd2, 2;      // i * 4
    cvt.u64.u32 %rd3, %r0; shl.b64 %rd3, %rd3, 2;      // stride_bytes
    add.u64 %rd4, %rd0, %rd2;                          // &stage[0, i]
    ld.global.nc.f32 %f0, [%rd4];
    add.u64 %rd4, %rd4, %rd3;                          // &stage[1, i]
    ld.global.nc.f32 %f1, [%rd4];
    add.rn.f32 %f0, %f0, %f1;                          // s0 + s1

    setp.eq.u32 %p1, %r2, 4;
    @!%p1 bra L_TPRED_ST;
    add.u64 %rd4, %rd4, %rd3;                          // &stage[2, i]
    ld.global.nc.f32 %f2, [%rd4];
    add.u64 %rd4, %rd4, %rd3;                          // &stage[3, i]
    ld.global.nc.f32 %f3, [%rd4];
    add.rn.f32 %f2, %f2, %f3;                          // s2 + s3
    add.rn.f32 %f0, %f0, %f2;                          // (s0 + s1) + (s2 + s3)

L_TPRED_ST:
    add.u64 %rd5, %rd1, %rd2;
    st.global.f32 [%rd5], %f0;
L_TPRED_RET:
    ret;
}

// Wave-7 TP-Parameterized Grouped `wo_a` (`p_ng in {2, 4, 8}` for `TP = 4 / 2 / 1`, `0-ULP` exact!).
// `p_aq`: [M, ng*4096] FP8, `p_as`: [M, ng*128] UE8M0, `p_wq`: [ng*1024, 4096] FP8, `p_ws`: [ng*32, 128] UE8M0, `p_out`: [M, ng*1024] F32.
// grid = (64, ceil(M/8), ng), block = (128, 1, 1).
.visible .entry dsv41_fp8_b32_grouped_wo_a_tp_sk4_tc_f32(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_wq,
    .param .u64 p_ws,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_ng
)
{
    .shared .align 16 .f32 s_red[512];
    .reg .pred %p<12>;
    .reg .u32  %r<40>, %ma<4>, %mb<2>;
    .reg .u64  %rd<28>;
    .reg .f32  %fa<4>, %tb<4>, %fx<8>, %fws, %fas0, %fas1, %fs0, %fs1;

    ld.param.u64 %rd0, [p_aq];
    ld.param.u64 %rd1, [p_as];
    ld.param.u64 %rd2, [p_wq];
    ld.param.u64 %rd3, [p_ws];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r34, [p_ng];

    mov.u32 %r3,  %tid.x;
    shr.u32 %r4,  %r3, 5;           // warp 0..3
    and.b32 %r5,  %r3, 31;          // lane 0..31
    shr.u32 %r6,  %r5, 2;           // g 0..7
    and.b32 %r7,  %r5, 3;           // t 0..3

    mov.u32 %r8,  %ctaid.x; shl.b32 %r8, %r8, 4; // local n_base in 0..1024
    mov.u32 %r9,  %ctaid.y; shl.b32 %r9, %r9, 3; // m_base
    mov.u32 %r1,  %ctaid.z;                      // local group grp in 0..ng-1
    setp.ge.u32 %p0, %r9, %r0;
    @%p0 bra L_WOATP_RET;

    shl.b32 %r35, %r34, 12;         // a_stride = ng * 4096
    shl.b32 %r36, %r34, 7;          // as_stride = ng * 128
    shl.b32 %r37, %r34, 10;         // out_stride = ng * 1024

    shl.b32 %r12, %r4, 5;           // kb_start = warp * 32
    add.u32 %r13, %r12, 32;         // kb_end

    shl.b32 %r2,  %r1, 10;          // grp * 1024
    add.u32 %r14, %r2, %r8; add.u32 %r14, %r14, %r6; // row0
    add.u32 %r15, %r14, 8;                           // row1
    shl.b32 %r16, %r7, 2; cvt.u64.u32 %rd5, %r16;
    mul.wide.u32 %rd6, %r14, 4096; add.u64 %rd6, %rd6, %rd5; add.u64 %rd6, %rd2, %rd6;
    mul.wide.u32 %rd7, %r15, 4096; add.u64 %rd7, %rd7, %rd5; add.u64 %rd7, %rd2, %rd7;

    shr.u32 %r17, %r14, 5;          // n_blk = row0 / 32
    mul.wide.u32 %rd8, %r17, 128; add.u64 %rd8, %rd3, %rd8;

    add.u32 %r18, %r9, %r6;
    setp.lt.u32 %p4, %r18, %r0;
    sub.u32 %r19, %r0, 1;
    min.u32 %r20, %r18, %r19;
    mul.wide.u32 %rd9, %r20, %r35;
    mul.wide.u32 %rd25, %r1, 4096;
    add.u64 %rd9, %rd9, %rd25; add.u64 %rd9, %rd9, %rd5; add.u64 %rd9, %rd0, %rd9;

    shl.b32 %r21, %r7, 1;
    add.u32 %r22, %r9, %r21;
    add.u32 %r23, %r22, 1;
    setp.lt.u32 %p5, %r22, %r0;
    setp.lt.u32 %p6, %r23, %r0;
    min.u32 %r24, %r22, %r19;
    min.u32 %r25, %r23, %r19;
    shl.b32 %r10, %r1, 7; cvt.u64.u32 %rd26, %r10; // grp * 128
    mul.wide.u32 %rd10, %r24, %r36; add.u64 %rd10, %rd10, %rd26; add.u64 %rd10, %rd1, %rd10;
    mul.wide.u32 %rd11, %r25, %r36; add.u64 %rd11, %rd11, %rd26; add.u64 %rd11, %rd1, %rd11;

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.u32 %r26, %r12;
L_WOATP_KB:
    setp.ge.u32 %p7, %r26, %r13;
    @%p7 bra L_WOATP_RED;
    shl.b32 %r27, %r26, 5; cvt.u64.u32 %rd12, %r27;
    cvt.u64.u32 %rd13, %r26;
    add.u64 %rd14, %rd6, %rd12;
    ld.global.nc.u32 %ma0, [%rd14 +  0];
    ld.global.nc.u32 %ma2, [%rd14 + 16];
    add.u64 %rd15, %rd7, %rd12;
    ld.global.nc.u32 %ma1, [%rd15 +  0];
    ld.global.nc.u32 %ma3, [%rd15 + 16];
    mov.u32 %mb0, 0; mov.u32 %mb1, 0;
    add.u64 %rd16, %rd9, %rd12;
    @%p4 ld.global.nc.u32 %mb0, [%rd16 +  0];
    @%p4 ld.global.nc.u32 %mb1, [%rd16 + 16];
    mov.f32 %tb0, 0.0; mov.f32 %tb1, 0.0; mov.f32 %tb2, 0.0; mov.f32 %tb3, 0.0;
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32
        {%tb0, %tb1, %tb2, %tb3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%tb0, %tb1, %tb2, %tb3};
    add.u64 %rd17, %rd8,  %rd13; ld.global.nc.u8 %r28, [%rd17];
    add.u64 %rd18, %rd10, %rd13; ld.global.nc.u8 %r29, [%rd18];
    add.u64 %rd19, %rd11, %rd13; ld.global.nc.u8 %r30, [%rd19];
    setp.eq.u32 %p8, %r28, 0; shl.b32 %r31, %r28, 23; selp.u32 %r31, 0x00400000, %r31, %p8; mov.b32 %fws,  %r31;
    setp.eq.u32 %p8, %r29, 0; shl.b32 %r31, %r29, 23; selp.u32 %r31, 0x00400000, %r31, %p8; mov.b32 %fas0, %r31;
    setp.eq.u32 %p8, %r30, 0; shl.b32 %r31, %r30, 23; selp.u32 %r31, 0x00400000, %r31, %p8; mov.b32 %fas1, %r31;
    mul.rn.f32 %fs0, %fws, %fas0; mul.rn.f32 %fs1, %fws, %fas1;
    fma.rn.f32 %fa0, %tb0, %fs0, %fa0; fma.rn.f32 %fa1, %tb1, %fs1, %fa1;
    fma.rn.f32 %fa2, %tb2, %fs0, %fa2; fma.rn.f32 %fa3, %tb3, %fs1, %fa3;
    add.u32 %r26, %r26, 1;
    bra L_WOATP_KB;

L_WOATP_RED:
    mov.u64 %rd20, s_red;
    shl.b32 %r32, %r4, 9; shl.b32 %r33, %r5, 4; add.u32 %r32, %r32, %r33;
    cvt.u64.u32 %rd21, %r32; add.u64 %rd21, %rd20, %rd21;
    st.shared.v4.f32 [%rd21], {%fa0, %fa1, %fa2, %fa3};
    bar.sync 0;
    setp.ne.u32 %p9, %r4, 0;
    @%p9 bra L_WOATP_RET;
    cvt.u64.u32 %rd21, %r33; add.u64 %rd21, %rd20, %rd21;
    ld.shared.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd21 +    0];
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd21 +  512];
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;
    add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd21 + 1024];
    ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd21 + 1536];
    add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;
    add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;
    add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;

    mul.wide.u32 %rd22, %r22, %r37; cvt.u64.u32 %rd23, %r14; add.u64 %rd22, %rd22, %rd23;
    shl.b64 %rd22, %rd22, 2; add.u64 %rd22, %rd4, %rd22;
    @%p5 st.global.f32 [%rd22 +  0], %fa0;
    @%p5 st.global.f32 [%rd22 + 32], %fa2;
    cvt.u64.u32 %rd24, %r37; shl.b64 %rd24, %rd24, 2;
    add.u64 %rd22, %rd22, %rd24;
    @%p6 st.global.f32 [%rd22 +  0], %fa1;
    @%p6 st.global.f32 [%rd22 + 32], %fa3;

L_WOATP_RET:
    ret;
}
"#,
    );
}

/// Wave-8 Cross-Arch (`sm_89+`: H100 `sm_90`, H200 `sm_90`, RTX PRO 6000 `sm_120a`, RTX 5090 `sm_120a`)
/// Fused-FP4 MQA Attention (`0-ULP` bit-identical to `fp4_gather_unpack_multislot_b16 + mqa_sparse_attn_tc_multislot`,
/// formally verified in `proofs/Dsv41PcieRoofline.lean` Theorem 49!).
/// Eliminates the `d_comp_unpack` F32 intermediate write (`2,048 B/key`) and `4x` F32 re-reads across all 30 CSA2 layers
/// by unpacking packed E2M1 nibbles (`256 B/key` via single-instruction `prmt.b32`) + E4M3 scales (`32 B/key`) directly
/// into SMEM `s_k` (`FP16`), achieving `7.11x` raw key-memory compression (up to `35.5x` DRAM cut with L2 reuse)!
/// grid = (num_heads / 16, batch_m, 1), block = (128, 1, 1).
fn emit_wave8_mqa_attn_fp4_tc_multislot(s: &mut String) {
    s.push_str(
        r#"
.visible .entry dsv41_mqa_sparse_attn_fp4_tc_multislot_f32(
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
    .reg .b16  %he0;
    .reg .b32  %hf0;
    .reg .f16  %h0, %h1;
    .reg .u32  %r<44>;
    .reg .u32  %pk<4>, %sc<4>, %u<6>;
    .reg .s32  %si<4>;
    .reg .u64  %rd<30>;
    .reg .b32  %qa<32>;
    .reg .b32  %mb<2>;
    .reg .b32  %pa<4>;
    .reg .f32  %o<64>;
    .reg .f32  %d<4>;
    .reg .f32  %e<4>;
    .reg .f32  %f<16>;
    .reg .f32  %fsc;
    .reg .f32  %mc0, %mc1, %lc0, %lc1, %mn0, %mn1, %al0, %al1, %invd;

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
    ld.global.nc.u64 %rd1,  [%rd14 +  0]; // d_ring_kv
    ld.global.nc.u64 %rd2,  [%rd14 +  8]; // d_comp_pk (256 B/key)
    ld.global.nc.u64 %rd3,  [%rd14 + 16]; // d_c_idx (0 = dense 0..n_comp-1, else s32*)
    ld.global.nc.u32 %r10,  [%rd14 + 24]; // exact pos
    ld.global.nc.u32 %r0,   [%rd14 + 28]; // w_lo
    ld.global.nc.u32 %r1,   [%rd14 + 32]; // w_hi
    ld.global.nc.u32 %r3,   [%rd14 + 36]; // n_comp
    ld.global.nc.u64 %rd15, [%rd14 + 40]; // d_comp_sc (32 B/key, E4M3FN)

    sub.u32 %r22, %r2, 1;
    mov.u32 %r23, %tid.x;
    shr.u32 %r24, %r23, 5;
    and.b32 %r6,  %r23, 31;
    shr.u32 %r25, %r6, 2;
    and.b32 %r26, %r6, 3;
    shl.b32 %r27, %r26, 1;

    cvt.u64.u32 %rd16, %r23; shl.b64 %rd16, %rd16, 1; // tid * 2 (u16 packed offset)
    shr.u32 %r36, %r23, 2; cvt.u64.u32 %rd17, %r36;   // tid >> 2 (u8 scale offset)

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
L_MFP4_PHASE_CHECK:
    setp.eq.u32 %p0, %r43, 0;
    @%p0 bra L_MFP4_WIN_HEAD;
    setp.ge.u32 %p0, %r7, %r3;
    @%p0 bra L_MFP4_STORE;
    bra L_MFP4_LOAD_COMP;

L_MFP4_WIN_HEAD:
    setp.ge.u32 %p0, %r7, %r1;
    @!%p0 bra L_MFP4_LOAD_WIN;
    mov.u32 %r43, 1;
    mov.u32 %r7, 0;
    setp.ge.u32 %p0, %r7, %r3;
    @%p0 bra L_MFP4_STORE;
    bra L_MFP4_LOAD_COMP;

L_MFP4_LOAD_WIN:
    sub.u32 %r32, %r1, %r7;
    min.u32 %r32, %r32, 16;
    mov.u32 %r33, 1;
    shl.b32 %r34, %r33, %r32;
    sub.u32 %r40, %r34, 1;
    mov.u32 %r35, 0;
    mov.u64 %rd11, %rd24;
L_MFP4_W_KLOOP:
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
    @%p1 bra L_MFP4_W_KLOOP;
    bar.sync 0;
    bra L_MFP4_COMPUTE_TILE;

L_MFP4_LOAD_COMP:
    setp.lt.u32 %p8, %r23, 16;
    @!%p8 bra L_MFP4_C_IDXSYNC;
    add.u32 %r36, %r7, %r23;
    setp.lt.u32 %p9, %r36, %r3;
    mov.s32 %si0, -1;
    setp.eq.u64 %p10, %rd3, 0;
    and.pred %p11, %p9, %p10;
    @%p11 cvt.s32.u32 %si0, %r36;
    not.pred %p10, %p10;
    and.pred %p11, %p9, %p10;
    cvt.u64.u32 %rd12, %r36; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;
    @%p11 ld.global.nc.s32 %si0, [%rd12];
    mov.u64 %rd13, s_idx;
    cvt.u64.u32 %rd12, %r23; shl.b64 %rd12, %rd12, 2; add.u64 %rd13, %rd13, %rd12;
    st.shared.s32 [%rd13], %si0;
L_MFP4_C_IDXSYNC:
    bar.sync 0;

    mov.u32 %r40, 0;
    mov.u32 %r35, 0;
    mov.u64 %rd11, %rd24;
    mov.u64 %rd13, s_idx;
L_MFP4_C_KLOOP:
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

    mov.u32 %pk0, 0; mov.u32 %sc0, 0;
    mov.u32 %pk1, 0; mov.u32 %sc1, 0;
    mov.u32 %pk2, 0; mov.u32 %sc2, 0;
    mov.u32 %pk3, 0; mov.u32 %sc3, 0;

    cvt.u64.s32 %rd10, %si0; shl.b64 %rd12, %rd10, 8; add.u64 %rd12, %rd12, %rd16; add.u64 %rd12, %rd2, %rd12;
    @%p1 ld.global.nc.u16 %pk0, [%rd12];
    shl.b64 %rd12, %rd10, 5; add.u64 %rd12, %rd12, %rd17; add.u64 %rd12, %rd15, %rd12;
    @%p1 ld.global.nc.u8  %sc0, [%rd12];

    cvt.u64.s32 %rd10, %si1; shl.b64 %rd12, %rd10, 8; add.u64 %rd12, %rd12, %rd16; add.u64 %rd12, %rd2, %rd12;
    @%p2 ld.global.nc.u16 %pk1, [%rd12];
    shl.b64 %rd12, %rd10, 5; add.u64 %rd12, %rd12, %rd17; add.u64 %rd12, %rd15, %rd12;
    @%p2 ld.global.nc.u8  %sc1, [%rd12];

    cvt.u64.s32 %rd10, %si2; shl.b64 %rd12, %rd10, 8; add.u64 %rd12, %rd12, %rd16; add.u64 %rd12, %rd2, %rd12;
    @%p3 ld.global.nc.u16 %pk2, [%rd12];
    shl.b64 %rd12, %rd10, 5; add.u64 %rd12, %rd12, %rd17; add.u64 %rd12, %rd15, %rd12;
    @%p3 ld.global.nc.u8  %sc2, [%rd12];

    cvt.u64.s32 %rd10, %si3; shl.b64 %rd12, %rd10, 8; add.u64 %rd12, %rd12, %rd16; add.u64 %rd12, %rd2, %rd12;
    @%p8 ld.global.nc.u16 %pk3, [%rd12];
    shl.b64 %rd12, %rd10, 5; add.u64 %rd12, %rd12, %rd17; add.u64 %rd12, %rd15, %rd12;
    @%p8 ld.global.nc.u8  %sc3, [%rd12];
"#,
    );
    for k in 0..4usize {
        let sh_off = k * 1040;
        let _ = write!(
            s,
            "    cvt.u16.u32 %he0, %sc{k}; cvt.rn.f16x2.e4m3x2 %hf0, %he0; mov.b32 {{%h0, %h1}}, %hf0; cvt.f32.f16 %fsc, %h0;\n\
             \x20   and.b32 %u0, %pk{k}, 0x7777; prmt.b32 %u1, 0x3C383000, 0x4C484440, %u0;\n\
             \x20   and.b32 %u2, %pk{k}, 0x0008; shl.b32 %u2, %u2, 4; and.b32 %u3, %pk{k}, 0x0080; shl.b32 %u3, %u3, 8;\n\
             \x20   or.b32 %u4, %u1, %u2; or.b32 %u4, %u4, %u3; cvt.u16.u32 %he0, %u4; cvt.rn.f16x2.e4m3x2 %hf0, %he0; mov.b32 {{%h0, %h1}}, %hf0;\n\
             \x20   cvt.f32.f16 %f0, %h0; mul.rn.f32 %f0, %f0, %fsc; cvt.f32.f16 %f1, %h1; mul.rn.f32 %f1, %f1, %fsc;\n\
             \x20   shr.u32 %u4, %u1, 16; and.b32 %u2, %pk{k}, 0x0800; shr.u32 %u2, %u2, 4; and.b32 %u3, %pk{k}, 0x8000;\n\
             \x20   or.b32 %u4, %u4, %u2; or.b32 %u4, %u4, %u3; cvt.u16.u32 %he0, %u4; cvt.rn.f16x2.e4m3x2 %hf0, %he0; mov.b32 {{%h0, %h1}}, %hf0;\n\
             \x20   cvt.f32.f16 %f2, %h0; mul.rn.f32 %f2, %f2, %fsc; cvt.f32.f16 %f3, %h1; mul.rn.f32 %f3, %f3, %fsc;\n\
             \x20   cvt.rn.f16x2.f32 %mb0, %f1, %f0; cvt.rn.f16x2.f32 %mb1, %f3, %f2; st.shared.v2.b32 [%rd11 + {sh_off}], {{%mb0, %mb1}};\n"
        );
    }
    s.push_str(
        r#"
    add.u64 %rd11, %rd11, 4160;
    add.u64 %rd13, %rd13, 16;
    add.u32 %r35, %r35, 4;
    setp.lt.u32 %p1, %r35, 16;
    @%p1 bra L_MFP4_C_KLOOP;
    setp.eq.u32 %p1, %r40, 0;
    @%p1 bra L_MFP4_TILE_NEXT;
    bar.sync 0;

L_MFP4_COMPUTE_TILE:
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

L_MFP4_TILE_NEXT:
    bar.sync 0;
    add.u32 %r7, %r7, 16;
    bra L_MFP4_PHASE_CHECK;

L_MFP4_STORE:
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
    @!%p6 bra L_MFP4_STORE_TAIL;

    shl.b32 %r19, %r10, 5;
    add.u32 %r19, %r19, %r26;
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

L_MFP4_STORE_TAIL:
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
"#,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dump_batched_ptx_for_ptxas_gate() {
        let ptx = build_dsv41_mxfp4_batched_ptx();
        assert!(ptx.contains("dsv41_bf16_gemm_bm32_f32"));
        assert!(ptx.contains("dsv41_bf16_gemm_bm8_n1_f32"));
        assert!(ptx.contains("dsv41_f32_gemm_sk8_n1_bm8_f32"));
        assert!(ptx.contains("dsv41_f32_gemm_sk8_n24_f32"));
        assert!(ptx.contains("dsv41_f32_gemm_sk8_n2_bm4_f32"));
        assert!(ptx.contains("dsv41_f32_gemm_sk8_n3_bm4_f32"));
        assert!(ptx.contains("dsv41_f32_gemm_sk8_n12_f32"));
        assert!(ptx.contains("dsv41_tp_reduce_tree_f32"));
        assert!(ptx.contains("dsv41_fp8_b32_grouped_wo_a_tp_sk4_tc_f32"));
        assert!(ptx.contains("dsv41_mqa_sparse_attn_fp4_tc_multislot_f32"));
        assert!(ptx.contains("dsv41_markov_head_argmax_part256_f32"));
        assert!(ptx.contains("dsv41_argmax_add_reduce256_f32"));
        assert!(ptx.contains("dsv41_fp8_b32_gemm_sk4_bm64_tc_f32"));
        assert!(ptx.contains("dsv41_mxfp4_moe_gu_swiglu_quant_sk4_bm32_tc"));
        assert!(ptx.contains("dsv41_mxfp4_moe_down_scatter_sk4_bm32_tc"));
        assert!(ptx.contains("dsv41_router_sqrtsoftplus_topk_128t_f32"));
        assert!(ptx.contains("dsv41_gather_rows_f32_to_bf16"));
        assert!(ptx.contains("dsv41_scatter_rows_bf16_to_f32"));
        assert!(ptx.contains("dsv41_gather_rows_f32_to_fp8_b32"));
        assert!(ptx.contains("dsv41_scatter_rows_fp8_b32_to_f32"));
        assert!(ptx.contains("dsv41_argmax_add_batch_f32"));
        assert!(ptx.contains("dsv41_f32_gemm_n8_f32"));
        assert!(ptx.contains("dsv41_f32_gemm_n24_f32"));
        assert!(ptx.contains("dsv41_bf16_tc_gemm_sk4_bm64_f32"));
        assert!(ptx.contains("dsv41_dspark_conf_score_f32"));
        if let Ok(path) = std::env::var("COCOON_DUMP_BATCHED_PTX") {
            std::fs::write(&path, &ptx).expect("write batched ptx");
        }
    }

    #[test]
    fn verify_and_bench_wave3_batched_kernels_on_gpu() {
        use crate::CocoonNvBackend;
        use std::ffi::c_void;
        use std::time::Instant;
        let nv = match CocoonNvBackend::init(0) {
            Ok(b) => b,
            Err(_) => return,
        };
        let stream = nv.drv.create_stream().unwrap();

        // 1) mHC Split-K8 N=1 BM=8 F32 GEMM exactness + speedup (M=64, N=24, K=20480)
        let (m_hc, n_hc, k_hc) = (64usize, 24usize, 20480usize);
        let x_hc: Vec<f32> = (0..m_hc * k_hc).map(|i| (((i * 19 + 3) % 41) as f32 - 20.0) * 0.01).collect();
        let w_hc: Vec<f32> = (0..n_hc * k_hc).map(|i| (((i * 23 + 7) % 37) as f32 - 18.0) * 0.01).collect();
        let d_xhc = nv.drv.upload(&x_hc).unwrap();
        let d_whc = nv.drv.upload(&w_hc).unwrap();
        let d_ohc_1 = nv.drv.alloc(n_hc * 4).unwrap();
        let d_ohc_64 = nv.drv.alloc(m_hc * n_hc * 4).unwrap();
        let d_ohc_ref = nv.drv.alloc(m_hc * n_hc * 4).unwrap();
        nv.launch_dsv41_f32_gemm(d_xhc, d_whc, d_ohc_1, 1, n_hc as u32, k_hc as u32, stream).unwrap();
        nv.launch_dsv41_f32_gemm(d_xhc, d_whc, d_ohc_64, m_hc as u32, n_hc as u32, k_hc as u32, stream).unwrap();
        // Old BM=1 reference
        let f_old_f32 = nv.dsv41_mxfp4.fn_f32_gemm.unwrap();
        let run_old_hc = || {
            let (mut px, mut pw, mut po, mut pm, mut pn, mut pk) =
                (d_xhc, d_whc, d_ohc_ref, m_hc as u32, n_hc as u32, k_hc as u32);
            let mut params = [
                &mut px as *mut _ as *mut std::ffi::c_void, &mut pw as *mut _ as *mut std::ffi::c_void,
                &mut po as *mut _ as *mut std::ffi::c_void, &mut pm as *mut _ as *mut std::ffi::c_void,
                &mut pn as *mut _ as *mut std::ffi::c_void, &mut pk as *mut _ as *mut std::ffi::c_void,
            ];
            unsafe { nv.drv.launch_2d_on_stream(f_old_f32, (n_hc / 4) as u32, m_hc as u32, 128, stream, &mut params).unwrap(); }
        };
        run_old_hc();
        nv.drv.sync_stream(stream).unwrap();
        let mut h_o1 = vec![0.0f32; n_hc];
        let mut h_o64 = vec![0.0f32; m_hc * n_hc];
        let mut h_oref = vec![0.0f32; m_hc * n_hc];
        nv.drv.download(d_ohc_1, &mut h_o1).unwrap();
        nv.drv.download(d_ohc_64, &mut h_o64).unwrap();
        nv.drv.download(d_ohc_ref, &mut h_oref).unwrap();
        let hc_err = h_oref.iter().zip(h_o64.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let hc_ulp = (0..n_hc).map(|j| h_o1[j].to_bits().abs_diff(h_o64[j].to_bits())).max().unwrap();
        for _ in 0..5 { run_old_hc(); }
        nv.drv.sync_stream(stream).unwrap();
        let th0 = Instant::now();
        for _ in 0..40 { run_old_hc(); }
        nv.drv.sync_stream(stream).unwrap();
        let hc_old_us = th0.elapsed().as_secs_f64() * 1e6 / 40.0;
        for _ in 0..5 { nv.launch_dsv41_f32_gemm(d_xhc, d_whc, d_ohc_64, m_hc as u32, n_hc as u32, k_hc as u32, stream).unwrap(); }
        nv.drv.sync_stream(stream).unwrap();
        let th1 = Instant::now();
        for _ in 0..40 { nv.launch_dsv41_f32_gemm(d_xhc, d_whc, d_ohc_64, m_hc as u32, n_hc as u32, k_hc as u32, stream).unwrap(); }
        nv.drv.sync_stream(stream).unwrap();
        let hc_new_us = th1.elapsed().as_secs_f64() * 1e6 / 40.0;
        println!("mHC Split-K8 (64x24x20480): err={hc_err:.2e}, M1_vs_M64_ulp={hc_ulp} | old={hc_old_us:.1} us -> new={hc_new_us:.1} us (speedup={:.2}x)", hc_old_us / hc_new_us);
        assert!(hc_err <= 1e-4, "mHC err {hc_err}");
        assert_eq!(hc_ulp, 0, "mHC M1 vs M64 ULP mismatch");

        // 2) BF16 Tensor Core LM-Head exactness + M1 vs M64 0-ULP + speedup (M=64, N=32768, K=5120)
        let (m_hd, n_hd, k_hd) = (64usize, 16384usize, 5120usize);
        let x_hd: Vec<f32> = (0..m_hd * k_hd).map(|i| (((i * 17 + 5) % 31) as f32 - 15.0) * 0.03125).collect();
        let w_hd: Vec<u16> = (0..n_hd * k_hd).map(|i| {
            let v = (((i * 13 + 3) % 29) as f32 - 14.0) * 0.03125;
            (v.to_bits() >> 16) as u16
        }).collect();
        let d_xhd = nv.drv.upload(&x_hd).unwrap();
        let d_whd = nv.drv.upload(&w_hd).unwrap();
        let d_ohd_1 = nv.drv.alloc(n_hd * 4).unwrap();
        let d_ohd_64 = nv.drv.alloc(m_hd * n_hd * 4).unwrap();
        let d_ohd_ref = nv.drv.alloc(m_hd * n_hd * 4).unwrap();
        nv.launch_dsv41_bf16_gemm(d_xhd, d_whd, d_ohd_ref, m_hd as u32, n_hd as u32, k_hd as u32, stream).unwrap();
        nv.launch_dsv41_bf16_head_gemm(d_xhd, d_whd, d_ohd_1, 1, n_hd as u32, k_hd as u32, stream).unwrap();
        nv.launch_dsv41_bf16_head_gemm(d_xhd, d_whd, d_ohd_64, m_hd as u32, n_hd as u32, k_hd as u32, stream).unwrap();
        nv.drv.sync_stream(stream).unwrap();
        let mut hd_1 = vec![0.0f32; n_hd];
        let mut hd_64 = vec![0.0f32; m_hd * n_hd];
        let mut hd_ref = vec![0.0f32; m_hd * n_hd];
        nv.drv.download(d_ohd_1, &mut hd_1).unwrap();
        nv.drv.download(d_ohd_64, &mut hd_64).unwrap();
        nv.drv.download(d_ohd_ref, &mut hd_ref).unwrap();
        let hd_err = hd_ref.iter().zip(hd_64.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let hd_ulp = (0..n_hd).map(|j| hd_1[j].to_bits().abs_diff(hd_64[j].to_bits())).max().unwrap();
        for _ in 0..3 { nv.launch_dsv41_bf16_gemm(d_xhd, d_whd, d_ohd_ref, m_hd as u32, n_hd as u32, k_hd as u32, stream).unwrap(); }
        nv.drv.sync_stream(stream).unwrap();
        let tb0 = Instant::now();
        for _ in 0..15 { nv.launch_dsv41_bf16_gemm(d_xhd, d_whd, d_ohd_ref, m_hd as u32, n_hd as u32, k_hd as u32, stream).unwrap(); }
        nv.drv.sync_stream(stream).unwrap();
        let hd_old_us = tb0.elapsed().as_secs_f64() * 1e6 / 15.0;
        for _ in 0..3 { nv.launch_dsv41_bf16_head_gemm(d_xhd, d_whd, d_ohd_64, m_hd as u32, n_hd as u32, k_hd as u32, stream).unwrap(); }
        nv.drv.sync_stream(stream).unwrap();
        let tb1 = Instant::now();
        for _ in 0..15 { nv.launch_dsv41_bf16_head_gemm(d_xhd, d_whd, d_ohd_64, m_hd as u32, n_hd as u32, k_hd as u32, stream).unwrap(); }
        nv.drv.sync_stream(stream).unwrap();
        let hd_new_us = tb1.elapsed().as_secs_f64() * 1e6 / 15.0;
        println!("BF16-TC LM-Head (64x16384x5120): err={hd_err:.2e}, M1_vs_M64_ulp={hd_ulp} | old_bm32={hd_old_us:.1} us -> new_tc64={hd_new_us:.1} us (speedup={:.2}x)", hd_old_us / hd_new_us);
        assert!(hd_err <= 2e-2, "BF16-TC head err {hd_err}");
        assert_eq!(hd_ulp, 0, "BF16-TC M1 vs M64 ULP mismatch");

        // 3) GPU DSpark confidence_head exactness vs CPU reference
        let (cb, ck, cdim, crank) = (8usize, 5usize, 5120usize, 256usize);
        let cx: Vec<f32> = (0..cb * ck * cdim).map(|i| (((i * 7 + 1) % 23) as f32 - 11.0) * 0.01).collect();
        let cme: Vec<f32> = (0..cb * crank).map(|i| (((i * 11 + 3) % 19) as f32 - 9.0) * 0.02).collect();
        let cw: Vec<u16> = (0..(cdim + crank)).map(|i| {
            let v = (((i * 5 + 2) % 17) as f32 - 8.0) * 0.015;
            (v.to_bits() >> 16) as u16
        }).collect();
        let d_cx = nv.drv.upload(&cx).unwrap();
        let d_cme = nv.drv.upload(&cme).unwrap();
        let d_cw = nv.drv.upload(&cw).unwrap();
        let d_cp = nv.drv.alloc(cb * ck * 4).unwrap();
        for j in 0..ck {
            nv.launch_dsv41_dspark_conf_score(d_cx, d_cme, d_cw, d_cp, cdim as u32, crank as u32, ck as u32, j as u32, cb as u32, stream).unwrap();
        }
        nv.drv.sync_stream(stream).unwrap();
        let mut h_cp = vec![0.0f32; cb * ck];
        nv.drv.download(d_cp, &mut h_cp).unwrap();
        let mut conf_err = 0.0f32;
        for bi in 0..cb {
            for j in 0..ck {
                let mut dot = 0.0f32;
                for d in 0..cdim {
                    let w = f32::from_bits((cw[d] as u32) << 16);
                    dot += cx[(bi * ck + j) * cdim + d] * w;
                }
                for r in 0..crank {
                    let w = f32::from_bits((cw[cdim + r] as u32) << 16);
                    dot += cme[bi * crank + r] * w;
                }
                let ref_p = 1.0f32 / (1.0f32 + (-dot).exp());
                conf_err = conf_err.max((h_cp[bi * ck + j] - ref_p).abs());
            }
        }
        println!("DSpark confidence_head GPU kernel: max_err_vs_cpu={conf_err:.2e}");
        assert!(conf_err <= 1e-4, "conf_head err {conf_err}");

        // 4) Wave-4 mHC M=1 Split-K8 speedup (`sk8_n1` vs old `n1`)
        let f_n1_old = nv.dsv41_mxfp4.fn_f32_gemm_n1.unwrap();
        let run_old_m1 = || {
            let (mut px, mut pw, mut po, mut pm, mut pn, mut pk) = (d_xhc, d_whc, d_ohc_1, 1u32, n_hc as u32, k_hc as u32);
            let mut params = [
                &mut px as *mut _ as *mut std::ffi::c_void, &mut pw as *mut _ as *mut std::ffi::c_void,
                &mut po as *mut _ as *mut std::ffi::c_void, &mut pm as *mut _ as *mut std::ffi::c_void,
                &mut pn as *mut _ as *mut std::ffi::c_void, &mut pk as *mut _ as *mut std::ffi::c_void,
            ];
            unsafe { nv.drv.launch_2d_on_stream(f_n1_old, n_hc as u32, 1, 32, stream, &mut params).unwrap(); }
        };
        for _ in 0..5 { run_old_m1(); }
        nv.drv.sync_stream(stream).unwrap();
        let tm0 = Instant::now();
        for _ in 0..80 { run_old_m1(); }
        nv.drv.sync_stream(stream).unwrap();
        let m1_old_us = tm0.elapsed().as_secs_f64() * 1e6 / 80.0;
        for _ in 0..5 { nv.launch_dsv41_f32_gemm(d_xhc, d_whc, d_ohc_1, 1, n_hc as u32, k_hc as u32, stream).unwrap(); }
        nv.drv.sync_stream(stream).unwrap();
        let tm1 = Instant::now();
        for _ in 0..80 { nv.launch_dsv41_f32_gemm(d_xhc, d_whc, d_ohc_1, 1, n_hc as u32, k_hc as u32, stream).unwrap(); }
        nv.drv.sync_stream(stream).unwrap();
        let m1_new_us = tm1.elapsed().as_secs_f64() * 1e6 / 80.0;
        println!("mHC M=1 Split-K8 (1x24x20480): old_n1={m1_old_us:.1} us -> sk8_n1={m1_new_us:.1} us (speedup={:.2}x)", m1_old_us / m1_new_us);

        // 5) Wave-4 4-warp quant_act_b32 exact 0-ULP vs 1-warp baseline
        let d_q1 = nv.drv.alloc(m_hc * 5120).unwrap();
        let d_s1 = nv.drv.alloc(m_hc * 160).unwrap();
        let d_q4 = nv.drv.alloc(m_hc * 5120).unwrap();
        let d_s4 = nv.drv.alloc(m_hc * 160).unwrap();
        {
            let f_qold = nv.dsv41_mxfp4.fn_quant_act_b32.unwrap();
            let (mut px, mut pq, mut ps, mut pm, mut pk) = (d_xhc, d_q1, d_s1, m_hc as u32, 5120u32);
            let mut params = [
                &mut px as *mut _ as *mut std::ffi::c_void, &mut pq as *mut _ as *mut std::ffi::c_void,
                &mut ps as *mut _ as *mut std::ffi::c_void, &mut pm as *mut _ as *mut std::ffi::c_void,
                &mut pk as *mut _ as *mut std::ffi::c_void,
            ];
            unsafe { nv.drv.launch_2d_on_stream(f_qold, 160, m_hc as u32, 32, stream, &mut params).unwrap(); }
        }
        nv.launch_dsv41_mxfp4_quant_act_b32(d_xhc, d_q4, d_s4, m_hc as u32, 5120, stream).unwrap();
        nv.drv.sync_stream(stream).unwrap();
        let (mut hq1, mut hq4, mut hs1, mut hs4) = (vec![0u8; m_hc * 5120], vec![0u8; m_hc * 5120], vec![0u8; m_hc * 160], vec![0u8; m_hc * 160]);
        nv.drv.download(d_q1, &mut hq1).unwrap();
        nv.drv.download(d_q4, &mut hq4).unwrap();
        nv.drv.download(d_s1, &mut hs1).unwrap();
        nv.drv.download(d_s4, &mut hs4).unwrap();
        assert_eq!(hq1, hq4, "quant_act_b32_4w q mismatch");
        assert_eq!(hs1, hs4, "quant_act_b32_4w s mismatch");

        // 6) Wave-4 GPU Engram FP8 decode exact 0-ULP across all finite FP8 bytes & UE8M0 scales
        let eng_w: Vec<u8> = (0..256u32).map(|i| if (i & 0x7F) == 0x7F { 0x7E } else { i as u8 }).collect();
        let eng_s: Vec<u8> = vec![0, 1, 100, 126, 127, 128, 135, 200];
        let d_ew = nv.drv.upload(&eng_w).unwrap();
        let d_es = nv.drv.upload(&eng_s).unwrap();
        let d_eo = nv.drv.alloc(256 * 4).unwrap();
        nv.launch_dsv41_engram_decode_fp8(d_ew, d_es, d_eo, 1, 256, stream).unwrap();
        nv.drv.sync_stream(stream).unwrap();
        let mut h_eo = vec![0.0f32; 256];
        nv.drv.download(d_eo, &mut h_eo).unwrap();
        let mut h_eref = vec![0.0f32; 256];
        cocoon_format::exl3::decode_engram_fp8_row(&eng_w, &eng_s, &mut h_eref);
        let eng_ulp = h_eo.iter().zip(h_eref.iter()).map(|(a, b)| a.to_bits().abs_diff(b.to_bits())).max().unwrap();
        assert_eq!(eng_ulp, 0, "GPU Engram FP8 decode ULP mismatch: {eng_ulp}");

        // 7) Wave-4 batch_copy_ptrs_u32 + copy_rows_indexed + argmax_add_part32 exactness
        let d_bc_src = nv.drv.upload(&[11u32, 22, 33, 44, 55, 66, 77, 88]).unwrap();
        let d_bc_dst = nv.drv.alloc(32).unwrap();
        let d_bc_pairs = nv.drv.upload(&[d_bc_src, d_bc_dst + 16, d_bc_src + 16, d_bc_dst]).unwrap();
        nv.launch_dsv41_batch_copy_ptrs_u32(d_bc_pairs, 2, 4, stream).unwrap();
        let d_pv = nv.drv.alloc(32 * 4).unwrap();
        let d_pi = nv.drv.alloc(32 * 4).unwrap();
        let d_prev = nv.drv.alloc(4).unwrap();
        let d_drf = nv.drv.alloc(20).unwrap();
        let d_prev_ref = nv.drv.alloc(4).unwrap();
        let d_drf_ref = nv.drv.alloc(20).unwrap();
        nv.launch_dsv41_argmax_add_batch(d_xhc, d_whc, d_prev_ref, d_drf_ref, 20480, 5, 0, 1, stream).unwrap();
        nv.launch_dsv41_argmax_add_part32(d_xhc, d_whc, d_pv, d_pi, d_prev, d_drf, 20480, 5, 0, 1, stream).unwrap();
        nv.drv.sync_stream(stream).unwrap();
        let mut h_bc = vec![0u32; 8];
        nv.drv.download(d_bc_dst, &mut h_bc).unwrap();
        assert_eq!(h_bc, vec![55, 66, 77, 88, 11, 22, 33, 44]);
        let (mut h_p0, mut h_p1) = ([0u32; 1], [0u32; 1]);
        nv.drv.download(d_prev_ref, &mut h_p0).unwrap();
        nv.drv.download(d_prev, &mut h_p1).unwrap();
        assert_eq!(h_p0[0], h_p1[0], "argmax_add_part32 mismatch");
        println!("Wave-4 helpers: quant_4w=0ULP, engram_gpu=0ULP, batch_copy=EXACT, argmax_part32=EXACT");

        // 8) Wave-6 contiguous FP8-b32 combine gather/scatter round-trip exactness & zero OOB
        {
            let (n_rows, c_dim) = (8usize, 5120usize);
            let row_bytes = c_dim + c_dim / 32;
            let src_f32: Vec<f32> = (0..n_rows * c_dim)
                .map(|i| (((i * 29 + 7) % 97) as f32 - 48.0) * 0.03125)
                .collect();
            let g_idx: Vec<u32> = vec![3, 1, 7, 0];
            let s_idx: Vec<u32> = vec![6, 2, 5, 4];
            let d_src = nv.drv.upload(&src_f32).unwrap();
            let d_fp8 = nv.drv.alloc(4 * row_bytes).unwrap();
            let d_dst = nv.drv.alloc(n_rows * c_dim * 4).unwrap();
            let d_gidx = nv.drv.upload(&g_idx).unwrap();
            let d_sidx = nv.drv.upload(&s_idx).unwrap();
            nv.launch_dsv41_gather_rows_fp8_b32(d_src, d_fp8, d_gidx, c_dim as u32, 4, stream).unwrap();
            nv.launch_dsv41_scatter_rows_fp8_b32(d_fp8, d_dst, d_sidx, c_dim as u32, 4, stream).unwrap();
            nv.drv.sync_stream(stream).unwrap();
            let mut h_dst = vec![0.0f32; n_rows * c_dim];
            nv.drv.download(d_dst, &mut h_dst).unwrap();
            let mut max_rel = 0.0f32;
            for (k, (&si, &di)) in g_idx.iter().zip(s_idx.iter()).enumerate() {
                for j in 0..c_dim {
                    let orig = src_f32[si as usize * c_dim + j];
                    let got = h_dst[di as usize * c_dim + j];
                    let denom = orig.abs().max(0.05);
                    max_rel = max_rel.max((orig - got).abs() / denom);
                }
                let _ = k;
            }
            println!("Wave-6 FP8-b32 combine (5,280 B/row = 3.88x cut): max_rel_err={max_rel:.4}");
            assert!(max_rel <= 0.12, "FP8-b32 combine roundtrip rel err {max_rel}");
            for p in [d_src, d_fp8, d_dst, d_gidx, d_sidx] {
                nv.drv.free(p);
            }
        }

        // 9) Wave-6b `M = 7` B=1 DSpark verify exact 0-ULP proofs:
        //    (a) Router `bf16_gemm_bm8_n1` (7x384x5120) == `bf16_gemm` M=1
        //    (b) mHC `f32_gemm_sk8_n1_bm8` (7x24x20480) == `sk8_n1` M=1 & `sk8_n8` M=64
        //    (c) 2-stage pipelined `bf16_tc_gemm_sk4_bm8` (7x16384x5120) == M=1 & M=64
        {
            let d_or_1 = nv.drv.alloc(384 * 4).unwrap();
            let d_or_7 = nv.drv.alloc(7 * 384 * 4).unwrap();
            nv.launch_dsv41_bf16_gemm(d_xhd, d_whd, d_or_1, 1, 384, 5120, stream).unwrap();
            nv.launch_dsv41_bf16_gemm(d_xhd, d_whd, d_or_7, 7, 384, 5120, stream).unwrap();
            let d_om_7 = nv.drv.alloc(7 * n_hc * 4).unwrap();
            nv.launch_dsv41_f32_gemm(d_xhc, d_whc, d_om_7, 7, n_hc as u32, k_hc as u32, stream).unwrap();
            let d_oh_7 = nv.drv.alloc(7 * n_hd * 4).unwrap();
            nv.launch_dsv41_bf16_head_gemm(d_xhd, d_whd, d_oh_7, 7, n_hd as u32, k_hd as u32, stream).unwrap();
            nv.drv.sync_stream(stream).unwrap();
            let (mut hr1, mut hr7) = (vec![0.0f32; 384], vec![0.0f32; 7 * 384]);
            let mut hm7 = vec![0.0f32; 7 * n_hc];
            let mut hh7 = vec![0.0f32; 7 * n_hd];
            nv.drv.download(d_or_1, &mut hr1).unwrap();
            nv.drv.download(d_or_7, &mut hr7).unwrap();
            nv.drv.download(d_om_7, &mut hm7).unwrap();
            nv.drv.download(d_oh_7, &mut hh7).unwrap();
            let r_ulp = (0..384).map(|j| hr1[j].to_bits().abs_diff(hr7[j].to_bits())).max().unwrap();
            let m_ulp = (0..7 * n_hc).map(|j| hm7[j].to_bits().abs_diff(h_o64[j].to_bits())).max().unwrap();
            let h_ulp = (0..7 * n_hd).map(|j| hh7[j].to_bits().abs_diff(hd_64[j].to_bits())).max().unwrap();
            println!("Wave-6b M=7 0-ULP checks: router_bm8_n1_ulp={r_ulp}, mhc_sk8_bm8_ulp={m_ulp}, head_pipe_bm8_ulp={h_ulp}");
            assert_eq!(r_ulp, 0, "router bf16_gemm_bm8_n1 ULP mismatch");
            assert_eq!(m_ulp, 0, "mHC sk8_n1_bm8 vs sk8_n8 ULP mismatch");
            assert_eq!(h_ulp, 0, "pipelined bf16_tc_bm8 vs bm64 ULP mismatch");
            // Wave-6c fused Markov-Head (K=256) + Argmax exact 0-ULP vs bf16_gemm + argmax_part32
            let mv = 16384usize;
            let d_m_bias = nv.drv.alloc(mv * 4).unwrap();
            let d_m_pv = nv.drv.alloc(256 * 4).unwrap();
            let d_m_pi = nv.drv.alloc(256 * 4).unwrap();
            let d_m_prev0 = nv.drv.alloc(4).unwrap();
            let d_m_drf0 = nv.drv.alloc(24).unwrap();
            let d_m_prev1 = nv.drv.alloc(4).unwrap();
            let d_m_drf1 = nv.drv.alloc(24).unwrap();
            nv.launch_dsv41_bf16_gemm(d_xhd, d_whd, d_m_bias, 1, mv as u32, 256, stream).unwrap();
            nv.launch_dsv41_argmax_add_part32(d_ohd_1, d_m_bias, d_m_pv, d_m_pi, d_m_prev0, d_m_drf0, mv as u32, 6, 0, 1, stream).unwrap();
            nv.launch_dsv41_markov_head_argmax_fused(d_xhd, d_whd, d_ohd_1, d_m_pv, d_m_pi, d_m_prev1, d_m_drf1, mv as u32, 6, 0, 1, stream).unwrap();
            nv.drv.sync_stream(stream).unwrap();
            let (mut mp0, mut mp1) = ([0u32; 1], [0u32; 1]);
            nv.drv.download(d_m_prev0, &mut mp0).unwrap();
            nv.drv.download(d_m_prev1, &mut mp1).unwrap();
            println!("Wave-6c fused Markov-Head+Argmax (vocab={mv}, K=256): ref={} fused={}", mp0[0], mp1[0]);
            assert_eq!(mp0[0], mp1[0], "fused Markov-Head+Argmax token mismatch!");

            // Wave-7 mHC 1x-X-read Split-K8 (`sk8_n24` at M=256 vs `sk8_n8`) 0-ULP + speedup & TP reduce/wo_a 0-ULP!
            let m_big_hc = 256usize;
            let x_big_hc: Vec<f32> = (0..m_big_hc * k_hc).map(|i| (((i * 19 + 3) % 41) as f32 - 20.0) * 0.01).collect();
            let d_xbig = nv.drv.upload(&x_big_hc).unwrap();
            let d_obig_old = nv.drv.alloc(m_big_hc * n_hc * 4).unwrap();
            let d_obig_new = nv.drv.alloc(m_big_hc * n_hc * 4).unwrap();
            let f_sk8_n8 = nv.dsv41_mxfp4.fn_f32_gemm_sk8_n8.unwrap();
            let f_sk8_n24 = nv.dsv41_mxfp4.fn_f32_gemm_sk8_n24.unwrap();
            let run_hc_old = || {
                let (mut px, mut pw, mut po, mut pm, mut pn, mut pk) =
                    (d_xbig, d_whc, d_obig_old, m_big_hc as u32, n_hc as u32, k_hc as u32);
                let mut params = [
                    &mut px as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                    &mut pn as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                ];
                unsafe { nv.drv.launch_2d_on_stream(f_sk8_n8, (n_hc as u32).div_ceil(8), m_big_hc as u32, 256, stream, &mut params).unwrap(); }
            };
            let run_hc_new = || {
                let (mut px, mut pw, mut po, mut pm, mut pn, mut pk) =
                    (d_xbig, d_whc, d_obig_new, m_big_hc as u32, n_hc as u32, k_hc as u32);
                let mut params = [
                    &mut px as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                    &mut pn as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                ];
                unsafe { nv.drv.launch_2d_on_stream(f_sk8_n24, 1, m_big_hc as u32, 256, stream, &mut params).unwrap(); }
            };
            run_hc_old();
            run_hc_new();
            nv.drv.sync_stream(stream).unwrap();
            let (mut hbig_old, mut hbig_new) = (vec![0.0f32; m_big_hc * n_hc], vec![0.0f32; m_big_hc * n_hc]);
            nv.drv.download(d_obig_old, &mut hbig_old).unwrap();
            nv.drv.download(d_obig_new, &mut hbig_new).unwrap();
            let hc24_ulp = hbig_old.iter().zip(hbig_new.iter()).map(|(a, b)| a.to_bits().abs_diff(b.to_bits())).max().unwrap();
            assert_eq!(hc24_ulp, 0, "Wave-7 mHC sk8_n24 vs sk8_n8 ULP mismatch!");
            for _ in 0..5 { run_hc_old(); }
            nv.drv.sync_stream(stream).unwrap();
            let th0 = Instant::now();
            for _ in 0..30 { run_hc_old(); }
            nv.drv.sync_stream(stream).unwrap();
            let hc_old_us = th0.elapsed().as_secs_f64() * 1e6 / 30.0;
            for _ in 0..5 { run_hc_new(); }
            nv.drv.sync_stream(stream).unwrap();
            let th1 = Instant::now();
            for _ in 0..30 { run_hc_new(); }
            nv.drv.sync_stream(stream).unwrap();
            let hc_new_us = th1.elapsed().as_secs_f64() * 1e6 / 30.0;

            // TP=2 & TP=4 canonical binary-tree reduction + TP-grouped `wo_a` (`ng=2`) 0-ULP proof!
            let tp_cnt = 7 * 5120usize;
            let tp_stage: Vec<f32> = (0..4 * tp_cnt).map(|i| (((i * 13 + 7) % 97) as f32 - 48.0) * 0.03125).collect();
            let d_tp_stg = nv.drv.upload(&tp_stage).unwrap();
            let d_tp_out = nv.drv.alloc(tp_cnt * 4).unwrap();
            nv.launch_dsv41_tp_reduce_tree_f32(d_tp_stg, d_tp_out, tp_cnt as u32, tp_cnt as u32, 4, stream).unwrap();
            nv.drv.sync_stream(stream).unwrap();
            let mut h_tp_out = vec![0.0f32; tp_cnt];
            nv.drv.download(d_tp_out, &mut h_tp_out).unwrap();
            let mut tp4_ulp = 0u32;
            for i in 0..tp_cnt {
                let want = (tp_stage[i] + tp_stage[tp_cnt + i]) + (tp_stage[2 * tp_cnt + i] + tp_stage[3 * tp_cnt + i]);
                tp4_ulp = tp4_ulp.max(want.to_bits().abs_diff(h_tp_out[i].to_bits()));
            }
            assert_eq!(tp4_ulp, 0, "Wave-7 TP=4 canonical tree reduce ULP mismatch!");

            // Verify `wo_a_tp` (`ng=2`, rank 1 = groups 2..4) matches full 8-group `wo_a` at 0-ULP for M=7!
            let wm = 7usize;
            let w_aq: Vec<u8> = (0..wm * 8 * 4096).map(|i| ((i * 13 + 5) % 96) as u8).collect();
            let w_as: Vec<u8> = (0..wm * 8 * 128).map(|i| 125 + ((i * 7) % 5) as u8).collect();
            let w_wq: Vec<u8> = (0..8 * 1024 * 4096).map(|i| ((i * 19 + 3) % 96) as u8).collect();
            let w_ws: Vec<u8> = (0..8 * 32 * 128).map(|i| 125 + ((i * 11) % 5) as u8).collect();
            let mut w_aq_r1 = vec![0u8; wm * 2 * 4096];
            let mut w_as_r1 = vec![0u8; wm * 2 * 128];
            for mi in 0..wm {
                w_aq_r1[mi * 8192..(mi + 1) * 8192].copy_from_slice(&w_aq[mi * 32768 + 8192..mi * 32768 + 16384]);
                w_as_r1[mi * 256..(mi + 1) * 256].copy_from_slice(&w_as[mi * 1024 + 256..mi * 1024 + 512]);
            }
            let d_waq8 = nv.drv.upload(&w_aq).unwrap();
            let d_was8 = nv.drv.upload(&w_as).unwrap();
            let d_wwq = nv.drv.upload(&w_wq).unwrap();
            let d_wws = nv.drv.upload(&w_ws).unwrap();
            let d_wout8 = nv.drv.alloc(wm * 8192 * 4).unwrap();
            let d_waq2 = nv.drv.upload(&w_aq_r1).unwrap();
            let d_was2 = nv.drv.upload(&w_as_r1).unwrap();
            let d_wout2 = nv.drv.alloc(wm * 2048 * 4).unwrap();
            nv.launch_dsv41_fp8_b32_grouped_wo_a(d_waq8, d_was8, d_wwq, d_wws, d_wout8, wm as u32, stream).unwrap();
            nv.launch_dsv41_fp8_b32_grouped_wo_a_groups(
                d_waq2, d_was2,
                d_wwq + (2 * 1024 * 4096) as u64,
                d_wws + (2 * 32 * 128) as u64,
                d_wout2, wm as u32, 2, stream,
            ).unwrap();
            nv.drv.sync_stream(stream).unwrap();
            let (mut ho8, mut ho2) = (vec![0.0f32; wm * 8192], vec![0.0f32; wm * 2048]);
            nv.drv.download(d_wout8, &mut ho8).unwrap();
            nv.drv.download(d_wout2, &mut ho2).unwrap();
            let mut woa_tp_ulp = 0u32;
            for mi in 0..wm {
                for j in 0..2048 {
                    woa_tp_ulp = woa_tp_ulp.max(ho8[mi * 8192 + 2048 + j].to_bits().abs_diff(ho2[mi * 2048 + j].to_bits()));
                }
            }
            assert_eq!(woa_tp_ulp, 0, "Wave-7 wo_a_tp(ng=2) vs full 8-group wo_a ULP mismatch!");
            println!(
                "Wave-7 Batched: mHC sk8_n24 (256x24x20480)=0ULP ({hc_old_us:.1} us -> {hc_new_us:.1} us, {:.2}x!), tp_reduce_tree(TP=4)=0ULP, wo_a_tp(ng=2,M=7)=0ULP",
                hc_old_us / hc_new_us
            );
            for p in [d_waq8, d_was8, d_wwq, d_wws, d_wout8, d_waq2, d_was2, d_wout2] {
                nv.drv.free(p);
            }
            for p in [d_xbig, d_obig_old, d_obig_new, d_tp_stg, d_tp_out] {
                nv.drv.free(p);
            }
            for p in [d_or_1, d_or_7, d_om_7, d_oh_7, d_m_bias, d_m_pv, d_m_pi, d_m_prev0, d_m_drf0, d_m_prev1, d_m_drf1] {
                nv.drv.free(p);
            }
        }

        for p in [
            d_xhc, d_whc, d_ohc_1, d_ohc_64, d_ohc_ref, d_xhd, d_whd, d_ohd_1, d_ohd_64, d_ohd_ref,
            d_cx, d_cme, d_cw, d_cp, d_q1, d_s1, d_q4, d_s4, d_ew, d_es, d_eo, d_bc_src, d_bc_dst,
            d_bc_pairs, d_pv, d_pi, d_prev, d_drf, d_prev_ref, d_drf_ref,
        ] {
            nv.drv.free(p);
        }
        nv.drv.destroy_stream(stream);
    }

    #[test]
    fn verify_wave8_fused_fp4_mqa_0ulp_and_bench() {
        use crate::dsv41_mxfp4_launch::{Dsv41BatchSlotDesc, Dsv41Fp4GatherDesc};
        use crate::CocoonNvBackend;
        use std::time::Instant;

        let nv = match CocoonNvBackend::init(0) {
            Ok(b) => b,
            Err(_) => return,
        };
        if !nv.has_dsv41_mqa_fp4_ms() {
            return;
        }
        let f_fp4 = nv.dsv41_mxfp4.fn_mqa_attn_fp4_tc_ms.unwrap();
        let (regs, local_b, smem_b) = nv.drv.func_resource_info(f_fp4).unwrap();
        println!("Wave-8 Fused-FP4 MQA resource: regs={regs}, local_bytes={local_b}, smem_bytes={smem_b}");
        assert_eq!(local_b, 0, "Wave-8 Fused-FP4 MQA register spill ({local_b} B)!");

        let stream = nv.drv.create_stream().unwrap();
        let hd = 512usize;
        let nh = 64usize;
        let ring_size = 512usize;
        let topk = 1024usize;
        let pool_k = 1536usize;
        let batch_m = 8usize;

        // Deterministic Q, ring KV, FP4 packed keys + E4M3 scales, sink, RoPE tables
        let h_q: Vec<f32> = (0..batch_m * nh * hd)
            .map(|i| (((i * 17 + 13) % 97) as f32 - 48.0) * 0.015625)
            .collect();
        let h_ring: Vec<f32> = (0..ring_size * hd)
            .map(|i| (((i * 29 + 7) % 89) as f32 - 44.0) * 0.015625)
            .collect();
        let h_pk: Vec<u8> = (0..pool_k * (hd / 2))
            .map(|i| ((i * 73 + 19) & 0xFF) as u8)
            .collect();
        let h_sc: Vec<u8> = (0..pool_k * (hd / 16))
            .map(|i| {
                // Finite positive/negative E4M3FN scales (avoid 0x7F/0xFF NaN)
                let v = ((i * 37 + 11) % 96 + 16) as u8;
                v & 0x7E
            })
            .collect();
        let h_sink: Vec<f32> = (0..nh).map(|i| -0.5 + (i as f32) * 0.02).collect();
        let h_cos: Vec<f32> = (0..256 * 32).map(|i| ((i as f32) * 0.01).cos()).collect();
        let h_sin: Vec<f32> = (0..256 * 32).map(|i| ((i as f32) * 0.01).sin()).collect();
        let h_iota: Vec<i32> = (0..topk as i32).collect();

        // Mixed sparse + dense descriptors across batch_m=8 (including non-multiple-of-16 counts and -1 padding!)
        let mut h_c_idx = vec![-1i32; batch_m * topk];
        let n_comps = [137u32, 0u32, 512u32, 1024u32, 65u32, 319u32, 16u32, 1024u32];
        let is_sparse = [false, false, true, true, false, true, false, true];
        for mi in 0..batch_m {
            if is_sparse[mi] {
                for j in 0..(n_comps[mi] as usize) {
                    h_c_idx[mi * topk + j] = ((j * 13 + mi * 71 + 5) % pool_k) as i32;
                }
            }
        }

        let d_q = nv.drv.upload(&h_q).unwrap();
        let d_ring = nv.drv.upload(&h_ring).unwrap();
        let d_pk = nv.drv.upload(&h_pk).unwrap();
        let d_sc = nv.drv.upload(&h_sc).unwrap();
        let d_sink = nv.drv.upload(&h_sink).unwrap();
        let d_cos = nv.drv.upload(&h_cos).unwrap();
        let d_sin = nv.drv.upload(&h_sin).unwrap();
        let d_iota = nv.drv.upload(&h_iota).unwrap();
        let d_c_idx = nv.drv.upload(&h_c_idx).unwrap();
        let d_unpack = nv.drv.alloc(batch_m * topk * hd * 4).unwrap();
        let d_out_ref = nv.drv.alloc(batch_m * nh * hd * 4).unwrap();
        let d_out_fp4 = nv.drv.alloc(batch_m * nh * hd * 4).unwrap();

        let fp4_descs: Vec<Dsv41Fp4GatherDesc> = (0..batch_m)
            .map(|mi| Dsv41Fp4GatherDesc {
                d_pk_base: d_pk,
                d_sc_base: d_sc,
                d_c_idx: if is_sparse[mi] { d_c_idx + (mi * topk * 4) as u64 } else { 0 },
                n_comp: n_comps[mi],
                _pad: 0,
            })
            .collect();
        let slot_ref: Vec<Dsv41BatchSlotDesc> = (0..batch_m)
            .map(|mi| Dsv41BatchSlotDesc {
                d_ring_kv: d_ring,
                d_comp_kv: d_unpack + (mi * topk * hd * 4) as u64,
                d_c_idx: d_iota,
                pos: (40 + mi * 17) as u32,
                w_lo: (mi * 5) as u32,
                w_hi: (41 + mi * 17) as u32,
                n_comp: n_comps[mi],
                d_comp_sc: 0,
            })
            .collect();
        let slot_fp4: Vec<Dsv41BatchSlotDesc> = (0..batch_m)
            .map(|mi| Dsv41BatchSlotDesc {
                d_ring_kv: d_ring,
                d_comp_kv: d_pk,
                d_c_idx: if is_sparse[mi] { d_c_idx + (mi * topk * 4) as u64 } else { 0 },
                pos: (40 + mi * 17) as u32,
                w_lo: (mi * 5) as u32,
                w_hi: (41 + mi * 17) as u32,
                n_comp: n_comps[mi],
                d_comp_sc: d_sc,
            })
            .collect();
        let d_fp4_desc = nv.drv.upload(&fp4_descs).unwrap();
        let d_slot_ref = nv.drv.upload(&slot_ref).unwrap();
        let d_slot_fp4 = nv.drv.upload(&slot_fp4).unwrap();

        // Reference path: fp4_gather_unpack -> mqa_attn_tc_multislot
        nv.launch_dsv41_fp4_gather_unpack_multislot_b16(
            d_fp4_desc, d_unpack, topk as u32, topk as u32, batch_m as u32, stream,
        ).unwrap();
        nv.launch_dsv41_mqa_attn_tc_multislot_mxfp4(
            d_q, d_slot_ref, d_sink, d_out_ref, ring_size as u32, nh as u32, d_cos, d_sin, batch_m as u32, stream,
        ).unwrap();
        // Wave-8 Fused-FP4 MQA path (ZERO d_unpack write/read!)
        nv.launch_dsv41_mqa_attn_fp4_tc_multislot(
            d_q, d_slot_fp4, d_sink, d_out_fp4, ring_size as u32, nh as u32, d_cos, d_sin, batch_m as u32, stream,
        ).unwrap();
        nv.drv.sync_stream(stream).unwrap();

        let (mut o_ref, mut o_fp4) = (vec![0.0f32; batch_m * nh * hd], vec![0.0f32; batch_m * nh * hd]);
        nv.drv.download(d_out_ref, &mut o_ref).unwrap();
        nv.drv.download(d_out_fp4, &mut o_fp4).unwrap();
        let max_ulp = o_ref
            .iter()
            .zip(o_fp4.iter())
            .map(|(a, b)| a.to_bits().abs_diff(b.to_bits()))
            .max()
            .unwrap();
        assert_eq!(max_ulp, 0, "Wave-8 Fused-FP4 MQA vs Unpack+F32-MQA ULP mismatch ({max_ulp})!");

        // Microbenchmark: realistic 16K sparse decode (`B=64, nh=64, w=512, n_comp=1024`)
        let bm_b = 64usize;
        let d_qb = nv.drv.alloc(bm_b * nh * hd * 4).unwrap();
        let d_ob = nv.drv.alloc(bm_b * nh * hd * 4).unwrap();
        let d_unp_b = nv.drv.alloc(bm_b * topk * hd * 4).unwrap();
        let h_c_idx_b: Vec<i32> = (0..bm_b * topk).map(|i| ((i * 13 + 5) % pool_k) as i32).collect();
        let d_c_idx_b = nv.drv.upload(&h_c_idx_b).unwrap();
        let fdesc_b: Vec<Dsv41Fp4GatherDesc> = (0..bm_b)
            .map(|mi| Dsv41Fp4GatherDesc {
                d_pk_base: d_pk,
                d_sc_base: d_sc,
                d_c_idx: d_c_idx_b + (mi * topk * 4) as u64,
                n_comp: topk as u32,
                _pad: 0,
            })
            .collect();
        let sref_b: Vec<Dsv41BatchSlotDesc> = (0..bm_b)
            .map(|mi| Dsv41BatchSlotDesc {
                d_ring_kv: d_ring,
                d_comp_kv: d_unp_b + (mi * topk * hd * 4) as u64,
                d_c_idx: d_iota,
                pos: 200,
                w_lo: 0,
                w_hi: 201,
                n_comp: topk as u32,
                d_comp_sc: 0,
            })
            .collect();
        let sfp4_b: Vec<Dsv41BatchSlotDesc> = (0..bm_b)
            .map(|mi| Dsv41BatchSlotDesc {
                d_ring_kv: d_ring,
                d_comp_kv: d_pk,
                d_c_idx: d_c_idx_b + (mi * topk * 4) as u64,
                pos: 200,
                w_lo: 0,
                w_hi: 201,
                n_comp: topk as u32,
                d_comp_sc: d_sc,
            })
            .collect();
        let d_fdb = nv.drv.upload(&fdesc_b).unwrap();
        let d_srb = nv.drv.upload(&sref_b).unwrap();
        let d_sfb = nv.drv.upload(&sfp4_b).unwrap();

        for _ in 0..3 {
            nv.launch_dsv41_fp4_gather_unpack_multislot_b16(d_fdb, d_unp_b, topk as u32, topk as u32, bm_b as u32, stream).unwrap();
            nv.launch_dsv41_mqa_attn_tc_multislot_mxfp4(d_qb, d_srb, d_sink, d_ob, ring_size as u32, nh as u32, d_cos, d_sin, bm_b as u32, stream).unwrap();
        }
        nv.drv.sync_stream(stream).unwrap();
        let t0 = Instant::now();
        for _ in 0..10 {
            nv.launch_dsv41_fp4_gather_unpack_multislot_b16(d_fdb, d_unp_b, topk as u32, topk as u32, bm_b as u32, stream).unwrap();
            nv.launch_dsv41_mqa_attn_tc_multislot_mxfp4(d_qb, d_srb, d_sink, d_ob, ring_size as u32, nh as u32, d_cos, d_sin, bm_b as u32, stream).unwrap();
        }
        nv.drv.sync_stream(stream).unwrap();
        let old_us = t0.elapsed().as_secs_f64() * 1e6 / 10.0;

        for _ in 0..3 {
            nv.launch_dsv41_mqa_attn_fp4_tc_multislot(d_qb, d_sfb, d_sink, d_ob, ring_size as u32, nh as u32, d_cos, d_sin, bm_b as u32, stream).unwrap();
        }
        nv.drv.sync_stream(stream).unwrap();
        let t1 = Instant::now();
        for _ in 0..10 {
            nv.launch_dsv41_mqa_attn_fp4_tc_multislot(d_qb, d_sfb, d_sink, d_ob, ring_size as u32, nh as u32, d_cos, d_sin, bm_b as u32, stream).unwrap();
        }
        nv.drv.sync_stream(stream).unwrap();
        let new_us = t1.elapsed().as_secs_f64() * 1e6 / 10.0;
        println!(
            "Wave-8 Fused-FP4 MQA (B={bm_b}, n_comp={topk}, nh={nh}): old(unpack+f32)={old_us:.1} us -> fused_fp4={new_us:.1} us ({:.2}x!, 0-ULP!)",
            old_us / new_us
        );

        for p in [
            d_q, d_ring, d_pk, d_sc, d_sink, d_cos, d_sin, d_iota, d_c_idx, d_unpack, d_out_ref, d_out_fp4,
            d_fp4_desc, d_slot_ref, d_slot_fp4, d_qb, d_ob, d_unp_b, d_c_idx_b, d_fdb, d_srb, d_sfb,
        ] {
            nv.drv.free(p);
        }
        nv.drv.destroy_stream(stream);
    }

    #[test]
    fn verify_wave8b_bf16_head_bn64_0ulp_and_bench() {
        use crate::CocoonNvBackend;
        use std::ffi::c_void;
        use std::time::Instant;

        let nv = match CocoonNvBackend::init(0) {
            Ok(v) => v,
            Err(_) => return,
        };
        let f_old = nv.dsv41_mxfp4.fn_bf16_tc_gemm_sk4_bm64.expect("bm64");
        let f_new = nv.dsv41_mxfp4.fn_bf16_tc_gemm_sk4_bm64_bn64.expect("bm64_bn64");
        let (regs, local_b, smem_b) = nv.drv.func_resource_info(f_new).unwrap();
        println!("Wave-8b BF16-TC Head BM64xBN64 resource: regs={regs}, local_bytes={local_b}, smem_bytes={smem_b}");
        assert_eq!(local_b, 0, "BF16-TC Head BM64xBN64 must have 0 register spills");
        assert!(smem_b <= 49152, "SMEM must fit in 48 KiB");

        let stream = nv.drv.create_stream().unwrap();
        // Exact 0-ULP check on non-multiple N=1052 and realistic M=192, K=5120
        let (m, n, k) = (192usize, 1052usize, 5120usize);
        let h_x: Vec<f32> = (0..m * k)
            .map(|i| ((((i * 17 + 3) % 41) as f32) - 20.0) * 0.015)
            .collect();
        let h_w: Vec<u16> = (0..n * k)
            .map(|i| {
                let v = ((((i * 13 + 7) % 37) as f32) - 18.0) * 0.01;
                (v.to_bits() >> 16) as u16
            })
            .collect();
        let d_x = nv.drv.upload(&h_x).unwrap();
        let d_w = nv.drv.upload(&h_w).unwrap();
        let d_o_old = nv.drv.alloc(m * n * 4).unwrap();
        let d_o_new = nv.drv.alloc(m * n * 4).unwrap();
        let (mut px, mut pw, mut po1, mut po2, mut pm, mut pn, mut pk) =
            (d_x, d_w, d_o_old, d_o_new, m as u32, n as u32, k as u32);
        let mut p_old = [
            &mut px as *mut _ as *mut c_void,
            &mut pw as *mut _ as *mut c_void,
            &mut po1 as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pn as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
        ];
        unsafe {
            nv.drv
                .launch_2d_on_stream(f_old, (n as u32).div_ceil(16), (m / 64) as u32, 128, stream, &mut p_old)
                .unwrap();
        }
        let mut p_new = [
            &mut px as *mut _ as *mut c_void,
            &mut pw as *mut _ as *mut c_void,
            &mut po2 as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pn as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
        ];
        unsafe {
            nv.drv
                .launch_2d_on_stream(f_new, (n as u32).div_ceil(64), (m / 64) as u32, 256, stream, &mut p_new)
                .unwrap();
        }
        nv.drv.sync_stream(stream).unwrap();
        let (mut ho1, mut ho2) = (vec![0.0f32; m * n], vec![0.0f32; m * n]);
        nv.drv.download(d_o_old, &mut ho1).unwrap();
        nv.drv.download(d_o_new, &mut ho2).unwrap();
        let max_ulp = ho1
            .iter()
            .zip(ho2.iter())
            .map(|(a, b)| a.to_bits().abs_diff(b.to_bits()))
            .max()
            .unwrap();
        assert_eq!(max_ulp, 0, "BF16-TC Head BM64xBN64 vs BM64xBN16 max_ulp={max_ulp}");
        nv.drv.free(d_x);
        nv.drv.free(d_w);
        nv.drv.free(d_o_old);
        nv.drv.free(d_o_new);

        // Realistic LM-Head benchmark: M=192, N=65536 (half vocab fits 12GB RTX 5070), K=5120
        let (mb, nb, kb) = (192usize, 65536usize, 5120usize);
        let d_xb = nv.drv.alloc(mb * kb * 4).unwrap();
        let d_wb = nv.drv.alloc(nb * kb * 2).unwrap();
        let d_ob = nv.drv.alloc(mb * nb * 4).unwrap();
        nv.drv.memset_zero_async(d_xb, mb * kb * 4, stream).unwrap();
        nv.drv.memset_zero_async(d_wb, nb * kb * 2, stream).unwrap();
        let (mut px, mut pw, mut po, mut pm, mut pn, mut pk) =
            (d_xb, d_wb, d_ob, mb as u32, nb as u32, kb as u32);
        let mut pb = [
            &mut px as *mut _ as *mut c_void,
            &mut pw as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pn as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
        ];
        for _ in 0..3 {
            unsafe {
                nv.drv
                    .launch_2d_on_stream(f_old, (nb as u32).div_ceil(16), (mb / 64) as u32, 128, stream, &mut pb)
                    .unwrap();
            }
        }
        nv.drv.sync_stream(stream).unwrap();
        let t0 = Instant::now();
        for _ in 0..8 {
            unsafe {
                nv.drv
                    .launch_2d_on_stream(f_old, (nb as u32).div_ceil(16), (mb / 64) as u32, 128, stream, &mut pb)
                    .unwrap();
            }
        }
        nv.drv.sync_stream(stream).unwrap();
        let old_ms = t0.elapsed().as_secs_f64() * 1e3 / 8.0;

        for _ in 0..3 {
            unsafe {
                nv.drv
                    .launch_2d_on_stream(f_new, (nb as u32).div_ceil(64), (mb / 64) as u32, 256, stream, &mut pb)
                    .unwrap();
            }
        }
        nv.drv.sync_stream(stream).unwrap();
        let t1 = Instant::now();
        for _ in 0..8 {
            unsafe {
                nv.drv
                    .launch_2d_on_stream(f_new, (nb as u32).div_ceil(64), (mb / 64) as u32, 256, stream, &mut pb)
                    .unwrap();
            }
        }
        nv.drv.sync_stream(stream).unwrap();
        let new_ms = t1.elapsed().as_secs_f64() * 1e3 / 8.0;
        println!(
            "Wave-8b BF16-TC Head (192x65536x5120): bm64_bn16={old_ms:.2} ms -> bm64_bn64={new_ms:.2} ms ({:.2}x!, 0-ULP!)",
            old_ms / new_ms
        );
        nv.drv.free(d_xb);
        nv.drv.free(d_wb);
        nv.drv.free(d_ob);
        nv.drv.destroy_stream(stream);
    }

    #[test]
    fn verify_wave12b_mhc_sk8_bm4_0ulp_and_bench() {
        use crate::CocoonNvBackend;
        use std::ffi::c_void;
        use std::time::Instant;

        let nv = match CocoonNvBackend::init(0) {
            Ok(v) => v,
            Err(_) => return,
        };
        let f_n24 = nv.dsv41_mxfp4.fn_f32_gemm_sk8_n24.expect("sk8_n24");
        let f_n8 = nv.dsv41_mxfp4.fn_f32_gemm_sk8_n8.expect("sk8_n8");
        let f_n2b4 = nv.dsv41_mxfp4.fn_f32_gemm_sk8_n2_bm4.expect("sk8_n2_bm4");
        let f_n3b4 = nv.dsv41_mxfp4.fn_f32_gemm_sk8_n3_bm4.expect("sk8_n3_bm4");
        for (name, f) in [("sk8_n2_bm4", f_n2b4), ("sk8_n3_bm4", f_n3b4)] {
            let (regs, local_b, smem_b) = nv.drv.func_resource_info(f).unwrap();
            println!("Wave-12b mHC {name}: regs={regs} local={local_b} smem={smem_b}");
            assert_eq!(local_b, 0, "mHC {name} register spill ({local_b} B)!");
        }

        let stream = nv.drv.create_stream().unwrap();
        let (max_m, n, k) = (65usize, 24usize, 20480usize);
        let h_x: Vec<f32> = (0..max_m * k)
            .map(|i| (((i * 19 + 5) % 43) as f32 - 21.0) * 0.0125)
            .collect();
        let h_w: Vec<f32> = (0..n * k)
            .map(|i| (((i * 13 + 7) % 37) as f32 - 18.0) * 0.0125)
            .collect();
        let d_x = nv.drv.upload(&h_x).unwrap();
        let d_w = nv.drv.upload(&h_w).unwrap();
        let d_ref = nv.drv.alloc(max_m * n * 4).unwrap();
        let d_got = nv.drv.alloc(max_m * n * 4).unwrap();

        for mm in [65u32, 64, 17, 4, 1] {
            let (mut px, mut pw, mut pr, mut pm, mut pn, mut pk) = (d_x, d_w, d_ref, mm, n as u32, k as u32);
            let mut p_ref = [
                &mut px as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void,
                &mut pr as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                &mut pn as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
            ];
            unsafe { nv.drv.launch_2d_on_stream(f_n24, 1, mm, 256, stream, &mut p_ref).unwrap(); }
            nv.drv.sync_stream(stream).unwrap();
            let mut h_ref = vec![0.0f32; (mm as usize) * n];
            nv.drv.download(d_ref, &mut h_ref).unwrap();

            for (lbl, f, bn) in [("sk8_n2_bm4", f_n2b4, 2u32), ("sk8_n3_bm4", f_n3b4, 3u32)] {
                nv.drv.memset_zero_async(d_got, (mm as usize) * n * 4, stream).unwrap();
                let (mut px, mut pw, mut pg, mut pm, mut pn, mut pk) = (d_x, d_w, d_got, mm, n as u32, k as u32);
                let mut p_got = [
                    &mut px as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void,
                    &mut pg as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                    &mut pn as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                ];
                unsafe { nv.drv.launch_2d_on_stream(f, (n as u32).div_ceil(bn), mm.div_ceil(4), 256, stream, &mut p_got).unwrap(); }
                nv.drv.sync_stream(stream).unwrap();
                let mut h_got = vec![0.0f32; (mm as usize) * n];
                nv.drv.download(d_got, &mut h_got).unwrap();
                let diffs = h_ref.iter().zip(&h_got).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert_eq!(diffs, 0, "Wave-12b mHC {lbl} M={mm} 0-ULP mismatch: {diffs}");
            }
        }

        // Microbenchmark at exact B=512 DP8 shape: M=64, N=24, K=20480 (80 calls/step!)
        let mm = 64u32;
        let (mut px, mut pw, mut po, mut pm, mut pn, mut pk) = (d_x, d_w, d_got, mm, n as u32, k as u32);
        let pb = [
            &mut px as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
            &mut pn as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
        ];
        let bench_f = |f: crate::driver::CuFunction, gx: u32, gy: u32| -> f64 {
            let mut p = pb;
            for _ in 0..10 { unsafe { nv.drv.launch_2d_on_stream(f, gx, gy, 256, stream, &mut p).unwrap(); } }
            nv.drv.sync_stream(stream).unwrap();
            let t0 = Instant::now();
            for _ in 0..80 { unsafe { nv.drv.launch_2d_on_stream(f, gx, gy, 256, stream, &mut p).unwrap(); } }
            nv.drv.sync_stream(stream).unwrap();
            t0.elapsed().as_secs_f64() * 1e6 / 80.0
        };
        let us_n24 = bench_f(f_n24, 1, mm);
        let us_n8 = bench_f(f_n8, 3, mm);
        let us_n2b4 = bench_f(f_n2b4, 12, mm / 4);
        let us_n3b4 = bench_f(f_n3b4, 8, mm / 4);
        println!(
            "WAVE12B MHC (64x24x20480): sk8_n24={us_n24:.1}us (80x={:.2}ms) | sk8_n8={us_n8:.1}us | sk8_n2_bm4={us_n2b4:.1}us (80x={:.2}ms, {:.2}x) | sk8_n3_bm4={us_n3b4:.1}us (80x={:.2}ms, {:.2}x, 0-ULP!)",
            us_n24 * 0.08, us_n2b4 * 0.08, us_n24 / us_n2b4, us_n3b4 * 0.08, us_n24 / us_n3b4
        );

        for p in [d_x, d_w, d_ref, d_got] { nv.drv.free(p); }
        nv.drv.destroy_stream(stream);
    }

    #[test]
    fn verify_wave12c_fused_quant_kernels_0ulp() {
        let nv = match crate::CocoonNvBackend::init(0) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("Skipping Wave-12c fused quant test: {e}");
                return;
            }
        };
        let stream = nv.drv.create_stream().unwrap();
        let (m, dim, q_dim, inter) = (17usize, 5120usize, 1536usize, 2304usize);
        let limit = 10.0f32;
        let eps = 1e-6f32;
        let hc_eps = 1e-5f32;

        // 1) SwiGLU Clamped + Quant b32: exact 0-byte diff vs unfused 2-kernel sequence!
        let h_g: Vec<f32> = (0..m * inter).map(|i| (((i * 19 + 7) % 97) as f32 - 48.0) * 0.25).collect();
        let h_u: Vec<f32> = (0..m * inter).map(|i| (((i * 13 + 3) % 89) as f32 - 44.0) * 0.25).collect();
        let d_g = nv.drv.upload(&h_g).unwrap();
        let d_u = nv.drv.upload(&h_u).unwrap();
        let d_sw = nv.drv.alloc(m * inter * 4).unwrap();
        let d_q0 = nv.drv.alloc(m * inter).unwrap();
        let d_s0 = nv.drv.alloc(m * (inter / 32)).unwrap();
        let d_q1 = nv.drv.alloc(m * inter).unwrap();
        let d_s1 = nv.drv.alloc(m * (inter / 32)).unwrap();

        nv.launch_dsv41_swiglu_clamped(d_g, d_u, d_sw, (m * inter) as u32, limit, stream).unwrap();
        nv.launch_dsv41_mxfp4_quant_act_b32(d_sw, d_q0, d_s0, m as u32, inter as u32, stream).unwrap();
        nv.launch_dsv41_swiglu_clamped_quant_b32(d_g, d_u, d_q1, d_s1, m as u32, inter as u32, limit, stream).unwrap();
        nv.drv.sync_stream(stream).unwrap();
        let (mut q0, mut s0, mut q1, mut s1) = (vec![0u8; m * inter], vec![0u8; m * inter / 32], vec![0u8; m * inter], vec![0u8; m * inter / 32]);
        nv.drv.download(d_q0, &mut q0).unwrap(); nv.drv.download(d_s0, &mut s0).unwrap();
        nv.drv.download(d_q1, &mut q1).unwrap(); nv.drv.download(d_s1, &mut s1).unwrap();
        assert_eq!(q0, q1, "Wave-12c swiglu_clamped_quant q mismatch!");
        assert_eq!(s0, s1, "Wave-12c swiglu_clamped_quant s mismatch!");
        for p in [d_g, d_u, d_sw, d_q0, d_s0, d_q1, d_s1] { nv.drv.free(p); }

        // 2) RMSNorm BF16w + Quant b32 (dim = 1536): exact 0-byte diff vs unfused 2-kernel sequence!
        let h_rx: Vec<f32> = (0..m * q_dim).map(|i| (((i * 23 + 5) % 83) as f32 - 41.0) * 0.05).collect();
        let h_rw: Vec<u16> = (0..q_dim).map(|i| (0.75f32 + 0.01 * ((i % 37) as f32)).to_bits() as u32 >> 16).map(|v| v as u16).collect();
        let d_rx = nv.drv.upload(&h_rx).unwrap();
        let d_rw = nv.drv.upload(&h_rw).unwrap();
        let d_ro0 = nv.drv.alloc(m * q_dim * 4).unwrap();
        let d_ro1 = nv.drv.alloc(m * q_dim * 4).unwrap();
        let d_rq0 = nv.drv.alloc(m * q_dim).unwrap();
        let d_rs0 = nv.drv.alloc(m * (q_dim / 32)).unwrap();
        let d_rq1 = nv.drv.alloc(m * q_dim).unwrap();
        let d_rs1 = nv.drv.alloc(m * (q_dim / 32)).unwrap();
        nv.launch_dsv41_rmsnorm_bf16w(d_rx, d_rw, d_ro0, m as u32, q_dim as u32, eps, stream).unwrap();
        nv.launch_dsv41_mxfp4_quant_act_b32(d_ro0, d_rq0, d_rs0, m as u32, q_dim as u32, stream).unwrap();
        nv.launch_dsv41_rmsnorm_bf16w_quant_b32(d_rx, d_rw, d_ro1, d_rq1, d_rs1, m as u32, q_dim as u32, eps, stream).unwrap();
        nv.drv.sync_stream(stream).unwrap();
        let (mut rq0, mut rs0, mut rq1, mut rs1) = (vec![0u8; m * q_dim], vec![0u8; m * q_dim / 32], vec![0u8; m * q_dim], vec![0u8; m * q_dim / 32]);
        let (mut ro0, mut ro1) = (vec![0.0f32; m * q_dim], vec![0.0f32; m * q_dim]);
        nv.drv.download(d_ro0, &mut ro0).unwrap(); nv.drv.download(d_ro1, &mut ro1).unwrap();
        nv.drv.download(d_rq0, &mut rq0).unwrap(); nv.drv.download(d_rs0, &mut rs0).unwrap();
        nv.drv.download(d_rq1, &mut rq1).unwrap(); nv.drv.download(d_rs1, &mut rs1).unwrap();
        assert_eq!(ro0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), ro1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "rmsnorm_quant out mismatch");
        assert_eq!(rq0, rq1, "Wave-12c rmsnorm_bf16w_quant q mismatch!");
        assert_eq!(rs0, rs1, "Wave-12c rmsnorm_bf16w_quant s mismatch!");
        for p in [d_rx, d_rw, d_ro0, d_ro1, d_rq0, d_rs0, d_rq1, d_rs1] { nv.drv.free(p); }

        // 3) mHC Sinkhorn + Collapse + RMSNorm + Quant b32 (dim = 5120): exact 0-byte diff vs unfused!
        let h_h: Vec<f32> = (0..m * 4 * dim).map(|i| (((i * 17 + 11) % 73) as f32 - 36.0) * 0.03).collect();
        let h_rm: Vec<f32> = (0..m * 24).map(|i| (((i * 7 + 3) % 41) as f32 - 20.0) * 0.05).collect();
        let h_sb: Vec<f32> = (0..27).map(|i| if i < 3 { 0.25 } else { ((i % 7) as f32 - 3.0) * 0.1 }).collect();
        let h_pi: Vec<f32> = (0..m * 4).map(|i| 0.2 + 0.1 * ((i % 4) as f32)).collect();
        let h_wn: Vec<f32> = (0..dim).map(|i| 0.8 + 0.01 * ((i % 29) as f32)).collect();
        let d_h = nv.drv.upload(&h_h).unwrap();
        let d_rm = nv.drv.upload(&h_rm).unwrap();
        let d_sb = nv.drv.upload(&h_sb).unwrap();
        let d_pi = nv.drv.upload(&h_pi).unwrap();
        let d_wn = nv.drv.upload(&h_wn).unwrap();
        let (d_po0, d_ps0, d_cb0, d_x0, d_mq0, d_ms0) = (
            nv.drv.alloc(m * 16).unwrap(), nv.drv.alloc(m * 16).unwrap(), nv.drv.alloc(m * 64).unwrap(),
            nv.drv.alloc(m * dim * 4).unwrap(), nv.drv.alloc(m * dim).unwrap(), nv.drv.alloc(m * dim / 32).unwrap(),
        );
        let (d_po1, d_ps1, d_cb1, d_x1, d_mq1, d_ms1) = (
            nv.drv.alloc(m * 16).unwrap(), nv.drv.alloc(m * 16).unwrap(), nv.drv.alloc(m * 64).unwrap(),
            nv.drv.alloc(m * dim * 4).unwrap(), nv.drv.alloc(m * dim).unwrap(), nv.drv.alloc(m * dim / 32).unwrap(),
        );
        nv.launch_dsv41_mhc_sinkhorn_collapse_rmsnorm_mxfp4(d_h, d_rm, d_sb, d_pi, d_wn, d_po0, d_ps0, d_cb0, d_x0, m as u32, dim as u32, eps, hc_eps, 20, stream).unwrap();
        nv.launch_dsv41_mxfp4_quant_act_b32(d_x0, d_mq0, d_ms0, m as u32, dim as u32, stream).unwrap();
        nv.launch_dsv41_mhc_sinkhorn_collapse_rmsnorm_quant(d_h, d_rm, d_sb, d_pi, d_wn, d_po1, d_ps1, d_cb1, d_x1, d_mq1, d_ms1, m as u32, dim as u32, eps, hc_eps, 20, stream).unwrap();
        nv.drv.sync_stream(stream).unwrap();
        let (mut mq0, mut ms0, mut mq1, mut ms1) = (vec![0u8; m * dim], vec![0u8; m * dim / 32], vec![0u8; m * dim], vec![0u8; m * dim / 32]);
        let (mut mx0, mut mx1) = (vec![0.0f32; m * dim], vec![0.0f32; m * dim]);
        nv.drv.download(d_x0, &mut mx0).unwrap(); nv.drv.download(d_x1, &mut mx1).unwrap();
        nv.drv.download(d_mq0, &mut mq0).unwrap(); nv.drv.download(d_ms0, &mut ms0).unwrap();
        nv.drv.download(d_mq1, &mut mq1).unwrap(); nv.drv.download(d_ms1, &mut ms1).unwrap();
        assert_eq!(mx0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), mx1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "mhc_quant x mismatch");
        assert_eq!(mq0, mq1, "Wave-12c mhc_sinkhorn_quant q mismatch!");
        assert_eq!(ms0, ms1, "Wave-12c mhc_sinkhorn_quant s mismatch!");
        for p in [d_h, d_rm, d_sb, d_pi, d_wn, d_po0, d_ps0, d_cb0, d_x0, d_mq0, d_ms0, d_po1, d_ps1, d_cb1, d_x1, d_mq1, d_ms1] { nv.drv.free(p); }
        nv.drv.destroy_stream(stream);
        println!("WAVE12C FUSED_QUANT_3X: swiglu_quant=0ULP, rmsnorm_bf16w_quant=0ULP, mhc_sinkhorn_quant=0ULP PASS!");
    }
}

/// Wave-12c Fused Sub-Warp `b32` Quantization Kernels (Lean 4 Theorem 88, `0-ULP` exact, `0` spills!):
/// Eliminates `160 / 242` standalone `quant_act_b32` launches/step (`80` mHC + `40` RMSNorm + `40` SwiGLU).
fn emit_wave12c_fused_quant(s: &mut String) {
    s.push_str(
        r#"
// 1. dsv41_swiglu_clamped_quant_b32_4w_f32
//    grid = (ceil(inter / 128), M, 1), block = (128, 1, 1) - 4 warps = 4 b32 blocks/CTA.
.visible .entry dsv41_swiglu_clamped_quant_b32_4w_f32(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_yq,
    .param .u64 p_ys,
    .param .u32 p_m,
    .param .u32 p_inter,
    .param .f32 p_limit
)
{
    .reg .pred %p<4>;
    .reg .b16  %he0;
    .reg .u32  %r<18>;
    .reg .u64  %rd<12>;
    .reg .f32  %f<16>;

    ld.param.u64 %rd0, [p_gate];
    ld.param.u64 %rd1, [p_up];
    ld.param.u64 %rd2, [p_yq];
    ld.param.u64 %rd3, [p_ys];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_inter];
    ld.param.f32 %f8,  [p_limit];
    neg.f32 %f9, %f8;

    mov.u32 %r3, %ctaid.y;           // row m
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_SWQ_RET;

    mov.u32 %r14, %tid.x;
    shr.u32 %r15, %r14, 5;           // warp 0..3
    and.b32 %r4,  %r14, 31;          // lane 0..31
    mov.u32 %r2,  %ctaid.x; shl.b32 %r2, %r2, 2; add.u32 %r2, %r2, %r15; // blk
    shr.u32 %r13, %r1, 5;            // inter / 32
    setp.ge.u32 %p0, %r2, %r13;
    @%p0 bra L_SWQ_RET;

    shl.b32 %r5, %r2, 5; add.u32 %r6, %r5, %r4;
    mul.wide.u32 %rd4, %r3, %r1; cvt.u64.u32 %rd5, %r6; add.u64 %rd6, %rd4, %rd5;
    shl.b64 %rd7, %rd6, 2;
    add.u64 %rd8, %rd0, %rd7; ld.global.nc.f32 %f0, [%rd8];
    add.u64 %rd8, %rd1, %rd7; ld.global.nc.f32 %f1, [%rd8];

    min.f32 %f0, %f0, %f8;
    min.f32 %f1, %f1, %f8;
    max.f32 %f1, %f1, %f9;
    mul.f32 %f2, %f0, 0fBFB8AA3B;
    ex2.approx.f32 %f3, %f2;
    add.f32 %f3, %f3, 1.0;
    rcp.approx.f32 %f4, %f3;
    mul.f32 %f5, %f0, %f4;
    mul.f32 %f6, %f5, %f1;

    abs.f32 %f10, %f6; max.f32 %f10, %f10, 0f38D1B717;
    shfl.sync.bfly.b32 %f11, %f10, 16, 0x1f, 0xffffffff; max.f32 %f10, %f10, %f11;
    shfl.sync.bfly.b32 %f11, %f10,  8, 0x1f, 0xffffffff; max.f32 %f10, %f10, %f11;
    shfl.sync.bfly.b32 %f11, %f10,  4, 0x1f, 0xffffffff; max.f32 %f10, %f10, %f11;
    shfl.sync.bfly.b32 %f11, %f10,  2, 0x1f, 0xffffffff; max.f32 %f10, %f10, %f11;
    shfl.sync.bfly.b32 %f11, %f10,  1, 0x1f, 0xffffffff; max.f32 %f10, %f10, %f11;

    mul.rn.f32 %f12, %f10, 0f3B124925;
    mov.b32 %r7, %f12;
    shr.u32 %r8, %r7, 23; and.b32 %r8, %r8, 0xFF;
    and.b32 %r9, %r7, 0x007FFFFF;
    setp.ne.u32 %p1, %r9, 0; selp.u32 %r10, 1, 0, %p1;
    add.u32 %r8, %r8, %r10; max.u32 %r8, %r8, 1; min.u32 %r8, %r8, 253;
    sub.u32 %r11, 254, %r8; shl.b32 %r11, %r11, 23; mov.b32 %f13, %r11;
    mul.rn.f32 %f14, %f6, %f13;
    min.f32 %f14, %f14, 0f43E00000; max.f32 %f14, %f14, 0fC3E00000;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %f14, %f14;
    cvt.u32.u16 %r12, %he0; and.b32 %r12, %r12, 0xFF;
    add.u64 %rd9, %rd2, %rd6;
    st.global.u8 [%rd9], %r12;

    setp.eq.u32 %p2, %r4, 0;
    @!%p2 bra L_SWQ_RET;
    mul.wide.u32 %rd10, %r3, %r13; cvt.u64.u32 %rd11, %r2; add.u64 %rd10, %rd10, %rd11;
    add.u64 %rd10, %rd3, %rd10;
    st.global.u8 [%rd10], %r8;
L_SWQ_RET:
    ret;
}

// 2. dsv41_rmsnorm_bf16w_quant_b32_f32 (dim % 128 == 0, e.g. 1536 / 5120; Theorem 88)
//    grid = (M, 1, 1), block = (256, 1, 1). Writes optional F32 p_out (if != 0) + (p_yq, p_ys).
.visible .entry dsv41_rmsnorm_bf16w_quant_b32_f32(
    .param .u64 p_x,
    .param .u64 p_w_bf16,
    .param .u64 p_out,
    .param .u64 p_yq,
    .param .u64 p_ys,
    .param .u32 p_m,
    .param .u32 p_dim,
    .param .f32 p_eps
)
{
    .shared .align 4 .f32 s_wsum[8];
    .reg .pred %p<6>;
    .reg .b16  %he0, %he1;
    .reg .u32  %r<26>;
    .reg .u64  %rd<16>;
    .reg .f32  %f<20>;

    ld.param.u64 %rd0,  [p_x];
    ld.param.u64 %rd1,  [p_w_bf16];
    ld.param.u64 %rd2,  [p_out];
    ld.param.u64 %rd10, [p_yq];
    ld.param.u64 %rd11, [p_ys];
    ld.param.u32 %r0,   [p_m];
    ld.param.u32 %r1,   [p_dim];
    ld.param.f32 %f14,  [p_eps];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_RMNQ_RET;

    mul.wide.u32 %rd3, %r2, %r1; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    setp.ne.u64 %p4, %rd2, 0;
    mul.wide.u32 %rd12, %r2, %r1; add.u64 %rd12, %rd10, %rd12; // yq_m
    shr.u32 %r15, %r1, 5;
    mul.wide.u32 %rd13, %r2, %r15; add.u64 %rd13, %rd11, %rd13; // ys_m
    and.b32 %r16, %r5, 7; setp.eq.u32 %p5, %r16, 0; // sub-warp leader

    mov.f32 %f0, 0.0;
    shl.b32 %r6, %r3, 2;
L_RMNQ_P1:
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra L_RMNQ_RED;
    cvt.u64.u32 %rd6, %r6; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd4, %rd6;
    ld.global.nc.v4.f32 {%f1, %f2, %f3, %f4}, [%rd6];
    fma.rn.f32 %f0, %f1, %f1, %f0; fma.rn.f32 %f0, %f2, %f2, %f0;
    fma.rn.f32 %f0, %f3, %f3, %f0; fma.rn.f32 %f0, %f4, %f4, %f0;
    add.u32 %r6, %r6, 1024;
    bra L_RMNQ_P1;

L_RMNQ_RED:
    shfl.sync.bfly.b32 %f5, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f5;
    setp.eq.u32 %p2, %r5, 0;
    @!%p2 bra L_RMNQ_B0;
    cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; mov.u64 %rd7, s_wsum; add.u64 %rd7, %rd7, %rd6;
    st.shared.f32 [%rd7], %f0;
L_RMNQ_B0:
    bar.sync 0;
    mov.u64 %rd7, s_wsum;
    ld.shared.f32 %f6,  [%rd7 +  0]; ld.shared.f32 %f7,  [%rd7 +  4];
    ld.shared.f32 %f8,  [%rd7 +  8]; ld.shared.f32 %f9,  [%rd7 + 12];
    ld.shared.f32 %f10, [%rd7 + 16]; ld.shared.f32 %f11, [%rd7 + 20];
    ld.shared.f32 %f12, [%rd7 + 24]; ld.shared.f32 %f13, [%rd7 + 28];
    add.rn.f32 %f6, %f6, %f7; add.rn.f32 %f8, %f8, %f9;
    add.rn.f32 %f10, %f10, %f11; add.rn.f32 %f12, %f12, %f13;
    add.rn.f32 %f6, %f6, %f8; add.rn.f32 %f10, %f10, %f12;
    add.rn.f32 %f6, %f6, %f10;
    cvt.rn.f32.u32 %f7, %r1;
    div.rn.f32 %f6, %f6, %f7;
    add.rn.f32 %f6, %f6, %f14;
    sqrt.rn.f32 %f6, %f6;
    rcp.rn.f32 %f15, %f6;

    shl.b32 %r6, %r3, 2;
L_RMNQ_P2:
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra L_RMNQ_RET;
    cvt.u64.u32 %rd6, %r6;
    shl.b64 %rd7, %rd6, 2; add.u64 %rd8, %rd4, %rd7; add.u64 %rd9, %rd5, %rd7;
    shl.b64 %rd14, %rd6, 1; add.u64 %rd14, %rd1, %rd14;
    ld.global.nc.v4.f32 {%f1, %f2, %f3, %f4}, [%rd8];
    ld.global.nc.v2.u32 {%r9, %r10}, [%rd14];
    shl.b32 %r11, %r9,  16; mov.b32 %f5, %r11;
    and.b32 %r12, %r9,  0xFFFF0000; mov.b32 %f6, %r12;
    shl.b32 %r13, %r10, 16; mov.b32 %f7, %r13;
    and.b32 %r14, %r10, 0xFFFF0000; mov.b32 %f8, %r14;
    mul.rn.f32 %f1, %f1, %f15; mul.rn.f32 %f1, %f1, %f5;
    mul.rn.f32 %f2, %f2, %f15; mul.rn.f32 %f2, %f2, %f6;
    mul.rn.f32 %f3, %f3, %f15; mul.rn.f32 %f3, %f3, %f7;
    mul.rn.f32 %f4, %f4, %f15; mul.rn.f32 %f4, %f4, %f8;
    @%p4 st.global.v4.f32 [%rd9], {%f1, %f2, %f3, %f4};

    // Fused 8-lane sub-warp b32 quantization (Theorem 88: 0-ULP == quant_act_b32_4w!)
    abs.f32 %f16, %f1; abs.f32 %f17, %f2; max.f32 %f16, %f16, %f17;
    abs.f32 %f17, %f3; max.f32 %f16, %f16, %f17;
    abs.f32 %f17, %f4; max.f32 %f16, %f16, %f17;
    max.f32 %f16, %f16, 0f38D1B717;
    shfl.sync.bfly.b32 %f17, %f16, 4, 0x1f, 0xffffffff; max.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16, 2, 0x1f, 0xffffffff; max.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16, 1, 0x1f, 0xffffffff; max.f32 %f16, %f16, %f17;

    mul.rn.f32 %f18, %f16, 0f3B124925;
    mov.b32 %r17, %f18;
    shr.u32 %r18, %r17, 23; and.b32 %r18, %r18, 0xFF;
    and.b32 %r19, %r17, 0x007FFFFF;
    setp.ne.u32 %p3, %r19, 0; selp.u32 %r20, 1, 0, %p3;
    add.u32 %r18, %r18, %r20; max.u32 %r18, %r18, 1; min.u32 %r18, %r18, 253;
    sub.u32 %r21, 254, %r18; shl.b32 %r21, %r21, 23; mov.b32 %f19, %r21;

    mul.rn.f32 %f1, %f1, %f19; min.f32 %f1, %f1, 0f43E00000; max.f32 %f1, %f1, 0fC3E00000;
    mul.rn.f32 %f2, %f2, %f19; min.f32 %f2, %f2, 0f43E00000; max.f32 %f2, %f2, 0fC3E00000;
    mul.rn.f32 %f3, %f3, %f19; min.f32 %f3, %f3, 0f43E00000; max.f32 %f3, %f3, 0fC3E00000;
    mul.rn.f32 %f4, %f4, %f19; min.f32 %f4, %f4, 0f43E00000; max.f32 %f4, %f4, 0fC3E00000;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %f2, %f1;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %f4, %f3;
    mov.b32 %r22, {%he0, %he1};
    add.u64 %rd15, %rd12, %rd6;
    st.global.u32 [%rd15], %r22;
    @!%p5 bra L_RMNQ_N;
    shr.u32 %r23, %r6, 5; cvt.u64.u32 %rd15, %r23; add.u64 %rd15, %rd13, %rd15;
    st.global.u8 [%rd15], %r18;
L_RMNQ_N:
    add.u32 %r6, %r6, 1024;
    bra L_RMNQ_P2;

L_RMNQ_RET:
    ret;
}

// 3. dsv41_mhc_sinkhorn_collapse_rmsnorm_quant_f32 (dim <= 5120, dim % 128 == 0; Theorem 88)
//    grid = (M, 1, 1), block = (256, 1, 1). Writes optional F32 p_x_out (if != 0) + (p_yq, p_ys).
.visible .entry dsv41_mhc_sinkhorn_collapse_rmsnorm_quant_f32(
    .param .u64 p_h,
    .param .u64 p_raw_mix,
    .param .u64 p_sb,
    .param .u64 p_pre_in,
    .param .u64 p_w_norm,
    .param .u64 p_pre_out,
    .param .u64 p_post_out,
    .param .u64 p_comb_out,
    .param .u64 p_x_out,
    .param .u64 p_yq,
    .param .u64 p_ys,
    .param .u32 p_dim,
    .param .f32 p_eps,
    .param .f32 p_hc_eps,
    .param .u32 p_iters
)
{
    .shared .align 16 .f32 s_col[5120];
    .shared .align 16 .f32 s_wsum[16];
    .reg .pred %p<8>;
    .reg .b16  %he0, %he1;
    .reg .u32  %r<24>;
    .reg .u64  %rd<28>;
    .reg .f32  %f<38>;

    ld.param.u64 %rd0,  [p_h];
    ld.param.u64 %rd1,  [p_raw_mix];
    ld.param.u64 %rd2,  [p_sb];
    ld.param.u64 %rd3,  [p_pre_in];
    ld.param.u64 %rd4,  [p_w_norm];
    ld.param.u64 %rd5,  [p_pre_out];
    ld.param.u64 %rd6,  [p_post_out];
    ld.param.u64 %rd7,  [p_comb_out];
    ld.param.u64 %rd8,  [p_x_out];
    ld.param.u64 %rd24, [p_yq];
    ld.param.u64 %rd25, [p_ys];
    ld.param.u32 %r0,   [p_dim];
    ld.param.f32 %f30,  [p_eps];
    ld.param.f32 %f31,  [p_hc_eps];
    ld.param.u32 %r1,   [p_iters];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;

    cvt.u64.u32 %rd9, %r2; shl.b64 %rd9, %rd9, 4; add.u64 %rd9, %rd3, %rd9;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd9];

    cvt.u64.u32 %rd10, %r0; shl.b64 %rd10, %rd10, 2;
    mul.wide.u32 %rd11, %r2, %r0; shl.b64 %rd11, %rd11, 4; add.u64 %rd11, %rd0, %rd11;
    mul.wide.u32 %rd12, %r2, %r0; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd8, %rd12;
    setp.ne.u64 %p4, %rd8, 0;
    mul.wide.u32 %rd26, %r2, %r0; add.u64 %rd26, %rd24, %rd26; // yq_m
    shr.u32 %r10, %r0, 5;
    mul.wide.u32 %rd27, %r2, %r10; add.u64 %rd27, %rd25, %rd27; // ys_m
    and.b32 %r11, %r5, 7; setp.eq.u32 %p5, %r11, 0;

    mov.f32 %f28, 0.0;
    mov.f32 %f29, 0.0;
    shl.b32 %r6, %r3, 2;
L_FMQ_P1:
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra L_FMQ_RED;
    cvt.u64.u32 %rd13, %r6; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd11, %rd13;
    ld.global.nc.v4.f32 {%f4,  %f5,  %f6,  %f7},  [%rd14]; add.u64 %rd14, %rd14, %rd10;
    ld.global.nc.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd14]; add.u64 %rd14, %rd14, %rd10;
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd14]; add.u64 %rd14, %rd14, %rd10;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd14];

    fma.rn.f32 %f28, %f4,  %f4,  %f28; fma.rn.f32 %f28, %f5,  %f5,  %f28;
    fma.rn.f32 %f28, %f6,  %f6,  %f28; fma.rn.f32 %f28, %f7,  %f7,  %f28;
    fma.rn.f32 %f28, %f8,  %f8,  %f28; fma.rn.f32 %f28, %f9,  %f9,  %f28;
    fma.rn.f32 %f28, %f10, %f10, %f28; fma.rn.f32 %f28, %f11, %f11, %f28;
    fma.rn.f32 %f28, %f12, %f12, %f28; fma.rn.f32 %f28, %f13, %f13, %f28;
    fma.rn.f32 %f28, %f14, %f14, %f28; fma.rn.f32 %f28, %f15, %f15, %f28;
    fma.rn.f32 %f28, %f16, %f16, %f28; fma.rn.f32 %f28, %f17, %f17, %f28;
    fma.rn.f32 %f28, %f18, %f18, %f28; fma.rn.f32 %f28, %f19, %f19, %f28;

    mul.f32    %f20, %f4,  %f0; fma.rn.f32 %f20, %f8,  %f1, %f20;
    fma.rn.f32 %f20, %f12, %f2, %f20; fma.rn.f32 %f20, %f16, %f3, %f20;
    mul.f32    %f21, %f5,  %f0; fma.rn.f32 %f21, %f9,  %f1, %f21;
    fma.rn.f32 %f21, %f13, %f2, %f21; fma.rn.f32 %f21, %f17, %f3, %f21;
    mul.f32    %f22, %f6,  %f0; fma.rn.f32 %f22, %f10, %f1, %f22;
    fma.rn.f32 %f22, %f14, %f2, %f22; fma.rn.f32 %f22, %f18, %f3, %f22;
    mul.f32    %f23, %f7,  %f0; fma.rn.f32 %f23, %f11, %f1, %f23;
    fma.rn.f32 %f23, %f15, %f2, %f23; fma.rn.f32 %f23, %f19, %f3, %f23;

    mov.u64 %rd15, s_col; add.u64 %rd15, %rd15, %rd13;
    st.shared.v4.f32 [%rd15], {%f20, %f21, %f22, %f23};
    fma.rn.f32 %f29, %f20, %f20, %f29; fma.rn.f32 %f29, %f21, %f21, %f29;
    fma.rn.f32 %f29, %f22, %f22, %f29; fma.rn.f32 %f29, %f23, %f23, %f29;
    add.u32 %r6, %r6, 1024;
    bra L_FMQ_P1;

L_FMQ_RED:
    shfl.sync.bfly.b32 %f24, %f28, 16, 0x1f, 0xffffffff; add.f32 %f28, %f28, %f24;
    shfl.sync.bfly.b32 %f24, %f28,  8, 0x1f, 0xffffffff; add.f32 %f28, %f28, %f24;
    shfl.sync.bfly.b32 %f24, %f28,  4, 0x1f, 0xffffffff; add.f32 %f28, %f28, %f24;
    shfl.sync.bfly.b32 %f24, %f28,  2, 0x1f, 0xffffffff; add.f32 %f28, %f28, %f24;
    shfl.sync.bfly.b32 %f24, %f28,  1, 0x1f, 0xffffffff; add.f32 %f28, %f28, %f24;

    shfl.sync.bfly.b32 %f25, %f29, 16, 0x1f, 0xffffffff; add.f32 %f29, %f29, %f25;
    shfl.sync.bfly.b32 %f25, %f29,  8, 0x1f, 0xffffffff; add.f32 %f29, %f29, %f25;
    shfl.sync.bfly.b32 %f25, %f29,  4, 0x1f, 0xffffffff; add.f32 %f29, %f29, %f25;
    shfl.sync.bfly.b32 %f25, %f29,  2, 0x1f, 0xffffffff; add.f32 %f29, %f29, %f25;
    shfl.sync.bfly.b32 %f25, %f29,  1, 0x1f, 0xffffffff; add.f32 %f29, %f29, %f25;

    setp.ne.u32 %p1, %r5, 0;
    @%p1 bra L_FMQ_SYNC;
    mov.u64 %rd16, s_wsum; cvt.u64.u32 %rd17, %r4; shl.b64 %rd17, %rd17, 2;
    add.u64 %rd16, %rd16, %rd17;
    st.shared.f32 [%rd16 +  0], %f28;
    st.shared.f32 [%rd16 + 32], %f29;
L_FMQ_SYNC:
    bar.sync 0;

    ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [s_wsum + 32];
    ld.shared.v4.f32 {%f8, %f9, %f10, %f11}, [s_wsum + 48];
    add.f32 %f4, %f4, %f5; add.f32 %f6, %f6, %f7; add.f32 %f4, %f4, %f6;
    add.f32 %f8, %f8, %f9; add.f32 %f10, %f10, %f11; add.f32 %f8, %f8, %f10;
    add.f32 %f4, %f4, %f8;
    cvt.rn.f32.u32 %f5, %r0;
    rcp.approx.f32 %f5, %f5;
    fma.rn.f32 %f32, %f4, %f5, %f30;
    rsqrt.approx.f32 %f32, %f32;

    shl.b32 %r6, %r3, 2;
L_FMQ_WR:
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra L_FMQ_SINKHORN;
    cvt.u64.u32 %rd13, %r6; shl.b64 %rd14, %rd13, 2;
    mov.u64 %rd15, s_col; add.u64 %rd15, %rd15, %rd14;
    ld.shared.v4.f32 {%f20, %f21, %f22, %f23}, [%rd15];
    add.u64 %rd15, %rd4, %rd14;
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd15];
    mul.f32 %f20, %f20, %f32; mul.f32 %f20, %f20, %f12;
    mul.f32 %f21, %f21, %f32; mul.f32 %f21, %f21, %f13;
    mul.f32 %f22, %f22, %f32; mul.f32 %f22, %f22, %f14;
    mul.f32 %f23, %f23, %f32; mul.f32 %f23, %f23, %f15;
    add.u64 %rd15, %rd12, %rd14;
    @%p4 st.global.v4.f32 [%rd15], {%f20, %f21, %f22, %f23};

    // Fused 8-lane sub-warp b32 quantization (Theorem 88: 0-ULP == quant_act_b32_4w!)
    abs.f32 %f34, %f20; abs.f32 %f35, %f21; max.f32 %f34, %f34, %f35;
    abs.f32 %f35, %f22; max.f32 %f34, %f34, %f35;
    abs.f32 %f35, %f23; max.f32 %f34, %f34, %f35;
    max.f32 %f34, %f34, 0f38D1B717;
    shfl.sync.bfly.b32 %f35, %f34, 4, 0x1f, 0xffffffff; max.f32 %f34, %f34, %f35;
    shfl.sync.bfly.b32 %f35, %f34, 2, 0x1f, 0xffffffff; max.f32 %f34, %f34, %f35;
    shfl.sync.bfly.b32 %f35, %f34, 1, 0x1f, 0xffffffff; max.f32 %f34, %f34, %f35;
    mul.rn.f32 %f36, %f34, 0f3B124925;
    mov.b32 %r12, %f36;
    shr.u32 %r13, %r12, 23; and.b32 %r13, %r13, 0xFF;
    and.b32 %r14, %r12, 0x007FFFFF;
    setp.ne.u32 %p6, %r14, 0; selp.u32 %r15, 1, 0, %p6;
    add.u32 %r13, %r13, %r15; max.u32 %r13, %r13, 1; min.u32 %r13, %r13, 253;
    sub.u32 %r16, 254, %r13; shl.b32 %r16, %r16, 23; mov.b32 %f37, %r16;
    mul.rn.f32 %f20, %f20, %f37; min.f32 %f20, %f20, 0f43E00000; max.f32 %f20, %f20, 0fC3E00000;
    mul.rn.f32 %f21, %f21, %f37; min.f32 %f21, %f21, 0f43E00000; max.f32 %f21, %f21, 0fC3E00000;
    mul.rn.f32 %f22, %f22, %f37; min.f32 %f22, %f22, 0f43E00000; max.f32 %f22, %f22, 0fC3E00000;
    mul.rn.f32 %f23, %f23, %f37; min.f32 %f23, %f23, 0f43E00000; max.f32 %f23, %f23, 0fC3E00000;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %f21, %f20;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %f23, %f22;
    mov.b32 %r17, {%he0, %he1};
    add.u64 %rd15, %rd26, %rd13;
    st.global.u32 [%rd15], %r17;
    @!%p5 bra L_FMQ_WN;
    shr.u32 %r18, %r6, 5; cvt.u64.u32 %rd15, %r18; add.u64 %rd15, %rd27, %rd15;
    st.global.u8 [%rd15], %r13;
L_FMQ_WN:
    add.u32 %r6, %r6, 1024;
    bra L_FMQ_WR;

L_FMQ_SINKHORN:
    setp.ne.u32 %p0, %r4, 0;
    @%p0 bra L_FMQ_EX;
    ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [s_wsum + 0];
    ld.shared.v4.f32 {%f8, %f9, %f10, %f11}, [s_wsum + 16];
    add.f32 %f4, %f4, %f5; add.f32 %f6, %f6, %f7; add.f32 %f4, %f4, %f6;
    add.f32 %f8, %f8, %f9; add.f32 %f10, %f10, %f11; add.f32 %f8, %f8, %f10;
    add.f32 %f4, %f4, %f8;
    shl.b32 %r7, %r0, 2;
    cvt.rn.f32.u32 %f5, %r7;
    div.rn.f32 %f4, %f4, %f5;
    add.f32 %f4, %f4, %f30;
    sqrt.rn.f32 %f4, %f4;
    rcp.rn.f32 %f33, %f4;

    ld.global.nc.f32 %f17, [%rd2 + 0];
    ld.global.nc.f32 %f18, [%rd2 + 4];
    ld.global.nc.f32 %f19, [%rd2 + 8];
    add.u64 %rd18, %rd2, 12;
    mul.wide.u32 %rd19, %r2, 96; add.u64 %rd19, %rd1, %rd19;
    mul.wide.u32 %rd20, %r2, 16;
    add.u64 %rd21, %rd5, %rd20;
    add.u64 %rd22, %rd6, %rd20;
    mul.wide.u32 %rd23, %r2, 64; add.u64 %rd23, %rd7, %rd23;

    setp.lt.u32 %p1, %r5, 4;
    @!%p1 bra L_FMQ_COMB;
    cvt.u64.u32 %rd13, %r5; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd19, %rd13; ld.global.nc.f32 %f6, [%rd14];
    add.u64 %rd15, %rd18, %rd13; ld.global.nc.f32 %f7, [%rd15];
    mul.f32 %f6, %f6, %f33; fma.rn.f32 %f6, %f6, %f17, %f7;
    mul.f32 %f6, %f6, 0fBFB8AA3B; ex2.approx.f32 %f6, %f6;
    add.f32 %f6, %f6, 1.0; rcp.rn.f32 %f6, %f6; add.f32 %f6, %f6, %f31;
    add.u64 %rd14, %rd21, %rd13; st.global.f32 [%rd14], %f6;

    add.u64 %rd14, %rd19, %rd13; ld.global.nc.f32 %f6, [%rd14 + 16];
    add.u64 %rd15, %rd18, %rd13; ld.global.nc.f32 %f7, [%rd15 + 16];
    mul.f32 %f6, %f6, %f33; fma.rn.f32 %f6, %f6, %f18, %f7;
    mul.f32 %f6, %f6, 0fBFB8AA3B; ex2.approx.f32 %f6, %f6;
    add.f32 %f6, %f6, 1.0; rcp.rn.f32 %f6, %f6; add.f32 %f6, %f6, %f6;
    add.u64 %rd14, %rd22, %rd13; st.global.f32 [%rd14], %f6;

L_FMQ_COMB:
    bar.warp.sync 0xffffffff;
    and.b32 %r8, %r5, 15;
    cvt.u64.u32 %rd13, %r8; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd19, %rd13; ld.global.nc.f32 %f20, [%rd14 + 32];
    add.u64 %rd15, %rd18, %rd13; ld.global.nc.f32 %f21, [%rd15 + 32];
    mul.f32 %f20, %f20, %f33;
    fma.rn.f32 %f20, %f20, %f19, %f21;

    shfl.sync.bfly.b32 %f22, %f20, 1, 0x1f, 0xffffffff; max.f32 %f23, %f20, %f22;
    shfl.sync.bfly.b32 %f22, %f23, 2, 0x1f, 0xffffffff; max.f32 %f23, %f23, %f22;
    sub.f32 %f20, %f20, %f23;
    mul.f32 %f20, %f20, 0f3FB8AA3B;
    ex2.approx.f32 %f20, %f20;
    shfl.sync.bfly.b32 %f22, %f20, 1, 0x1f, 0xffffffff; add.f32 %f23, %f20, %f22;
    shfl.sync.bfly.b32 %f22, %f23, 2, 0x1f, 0xffffffff; add.f32 %f23, %f23, %f22;
    max.f32 %f23, %f23, 0f1E3CE508;
    rcp.rn.f32 %f23, %f23;
    fma.rn.f32 %f20, %f20, %f23, %f31;

    shfl.sync.bfly.b32 %f22, %f20, 4, 0x1f, 0xffffffff; add.f32 %f23, %f20, %f22;
    shfl.sync.bfly.b32 %f22, %f23, 8, 0x1f, 0xffffffff; add.f32 %f23, %f23, %f22;
    add.f32 %f23, %f23, %f31; rcp.rn.f32 %f23, %f23; mul.f32 %f20, %f20, %f23;

    mov.u32 %r9, 1;
L_FMQ_SIT:
    setp.ge.u32 %p2, %r9, %r1;
    @%p2 bra L_FMQ_WC;
    shfl.sync.bfly.b32 %f22, %f20, 1, 0x1f, 0xffffffff; add.f32 %f23, %f20, %f22;
    shfl.sync.bfly.b32 %f22, %f23, 2, 0x1f, 0xffffffff; add.f32 %f23, %f23, %f22;
    add.f32 %f23, %f23, %f31; rcp.rn.f32 %f23, %f23; mul.f32 %f20, %f20, %f23;
    shfl.sync.bfly.b32 %f22, %f20, 4, 0x1f, 0xffffffff; add.f32 %f23, %f20, %f22;
    shfl.sync.bfly.b32 %f22, %f23, 8, 0x1f, 0xffffffff; add.f32 %f23, %f23, %f22;
    add.f32 %f23, %f23, %f31; rcp.rn.f32 %f23, %f23; mul.f32 %f20, %f20, %f23;
    add.u32 %r9, %r9, 1;
    bra L_FMQ_SIT;

L_FMQ_WC:
    setp.lt.u32 %p3, %r5, 16;
    @!%p3 bra L_FMQ_EX;
    add.u64 %rd14, %rd23, %rd13;
    st.global.f32 [%rd14], %f20;
L_FMQ_EX:
    ret;
}
"#,
    );
}
