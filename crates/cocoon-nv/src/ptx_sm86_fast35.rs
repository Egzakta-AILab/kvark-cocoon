//! cycle3-r112 (profile #26): Ampere `sm_86` fast35 decode_b8 0-ULP PTX suite.
//! Immutable append-only PTX module loaded ONLY on Ampere (`major == 8 && minor < 9`, never on
//! Ada `sm_89`, Hopper `sm_90`, or Blackwell `sm_120/121`), leaving all other families 0-ULP untouched.
//!
//! 1. `sm86_gdn_step_rmsnorm_gated_bf16s_v5`:
//!    1-CTA-per-head `Grid=(nv, 1, B), Block=(256, 1, 1)` GDN decode fusing `q4_rmsnorm_gated_sigmoid_f32`
//!    directly into the SMEM epilogue (`-30` launches, zero `d_attn_tmp` DRAM traffic, halves Q/K/a/b
//!    loads & reductions, strict 0-ULP == `sm86_gdn_step_batched_bf16s_v4` + `q4_rmsnorm_gated_sigmoid_f32`).
//! 2. `sm86_bf16_reg_hmma_gemm_bm8_bn32_sk4_f32`:
//!    Low-register `BM=8, BN=32, SK=4` BF16 HMMA decode (`8` accumulators vs `32` in `bm64`, 2x less
//!    `X` traffic & CTAs, strict 0-ULP == `sm120_bf16_hmma_bm64_bn16_sk4_f32`).
//! 3. `sm86_nvfp4_moe_ptrtbl_zstc_gu_bn64_256_v5_f32`:
//!    256-thread 2-quad `BN=64` MoE Gate+Up+SwiGLU sharing cooperative `s_x[8192]` (`2x` fewer X loads,
//!    `2x` fewer `cvt.rn.f16x2`, `2x` fewer CTAs, exact same per-thread regs as `gu_bn32_lowreg_v4`,
//!    strict 0-ULP == `sm86_nvfp4_moe_ptrtbl_zstc_gu_bn32_lowreg_v4_f32`).

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm86_fast35.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

fn emit_sk4_tree_reduce_v4(out: &mut String, ptr: &str, d0: &str, d1: &str, d2: &str, d3: &str) {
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

fn emit_moe_sx_substeps(out: &mut String, w_pfx: &str, acc: &str) {
    for sub in 0..8usize {
        let wa = format!("{w_pfx}{}", sub >> 1);
        let wb = format!("{w_pfx}{}", 4 + (sub >> 1));
        let is_hi = (sub & 1) != 0;
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        let scb = if sub < 4 { "%scb0" } else { "%scb1" };
        let sx_off = sub * 256;
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   shr.u32 %r36, {wb}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%r_sxp + {sx_off}];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%r_sxp + {sx_off}];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc};"
            );
        }
    }
}

fn build_body() -> String {
    let mut out = String::with_capacity(96 * 1024);

    // ========================================================================
    // 1. sm86_gdn_step_rmsnorm_gated_bf16s_v5
    //    1-CTA-per-head GDN decode + fused `q4_rmsnorm_gated_sigmoid_f32` epilogue!
    //    Grid=(nv, 1, B), Block=(256, 1, 1). Strict 0-ULP == v4 + q4_rmsnorm_gated_sigmoid_f32.
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_gdn_step_rmsnorm_gated_bf16s_v5(\n\
             .param .u64 p_qkv, .param .u64 p_a, .param .u64 p_b,\n\
             .param .u64 p_A_log, .param .u64 p_dt_bias,\n\
             .param .u64 p_states, .param .u64 p_z, .param .u64 p_norm_w_bf16,\n\
             .param .u64 p_out, .param .u64 p_slot_ids,\n\
             .param .u32 p_nk, .param .u32 p_nv, .param .u64 p_slot_stride, .param .f32 p_eps\n\
         )\n\
         .maxntid 256, 1, 1\n\
         {\n\
             .shared .align 16 .f32 s_q[128];\n\
             .shared .align 16 .f32 s_k[128];\n\
             .shared .align 16 .f32 s_v[128];\n\
             .shared .align 16 .f32 s_wsum[8];\n\
             .shared .align 16 .f32 s_meta[2];\n\
             .shared .align 16 .f32 s_red[512];\n\
             .shared .align 16 .f32 s_red2[512];\n\
             .shared .align 16 .f32 s_out[128];\n\
             .shared .align 4  .f32 s_warp[4];\n\
             .reg .pred %p0, %p1, %p2, %p3, %p4, %p_h0;\n\
             .reg .u32 %r<34>;\n\
             .reg .u64 %rd<20>;\n\
             .reg .b32 %pk<32>, %t0;\n\
             .reg .f32 %fs<64>, %fp<8>, %fd<8>, %f<20>;\n\
             ld.param.u64 %rd0,[p_qkv]; ld.param.u64 %rd1,[p_a]; ld.param.u64 %rd2,[p_b];\n\
             ld.param.u64 %rd3,[p_A_log]; ld.param.u64 %rd4,[p_dt_bias];\n\
             ld.param.u64 %rd5,[p_states]; ld.param.u64 %rd16,[p_z]; ld.param.u64 %rd17,[p_norm_w_bf16];\n\
             ld.param.u64 %rd6,[p_out]; ld.param.u64 %rd7,[p_slot_ids];\n\
             ld.param.u32 %r20,[p_nk]; ld.param.u32 %r21,[p_nv]; ld.param.u64 %rd8,[p_slot_stride];\n\
             ld.param.f32 %f19,[p_eps];\n\
             mov.u32 %r1, %ctaid.x; mov.u32 %r13, %ctaid.z;\n\
             mov.u32 %r30, %tid.x; shr.u32 %r2, %r30, 7; and.b32 %r4, %r30, 127;\n\
             setp.eq.u32 %p_h0, %r2, 0;\n\
             div.u32 %r26, %r21, %r20; div.u32 %r3, %r1, %r26;\n\
             shl.b32 %r22, %r20, 7; shl.b32 %r23, %r21, 7; shl.b32 %r24, %r22, 1; add.u32 %r24, %r24, %r23;\n\
             shr.u32 %r5, %r4, 5; and.b32 %r6, %r4, 31;\n\
             shr.u32 %r7, %r6, 3; and.b32 %r8, %r6, 7;\n\
             shl.b32 %r9, %r5, 2; add.u32 %r9, %r9, %r7;\n\
             shl.b32 %r10, %r2, 6; shl.b32 %r11, %r8, 3; add.u32 %r10, %r10, %r11;\n\
             setp.eq.u32 %p1, %r6, 0; setp.eq.u32 %p2, %r5, 0;\n\
             cvt.u64.u32 %rd9, %r13; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd7, %rd9; ld.global.nc.u32 %r12, [%rd9];\n\
             cvt.u64.u32 %rd9, %r12; mul.lo.u64 %rd9, %rd9, %rd8; add.u64 %rd9, %rd5, %rd9;\n\
             shl.b32 %r14, %r1, 15; cvt.u64.u32 %rd10, %r14; add.u64 %rd9, %rd9, %rd10;\n\
             shl.b32 %r14, %r9, 8; shl.b32 %r15, %r10, 1; add.u32 %r14, %r14, %r15;\n\
             cvt.u64.u32 %rd10, %r14; add.u64 %rd9, %rd9, %rd10;\n\
             ld.global.v4.b32 {%pk0,%pk1,%pk2,%pk3}, [%rd9 + 0];\n\
             ld.global.v4.b32 {%pk4,%pk5,%pk6,%pk7}, [%rd9 + 4096];\n\
             ld.global.v4.b32 {%pk8,%pk9,%pk10,%pk11}, [%rd9 + 8192];\n\
             ld.global.v4.b32 {%pk12,%pk13,%pk14,%pk15}, [%rd9 + 12288];\n\
             ld.global.v4.b32 {%pk16,%pk17,%pk18,%pk19}, [%rd9 + 16384];\n\
             ld.global.v4.b32 {%pk20,%pk21,%pk22,%pk23}, [%rd9 + 20480];\n\
             ld.global.v4.b32 {%pk24,%pk25,%pk26,%pk27}, [%rd9 + 24576];\n\
             ld.global.v4.b32 {%pk28,%pk29,%pk30,%pk31}, [%rd9 + 28672];\n\
             mul.lo.u32 %r14, %r13, %r24;\n\
             // Both halves load their 64 V elements into s_v[half*64 + ltid] (ltid < 64)\n\
             setp.lt.u32 %p4, %r4, 64; @!%p4 bra L_G86V5_QK;\n\
             shl.b32 %r25, %r22, 1; add.u32 %r16, %r14, %r25;\n\
             shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17;\n\
             shl.b32 %r29, %r2, 6; add.u32 %r16, %r16, %r29; add.u32 %r16, %r16, %r4;\n\
             cvt.u64.u32 %rd13, %r16; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;\n\
             ld.global.nc.f32 %f6, [%rd13];\n\
             add.u32 %r31, %r29, %r4;\n\
             mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r31; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;\n\
             st.shared.f32 [%rd14], %f6;\n\
         L_G86V5_QK:\n\
             @!%p_h0 bra L_G86V5_S1;\n\
             shl.b32 %r15, %r3, 7; add.u32 %r15, %r14, %r15; add.u32 %r15, %r15, %r4;\n\
             cvt.u64.u32 %rd10, %r15; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd0, %rd10;\n\
             ld.global.nc.f32 %f0, [%rd10];\n\
             cvt.u64.u32 %rd11, %r22; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd10, %rd11;\n\
             ld.global.nc.f32 %f1, [%rd11];\n\
             mul.rn.f32 %f2, %f0, %f0;\n\
             shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             mov.u64 %rd11, s_wsum; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;\n\
             @%p1 st.shared.f32 [%rd11], %f2;\n\
             mul.rn.f32 %f16, %f1, %f1;\n\
             shfl.sync.bfly.b32 %f17, %f16, 16, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             shfl.sync.bfly.b32 %f17, %f16,  8, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             shfl.sync.bfly.b32 %f17, %f16,  4, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             shfl.sync.bfly.b32 %f17, %f16,  2, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             shfl.sync.bfly.b32 %f17, %f16,  1, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             @%p1 st.shared.f32 [%rd11 + 16], %f16;\n\
             setp.ne.u32 %p3, %r4, 0; @%p3 bra L_G86V5_S1;\n\
             cvt.u64.u32 %rd10, %r1; shl.b64 %rd10, %rd10, 1;\n\
             add.u64 %rd11, %rd3, %rd10; ld.global.nc.u16 %r14, [%rd11]; shl.b32 %r14, %r14, 16; mov.b32 %f12, %r14;\n\
             mul.rn.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12; neg.f32 %f12, %f12;\n\
             add.u64 %rd11, %rd4, %rd10; ld.global.nc.u16 %r14, [%rd11]; shl.b32 %r14, %r14, 16; mov.b32 %f13, %r14;\n\
             mul.lo.u32 %r18, %r13, %r21; add.u32 %r18, %r18, %r1;\n\
             cvt.u64.u32 %rd13, %r18; shl.b64 %rd13, %rd13, 2;\n\
             add.u64 %rd14, %rd1, %rd13; ld.global.nc.f32 %f6, [%rd14];\n\
             add.u64 %rd14, %rd2, %rd13; ld.global.nc.f32 %f7, [%rd14];\n\
             mul.rn.f32 %f8, %f7, 0fBFB8AA3B; ex2.approx.f32 %f8, %f8; add.rn.f32 %f8, %f8, 1.0; rcp.approx.f32 %f8, %f8;\n\
             add.rn.f32 %f9, %f6, %f13; setp.gt.f32 %p4, %f9, 20.0; @%p4 bra L_G86V5_SP;\n\
             mul.rn.f32 %f10, %f9, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10; add.rn.f32 %f10, %f10, 1.0;\n\
             lg2.approx.f32 %f10, %f10; mul.rn.f32 %f9, %f10, 0f3F317218;\n\
         L_G86V5_SP:\n\
             mul.rn.f32 %f9, %f12, %f9; mul.rn.f32 %f9, %f9, 0f3FB8AA3B; ex2.approx.f32 %f9, %f9;\n\
             st.shared.f32 [s_meta], %f9; st.shared.f32 [s_meta + 4], %f8;\n\
         L_G86V5_S1:\n\
             bar.sync 0;\n\
             @!%p_h0 bra L_G86V5_S2;\n\
             ld.shared.f32 %f2,[s_wsum]; ld.shared.f32 %f3,[s_wsum+4]; ld.shared.f32 %f4,[s_wsum+8]; ld.shared.f32 %f5,[s_wsum+12];\n\
             add.rn.f32 %f2,%f2,%f3; add.rn.f32 %f4,%f4,%f5; add.rn.f32 %f2,%f2,%f4;\n\
             add.rn.f32 %f2,%f2,0f358637BD; rsqrt.approx.f32 %f2,%f2; mul.rn.f32 %f2,%f2,0f3DB504F3; mul.rn.f32 %f0,%f0,%f2;\n\
             mov.u64 %rd11, s_q; cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12; st.shared.f32 [%rd11], %f0;\n\
             ld.shared.f32 %f2,[s_wsum+16]; ld.shared.f32 %f3,[s_wsum+20]; ld.shared.f32 %f4,[s_wsum+24]; ld.shared.f32 %f5,[s_wsum+28];\n\
             add.rn.f32 %f2,%f2,%f3; add.rn.f32 %f4,%f4,%f5; add.rn.f32 %f2,%f2,%f4;\n\
             add.rn.f32 %f2,%f2,0f358637BD; rsqrt.approx.f32 %f2,%f2; mul.rn.f32 %f1,%f1,%f2;\n\
             mov.u64 %rd11, s_k; add.u64 %rd11, %rd11, %rd12; st.shared.f32 [%rd11], %f1;\n\
         L_G86V5_S2:\n\
             ld.shared.f32 %f14, [s_meta]; ld.shared.f32 %f15, [s_meta + 4];\n\
             bar.sync 0;\n\
             mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r9; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;\n\
             mov.f32 %fp0,0.0; mov.f32 %fp1,0.0; mov.f32 %fp2,0.0; mov.f32 %fp3,0.0;\n\
             mov.f32 %fp4,0.0; mov.f32 %fp5,0.0; mov.f32 %fp6,0.0; mov.f32 %fp7,0.0;\n",
    );
    for blk in 0..8usize {
        let off = blk * 64;
        let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd11 + {off}];");
        for j in 0..4usize {
            let pk = blk * 4 + j;
            let (s0, s1) = (pk * 2, pk * 2 + 1);
            let (p0, p1) = (j * 2, j * 2 + 1);
            let _ = writeln!(
                out,
                "    shl.b32 %t0,%pk{pk},16; mov.b32 %fs{s0},%t0; and.b32 %t0,%pk{pk},0xFFFF0000; mov.b32 %fs{s1},%t0; mul.rn.f32 %fs{s0},%fs{s0},%f14; mul.rn.f32 %fs{s1},%fs{s1},%f14; fma.rn.f32 %fp{p0},%fs{s0},%f1,%fp{p0}; fma.rn.f32 %fp{p1},%fs{s1},%f1,%fp{p1};"
            );
        }
    }
    for j in 0..8usize {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f2,%fp{j},16,0x1f,0xffffffff; add.rn.f32 %fp{j},%fp{j},%f2; shfl.sync.bfly.b32 %f2,%fp{j},8,0x1f,0xffffffff; add.rn.f32 %fp{j},%fp{j},%f2;"
        );
    }
    out.push_str(
        "    setp.eq.u32 %p0, %r7, 0; @!%p0 bra L_G86V5_R1;\n\
             shl.b32 %r32, %r2, 8; shl.b32 %r14, %r5, 6; add.u32 %r14, %r14, %r32;\n\
             shl.b32 %r15, %r8, 3; add.u32 %r14, %r14, %r15;\n\
             mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r14; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;\n\
             st.shared.v4.f32 [%rd13 +  0], {%fp0,%fp1,%fp2,%fp3};\n\
             st.shared.v4.f32 [%rd13 + 16], {%fp4,%fp5,%fp6,%fp7};\n\
         L_G86V5_R1:\n\
             bar.sync 0;\n\
             shl.b32 %r32, %r2, 8; shl.b32 %r15, %r8, 3; add.u32 %r33, %r32, %r15;\n\
             cvt.u64.u32 %rd14, %r33; shl.b64 %rd14, %rd14, 2;\n\
             mov.u64 %rd13, s_red; add.u64 %rd13, %rd13, %rd14;\n\
             ld.shared.v4.f32 {%fp0,%fp1,%fp2,%fp3}, [%rd13 +   0]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 256];\n\
             add.rn.f32 %fp0,%fp0,%f2; add.rn.f32 %fp1,%fp1,%f3; add.rn.f32 %fp2,%fp2,%f4; add.rn.f32 %fp3,%fp3,%f5;\n\
             ld.shared.v4.f32 {%f6,%f7,%f8,%f9}, [%rd13 + 512]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 768];\n\
             add.rn.f32 %f6,%f6,%f2; add.rn.f32 %f7,%f7,%f3; add.rn.f32 %f8,%f8,%f4; add.rn.f32 %f9,%f9,%f5;\n\
             add.rn.f32 %fp0,%fp0,%f6; add.rn.f32 %fp1,%fp1,%f7; add.rn.f32 %fp2,%fp2,%f8; add.rn.f32 %fp3,%fp3,%f9;\n\
             ld.shared.v4.f32 {%fp4,%fp5,%fp6,%fp7}, [%rd13 +  16]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 272];\n\
             add.rn.f32 %fp4,%fp4,%f2; add.rn.f32 %fp5,%fp5,%f3; add.rn.f32 %fp6,%fp6,%f4; add.rn.f32 %fp7,%fp7,%f5;\n\
             ld.shared.v4.f32 {%f6,%f7,%f8,%f9}, [%rd13 + 528]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 784];\n\
             add.rn.f32 %f6,%f6,%f2; add.rn.f32 %f7,%f7,%f3; add.rn.f32 %f8,%f8,%f4; add.rn.f32 %f9,%f9,%f5;\n\
             add.rn.f32 %fp4,%fp4,%f6; add.rn.f32 %fp5,%fp5,%f7; add.rn.f32 %fp6,%fp6,%f8; add.rn.f32 %fp7,%fp7,%f9;\n\
             // s_v offset = half * 64 + r8 * 8 = r10!\n\
             cvt.u64.u32 %rd18, %r10; shl.b64 %rd18, %rd18, 2;\n\
             mov.u64 %rd15, s_v; add.u64 %rd15, %rd15, %rd18;\n\
             ld.shared.v4.f32 {%fd0,%fd1,%fd2,%fd3}, [%rd15 +  0]; ld.shared.v4.f32 {%fd4,%fd5,%fd6,%fd7}, [%rd15 + 16];\n\
             sub.rn.f32 %fd0,%fd0,%fp0; mul.rn.f32 %fd0,%fd0,%f15; sub.rn.f32 %fd1,%fd1,%fp1; mul.rn.f32 %fd1,%fd1,%f15;\n\
             sub.rn.f32 %fd2,%fd2,%fp2; mul.rn.f32 %fd2,%fd2,%f15; sub.rn.f32 %fd3,%fd3,%fp3; mul.rn.f32 %fd3,%fd3,%f15;\n\
             sub.rn.f32 %fd4,%fd4,%fp4; mul.rn.f32 %fd4,%fd4,%f15; sub.rn.f32 %fd5,%fd5,%fp5; mul.rn.f32 %fd5,%fd5,%f15;\n\
             sub.rn.f32 %fd6,%fd6,%fp6; mul.rn.f32 %fd6,%fd6,%f15; sub.rn.f32 %fd7,%fd7,%fp7; mul.rn.f32 %fd7,%fd7,%f15;\n\
             mov.u64 %rd15, s_q; add.u64 %rd15, %rd15, %rd12;\n\
             mov.f32 %fp0,0.0; mov.f32 %fp1,0.0; mov.f32 %fp2,0.0; mov.f32 %fp3,0.0;\n\
             mov.f32 %fp4,0.0; mov.f32 %fp5,0.0; mov.f32 %fp6,0.0; mov.f32 %fp7,0.0;\n",
    );
    for blk in 0..8usize {
        let off = blk * 64;
        let st_off = blk * 4096;
        let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd11 + {off}]; ld.shared.f32 %f2, [%rd15 + {off}];");
        for j in 0..4usize {
            let (s0, s1) = (blk * 8 + j * 2, blk * 8 + j * 2 + 1);
            let (p0, p1) = (j * 2, j * 2 + 1);
            let _ = writeln!(
                out,
                "    fma.rn.f32 %fs{s0},%f1,%fd{p0},%fs{s0}; fma.rn.f32 %fp{p0},%fs{s0},%f2,%fp{p0}; fma.rn.f32 %fs{s1},%f1,%fd{p1},%fs{s1}; fma.rn.f32 %fp{p1},%fs{s1},%f2,%fp{p1}; cvt.rn.bf16x2.f32 %pk{j},%fs{s1},%fs{s0};"
            );
        }
        let _ = writeln!(out, "    st.global.v4.b32 [%rd9 + {st_off}], {{%pk0,%pk1,%pk2,%pk3}};");
    }
    for j in 0..8usize {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f2,%fp{j},16,0x1f,0xffffffff; add.rn.f32 %fp{j},%fp{j},%f2; shfl.sync.bfly.b32 %f2,%fp{j},8,0x1f,0xffffffff; add.rn.f32 %fp{j},%fp{j},%f2;"
        );
    }
    out.push_str(
        "    @!%p0 bra L_G86V5_R2;\n\
             shl.b32 %r32, %r2, 8; shl.b32 %r14, %r5, 6; add.u32 %r14, %r14, %r32;\n\
             shl.b32 %r15, %r8, 3; add.u32 %r14, %r14, %r15;\n\
             mov.u64 %rd13, s_red2; cvt.u64.u32 %rd14, %r14; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;\n\
             st.shared.v4.f32 [%rd13 +  0], {%fp0,%fp1,%fp2,%fp3};\n\
             st.shared.v4.f32 [%rd13 + 16], {%fp4,%fp5,%fp6,%fp7};\n\
         L_G86V5_R2:\n\
             bar.sync 0;\n\
             and.pred %p3, %p2, %p0; @!%p3 bra L_G86V5_NORM;\n\
             shl.b32 %r32, %r2, 8; shl.b32 %r15, %r8, 3; add.u32 %r33, %r32, %r15;\n\
             cvt.u64.u32 %rd14, %r33; shl.b64 %rd14, %rd14, 2;\n\
             mov.u64 %rd13, s_red2; add.u64 %rd13, %rd13, %rd14;\n\
             ld.shared.v4.f32 {%fp0,%fp1,%fp2,%fp3}, [%rd13 +   0]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 256];\n\
             add.rn.f32 %fp0,%fp0,%f2; add.rn.f32 %fp1,%fp1,%f3; add.rn.f32 %fp2,%fp2,%f4; add.rn.f32 %fp3,%fp3,%f5;\n\
             ld.shared.v4.f32 {%f6,%f7,%f8,%f9}, [%rd13 + 512]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 768];\n\
             add.rn.f32 %f6,%f6,%f2; add.rn.f32 %f7,%f7,%f3; add.rn.f32 %f8,%f8,%f4; add.rn.f32 %f9,%f9,%f5;\n\
             add.rn.f32 %fp0,%fp0,%f6; add.rn.f32 %fp1,%fp1,%f7; add.rn.f32 %fp2,%fp2,%f8; add.rn.f32 %fp3,%fp3,%f9;\n\
             ld.shared.v4.f32 {%fp4,%fp5,%fp6,%fp7}, [%rd13 +  16]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 272];\n\
             add.rn.f32 %fp4,%fp4,%f2; add.rn.f32 %fp5,%fp5,%f3; add.rn.f32 %fp6,%fp6,%f4; add.rn.f32 %fp7,%fp7,%f5;\n\
             ld.shared.v4.f32 {%f6,%f7,%f8,%f9}, [%rd13 + 528]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 784];\n\
             add.rn.f32 %f6,%f6,%f2; add.rn.f32 %f7,%f7,%f3; add.rn.f32 %f8,%f8,%f4; add.rn.f32 %f9,%f9,%f5;\n\
             add.rn.f32 %fp4,%fp4,%f6; add.rn.f32 %fp5,%fp5,%f7; add.rn.f32 %fp6,%fp6,%f8; add.rn.f32 %fp7,%fp7,%f9;\n\
             mov.u64 %rd15, s_out; add.u64 %rd15, %rd15, %rd18;\n\
             st.shared.v4.f32 [%rd15 +  0], {%fp0,%fp1,%fp2,%fp3};\n\
             st.shared.v4.f32 [%rd15 + 16], {%fp4,%fp5,%fp6,%fp7};\n\
         L_G86V5_NORM:\n\
             bar.sync 0;\n\
             // Exact 0-ULP q4_rmsnorm_gated_sigmoid_f32 epilogue on threads 0..127 (half == 0)!\n\
             @!%p_h0 bra L_G86V5_DONE;\n\
             mov.u64 %rd15, s_out; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd15, %rd14;\n\
             ld.shared.f32 %f0, [%rd15];\n\
             mul.lo.u32 %r16, %r13, %r23; shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r4;\n\
             cvt.u64.u32 %rd15, %r16; shl.b64 %rd15, %rd15, 2;\n\
             add.u64 %rd18, %rd16, %rd15; ld.global.nc.f32 %f1, [%rd18];\n\
             mul.f32 %f2, %f0, %f0;\n\
             shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;\n\
             mov.u64 %rd14, s_warp; cvt.u64.u32 %rd18, %r5; shl.b64 %rd18, %rd18, 2; add.u64 %rd14, %rd14, %rd18;\n\
             @%p1 st.shared.f32 [%rd14], %f2;\n\
             bar.sync 1, 128;\n\
             ld.shared.f32 %f3, [s_warp]; ld.shared.f32 %f4, [s_warp+4]; ld.shared.f32 %f5, [s_warp+8]; ld.shared.f32 %f6, [s_warp+12];\n\
             add.f32 %f3, %f3, %f4; add.f32 %f5, %f5, %f6; add.f32 %f3, %f3, %f5;\n\
             mul.f32 %f3, %f3, 0f3C000000;\n\
             add.f32 %f3, %f3, %f19;\n\
             rsqrt.approx.f32 %f3, %f3;\n\
             cvt.u64.u32 %rd18, %r4; shl.b64 %rd18, %rd18, 1; add.u64 %rd18, %rd17, %rd18;\n\
             ld.global.nc.u16 %r18, [%rd18]; shl.b32 %r18, %r18, 16; mov.b32 %f4, %r18;\n\
             mul.f32 %f5, %f1, 0fBFB8AA3B; ex2.approx.f32 %f5, %f5; add.f32 %f5, %f5, 1.0; rcp.approx.f32 %f5, %f5;\n\
             mul.f32 %f0, %f0, %f3;\n\
             mul.f32 %f0, %f0, %f4;\n\
             mul.f32 %f0, %f0, %f5;\n\
             add.u64 %rd18, %rd6, %rd15;\n\
             st.global.f32 [%rd18], %f0;\n\
         L_G86V5_DONE:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 2. sm86_bf16_reg_hmma_gemm_bm8_bn32_sk4_f32
    //    Low-reg BM=8, BN=32, SK=4 BF16 HMMA decode (8 accumulators vs 32 in bm64!).
    //    Grid=(ceil(N/32), ceil(M/8), 1), Block=(128, 1, 1), K % 64 == 0.
    //    Strict 0-ULP == sm120_bf16_hmma_bm64_bn16_sk4_f32!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_bf16_reg_hmma_gemm_bm8_bn32_sk4_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w,\n\
             .param .u64 p_out,\n\
             .param .u64 p_accum_scale,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_buf[9216];\n\
             .reg .pred %p<14>, %pr0;\n\
             .reg .b32  %ma<4>, %xb<8>;\n\
             .reg .u32  %r<40>, %rw<16>;\n\
             .reg .u64  %rd<28>, %rd_swl, %rd_swr, %rd_tstr, %rd_sred;\n\
             .reg .f32  %fa<8>, %fx<8>, %fsc, %fold;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w];\n\
             ld.param.u64 %rd2, [p_out];\n\
             ld.param.u64 %rd3, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_N];\n\
             ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2;\n\
             and.b32 %r4, %r2, 3;\n\
             shl.b32 %r26, %r4, 1;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 5;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_B32_EXIT;\n\
             sub.u32 %r34, %r10, %r6; min.u32 %r34, %r34, 8;\n\
             setp.lt.u32 %pr0, %r3, %r34;\n\
             shr.u32 %r7, %r2, 1;\n\
             and.b32 %r8, %r2, 1; shl.b32 %r8, %r8, 6;\n\
             add.u32 %r9, %r5, %r7;\n\
             setp.lt.u32 %p9, %r9, %r11;\n\
             add.u32 %r37, %r9, 16; setp.lt.u32 %p10, %r37, %r11;\n\
             mul.wide.u32 %rd5, %r9, %r12; shl.b64 %rd5, %rd5, 1;\n\
             cvt.u64.u32 %rd6, %r8; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;\n\
             cvt.u64.u32 %rd_tstr, %r12; shl.b64 %rd_tstr, %rd_tstr, 5;\n\
             mov.u64 %rd8, s_buf;\n\
             mul.lo.u32 %r16, %r1, 2304;\n\
             mul.lo.u32 %r17, %r7, 144; add.u32 %r17, %r16, %r17; add.u32 %r17, %r17, %r8;\n\
             cvt.u64.u32 %rd9, %r17; add.u64 %rd_swl, %rd8, %rd9;\n\
             mul.lo.u32 %r18, %r3, 144; add.u32 %r18, %r16, %r18; shl.b32 %r19, %r4, 2; add.u32 %r18, %r18, %r19;\n\
             cvt.u64.u32 %rd9, %r18; add.u64 %rd_swr, %rd8, %rd9;\n\
             sub.u32 %r20, %r34, 1; min.u32 %r20, %r3, %r20; add.u32 %r20, %r6, %r20;\n\
             shl.b32 %r21, %r4, 3;\n\
             mul.wide.u32 %rd7, %r20, %r12; shl.b64 %rd7, %rd7, 2;\n\
             cvt.u64.u32 %rd9, %r21; add.u64 %rd7, %rd7, %rd9; add.u64 %rd7, %rd0, %rd7;\n\
             shr.u32 %r15, %r12, 6;\n\
             mov.u32 %r25, %r1;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;\n\
         L_B32_KB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_B32_RED;\n\
             shl.b32 %r28, %r25, 7; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.u32 %rw8, 0; mov.u32 %rw9, 0; mov.u32 %rw10, 0; mov.u32 %rw11, 0;\n\
             mov.u32 %rw12, 0; mov.u32 %rw13, 0; mov.u32 %rw14, 0; mov.u32 %rw15, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0,  %rw1,  %rw2,  %rw3},  [%rd20 +  0];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4,  %rw5,  %rw6,  %rw7},  [%rd20 + 16];\n\
             @%p9 ld.global.nc.v4.u32 {%rw8,  %rw9,  %rw10, %rw11}, [%rd20 + 32];\n\
             @%p9 ld.global.nc.v4.u32 {%rw12, %rw13, %rw14, %rw15}, [%rd20 + 48];\n\
             shl.b32 %r28, %r25, 8; cvt.u64.u32 %rd24, %r28; add.u64 %rd24, %rd7, %rd24;\n",
    );
    for s in 0..4usize {
        let (x0, x1) = (s * 2, s * 2 + 1);
        let goff = s * 64;
        let _ = writeln!(
            out,
            "    mov.f32 %fx0, 0.0; mov.f32 %fx1, 0.0; mov.f32 %fx2, 0.0; mov.f32 %fx3, 0.0;\n\
             \x20   @%pr0 ld.global.nc.v2.f32 {{%fx0, %fx1}}, [%rd24 + {}];\n\
             \x20   @%pr0 ld.global.nc.v2.f32 {{%fx2, %fx3}}, [%rd24 + {}];\n\
             \x20   cvt.rn.bf16x2.f32 %xb{x0}, %fx1, %fx0;\n\
             \x20   cvt.rn.bf16x2.f32 %xb{x1}, %fx3, %fx2;",
            goff, goff + 32
        );
    }
    out.push_str(
        "    st.shared.v4.u32 [%rd_swl +  0], {%rw0,  %rw1,  %rw2,  %rw3};\n\
             st.shared.v4.u32 [%rd_swl + 16], {%rw4,  %rw5,  %rw6,  %rw7};\n\
             st.shared.v4.u32 [%rd_swl + 32], {%rw8,  %rw9,  %rw10, %rw11};\n\
             st.shared.v4.u32 [%rd_swl + 48], {%rw12, %rw13, %rw14, %rw15};\n\
             bar.warp.sync 0xffffffff;\n\
             // Prefetch tile 1 W while computing tile 0 MMAs!\n\
             add.u64 %rd20, %rd20, %rd_tstr;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.u32 %rw8, 0; mov.u32 %rw9, 0; mov.u32 %rw10, 0; mov.u32 %rw11, 0;\n\
             mov.u32 %rw12, 0; mov.u32 %rw13, 0; mov.u32 %rw14, 0; mov.u32 %rw15, 0;\n\
             @%p10 ld.global.nc.v4.u32 {%rw0,  %rw1,  %rw2,  %rw3},  [%rd20 +  0];\n\
             @%p10 ld.global.nc.v4.u32 {%rw4,  %rw5,  %rw6,  %rw7},  [%rd20 + 16];\n\
             @%p10 ld.global.nc.v4.u32 {%rw8,  %rw9,  %rw10, %rw11}, [%rd20 + 32];\n\
             @%p10 ld.global.nc.v4.u32 {%rw12, %rw13, %rw14, %rw15}, [%rd20 + 48];\n",
    );
    for s in 0..4usize {
        let so = s * 32;
        let (x0, x1) = (s * 2, s * 2 + 1);
        let _ = writeln!(
            out,
            "    ld.shared.b32 %ma0, [%rd_swr + {}]; ld.shared.b32 %ma1, [%rd_swr + {}];\n\
             \x20   ld.shared.b32 %ma2, [%rd_swr + {}]; ld.shared.b32 %ma3, [%rd_swr + {}];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{x0}, %xb{x1}}}, {{%fa0, %fa1, %fa2, %fa3}};",
            so, so + 1152, so + 16, so + 1168
        );
    }
    out.push_str(
        "    bar.warp.sync 0xffffffff;\n\
             st.shared.v4.u32 [%rd_swl +  0], {%rw0,  %rw1,  %rw2,  %rw3};\n\
             st.shared.v4.u32 [%rd_swl + 16], {%rw4,  %rw5,  %rw6,  %rw7};\n\
             st.shared.v4.u32 [%rd_swl + 32], {%rw8,  %rw9,  %rw10, %rw11};\n\
             st.shared.v4.u32 [%rd_swl + 48], {%rw12, %rw13, %rw14, %rw15};\n\
             bar.warp.sync 0xffffffff;\n",
    );
    for s in 0..4usize {
        let so = s * 32;
        let (x0, x1) = (s * 2, s * 2 + 1);
        let _ = writeln!(
            out,
            "    ld.shared.b32 %ma0, [%rd_swr + {}]; ld.shared.b32 %ma1, [%rd_swr + {}];\n\
             \x20   ld.shared.b32 %ma2, [%rd_swr + {}]; ld.shared.b32 %ma3, [%rd_swr + {}];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa4, %fa5, %fa6, %fa7}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{x0}, %xb{x1}}}, {{%fa4, %fa5, %fa6, %fa7}};",
            so, so + 1152, so + 16, so + 1168
        );
    }
    out.push_str(
        "    bar.warp.sync 0xffffffff;\n\
             add.u32 %r25, %r25, 4;\n\
             bra L_B32_KB;\n\
         L_B32_RED:\n\
             bar.sync 0;\n\
             shl.b32 %r28, %r1, 9; shl.b32 %r29, %r2, 4; add.u32 %r28, %r28, %r29;\n\
             cvt.u64.u32 %rd_sred, %r28; add.u64 %rd_sred, %rd8, %rd_sred;\n\
             st.shared.v4.f32 [%rd_sred +    0], {%fa0, %fa1, %fa2, %fa3};\n\
             st.shared.v4.f32 [%rd_sred + 2048], {%fa4, %fa5, %fa6, %fa7};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p1, %r1, 0; @%p1 bra L_B32_EXIT;\n\
             setp.ne.u64 %p8, %rd3, 0;\n\
             add.u32 %r29, %r6, %r26;\n",
    );
    for t in 0..2usize {
        let (c0, c1, c2, c3) = (t * 4, t * 4 + 1, t * 4 + 2, t * 4 + 3);
        let col_off = t * 16;
        let sm_off = t * 2048;
        let _ = writeln!(
            out,
            "    add.u64 %rd20, %rd_sred, {sm_off};\n\
             \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd20 +  512];\n\
             \x20   add.rn.f32 %fa{c0}, %fa{c0}, %fx0; add.rn.f32 %fa{c1}, %fa{c1}, %fx1;\n\
             \x20   add.rn.f32 %fa{c2}, %fa{c2}, %fx2; add.rn.f32 %fa{c3}, %fa{c3}, %fx3;\n\
             \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd20 + 1024];\n\
             \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd20 + 1536];\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;\n\
             \x20   add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
             \x20   add.rn.f32 %fa{c0}, %fa{c0}, %fx0; add.rn.f32 %fa{c1}, %fa{c1}, %fx1;\n\
             \x20   add.rn.f32 %fa{c2}, %fa{c2}, %fx2; add.rn.f32 %fa{c3}, %fa{c3}, %fx3;\n\
             \x20   add.u32 %r7, %r5, %r3; add.u32 %r7, %r7, {col_off};\n\
             \x20   add.u32 %r8, %r7, 8;\n\
             \x20   setp.lt.u32 %p2, %r7, %r11; setp.lt.u32 %p3, %r8, %r11;\n\
             \x20   setp.lt.u32 %p5, %r29, %r10; @!%p5 bra L_B32_T{t}_R1;\n\
             \x20   mul.wide.u32 %rd25, %r29, %r11; cvt.u64.u32 %rd26, %r7; add.u64 %rd25, %rd25, %rd26;\n\
             \x20   shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd2, %rd25;\n\
             \x20   @%p8 bra L_B32_T{t}_A0;\n\
             \x20   @%p2 st.global.f32 [%rd25 +  0], %fa{c0};\n\
             \x20   @%p3 st.global.f32 [%rd25 + 32], %fa{c2};\n\
             \x20   bra L_B32_T{t}_R1;\n\
             L_B32_T{t}_A0:\n\
             \x20   cvt.u64.u32 %rd26, %r29; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd3, %rd26;\n\
             \x20   ld.global.nc.f32 %fsc, [%rd26];\n\
             \x20   mov.f32 %fold, 0.0; @%p2 ld.global.f32 %fold, [%rd25 +  0]; fma.rn.f32 %fa{c0}, %fa{c0}, %fsc, %fold; @%p2 st.global.f32 [%rd25 +  0], %fa{c0};\n\
             \x20   mov.f32 %fold, 0.0; @%p3 ld.global.f32 %fold, [%rd25 + 32]; fma.rn.f32 %fa{c2}, %fa{c2}, %fsc, %fold; @%p3 st.global.f32 [%rd25 + 32], %fa{c2};\n\
             L_B32_T{t}_R1:\n\
             \x20   add.u32 %r30, %r29, 1;\n\
             \x20   setp.lt.u32 %p6, %r30, %r10; @!%p6 bra L_B32_T{t}_DN;\n\
             \x20   mul.wide.u32 %rd25, %r30, %r11; cvt.u64.u32 %rd26, %r7; add.u64 %rd25, %rd25, %rd26;\n\
             \x20   shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd2, %rd25;\n\
             \x20   @%p8 bra L_B32_T{t}_A1;\n\
             \x20   @%p2 st.global.f32 [%rd25 +  0], %fa{c1};\n\
             \x20   @%p3 st.global.f32 [%rd25 + 32], %fa{c3};\n\
             \x20   bra L_B32_T{t}_DN;\n\
             L_B32_T{t}_A1:\n\
             \x20   cvt.u64.u32 %rd26, %r30; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd3, %rd26;\n\
             \x20   ld.global.nc.f32 %fsc, [%rd26];\n\
             \x20   mov.f32 %fold, 0.0; @%p2 ld.global.f32 %fold, [%rd25 +  0]; fma.rn.f32 %fa{c1}, %fa{c1}, %fsc, %fold; @%p2 st.global.f32 [%rd25 +  0], %fa{c1};\n\
             \x20   mov.f32 %fold, 0.0; @%p3 ld.global.f32 %fold, [%rd25 + 32]; fma.rn.f32 %fa{c3}, %fa{c3}, %fsc, %fold; @%p3 st.global.f32 [%rd25 + 32], %fa{c3};\n\
             L_B32_T{t}_DN:"
        );
    }
    out.push_str("L_B32_EXIT:\n    ret;\n}\n\n");

    // ========================================================================
    // 3. sm86_nvfp4_moe_ptrtbl_zstc_gu_bn64_256_v5_f32
    //    256-thread 2-quad BN=64 MoE Gate+Up+SwiGLU sharing cooperative s_x[8192]!
    //    Grid=(I/64, grid_y, 1), Block=(256, 1, 1). Strict 0-ULP == gu_bn32_lowreg_v4!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_moe_ptrtbl_zstc_gu_bn64_256_v5_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_ptrs,\n\
             .param .u64 p_scale2,\n\
             .param .u64 p_bucket_pairs,\n\
             .param .u64 p_bucket_cnt,\n\
             .param .u64 p_act_out,\n\
             .param .u64 p_stride,\n\
             .param .u32 p_off_gw,\n\
             .param .u32 p_off_gs,\n\
             .param .u32 p_off_uw,\n\
             .param .u32 p_off_us,\n\
             .param .u32 p_H,\n\
             .param .u32 p_I,\n\
             .param .u32 p_max_m\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[16384];\n\
             .reg .pred %p<10>, %pr0;\n\
             .reg .b16  %hs0, %hs1, %hsn0, %hsn1;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<44>, %rw<8>, %rwn<8>, %rt<3>, %r_sxp, %r_sxs;\n\
             .reg .u64  %rd<28>, %rd_w8, %rd_s8;\n\
             .reg .f32  %fg<8>, %fu<8>, %fx<8>, %ft<4>, %fgsc2, %fusc2;\n\
             ld.param.u64 %rd0,  [p_x];\n\
             ld.param.u64 %rd1,  [p_slab];\n\
             ld.param.u64 %rd20, [p_ptrs];\n\
             ld.param.u64 %rd2,  [p_scale2];\n\
             ld.param.u64 %rd3,  [p_bucket_pairs];\n\
             ld.param.u64 %rd13, [p_bucket_cnt];\n\
             ld.param.u64 %rd17, [p_act_out];\n\
             ld.param.u64 %rd18, [p_stride];\n\
             ld.param.u32 %r26,  [p_off_gw]; ld.param.u32 %r27, [p_off_gs];\n\
             ld.param.u32 %r32,  [p_off_uw]; ld.param.u32 %r33, [p_off_us];\n\
             ld.param.u32 %r12,  [p_H]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r34, [p_max_m];\n\
             mov.u32 %r35, %ctaid.y; add.u32 %r35, %r35, 256;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r35, [%rd8];\n\
             setp.eq.u32 %p0, %r35, 0xffffffff; @%p0 bra L_MG64_EXIT;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_MG64_EXIT;\n\
             setp.ne.u64 %p0, %rd20, 0; @%p0 bra L_MG64_PTRS;\n\
             cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd18; add.u64 %rd8, %rd1, %rd8;\n\
             bra L_MG64_BASE_OK;\n\
         L_MG64_PTRS:\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd20, %rd8;\n\
             ld.global.nc.u64 %rd8, [%rd8];\n\
             setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_MG64_EXIT;\n\
         L_MG64_BASE_OK:\n\
             mul.lo.u32 %r37, %r35, 3;\n\
             cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;\n\
             ld.global.nc.f32 %fgsc2, [%rd9 + 0];\n\
             ld.global.nc.f32 %fusc2, [%rd9 + 4];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r40, %r0, 7;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r1, %r1, 3;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;\n\
             shl.b32 %r41, %r40, 5; add.u32 %r5, %r5, %r41;\n\
             add.u32 %r7, %r5, %r3;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             shl.b32 %r16, %r14, 3; cvt.u64.u32 %rd_w8, %r16;\n\
             mul.wide.u32 %rd9, %r7, %r14; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;\n\
             cvt.u64.u32 %rd5,  %r26; add.u64 %rd5,  %rd8, %rd5;  add.u64 %rd5,  %rd5,  %rd9;\n\
             cvt.u64.u32 %rd26, %r32; add.u64 %rd26, %rd8, %rd26; add.u64 %rd26, %rd26, %rd9;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             shl.b32 %r19, %r13, 3; cvt.u64.u32 %rd_s8, %r19;\n\
             mul.wide.u32 %rd9, %r7, %r13; cvt.u64.u32 %rd10, %r16; add.u64 %rd9, %rd9, %rd10;\n\
             cvt.u64.u32 %rd6,  %r27; add.u64 %rd6,  %rd8, %rd6;  add.u64 %rd6,  %rd6,  %rd9;\n\
             cvt.u64.u32 %rd27, %r33; add.u64 %rd27, %rd8, %rd27; add.u64 %rd27, %rd27, %rd9;\n\
             mul.wide.u32 %rd9, %r35, %r34; shl.b64 %rd9, %rd9, 2; add.u64 %rd14, %rd3, %rd9;\n\
             mov.u32 %r_sxp, s_x;\n\
             shl.b32 %r16, %r1, 11; add.u32 %r_sxp, %r_sxp, %r16;\n\
             shl.b32 %r16, %r2, 3;  add.u32 %r_sxp, %r_sxp, %r16;\n\
             // Cooperative X store ptr: quad 0 writes sub=0..3 (+0), quad 1 writes sub=4..7 (+1024)\n\
             shl.b32 %r42, %r40, 10; add.u32 %r_sxs, %r_sxp, %r42;\n\
             shr.u32 %r15, %r12, 7;\n\
             mov.u32 %r6, 0;\n\
         L_MG64_T0:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_MG64_EXIT;\n\
             add.u32 %r17, %r6, %r3; setp.lt.u32 %pr0, %r17, %r10;\n\
             mov.u64 %rd7, %rd0;\n\
             @!%pr0 bra L_MG64_XP_OK;\n\
             cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd14, %rd9;\n\
             ld.global.nc.u32 %r17, [%rd9]; shr.u32 %r17, %r17, 3;\n\
             // Cooperative X load offset: quad 0 loads +0..+48 B (sub=0..3), quad 1 loads +64..+112 B (sub=4..7)\n\
             mul.wide.u32 %rd7, %r17, %r12; shl.b32 %r18, %r4, 5; shl.b32 %r43, %r40, 4; add.u32 %r18, %r18, %r43;\n\
             cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         L_MG64_XP_OK:\n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
             mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;\n\
             mov.f32 %fg4, 0.0; mov.f32 %fg5, 0.0; mov.f32 %fg6, 0.0; mov.f32 %fg7, 0.0;\n\
             mov.f32 %fu4, 0.0; mov.f32 %fu5, 0.0; mov.f32 %fu6, 0.0; mov.f32 %fu7, 0.0;\n\
             mov.u32 %r25, %r1;\n\
         L_MG64_KB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_MG64_RED;\n\
             shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd21, %r28; add.u64 %rd19, %rd5, %rd21;\n\
             ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd_w8;\n\
             ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd22, %r28; add.u64 %rd19, %rd6, %rd22;\n\
             ld.global.nc.b16 %hs0, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd_s8;\n\
             ld.global.nc.b16 %hs1, [%rd19];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n",
    );
    for sub in 0..4usize {
        let off = sub * 16;
        let sx_off = sub * 256;
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%pr0 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {off}];\n\
             \x20   @%pr0 cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; @%pr0 cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
             \x20   st.shared.v2.b32 [%r_sxs + {sx_off}], {{%mb0, %mb1}};"
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
             add.u64 %rd19, %rd26, %rd21;\n\
             ld.global.nc.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd_w8;\n\
             ld.global.nc.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd19];\n\
             add.u64 %rd19, %rd27, %rd22;\n\
             ld.global.nc.b16 %hsn0, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd_s8;\n\
             ld.global.nc.b16 %hsn1, [%rd19];\n\
             // @E4M3X2_F16X2 %hs0 %sca\n\
             // @E4M3X2_F16X2 %hs1 %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_moe_sx_substeps(&mut out, "%rw", "{%fg0, %fg1, %fg2, %fg3}");
    out.push_str(
        "    add.u64 %rd19, %rd5, %rd21; add.u64 %rd19, %rd19, %rd_w8; add.u64 %rd19, %rd19, %rd_w8;\n\
             ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd_w8;\n\
             ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];\n\
             add.u64 %rd19, %rd6, %rd22; add.u64 %rd19, %rd19, %rd_s8; add.u64 %rd19, %rd19, %rd_s8;\n\
             ld.global.nc.b16 %hs0, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd_s8;\n\
             ld.global.nc.b16 %hs1, [%rd19];\n\
             // @E4M3X2_F16X2 %hsn0 %sca\n\
             // @E4M3X2_F16X2 %hsn1 %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_moe_sx_substeps(&mut out, "%rwn", "{%fu0, %fu1, %fu2, %fu3}");
    out.push_str(
        "    add.u64 %rd19, %rd26, %rd21; add.u64 %rd19, %rd19, %rd_w8; add.u64 %rd19, %rd19, %rd_w8;\n\
             ld.global.nc.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd_w8;\n\
             ld.global.nc.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd19];\n\
             add.u64 %rd19, %rd27, %rd22; add.u64 %rd19, %rd19, %rd_s8; add.u64 %rd19, %rd19, %rd_s8;\n\
             ld.global.nc.b16 %hsn0, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd_s8;\n\
             ld.global.nc.b16 %hsn1, [%rd19];\n\
             // @E4M3X2_F16X2 %hs0 %sca\n\
             // @E4M3X2_F16X2 %hs1 %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_moe_sx_substeps(&mut out, "%rw", "{%fg4, %fg5, %fg6, %fg7}");
    out.push_str(
        "    // @E4M3X2_F16X2 %hsn0 %sca\n\
             // @E4M3X2_F16X2 %hsn1 %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_moe_sx_substeps(&mut out, "%rwn", "{%fu4, %fu5, %fu6, %fu7}");
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r25, %r25, 4;\n\
             bra L_MG64_KB;\n\
         L_MG64_RED:\n\
             mov.u64 %rd8, s_x;\n\
             shl.b32 %r42, %r40, 13;\n\
             shl.b32 %r28, %r1, 9; shl.b32 %r29, %r2, 4; add.u32 %r28, %r28, %r29; add.u32 %r28, %r28, %r42;\n\
             cvt.u64.u32 %rd9, %r28; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9 +    0], {%fg0, %fg1, %fg2, %fg3};\n\
             st.shared.v4.f32 [%rd9 + 2048], {%fu0, %fu1, %fu2, %fu3};\n\
             st.shared.v4.f32 [%rd9 + 4096], {%fg4, %fg5, %fg6, %fg7};\n\
             st.shared.v4.f32 [%rd9 + 6144], {%fu4, %fu5, %fu6, %fu7};\n\
             bar.sync 0;\n\
             setp.ge.u32 %p2, %r1, 2; @%p2 bra L_MG64_NEXT;\n\
             shl.b32 %r38, %r1, 12; add.u32 %r38, %r38, %r42; add.u32 %r38, %r38, %r29;\n\
             cvt.u64.u32 %rd10, %r38; add.u64 %rd10, %rd8, %rd10;\n\
             shl.b32 %r38, %r1, 4; add.u32 %r8, %r7, %r38;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fg0", "%fg1", "%fg2", "%fg3");
    out.push_str(
        "    mul.rn.f32 %fg0, %fg0, %fgsc2; mul.rn.f32 %fg1, %fg1, %fgsc2;\n\
             mul.rn.f32 %fg2, %fg2, %fgsc2; mul.rn.f32 %fg3, %fg3, %fgsc2;\n\
             add.u64 %rd10, %rd10, 2048;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fu0", "%fu1", "%fu2", "%fu3");
    out.push_str(
        "    mul.rn.f32 %fu0, %fu0, %fusc2; mul.rn.f32 %fu1, %fu1, %fusc2;\n\
             mul.rn.f32 %fu2, %fu2, %fusc2; mul.rn.f32 %fu3, %fu3, %fusc2;\n\
             mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;\n\
             mul.rn.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fg1, %fg1, %ft1; mul.rn.f32 %fg1, %fg1, %fu1;\n\
             mul.rn.f32 %ft2, %fg2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 %fg2, %fg2, %ft2; mul.rn.f32 %fg2, %fg2, %fu2;\n\
             mul.rn.f32 %ft3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 %fg3, %fg3, %ft3; mul.rn.f32 %fg3, %fg3, %fu3;\n\
             shl.b32 %r28, %r4, 1; add.u32 %r28, %r6, %r28;\n\
             setp.lt.u32 %p3, %r28, %r10; @!%p3 bra L_MG64_NEXT;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;\n\
             ld.global.nc.u32 %r29, [%rd11];\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fg0;\n\
             st.global.f32 [%rd11 + 32], %fg2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r10; @!%p4 bra L_MG64_NEXT;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;\n\
             ld.global.nc.u32 %r29, [%rd11];\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fg1;\n\
             st.global.f32 [%rd11 + 32], %fg3;\n\
         L_MG64_NEXT:\n\
             add.u32 %r6, %r6, 8;\n\
             setp.ge.u32 %p7, %r6, %r10; @%p7 bra L_MG64_EXIT;\n\
             bar.sync 0;\n\
             bra L_MG64_T0;\n\
         L_MG64_EXIT:\n\
             ret;\n}\n\n",
    );

    out
}

/// Build Ampere `sm_86` fast35 PTX with software FP8/E4M3 & E2M1 macros expanded.
pub fn build_sm86_fast35_ptx(cc_major: u32, cc_minor: u32) -> String {
    let body = build_body();
    let mut expanded = String::with_capacity(body.len() + 32768);
    let _ = writeln!(expanded, ".version 8.0\n.target sm_80\n.address_size 64\n");
    for line in body.lines() {
        let trim = line.trim();
        if let Some(rest) = trim.strip_prefix("// @SM120_E2M1X4_F16X2 ") {
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 3);
            let _ = writeln!(
                expanded,
                "    // @E2M1X4_F16X2 {} {} {} %rt0 %rt1 %rt2",
                t[0], t[1], t[2]
            );
            continue;
        }
        expanded.push_str(line);
        expanded.push('\n');
    }
    crate::build_sm80_safe_fp8_fp4_ptx(&expanded, cc_major, cc_minor)
}
