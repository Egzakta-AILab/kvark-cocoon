//! Arena B V12 Domination Suite (`ptx_sm120_fast12.rs`):
//!  1. `sm120_nvfp4_smem_zstc_dec_bm8_bn16_sk4_f32` - 0-bank-conflict `8 KiB` SMEM `s_x` + `mma.m16n8k16.f32.f16.f16.f32`
//!     NVFP4 decode (`K % 512 == 0`, `M=1..64` `0-ULP` bit-identical to `fast9` `zstc_dec`!). Eliminates the 2.3x `M=8`
//!     L1 cache-thrashing bottleneck on RTX 5090 / 4090 / 3090 / 8 GB Laptop while preserving exact F32 accumulation.
//!  2. `sm120_nvfp4_smem_zstc_swiglu_bm8_bn16_sk4_f32` - Fused Gate+Up+SwiGLU sharing SMEM `s_x` across BOTH Gate and Up
//!     and all 4 warps (`0-ULP` == `fast9` `zstc_swiglu`), PLUS optional `+1` CTA for BF16 `shared_expert_gate` scalar
//!     so all 40 Qwen4 shared experts also use Tensor Core SwiGLU in 1 launch!
//!  3. `sm120_nvfp4_smem_zstc_multi3_bm8_bn16_sk4_f32` - 1-launch fused 2/3-matrix SMEM-ZSTC decode (`0-ULP` == `fast9`).
//!  4. `sm120_nvfp4_hc_down_inj_post_f32acc_bm8_f32` - Coalesced `v2.u32` `SK=4` NVFP4 `hc.down` + BF16 `hc.inject` with
//!     exact F32 dot-product accumulation (fixes `fast6`'s FP16-accum bug and replaces scalar `q4_nvfp4_g16_smalln_m8_f32`).
//!  5. `sm120_nvfp4_hc_up_gate_mix_f32acc_bm8_f32` - Zero-K-loop half-warp coalesced `v2.u32` NVFP4 `hc.up` + sigmoid +
//!     `mean_c(g * xn)` with exact F32 `s_d` SMEM and exact F32 dot-product accumulation (replaces scalar `q4_hc_up_gate_mix_nvfp4`).
//!
//! Brand-new PTX module (never loaded on Hopper `use_hopper_wgmma`, leaving all frozen
//! Hopper and prior PTX module hashes 0-ULP untouched).

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_fast12.rs")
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

/// Precompute 0-bank-conflict `s_x` store pointers (`%rd_sxs0` for even `s`, `%rd_sxs1` for odd `s`),
/// global load base (`%rd_xld`), load row predicate (`%p_ld`), SMEM MMA read base (`%rd_sx0`),
/// and 3-bit XOR swizzle mask (`%r_swz = ((r3 & 3) << 1) ^ (r4 >> 1)`).
/// Expects: `%r0=tid`, `%r1=warp(0..3)`, `%r3=lane>>2(0..7)`, `%r4=lane&3(0..3)`,
///          `%r6=m_base`, `%r24=take`, `%r12=K`, `%rd0=d_x`, shared `s_x[8192]`.
fn emit_smem_sx_setup(out: &mut String) {
    out.push_str(
        "    // Exact 0-bank-conflict involution on s_x[8 rows][128 slots of 8B] = 8192 B:\n\
         \x20   // slot_swz = slot_logical ^ ((row & 3) << 1) ^ ((slot_logical >> 4) & 1)\n\
         \x20   shr.u32 %r34, %r0, 4; and.b32 %r35, %r0, 15;\n\
         \x20   setp.lt.u32 %p_ld, %r34, %r24;\n\
         \x20   add.u32 %r36, %r6, %r34;\n\
         \x20   mul.wide.u32 %rd_xld, %r36, %r12; shl.b32 %r36, %r35, 2; cvt.u64.u32 %rd26, %r36;\n\
         \x20   add.u64 %rd_xld, %rd_xld, %rd26; shl.b64 %rd_xld, %rd_xld, 2; add.u64 %rd_xld, %rd0, %rd_xld;\n\
         \x20   and.b32 %r36, %r34, 3; shl.b32 %r36, %r36, 1; xor.b32 %r36, %r35, %r36;\n\
         \x20   shl.b32 %r34, %r34, 10;\n\
         \x20   mov.u64 %rd26, s_x;\n\
         \x20   shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs0, %rd26, %rd27;\n\
         \x20   xor.b32 %r36, %r36, 1; shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs1, %rd26, %rd27;\n\
         \x20   // MMA read base %rd_sx0 = &s_x[r3*1024 + w*256 + t*64], swizzle mask %r_swz = ((r3 & 3) << 1) ^ (t >> 1)\n\
         \x20   shl.b32 %r34, %r3, 10; shl.b32 %r35, %r1, 8; add.u32 %r34, %r34, %r35;\n\
         \x20   shl.b32 %r35, %r4, 6; add.u32 %r34, %r34, %r35;\n\
         \x20   cvt.u64.u32 %rd27, %r34; add.u64 %rd_sx0, %rd26, %rd27;\n\
         \x20   and.b32 %r35, %r3, 3; shl.b32 %r35, %r35, 1; shr.u32 %r36, %r4, 1; xor.b32 %r_swz, %r35, %r36;\n",
    );
}

/// Emit cooperative coalesced load of `8 x 512` f32 activations into `s_x` (f16x2) for outer K-block `%r25`.
fn emit_smem_sx_load(out: &mut String) {
    out.push_str("    cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd_xld, %rd24;\n");
    for s in 0..8usize {
        let g_off = s * 256;
        let s_off = s * 128;
        let sptr = if (s & 1) == 0 { "%rd_sxs0" } else { "%rd_sxs1" };
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%p_ld ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {g_off}];\n\
             \x20   @%p_ld cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;\n\
             \x20   @%p_ld cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
             \x20   st.shared.v2.b32 [{sptr} + {s_off}], {{%mb0, %mb1}};"
        );
    }
    out.push_str("    bar.sync 0;\n");
}

/// Emit 8 zero-bank-conflict SMEM-fed `m16n8k16.f32.f16.f16.f32` substeps (`0-ULP` == `fast9`).
fn emit_smem_zstc_substeps(out: &mut String, acc_tuple: &str) {
    for sub in 0..8usize {
        let w_idx = sub >> 1;
        let is_hi = (sub & 1) != 0;
        let wa = format!("%rw{w_idx}");
        let wb = format!("%rw{}", w_idx + 4);
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        let scb = if sub < 4 { "%scb0" } else { "%scb1" };
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   shr.u32 %r36, {wb}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc_tuple}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc_tuple};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc_tuple}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc_tuple};"
            );
        }
    }
}

/// Unpack 16 FP4 E2M1 nibbles (`%rw0, %rw1`) into 16 exact F32 weights (`%we0..%we7`, `%wo0..%wo7`)
/// and 1 E4M3FN byte (`%rs`) into `%fws`.
fn emit_unpack_nvfp4x16_f32(out: &mut String) {
    let _ = writeln!(
        out,
        "    cvt.u16.u32 %he0, %rs;\n\
         \x20   // @E4M3X2_F16X2 %he0 %wf0\n\
         \x20   mov.b32 {{%hs0, %hs1}}, %wf0;\n\
         \x20   cvt.f32.f16 %fws, %hs0;\n\
         \x20   // @SM120_E2M1X4_F16X2 %rw0 %wf0 %wf1\n\
         \x20   shr.u32 %rw_hi, %rw0, 16;\n\
         \x20   // @SM120_E2M1X4_F16X2 %rw_hi %wf2 %wf3\n\
         \x20   // @SM120_E2M1X4_F16X2 %rw1 %wf4 %wf5\n\
         \x20   shr.u32 %rw_hi, %rw1, 16;\n\
         \x20   // @SM120_E2M1X4_F16X2 %rw_hi %wf6 %wf7"
    );
    for k in 0..8 {
        let _ = writeln!(
            out,
            "    mov.b32 {{%hs0, %hs1}}, %wf{k}; cvt.f32.f16 %we{k}, %hs0; cvt.f32.f16 %wo{k}, %hs1;"
        );
    }
}

/// Exact F32 16-element dot product from global/shared `v4.f32` pointer `ptr` into `acc` scaled by `%fws`.
fn emit_f32_dot16_accum(out: &mut String, space: &str, ptr: &str, base_off: usize, acc: &str) {
    let o0 = base_off;
    let o1 = base_off + 16;
    let o2 = base_off + 32;
    let o3 = base_off + 48;
    let _ = writeln!(
        out,
        "    ld.{space}.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{ptr} + {o0}];\n\
         \x20   ld.{space}.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [{ptr} + {o1}];\n\
         \x20   mul.rn.f32 %fp0, %we0, %fx0; fma.rn.f32 %fp0, %wo0, %fx1, %fp0;\n\
         \x20   mul.rn.f32 %fp1, %we1, %fx2; fma.rn.f32 %fp1, %wo1, %fx3, %fp1;\n\
         \x20   mul.rn.f32 %fp2, %we2, %fx4; fma.rn.f32 %fp2, %wo2, %fx5, %fp2;\n\
         \x20   mul.rn.f32 %fp3, %we3, %fx6; fma.rn.f32 %fp3, %wo3, %fx7, %fp3;\n\
         \x20   ld.{space}.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{ptr} + {o2}];\n\
         \x20   ld.{space}.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [{ptr} + {o3}];\n\
         \x20   mul.rn.f32 %fp4, %we4, %fx0; fma.rn.f32 %fp4, %wo4, %fx1, %fp4;\n\
         \x20   mul.rn.f32 %fp5, %we5, %fx2; fma.rn.f32 %fp5, %wo5, %fx3, %fp5;\n\
         \x20   mul.rn.f32 %fp6, %we6, %fx4; fma.rn.f32 %fp6, %wo6, %fx5, %fp6;\n\
         \x20   mul.rn.f32 %fp7, %we7, %fx6; fma.rn.f32 %fp7, %wo7, %fx7, %fp7;\n\
         \x20   add.rn.f32 %fp0, %fp0, %fp4; add.rn.f32 %fp1, %fp1, %fp5;\n\
         \x20   add.rn.f32 %fp2, %fp2, %fp6; add.rn.f32 %fp3, %fp3, %fp7;\n\
         \x20   add.rn.f32 %fp0, %fp0, %fp2; add.rn.f32 %fp1, %fp1, %fp3;\n\
         \x20   add.rn.f32 %ft0, %fp0, %fp1;\n\
         \x20   fma.rn.f32 {acc}, %ft0, %fws, {acc};"
    );
}

/// Warp butterfly reduction of `reg` (F32).
fn emit_warp_reduce_f32(out: &mut String, reg: &str) {
    let _ = writeln!(
        out,
        "    shfl.sync.bfly.b32 %ft0, {reg}, 16, 0x1f, 0xffffffff; add.rn.f32 {reg}, {reg}, %ft0;\n\
         \x20   shfl.sync.bfly.b32 %ft0, {reg},  8, 0x1f, 0xffffffff; add.rn.f32 {reg}, {reg}, %ft0;\n\
         \x20   shfl.sync.bfly.b32 %ft0, {reg},  4, 0x1f, 0xffffffff; add.rn.f32 {reg}, {reg}, %ft0;\n\
         \x20   shfl.sync.bfly.b32 %ft0, {reg},  2, 0x1f, 0xffffffff; add.rn.f32 {reg}, {reg}, %ft0;\n\
         \x20   shfl.sync.bfly.b32 %ft0, {reg},  1, 0x1f, 0xffffffff; add.rn.f32 {reg}, {reg}, %ft0;"
    );
}

fn build_body() -> String {
    let mut out = String::with_capacity(64 * 1024);

    // ========================================================================
    // 1. sm120_nvfp4_smem_zstc_dec_bm8_bn16_sk4_f32
    //    0-bank-conflict SMEM s_x + mma.m16n8k16.f32.f16.f16.f32 (0-ULP == fast9!).
    //    Grid: (ceil(N/16), ceil(M/8), 1), Block: (128, 1, 1), K % 512 == 0.
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_smem_zstc_dec_bm8_bn16_sk4_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w,\n\
             .param .u64 p_s,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_out,\n\
             .param .u64 p_accum_scale,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .shared .align 16 .b8 s_red[2048];\n\
             .reg .pred %p<12>, %p_ld;\n\
             .reg .b16  %hsa, %hsb;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<40>, %rw<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs<2>, %rd_sx0;\n\
             .reg .f32  %fa<4>, %fx<8>, %fsc2;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w];\n\
             ld.param.u64 %rd2, [p_s];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_SD12_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;\n\
             shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             mul.wide.u32 %rd6, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             shl.b32 %r17, %r13, 3; cvt.u64.u32 %rd17, %r17;\n\
             // Add per-warp initial K-offset (w * 64B weights, w * 8B scales)\n\
             shl.b32 %r18, %r1, 6; cvt.u64.u32 %rd8, %r18; add.u64 %rd5, %rd5, %rd8;\n\
             shl.b32 %r18, %r1, 3; cvt.u64.u32 %rd8, %r18; add.u64 %rd6, %rd6, %rd8;\n",
    );
    emit_smem_sx_setup(&mut out);
    out.push_str(
        "    shr.u32 %r15, %r12, 9;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.u32 %r25, 0;\n\
         L_SD12_KB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_SD12_RED;\n",
    );
    emit_smem_sx_load(&mut out);
    out.push_str(
        "    shl.b32 %r28, %r25, 8; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             add.u64 %rd20, %rd20, %rd16;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
             shl.b32 %r28, %r25, 5; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9 ld.global.nc.b16 %hsa, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd17;\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd19];\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             // @E4M3X2_F16X2 %hsb %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_smem_zstc_substeps(&mut out, "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r25, %r25, 1;\n\
             bra L_SD12_KB;\n\
         L_SD12_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_SD12_EXIT;\n\
             setp.ne.u64 %p5, %rd4, 0;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_SD12_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @!%p5 bra L_SD12_S0;\n\
             cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];\n\
             @%p9  ld.global.f32 %fx1, [%rd11];      @%p9  fma.rn.f32 %fa0, %fa0, %fx0, %fx1;\n\
             @%p10 ld.global.f32 %fx2, [%rd11 + 32]; @%p10 fma.rn.f32 %fa2, %fa2, %fx0, %fx2;\n\
         L_SD12_S0:\n\
             @%p9  st.global.f32 [%rd11], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_SD12_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @!%p5 bra L_SD12_S1;\n\
             cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];\n\
             @%p9  ld.global.f32 %fx1, [%rd11];      @%p9  fma.rn.f32 %fa1, %fa1, %fx0, %fx1;\n\
             @%p10 ld.global.f32 %fx2, [%rd11 + 32]; @%p10 fma.rn.f32 %fa3, %fa3, %fx0, %fx2;\n\
         L_SD12_S1:\n\
             @%p9  st.global.f32 [%rd11], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa3;\n\
         L_SD12_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 2. sm120_nvfp4_smem_zstc_swiglu_bm8_bn16_sk4_f32
    //    Fused Gate+Up+SwiGLU sharing SMEM s_x across Gate+Up & 4 warps (0-ULP == fast9!),
    //    PLUS optional +1 CTA (`ctaid.x == ceil(I/16)`) for BF16 `shared_expert_gate` scalar!
    //    Grid: (ceil(I/16) + has_scalar, ceil(M/8), 1), Block: (128, 1, 1), K % 512 == 0.
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_smem_zstc_swiglu_bm8_bn16_sk4_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wg,\n\
             .param .u64 p_sg,\n\
             .param .f32 p_s2g,\n\
             .param .u64 p_wu,\n\
             .param .u64 p_su,\n\
             .param .f32 p_s2u,\n\
             .param .u64 p_out,\n\
             .param .u64 p_w_scalar_bf16,\n\
             .param .u64 p_out_scalar,\n\
             .param .u32 p_M,\n\
             .param .u32 p_I,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .shared .align 16 .b8 s_red[4096];\n\
             .reg .pred %p<12>, %p_ld, %p_sc;\n\
             .reg .b16  %hsa, %hsb;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<40>, %rw<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs<2>, %rd_sx0;\n\
             .reg .f32  %fg<4>, %fu<4>, %fs<8>, %fw<8>, %fx<8>, %ft<4>, %fsg, %fsu;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_wg]; ld.param.u64 %rd2, [p_sg]; ld.param.f32 %fsg, [p_s2g];\n\
             ld.param.u64 %rd21, [p_wu]; ld.param.u64 %rd22, [p_su]; ld.param.f32 %fsu, [p_s2u];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_SS12_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             setp.ge.u32 %p_sc, %r5, %r11;\n\
             @%p_sc bra L_SS12_SCALAR;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             mul.wide.u32 %rd14, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd14, %rd14, %rd8;\n\
             shl.b32 %r18, %r1, 6; cvt.u64.u32 %rd8, %r18; add.u64 %rd14, %rd14, %rd8;\n\
             add.u64 %rd5, %rd1, %rd14; add.u64 %rd25, %rd21, %rd14;\n\
             shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             mul.wide.u32 %rd15, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd15, %rd15, %rd8;\n\
             shl.b32 %r18, %r1, 3; cvt.u64.u32 %rd8, %r18; add.u64 %rd15, %rd15, %rd8;\n\
             add.u64 %rd6, %rd2, %rd15; add.u64 %rd18, %rd22, %rd15;\n\
             shl.b32 %r17, %r13, 3; cvt.u64.u32 %rd17, %r17;\n",
    );
    emit_smem_sx_setup(&mut out);
    out.push_str(
        "    shr.u32 %r15, %r12, 9;\n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
             mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;\n\
             mov.u32 %r25, 0;\n\
         L_SS12_KB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_SS12_RED;\n",
    );
    emit_smem_sx_load(&mut out);
    out.push_str(
        "    // Gate\n\
             shl.b32 %r28, %r25, 8; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             add.u64 %rd20, %rd20, %rd16;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
             shl.b32 %r28, %r25, 5; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9 ld.global.nc.b16 %hsa, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd17;\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd19];\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             // @E4M3X2_F16X2 %hsb %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_smem_zstc_substeps(&mut out, "{%fg0, %fg1, %fg2, %fg3}");
    out.push_str(
        "    // Up (reuses s_x in SMEM -- zero extra global X traffic!)\n\
             shl.b32 %r28, %r25, 8; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd25, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             add.u64 %rd20, %rd20, %rd16;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
             shl.b32 %r28, %r25, 5; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd18, %rd19;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9 ld.global.nc.b16 %hsa, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd17;\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd19];\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             // @E4M3X2_F16X2 %hsb %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_smem_zstc_substeps(&mut out, "{%fu0, %fu1, %fu2, %fu3}");
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r25, %r25, 1;\n\
             bra L_SS12_KB;\n\
         L_SS12_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9 +    0], {%fg0, %fg1, %fg2, %fg3};\n\
             st.shared.v4.f32 [%rd9 + 2048], {%fu0, %fu1, %fu2, %fu3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_SS12_EXIT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce(&mut out, "%rd10", "%fg0", "%fg1", "%fg2", "%fg3");
    out.push_str(
        "    mul.rn.f32 %fg0, %fg0, %fsg; mul.rn.f32 %fg1, %fg1, %fsg;\n\
             mul.rn.f32 %fg2, %fg2, %fsg; mul.rn.f32 %fg3, %fg3, %fsg;\n\
             add.u64 %rd10, %rd10, 2048;\n",
    );
    emit_sk4_tree_reduce(&mut out, "%rd10", "%fu0", "%fu1", "%fu2", "%fu3");
    out.push_str(
        "    mul.rn.f32 %fu0, %fu0, %fsu; mul.rn.f32 %fu1, %fu1, %fsu;\n\
             mul.rn.f32 %fu2, %fu2, %fsu; mul.rn.f32 %fu3, %fu3, %fsu;\n\
             mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;\n\
             mul.rn.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fg1, %fg1, %ft1; mul.rn.f32 %fg1, %fg1, %fu1;\n\
             mul.rn.f32 %ft2, %fg2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 %fg2, %fg2, %ft2; mul.rn.f32 %fg2, %fg2, %fu2;\n\
             mul.rn.f32 %ft3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 %fg3, %fg3, %ft3; mul.rn.f32 %fg3, %fg3, %fu3;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_SS12_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fg0;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fg2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_SS12_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fg1;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fg3;\n\
             ret;\n\
         L_SS12_SCALAR:\n\
             // +1 parallel CTA: exact F32 sigmoid(dot(x[m], w_scalar_bf16)) for m_base..m_base+take\n\
             ld.param.u64 %rd4, [p_w_scalar_bf16];\n\
             ld.param.u64 %rd5, [p_out_scalar];\n\
             setp.eq.u64 %p0, %rd4, 0; @%p0 bra L_SS12_EXIT;\n\
             cvt.u64.u32 %rd16, %r12; shl.b64 %rd16, %rd16, 2;\n",
    );
    for r in 0..8 {
        let _ = writeln!(out, "    mov.f32 %fs{r}, 0.0;");
    }
    out.push_str(
        "    shl.b32 %r18, %r0, 3;\n\
             mul.wide.u32 %rd7, %r6, %r12; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         L_SS12_SCL:\n\
             setp.ge.u32 %p1, %r18, %r12; @%p1 bra L_SS12_SCRED;\n\
             cvt.u64.u32 %rd14, %r18; shl.b64 %rd15, %rd14, 1; add.u64 %rd15, %rd4, %rd15;\n\
             ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd15];\n\
             shl.b32 %r25, %rw0, 16; mov.b32 %fw0, %r25; and.b32 %r25, %rw0, 0xFFFF0000; mov.b32 %fw1, %r25;\n\
             shl.b32 %r25, %rw1, 16; mov.b32 %fw2, %r25; and.b32 %r25, %rw1, 0xFFFF0000; mov.b32 %fw3, %r25;\n\
             shl.b32 %r25, %rw2, 16; mov.b32 %fw4, %r25; and.b32 %r25, %rw2, 0xFFFF0000; mov.b32 %fw5, %r25;\n\
             shl.b32 %r25, %rw3, 16; mov.b32 %fw6, %r25; and.b32 %r25, %rw3, 0xFFFF0000; mov.b32 %fw7, %r25;\n\
             shl.b64 %rd17, %rd14, 2; add.u64 %rd17, %rd7, %rd17;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p2, {r}, %r24; @!%p2 bra L_SS12_SCN;");
            out.push_str("    add.u64 %rd17, %rd17, %rd16;\n");
        }
        let _ = writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd17 +  0];\n\
             \x20   ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd17 + 16];\n\
             \x20   fma.rn.f32 %fs{r}, %fw0, %fx0, %fs{r}; fma.rn.f32 %fs{r}, %fw1, %fx1, %fs{r};\n\
             \x20   fma.rn.f32 %fs{r}, %fw2, %fx2, %fs{r}; fma.rn.f32 %fs{r}, %fw3, %fx3, %fs{r};\n\
             \x20   fma.rn.f32 %fs{r}, %fw4, %fx4, %fs{r}; fma.rn.f32 %fs{r}, %fw5, %fx5, %fs{r};\n\
             \x20   fma.rn.f32 %fs{r}, %fw6, %fx6, %fs{r}; fma.rn.f32 %fs{r}, %fw7, %fx7, %fs{r};"
        );
    }
    out.push_str(
        "L_SS12_SCN:\n\
             add.u32 %r18, %r18, 1024; bra L_SS12_SCL;\n\
         L_SS12_SCRED:\n\
             mov.u64 %rd8, s_red; setp.eq.u32 %p3, %r2, 0;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p2, {r}, %r24; @!%p2 bra L_SS12_SCSYNC;");
        }
        emit_warp_reduce_f32(&mut out, &format!("%fs{r}"));
        let base = r * 4;
        let _ = writeln!(
            out,
            "    add.u32 %r26, %r1, {base}; cvt.u64.u32 %rd9, %r26; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd8, %rd9;\n\
             \x20   @%p3 st.shared.f32 [%rd9], %fs{r};"
        );
    }
    out.push_str(
        "L_SS12_SCSYNC:\n\
             bar.sync 0;\n\
             setp.ge.u32 %p4, %r0, %r24; @%p4 bra L_SS12_EXIT;\n\
             shl.b32 %r26, %r0, 4; cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9];\n\
             add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;\n\
             mul.rn.f32 %ft0, %fx0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0;\n\
             add.u32 %r29, %r6, %r0; cvt.u64.u32 %rd11, %r29; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd5, %rd11;\n\
             st.global.f32 [%rd11], %ft0;\n\
         L_SS12_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 3. sm120_nvfp4_smem_zstc_multi3_bm8_bn16_sk4_f32
    //    1-launch fused 2/3-matrix SMEM-ZSTC decode (0-ULP == fast9!).
    //    Grid: (t0 + t1 + t2, ceil(M/8), 1), Block: (128, 1, 1), K % 512 == 0.
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_smem_zstc_multi3_bm8_bn16_sk4_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w0, .param .u64 p_s0, .param .f32 p_sc0, .param .u64 p_o0, .param .u32 p_n0, .param .u32 p_t0,\n\
             .param .u64 p_w1, .param .u64 p_s1, .param .f32 p_sc1, .param .u64 p_o1, .param .u32 p_n1, .param .u32 p_t1,\n\
             .param .u64 p_w2, .param .u64 p_s2, .param .f32 p_sc2, .param .u64 p_o2, .param .u32 p_n2,\n\
             .param .u32 p_M,  .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .shared .align 16 .b8 s_red[2048];\n\
             .reg .pred %p<12>, %p_ld;\n\
             .reg .b16  %hsa, %hsb;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<40>, %rw<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs<2>, %rd_sx0;\n\
             .reg .f32  %fa<4>, %fx<8>, %fsc2;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r30, [p_t0]; ld.param.u32 %r31, [p_t1];\n\
             mov.u32 %r32, %ctaid.x;\n\
             setp.lt.u32 %p0, %r32, %r30; @%p0 bra L_SM12_M0;\n\
             sub.u32 %r32, %r32, %r30;\n\
             setp.lt.u32 %p0, %r32, %r31; @%p0 bra L_SM12_M1;\n\
             sub.u32 %r32, %r32, %r31;\n\
             ld.param.u64 %rd1, [p_w2]; ld.param.u64 %rd2, [p_s2]; ld.param.f32 %fsc2, [p_sc2]; ld.param.u64 %rd3, [p_o2]; ld.param.u32 %r11, [p_n2];\n\
             bra L_SM12_SEL;\n\
         L_SM12_M0:\n\
             ld.param.u64 %rd1, [p_w0]; ld.param.u64 %rd2, [p_s0]; ld.param.f32 %fsc2, [p_sc0]; ld.param.u64 %rd3, [p_o0]; ld.param.u32 %r11, [p_n0];\n\
             bra L_SM12_SEL;\n\
         L_SM12_M1:\n\
             ld.param.u64 %rd1, [p_w1]; ld.param.u64 %rd2, [p_s1]; ld.param.f32 %fsc2, [p_sc1]; ld.param.u64 %rd3, [p_o1]; ld.param.u32 %r11, [p_n1];\n\
         L_SM12_SEL:\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shl.b32 %r5, %r32, 4;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_SM12_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;\n\
             shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             mul.wide.u32 %rd6, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             shl.b32 %r17, %r13, 3; cvt.u64.u32 %rd17, %r17;\n\
             shl.b32 %r18, %r1, 6; cvt.u64.u32 %rd8, %r18; add.u64 %rd5, %rd5, %rd8;\n\
             shl.b32 %r18, %r1, 3; cvt.u64.u32 %rd8, %r18; add.u64 %rd6, %rd6, %rd8;\n",
    );
    emit_smem_sx_setup(&mut out);
    out.push_str(
        "    shr.u32 %r15, %r12, 9;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.u32 %r25, 0;\n\
         L_SM12_KB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_SM12_RED;\n",
    );
    emit_smem_sx_load(&mut out);
    out.push_str(
        "    shl.b32 %r28, %r25, 8; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             add.u64 %rd20, %rd20, %rd16;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
             shl.b32 %r28, %r25, 5; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9 ld.global.nc.b16 %hsa, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd17;\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd19];\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             // @E4M3X2_F16X2 %hsb %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_smem_zstc_substeps(&mut out, "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r25, %r25, 1;\n\
             bra L_SM12_KB;\n\
         L_SM12_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_SM12_EXIT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_SM12_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_SM12_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa3;\n\
         L_SM12_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 4. sm120_nvfp4_hc_down_inj_post_f32acc_bm8_f32
    //    Coalesced v2.u32 SK=4 NVFP4 hc.down (+SiLU) & BF16 hc.inject (+2*sig)
    //    with EXACT F32 dot-product accumulation (fixes fast6 FP16-accum bug!).
    //    Grid: (N + N_inj, ceil(M/8), 1), Block: 128, K % 512 == 0, M=1..64 BI64!
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_hc_down_inj_post_f32acc_bm8_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w_u8,\n\
             .param .u64 p_s_e4m3,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_out,\n\
             .param .u64 p_w_inj_bf16,\n\
             .param .u64 p_out_inj,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K,\n\
             .param .f32 p_inv_hc\n\
         )\n\
         {\n\
             .shared .align 16 .f32 s_red[32];\n\
             .reg .pred %p<12>, %p_inj, %p_m1;\n\
             .reg .b16  %he0, %hs<2>;\n\
             .reg .b32  %wf<8>;\n\
             .reg .u32  %r<36>, %rw<4>, %rw_hi, %rs, %rt<3>;\n\
             .reg .u64  %rd<26>, %rd_w, %rd_s, %rd_x0, %rd_xstep;\n\
             .reg .f32  %fa<8>, %fx<8>, %we<8>, %wo<8>, %fp<8>, %ft0, %fws, %fsc2, %finv;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_w_inj_bf16];\n\
             ld.param.u64 %rd5, [p_out_inj];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_N];\n\
             ld.param.u32 %r12, [p_K];\n\
             ld.param.f32 %finv, [p_inv_hc];\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_HCD12_EXIT;\n\
             sub.u32 %r13, %r10, %r6; min.u32 %r13, %r13, 8;\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             mov.u32 %r5, %ctaid.x;\n\
             setp.ge.u32 %p_inj, %r5, %r11;\n\
             cvt.u64.u32 %rd_xstep, %r12; shl.b64 %rd_xstep, %rd_xstep, 2;\n",
    );
    for r in 0..8 {
        let _ = writeln!(out, "    mov.f32 %fa{r}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p_m1, %r13, 1;\n\
             @%p_inj bra L_HCD12_INJ;\n\
             shr.u32 %r14, %r12, 9; shr.u32 %r15, %r12, 1; shr.u32 %r16, %r12, 4;\n\
             shl.b32 %r17, %r2, 3; shl.b32 %r19, %r2, 6;\n\
             mul.wide.u32 %rd10, %r5, %r15; cvt.u64.u32 %rd11, %r17; add.u64 %rd_w, %rd1, %rd10; add.u64 %rd_w, %rd_w, %rd11;\n\
             mul.wide.u32 %rd10, %r5, %r16; cvt.u64.u32 %rd11, %r2;  add.u64 %rd_s, %rd2, %rd10; add.u64 %rd_s, %rd_s, %rd11;\n\
             mul.wide.u32 %rd10, %r6, %r12; shl.b64 %rd10, %rd10, 2; cvt.u64.u32 %rd11, %r19; add.u64 %rd_x0, %rd0, %rd10; add.u64 %rd_x0, %rd_x0, %rd11;\n\
             mov.u32 %r20, %r1;\n\
             @!%p_m1 bra L_HCD12_NV_GEN;\n\
         L_HCD12_NV_M1:\n\
             setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_HCD12_RED;\n\
             shl.b32 %r21, %r20, 8;  cvt.u64.u32 %rd15, %r21;\n\
             shl.b32 %r22, %r20, 5;  cvt.u64.u32 %rd16, %r22;\n\
             shl.b32 %r23, %r20, 11; cvt.u64.u32 %rd17, %r23;\n\
             add.u64 %rd18, %rd_w, %rd15; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18];\n\
             add.u64 %rd19, %rd_s, %rd16; ld.global.nc.u8 %rs, [%rd19];\n\
             add.u64 %rd20, %rd_x0, %rd17;\n",
    );
    emit_unpack_nvfp4x16_f32(&mut out);
    emit_f32_dot16_accum(&mut out, "global.nc", "%rd20", 0, "%fa0");
    out.push_str(
        "    add.u32 %r20, %r20, 4; bra L_HCD12_NV_M1;\n\
         L_HCD12_NV_GEN:\n\
             setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_HCD12_RED;\n\
             shl.b32 %r21, %r20, 8;  cvt.u64.u32 %rd15, %r21;\n\
             shl.b32 %r22, %r20, 5;  cvt.u64.u32 %rd16, %r22;\n\
             shl.b32 %r23, %r20, 11; cvt.u64.u32 %rd17, %r23;\n\
             add.u64 %rd18, %rd_w, %rd15; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18];\n\
             add.u64 %rd19, %rd_s, %rd16; ld.global.nc.u8 %rs, [%rd19];\n",
    );
    emit_unpack_nvfp4x16_f32(&mut out);
    out.push_str("    add.u64 %rd20, %rd_x0, %rd17;\n");
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_HCD12_NV_NEXT;");
            out.push_str("    add.u64 %rd20, %rd20, %rd_xstep;\n");
        }
        emit_f32_dot16_accum(&mut out, "global.nc", "%rd20", 0, &format!("%fa{r}"));
    }
    out.push_str(
        "L_HCD12_NV_NEXT:\n\
             add.u32 %r20, %r20, 4; bra L_HCD12_NV_GEN;\n\
         L_HCD12_INJ:\n\
             sub.u32 %r24, %r5, %r11;\n\
             mul.wide.u32 %rd10, %r24, %r12; shl.b64 %rd10, %rd10, 1; add.u64 %rd_w, %rd4, %rd10;\n\
             shl.b32 %r17, %r2, 4; cvt.u64.u32 %rd11, %r17; add.u64 %rd_w, %rd_w, %rd11;\n\
             shl.b32 %r19, %r2, 5;\n\
             mul.wide.u32 %rd10, %r6, %r12; shl.b64 %rd10, %rd10, 2; cvt.u64.u32 %rd11, %r19; add.u64 %rd_x0, %rd0, %rd10; add.u64 %rd_x0, %rd_x0, %rd11;\n\
             shr.u32 %r14, %r12, 8;\n\
             mov.u32 %r20, %r1;\n\
         L_HCD12_BF_LOOP:\n\
             setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_HCD12_RED;\n\
             shl.b32 %r21, %r20, 9;  cvt.u64.u32 %rd15, %r21; add.u64 %rd18, %rd_w, %rd15;\n\
             ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd18];\n\
             shl.b32 %r25, %rw0, 16; mov.b32 %we0, %r25; and.b32 %r25, %rw0, 0xffff0000; mov.b32 %we1, %r25;\n\
             shl.b32 %r25, %rw1, 16; mov.b32 %we2, %r25; and.b32 %r25, %rw1, 0xffff0000; mov.b32 %we3, %r25;\n\
             shl.b32 %r25, %rw2, 16; mov.b32 %we4, %r25; and.b32 %r25, %rw2, 0xffff0000; mov.b32 %we5, %r25;\n\
             shl.b32 %r25, %rw3, 16; mov.b32 %we6, %r25; and.b32 %r25, %rw3, 0xffff0000; mov.b32 %we7, %r25;\n\
             shl.b32 %r23, %r20, 10; cvt.u64.u32 %rd17, %r23; add.u64 %rd20, %rd_x0, %rd17;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_HCD12_BF_NEXT;");
            out.push_str("    add.u64 %rd20, %rd20, %rd_xstep;\n");
        }
        let _ = writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd20 +  0];\n\
             \x20   ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd20 + 16];\n\
             \x20   fma.rn.f32 %fa{r}, %we0, %fx0, %fa{r}; fma.rn.f32 %fa{r}, %we1, %fx1, %fa{r};\n\
             \x20   fma.rn.f32 %fa{r}, %we2, %fx2, %fa{r}; fma.rn.f32 %fa{r}, %we3, %fx3, %fa{r};\n\
             \x20   fma.rn.f32 %fa{r}, %we4, %fx4, %fa{r}; fma.rn.f32 %fa{r}, %we5, %fx5, %fa{r};\n\
             \x20   fma.rn.f32 %fa{r}, %we6, %fx6, %fa{r}; fma.rn.f32 %fa{r}, %we7, %fx7, %fa{r};"
        );
    }
    out.push_str(
        "L_HCD12_BF_NEXT:\n\
             add.u32 %r20, %r20, 4; bra L_HCD12_BF_LOOP;\n\
         L_HCD12_RED:\n\
             mov.u64 %rd20, s_red; setp.eq.u32 %p2, %r2, 0;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_HCD12_RSYNC;");
        }
        emit_warp_reduce_f32(&mut out, &format!("%fa{r}"));
        let base = r * 4;
        let _ = writeln!(
            out,
            "    add.u32 %r22, %r1, {base}; cvt.u64.u32 %rd21, %r22; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd20, %rd21;\n\
             \x20   @%p2 st.shared.f32 [%rd21], %fa{r};"
        );
    }
    out.push_str(
        "L_HCD12_RSYNC:\n\
             bar.sync 0;\n\
             setp.ge.u32 %p3, %r0, %r13; @%p3 bra L_HCD12_EXIT;\n\
             shl.b32 %r26, %r0, 4; cvt.u64.u32 %rd22, %r26; add.u64 %rd22, %rd20, %rd22;\n\
             ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd22];\n\
             add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;\n\
             add.u32 %r24, %r6, %r0;\n\
             @%p_inj bra L_HCD12_WR_INJ;\n\
             mul.rn.f32 %fx0, %fx0, %fsc2;\n\
             setp.gt.f32 %p4, %finv, 0.0; @!%p4 bra L_HCD12_ST_D;\n\
             mul.rn.f32 %fx0, %fx0, %finv;\n\
             mul.rn.f32 %ft0, %fx0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             mul.rn.f32 %fx0, %fx0, %ft0;\n\
         L_HCD12_ST_D:\n\
             mul.wide.u32 %rd23, %r24, %r11; cvt.u64.u32 %rd24, %r5; add.u64 %rd23, %rd23, %rd24;\n\
             shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd3, %rd23;\n\
             st.global.f32 [%rd23], %fx0; ret;\n\
         L_HCD12_WR_INJ:\n\
             mul.rn.f32 %fx0, %fx0, %finv;\n\
             mul.rn.f32 %ft0, %fx0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             add.rn.f32 %fx0, %ft0, %ft0;\n\
             sub.u32 %r25, %r5, %r11; shl.b32 %r26, %r24, 2; add.u32 %r26, %r26, %r25;\n\
             cvt.u64.u32 %rd23, %r26; shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd5, %rd23;\n\
             st.global.f32 [%rd23], %fx0;\n\
         L_HCD12_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 5. sm120_nvfp4_hc_up_gate_mix_f32acc_bm8_f32
    //    Zero-K-loop half-warp coalesced v2.u32 NVFP4 hc.up (lr=256) + sigmoid + mean_c(g * xn)
    //    with EXACT F32 s_d[2048] SMEM (8 KiB) & EXACT F32 dot-product accumulation!
    //    Grid: (ceil(H/8), ceil(M/8), 1), Block: 128, M=1..64 BI64!
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_hc_up_gate_mix_f32acc_bm8_f32(\n\
             .param .u64 p_d,\n\
             .param .u64 p_w_u8,\n\
             .param .u64 p_s_e4m3,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_xn,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_H,\n\
             .param .u32 p_hc_count\n\
         )\n\
         {\n\
             .shared .align 16 .f32 s_d[2048];\n\
             .reg .pred %p<12>, %p_hl0, %p_v;\n\
             .reg .b16  %he0, %hs<2>;\n\
             .reg .b32  %wf<8>;\n\
             .reg .u32  %r<32>, %rw<2>, %rw_hi, %rs, %rt<3>;\n\
             .reg .u64  %rd<24>, %rd_d0, %rd_sd, %rd_w, %rd_s, %rd_xn, %rd_xn_m;\n\
             .reg .f32  %fa<8>, %fm<8>, %fx<8>, %we<8>, %wo<8>, %fp<8>, %ft0, %fws, %fsc2, %fg, %fxv, %finv;\n\
             ld.param.u64 %rd0, [p_d];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_xn];\n\
             ld.param.u64 %rd4, [p_out];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_H];\n\
             ld.param.u32 %r12, [p_hc_count];\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_HCU12_EXIT;\n\
             sub.u32 %r13, %r10, %r6; min.u32 %r13, %r13, 8;\n\
             mov.u32 %r0, %tid.x;\n\
             // Cooperative load d[0..take, 0..256] (exact f32) into s_d[8 rows x 256 f32] (8 KiB)\n\
             shl.b32 %r14, %r6, 8; add.u32 %r14, %r14, %r0; add.u32 %r14, %r14, %r0;\n\
             cvt.u64.u32 %rd_d0, %r14; shl.b64 %rd_d0, %rd_d0, 2; add.u64 %rd_d0, %rd0, %rd_d0;\n\
             mov.u64 %rd_sd, s_d; cvt.u64.u32 %rd10, %r0; shl.b64 %rd10, %rd10, 3; add.u64 %rd_sd, %rd_sd, %rd10;\n",
    );
    for r in 0..8 {
        let so = r * 1024;
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_HCU12_DLD_DN;");
            out.push_str("    add.u64 %rd_d0, %rd_d0, 1024;\n");
        }
        let _ = writeln!(
            out,
            "    ld.global.nc.v2.f32 {{%fx0, %fx1}}, [%rd_d0];\n\
             \x20   st.shared.v2.f32 [%rd_sd + {so}], {{%fx0, %fx1}};"
        );
    }
    out.push_str(
        "L_HCU12_DLD_DN:\n\
             bar.sync 0;\n\
             shr.u32 %r1, %r0, 4; and.b32 %r2, %r0, 15;\n\
             setp.eq.u32 %p_hl0, %r2, 0;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3; add.u32 %r5, %r5, %r1;\n\
             setp.lt.u32 %p_v, %r5, %r11;\n\
             @!%p_v bra L_HCU12_EXIT;\n\
             // s_d read base for hl: hl * 16 f32 = hl * 64 bytes\n\
             shl.b32 %r15, %r2, 6; mov.u64 %rd_sd, s_d; cvt.u64.u32 %rd10, %r15; add.u64 %rd_sd, %rd_sd, %rd10;\n\
             mul.lo.u32 %r16, %r11, %r12; cvt.u64.u32 %rd_xn_m, %r16; shl.b64 %rd_xn_m, %rd_xn_m, 2;\n",
    );
    for r in 0..8 {
        let _ = writeln!(out, "    mov.f32 %fm{r}, 0.0;");
    }
    out.push_str(
        "    mov.u32 %r9, 0;\n\
         L_HCU12_C:\n\
             setp.ge.u32 %p0, %r9, %r12; @%p0 bra L_HCU12_FIN;\n\
             mul.lo.u32 %r17, %r9, %r11; add.u32 %r17, %r17, %r5;\n\
             shl.b32 %r18, %r2, 3;\n\
             cvt.u64.u32 %rd10, %r17; shl.b64 %rd10, %rd10, 7; cvt.u64.u32 %rd11, %r18; add.u64 %rd_w, %rd1, %rd10; add.u64 %rd_w, %rd_w, %rd11;\n\
             cvt.u64.u32 %rd10, %r17; shl.b64 %rd10, %rd10, 4; cvt.u64.u32 %rd11, %r2;  add.u64 %rd_s, %rd2, %rd10; add.u64 %rd_s, %rd_s, %rd11;\n\
             ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd_w];\n\
             ld.global.nc.u8 %rs, [%rd_s];\n",
    );
    emit_unpack_nvfp4x16_f32(&mut out);
    out.push_str(
        "    mul.wide.u32 %rd_xn, %r6, %r16; cvt.u64.u32 %rd10, %r17; add.u64 %rd_xn, %rd_xn, %rd10;\n\
             shl.b64 %rd_xn, %rd_xn, 2; add.u64 %rd_xn, %rd3, %rd_xn;\n",
    );
    for r in 0..8 {
        let so = r * 1024;
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_HCU12_CN;");
            out.push_str("    add.u64 %rd_xn, %rd_xn, %rd_xn_m;\n");
        }
        let _ = writeln!(out, "    mov.f32 %fa{r}, 0.0;");
        emit_f32_dot16_accum(&mut out, "shared", "%rd_sd", so, &format!("%fa{r}"));
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft0, %fa{r}, 8, 0x1f, 0xffffffff; add.rn.f32 %fa{r}, %fa{r}, %ft0;\n\
             \x20   shfl.sync.bfly.b32 %ft0, %fa{r}, 4, 0x1f, 0xffffffff; add.rn.f32 %fa{r}, %fa{r}, %ft0;\n\
             \x20   shfl.sync.bfly.b32 %ft0, %fa{r}, 2, 0x1f, 0xffffffff; add.rn.f32 %fa{r}, %fa{r}, %ft0;\n\
             \x20   shfl.sync.bfly.b32 %ft0, %fa{r}, 1, 0x1f, 0xffffffff; add.rn.f32 %fa{r}, %fa{r}, %ft0;\n\
             \x20   @%p_hl0 mul.rn.f32 %fg, %fa{r}, %fsc2;\n\
             \x20   @%p_hl0 mul.rn.f32 %fg, %fg, 0fBFB8AA3B; @%p_hl0 ex2.approx.f32 %fg, %fg; @%p_hl0 add.rn.f32 %fg, %fg, 1.0; @%p_hl0 rcp.rn.f32 %fg, %fg;\n\
             \x20   @%p_hl0 ld.global.nc.f32 %fxv, [%rd_xn]; @%p_hl0 fma.rn.f32 %fm{r}, %fg, %fxv, %fm{r};"
        );
    }
    out.push_str(
        "L_HCU12_CN:\n\
             add.u32 %r9, %r9, 1; bra L_HCU12_C;\n\
         L_HCU12_FIN:\n\
             @!%p_hl0 bra L_HCU12_EXIT;\n\
             cvt.rn.f32.u32 %finv, %r12; rcp.rn.f32 %finv, %finv;\n\
             cvt.u64.u32 %rd12, %r11; shl.b64 %rd12, %rd12, 2;\n\
             mul.wide.u32 %rd13, %r6, %r11; cvt.u64.u32 %rd14, %r5; add.u64 %rd13, %rd13, %rd14;\n\
             shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_HCU12_EXIT;");
            out.push_str("    add.u64 %rd13, %rd13, %rd12;\n");
        }
        let _ = writeln!(out, "    mul.rn.f32 %fm{r}, %fm{r}, %finv; st.global.f32 [%rd13], %fm{r};");
    }
    out.push_str("L_HCU12_EXIT:\n    ret;\n}\n\n");

    out
}

/// Build native Blackwell (`sm_120a` / `sm_121a`, PTX 8.7) PTX using hardware `cvt.rn.f16x2.e2m1x2` & `e4m3x2`.
pub fn build_native_blackwell_ptx(target_arch: &str) -> String {
    let raw = build_body();
    let mut out = String::with_capacity(raw.len() + 8192);
    let _ = writeln!(out, ".version 8.7\n.target {target_arch}\n.address_size 64\n");
    for line in raw.lines() {
        let trim = line.trim();
        if let Some(rest) = trim.strip_prefix("// @E4M3X2_F16X2 ") {
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 2);
            let _ = writeln!(out, "    cvt.rn.f16x2.e4m3x2 {}, {};", t[1], t[0]);
            continue;
        }
        if let Some(rest) = trim.strip_prefix("// @SM120_E2M1X4_F16X2 ") {
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 3);
            let (src, dlo, dhi) = (t[0], t[1], t[2]);
            let _ = writeln!(
                out,
                "    {{\n\
                 \x20       .reg .b8 %_b0, %_b1, %_b2, %_b3;\n\
                 \x20       mov.b32 {{%_b0, %_b1, %_b2, %_b3}}, {src};\n\
                 \x20       cvt.rn.f16x2.e2m1x2 {dlo}, %_b0;\n\
                 \x20       cvt.rn.f16x2.e2m1x2 {dhi}, %_b1;\n\
                 \x20   }}"
            );
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// Build portable SM80+ (`sm_80`/`sm_86`/`sm_89`/`sm_90`/`sm_120`) PTX using fast bitwise `prmt` FP4/E4M3 unpack.
pub fn build_portable_ptx(cc_major: u32, cc_minor: u32) -> String {
    let raw = build_body();
    let mut pre = String::with_capacity(raw.len() + 8192);
    pre.push_str(".version 8.0\n.target sm_80\n.address_size 64\n\n");
    for line in raw.lines() {
        let trim = line.trim();
        if let Some(rest) = trim.strip_prefix("// @SM120_E2M1X4_F16X2 ") {
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 3);
            let _ = writeln!(
                pre,
                "    // @E2M1X4_F16X2 {} {} {} %rt0 %rt1 %rt2",
                t[0], t[1], t[2]
            );
            continue;
        }
        pre.push_str(line);
        pre.push('\n');
    }
    crate::build_sm80_safe_fp8_fp4_ptx(&pre, cc_major, cc_minor)
}
