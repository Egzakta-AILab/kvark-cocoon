//! Ampere `sm_86` fast39 decode_b8 0-ULP PTX suite (`cycle3-r116`).
//! Immutable append-only PTX module loaded ONLY on Ampere (`major == 8 && minor < 9`, never on
//! Ada `sm_89`, Hopper `sm_90`, or Blackwell `sm_120/121`), leaving all other families 0-ULP untouched.
//!
//! 1. `sm86_hc_mega3_res_f32`:
//!    Single-launch 3-phase grid-sync fused Hyper-Connections kernel (`Grid=(144,1,1)` for `n_inj=4`,
//!    `Grid=(128,1,1)` for `n_inj=0`, `Block=256`, `smem=8196B`, `<=56` regs via disjoint lexical scopes)
//!    fusing `sm86_q38_res_rmsnorm_h2048_reg_f32` + `sm86_nvfp4_hc_down_inj_bn32_sk16_fused_f32` +
//!    `sm86_nvfp4_hc_up_gate_mix_bn32_bm8_f32` (`-82` launches/step, `d_xn`+`d_hc_f16` L2-resident, 0-ULP!).
//! 2. `sm86_hc_mega3_moe_f32`:
//!    Single-launch 3-phase grid-sync fused MoE Hyper-Connections kernel fusing
//!    `sm86_q4_hc_combine_moe8_sh_norm_h2048_f32` + `hc_down_inj_bn32_sk16` + `hc_up_gate_mix_bn32_bm8`
//!    (`-78` launches/step, `d_xn`+`d_hc_f16` L2-resident, strict 0-ULP!).
//! 3. `sm86_fp8_rtr_shgu_shs_par8_rtrfirst_f32`:
//!    Remaps `Grid=(25,1,4)` -> 1D `Grid=(100,1,1)` (`tile=cta>>2, z=cta&3`) so ALL 32 Router CTAs
//!    launch first on SMs `0..31` in Wave 1 (eliminating the Wave-2 router stall that serialized
//!    in-kernel `par8` into Wave 3 on 82-SM RTX 3090), at strict 0-ULP == `fast32`.
//! 4. `sm86_gdn_step_batched_bf16s_v4_cs`:
//!    Exact clone of `sm86_gdn_step_batched_bf16s_v4` (`Grid=(32,2,B), Block=128`) using cache-streaming
//!    `ld.global.cs.v4.b32` / `st.global.cs.v4.b32` on the 503 MB streaming BF16 GDN state to prevent
//!    L2 thrashing on Ampere's 6 MiB L2 cache at strict 0-ULP == `v4`.

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm86_fast39.rs")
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

fn emit_warp_reduce_f32(out: &mut String, reg: &str) {
    for d in [16u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft0, {reg}, {d}, 0x1f, 0xffffffff; add.rn.f32 {reg}, {reg}, %ft0;"
        );
    }
}

fn emit_f16x2_to_bf16x2(out: &mut String, dst: &str, src: &str) {
    let _ = writeln!(
        out,
        "    mov.b32 {{%hs0, %hs1}}, {src}; cvt.f32.f16 %ft0, %hs0; cvt.f32.f16 %ft1, %hs1; cvt.rn.bf16x2.f32 {dst}, %ft1, %ft0;"
    );
}

/// Race-free, CUDA-Graph-replayable sense-reversing GPU grid barrier using `p_sync + slot_off`
/// (`[arrived: u32, epoch: u32]`, zero-initialized once at boot). Caller guarantees `nctaid.x <= co-resident CTAs`.
fn emit_grid_sense_barrier(out: &mut String, id: &str, slot_off: usize) {
    let _ = writeln!(
        out,
        "    fence.acq_rel.gpu;\n\
         \x20   bar.sync 0;\n\
         \x20   {{\n\
         \x20       .reg .pred %pgb0, %pgb1;\n\
         \x20       .reg .u32 %rgb_t, %rgb_n, %rgb_ep, %rgb_old, %rgb_cur, %rgb_nxt;\n\
         \x20       .reg .u64 %rdgb;\n\
         \x20       mov.u32 %rgb_t, %tid.x;\n\
         \x20       setp.ne.u32 %pgb0, %rgb_t, 0;\n\
         \x20       @%pgb0 bra L_GB_DONE_{id};\n\
         \x20       ld.param.u64 %rdgb, [p_sync];\n\
         \x20       add.u64 %rdgb, %rdgb, {slot_off};\n\
         \x20       mov.u32 %rgb_n, %nctaid.x;\n\
         \x20       sub.u32 %rgb_n, %rgb_n, 1;\n\
         \x20       ld.global.acquire.gpu.u32 %rgb_ep, [%rdgb + 4];\n\
         \x20       atom.global.acq_rel.gpu.add.u32 %rgb_old, [%rdgb + 0], 1;\n\
         \x20       setp.eq.u32 %pgb1, %rgb_old, %rgb_n;\n\
         \x20       @!%pgb1 bra L_GB_SPIN_{id};\n\
         \x20       st.global.release.gpu.u32 [%rdgb + 0], 0;\n\
         \x20       add.u32 %rgb_nxt, %rgb_ep, 1;\n\
         \x20       st.global.release.gpu.u32 [%rdgb + 4], %rgb_nxt;\n\
         \x20       bra L_GB_DONE_{id};\n\
         \x20   L_GB_SPIN_{id}:\n\
         \x20       nanosleep.u32 64;\n\
         \x20       ld.global.acquire.gpu.u32 %rgb_cur, [%rdgb + 4];\n\
         \x20       setp.eq.u32 %pgb1, %rgb_cur, %rgb_ep;\n\
         \x20       @%pgb1 bra L_GB_SPIN_{id};\n\
         \x20   L_GB_DONE_{id}:\n\
         \x20   }}\n\
         \x20   bar.sync 0;\n\
         \x20   fence.acq_rel.gpu;"
    );
}

fn emit_rmsnorm_h2048_epilogue_256(out: &mut String, pfx: &str, done_lbl: &str) {
    let _ = writeln!(
        out,
        "{pfx}_RED:\n\
         \x20   shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
         \x20   shfl.sync.bfly.b32 %f2, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
         \x20   shfl.sync.bfly.b32 %f2, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
         \x20   shfl.sync.bfly.b32 %f2, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
         \x20   shfl.sync.bfly.b32 %f2, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
         \x20   setp.ne.u32 %p3, %r8, 0; @%p3 bra {pfx}_SYNC;\n\
         \x20   mov.u64 %rd16, s_mem; cvt.u64.u32 %rd17, %r7; shl.b64 %rd17, %rd17, 2; add.u64 %rd16, %rd16, %rd17;\n\
         \x20   st.shared.f32 [%rd16], %f0;\n\
         {pfx}_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   @%p_hi bra {done_lbl};\n\
         \x20   ld.shared.f32 %f3, [s_mem +  0];\n\
         \x20   ld.shared.f32 %f4, [s_mem +  4];\n\
         \x20   ld.shared.f32 %f5, [s_mem +  8];\n\
         \x20   ld.shared.f32 %f6, [s_mem + 12];\n\
         \x20   add.f32 %f3, %f3, %f4; add.f32 %f5, %f5, %f6; add.f32 %f3, %f3, %f5;\n\
         \x20   cvt.rn.f32.u32 %f7, %r0;\n\
         \x20   div.rn.f32 %f3, %f3, %f7;\n\
         \x20   add.f32 %f3, %f3, %f9;\n\
         \x20   rsqrt.approx.f32 %f7, %f3;\n\
         \x20   shl.b64 %rd16, %rd11, 1; add.u64 %rd16, %rd9, %rd16;\n\
         \x20   add.u64 %rd17, %rd7, %rd12;"
    );
    for c in 0..4usize {
        let base_w = c * 1024;
        let base_x = c * 2048;
        let v0 = c * 4;
        let v1 = c * 4 + 1;
        let v2 = c * 4 + 2;
        let v3 = c * 4 + 3;
        let _ = writeln!(
            out,
            "    ld.global.nc.u16 %r11, [%rd16 + {}];\n\
             \x20   ld.global.nc.u16 %r12, [%rd16 + {}];\n\
             \x20   ld.global.nc.u16 %r13, [%rd16 + {}];\n\
             \x20   ld.global.nc.u16 %r14, [%rd16 + {}];\n\
             \x20   shl.b32 %r11, %r11, 16; mov.b32 %f14, %r11; add.f32 %f14, %f14, 1.0; mul.f32 %fv{v0}, %fv{v0}, %f7; mul.f32 %fv{v0}, %fv{v0}, %f14;\n\
             \x20   shl.b32 %r12, %r12, 16; mov.b32 %f15, %r12; add.f32 %f15, %f15, 1.0; mul.f32 %fv{v1}, %fv{v1}, %f7; mul.f32 %fv{v1}, %fv{v1}, %f15;\n\
             \x20   shl.b32 %r13, %r13, 16; mov.b32 %f16, %r13; add.f32 %f16, %f16, 1.0; mul.f32 %fv{v2}, %fv{v2}, %f7; mul.f32 %fv{v2}, %fv{v2}, %f16;\n\
             \x20   shl.b32 %r14, %r14, 16; mov.b32 %f17, %r14; add.f32 %f17, %f17, 1.0; mul.f32 %fv{v3}, %fv{v3}, %f7; mul.f32 %fv{v3}, %fv{v3}, %f17;\n\
             \x20   st.global.f32 [%rd17 + {}], %fv{v0};\n\
             \x20   st.global.f32 [%rd17 + {}], %fv{v1};\n\
             \x20   st.global.f32 [%rd17 + {}], %fv{v2};\n\
             \x20   st.global.f32 [%rd17 + {}], %fv{v3};",
            base_w, base_w + 256, base_w + 512, base_w + 768,
            base_x, base_x + 512, base_x + 1024, base_x + 1536
        );
    }
    let _ = writeln!(out, "{done_lbl}:");
}

fn emit_smem_sx256_setup_base(out: &mut String, smem_sym: &str) {
    let _ = writeln!(
        out,
        "    shr.u32 %r34, %r0, 5; and.b32 %r35, %r0, 31;\n\
         \x20   setp.lt.u32 %p_ld, %r34, %r24;\n\
         \x20   add.u32 %r36, %r6, %r34;\n\
         \x20   mul.wide.u32 %rd_xld, %r36, %r12; shl.b32 %r36, %r35, 2; cvt.u64.u32 %rd26, %r36;\n\
         \x20   add.u64 %rd_xld, %rd_xld, %rd26; shl.b64 %rd_xld, %rd_xld, 2; add.u64 %rd_xld, %rd0, %rd_xld;\n\
         \x20   and.b32 %r36, %r34, 3; shl.b32 %r36, %r36, 1;\n\
         \x20   shr.u32 %r37, %r35, 4; xor.b32 %r36, %r36, %r37;\n\
         \x20   xor.b32 %r36, %r35, %r36;\n\
         \x20   shl.b32 %r34, %r34, 10; shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35;\n\
         \x20   mov.u64 %rd26, {smem_sym}; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs0, %rd26, %rd27;\n\
         \x20   shl.b32 %r34, %r3, 10; shl.b32 %r35, %r1, 8; add.u32 %r34, %r34, %r35;\n\
         \x20   shl.b32 %r35, %r4, 6; add.u32 %r34, %r34, %r35;\n\
         \x20   cvt.u64.u32 %rd27, %r34; add.u64 %rd_sx0, %rd26, %rd27;\n\
         \x20   and.b32 %r35, %r3, 3; shl.b32 %r35, %r35, 1; shr.u32 %r36, %r4, 1; xor.b32 %r_swz, %r35, %r36;"
    );
}

fn emit_smem_sx256_load(out: &mut String, kb_reg: &str, cvt_op: &str, do_bar: bool) {
    let _ = writeln!(
        out,
        "    cvt.u64.u32 %rd24, {kb_reg}; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd_xld, %rd24;"
    );
    for s in 0..4usize {
        let g_off = s * 512;
        let s_off = s * 256;
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%p_ld ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {g_off}];\n\
             \x20   @%p_ld {cvt_op} %mb0, %fx1, %fx0;\n\
             \x20   @%p_ld {cvt_op} %mb1, %fx3, %fx2;\n\
             \x20   st.shared.v2.b32 [%rd_sxs0 + {s_off}], {{%mb0, %mb1}};"
        );
    }
    if do_bar {
        out.push_str("    bar.sync 0;\n");
    }
}

fn emit_smem_bn16_substeps_at(
    out: &mut String,
    w_prefix: &str,
    hsa: &str,
    hsb: &str,
    sx_base: &str,
    acc_tuple: &str,
) {
    let _ = writeln!(
        out,
        "    // @E4M3X2_F16X2 {hsa} %sca\n\
         \x20   // @E4M3X2_F16X2 {hsb} %scb\n\
         \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
         \x20   prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;"
    );
    for sub in 0..8usize {
        let w_idx = sub >> 1;
        let is_hi = (sub & 1) != 0;
        let wa = format!("{w_prefix}{w_idx}");
        let wb = format!("{w_prefix}{}", w_idx + 4);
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
                 \x20   xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, {sx_base}, %rd26;\n\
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
                 \x20   xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, {sx_base}, %rd26;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc_tuple}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc_tuple};"
            );
        }
    }
}

/// Phase 1 (ALL `144` or `128` CTAs): exact `sm86_nvfp4_hc_down_inj_bn32_sk16_fused_f32`
/// mapped from 1D `ctaid.x` (`gx = ctaid.x >> 4`, `gz = ctaid.x & 15`, `M <= 8`).
/// Never executes `ret;` — all CTAs converge cleanly to `{pfx}_P1_DONE`.
fn emit_hc_mega3_phase1_down_inj(out: &mut String, pfx: &str) {
    let _ = writeln!(
        out,
        "    {{\n\
         \x20       .reg .pred %p<12>, %p_inj, %p_ld, %p_inv, %p_q1;\n\
         \x20       .reg .b16  %hsa, %hsb;\n\
         \x20       .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
         \x20       .reg .u32  %r<46>, %rw<8>, %rt<3>, %r_swz, %r_gx;\n\
         \x20       .reg .u64  %rd<28>, %rd_xld, %rd_sxs0, %rd_sx0;\n\
         \x20       .reg .f32  %fa<4>, %fb<4>, %fc<4>, %fd<4>, %fx<8>, %ft0, %fv0, %fv1, %fsc2_dn, %finv;\n\
         \x20       ld.param.u64 %rd0, [p_xn]; ld.param.u64 %rd1, [p_wd_u8]; ld.param.u64 %rd2, [p_sd_e4m3];\n\
         \x20       ld.param.u64 %rd4, [p_w_inj_bf16]; ld.param.u64 %rd3, [p_part];\n\
         \x20       ld.param.u32 %r10, [p_M]; mov.u32 %r11, 256; ld.param.u32 %r30, [p_N_inj]; mov.u32 %r12, 8192;\n\
         \x20       mov.u32 %r0, %tid.x;\n\
         \x20       shr.u32 %r44, %r0, 7;\n\
         \x20       shr.u32 %r1, %r0, 5; and.b32 %r1, %r1, 3;\n\
         \x20       and.b32 %r2, %r0, 31;\n\
         \x20       shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
         \x20       mov.u32 %r6, 0;\n\
         \x20       mov.u32 %r24, %r10;\n\
         \x20       mov.u32 %r_gx, %ctaid.x; shr.u32 %r_gx, %r_gx, 4;\n\
         \x20       mov.u32 %r25, %ctaid.x; and.b32 %r25, %r25, 15;\n\
         \x20       shl.b32 %r5, %r_gx, 5;\n\
         \x20       setp.ge.u32 %p_inj, %r5, %r11;\n\
         \x20       shl.b32 %r45, %r44, 4; add.u32 %r5, %r5, %r45;\n\
         \x20       add.u32 %r33, %r11, %r30;\n\
         \x20       mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;"
    );
    emit_smem_sx256_setup_base(out, "s_mem");
    let _ = writeln!(
        out,
        "        @%p_inj bra {pfx}_INJ;\n\
         \x20       add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
         \x20       setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
         \x20       shr.u32 %r14, %r12, 1;\n\
         \x20       shl.b32 %r9, %r25, 8; shl.b32 %r18, %r1, 6; add.u32 %r9, %r9, %r18; shl.b32 %r18, %r4, 4; add.u32 %r9, %r9, %r18;\n\
         \x20       mul.wide.u32 %rd6, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd1, %rd6;\n\
         \x20       shl.b32 %r19, %r14, 3; cvt.u64.u32 %rd16, %r19;\n\
         \x20       shr.u32 %r13, %r12, 4;\n\
         \x20       shl.b32 %r16, %r25, 5; shl.b32 %r18, %r1, 3; add.u32 %r16, %r16, %r18; shl.b32 %r18, %r4, 1; add.u32 %r16, %r16, %r18;\n\
         \x20       mul.wide.u32 %rd7, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd2, %rd7;\n\
         \x20       shl.b32 %r19, %r13, 3; cvt.u64.u32 %rd17, %r19;\n\
         \x20       mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
         \x20       mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
         \x20       mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
         \x20       @%p9  ld.global.nc.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd6];\n\
         \x20       add.u64 %rd18, %rd6, %rd16;\n\
         \x20       @%p10 ld.global.nc.v4.u32 {{%rw4, %rw5, %rw6, %rw7}}, [%rd18];\n\
         \x20       @%p9  ld.global.nc.b16 %hsa, [%rd7];\n\
         \x20       add.u64 %rd18, %rd7, %rd17;\n\
         \x20       @%p10 ld.global.nc.b16 %hsb, [%rd18];"
    );
    emit_smem_sx256_load(out, "%r25", "cvt.rn.f16x2.f32", true);
    emit_smem_bn16_substeps_at(out, "%rw", "%hsa", "%hsb", "%rd_sx0", "{%fa0, %fa1, %fa2, %fa3}");
    let _ = writeln!(
        out,
        "        bra {pfx}_RED;\n\
         \x20   {pfx}_INJ:\n\
         \x20       setp.ne.u32 %p_q1, %r44, 0;\n\
         \x20       mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
         \x20       add.u32 %r7, %r11, %r3; setp.lt.u32 %p9, %r3, %r30; setp.lt.u32 %p10, %r3, 0;\n\
         \x20       shl.b32 %r9, %r25, 10; shl.b32 %r18, %r1, 8; add.u32 %r9, %r9, %r18; shl.b32 %r18, %r4, 6; add.u32 %r9, %r9, %r18;\n\
         \x20       mul.wide.u32 %rd6, %r3, %r12; shl.b64 %rd6, %rd6, 1; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd4, %rd6;\n\
         \x20       mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
         \x20       mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
         \x20       @%p9 ld.global.nc.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd6 +  0];\n\
         \x20       @%p9 ld.global.nc.v4.u32 {{%rw4, %rw5, %rw6, %rw7}}, [%rd6 + 16];"
    );
    emit_smem_sx256_load(out, "%r25", "cvt.rn.bf16x2.f32", true);
    let _ = writeln!(out, "        @%p_q1 bra {pfx}_RED;");
    for loc in 0..4usize {
        let (r_lo, r_hi) = (loc * 2, loc * 2 + 1);
        let _ = writeln!(
            out,
            "        xor.b32 %r36, %r_swz, {loc}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20       ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
             \x20       mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    out.push_str(
        "        mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
         \x20       mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
         \x20       @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd6 + 32];\n\
         \x20       @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd6 + 48];\n",
    );
    for loc in 0..4usize {
        let (sub, r_lo, r_hi) = (4 + loc, loc * 2, loc * 2 + 1);
        let _ = writeln!(
            out,
            "        xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20       ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
             \x20       mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    let _ = writeln!(
        out,
        "    {pfx}_RED:\n\
         \x20       bar.sync 0;\n\
         \x20       mov.u64 %rd8, s_mem;\n\
         \x20       shl.b32 %r26, %r44, 11; shl.b32 %r38, %r1, 9; add.u32 %r26, %r26, %r38;\n\
         \x20       shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
         \x20       cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
         \x20       st.shared.v4.f32 [%rd9], {{%fa0, %fa1, %fa2, %fa3}};\n\
         \x20       bar.sync 0;\n\
         \x20       setp.ne.u32 %p2, %r1, 0; @%p2 bra {pfx}_SYNC;\n\
         \x20       setp.ne.u32 %p_q1, %r44, 0; and.pred %p2, %p_inj, %p_q1; @%p2 bra {pfx}_SYNC;\n\
         \x20       shl.b32 %r38, %r44, 11; add.u32 %r38, %r38, %r27;\n\
         \x20       cvt.u64.u32 %rd10, %r38; add.u64 %rd10, %rd8, %rd10;"
    );
    emit_sk4_tree_reduce_v4(out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    let _ = writeln!(
        out,
        "        shl.b32 %r28, %r4, 1;\n\
         \x20       setp.lt.u32 %p3, %r28, %r24; @!%p3 bra {pfx}_W0DONE;\n\
         \x20       add.u32 %r29, %r6, %r28;\n\
         \x20       mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20       shl.b64 %rd11, %rd11, 4; cvt.u64.u32 %rd12, %r25; add.u64 %rd11, %rd11, %rd12;\n\
         \x20       shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20       @%p9  st.global.f32 [%rd11 +   0], %fa0;\n\
         \x20       @%p10 st.global.f32 [%rd11 + 512], %fa2;\n\
         \x20       add.u32 %r28, %r28, 1;\n\
         \x20       setp.lt.u32 %p4, %r28, %r24; @!%p4 bra {pfx}_W0DONE;\n\
         \x20       cvt.u64.u32 %rd13, %r33; shl.b64 %rd13, %rd13, 6; add.u64 %rd11, %rd11, %rd13;\n\
         \x20       @%p9  st.global.f32 [%rd11 +   0], %fa1;\n\
         \x20       @%p10 st.global.f32 [%rd11 + 512], %fa3;\n\
         \x20   {pfx}_W0DONE:\n\
         \x20       membar.gl;\n\
         \x20   {pfx}_SYNC:\n\
         \x20       bar.sync 0;\n\
         \x20       setp.ne.u32 %p5, %r0, 0; @%p5 bra {pfx}_CHK;\n\
         \x20       ld.param.u64 %rd21, [p_ctr];\n\
         \x20       cvt.u64.u32 %rd22, %r_gx; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
         \x20       atom.global.add.u32 %r40, [%rd21], 1;\n\
         \x20       st.shared.u32 [s_mem + 8192], %r40;\n\
         \x20       setp.eq.u32 %p6, %r40, 15;\n\
         \x20       @%p6 st.global.cg.u32 [%rd21], 0;\n\
         \x20   {pfx}_CHK:\n\
         \x20       bar.sync 0;\n\
         \x20       ld.shared.u32 %r40, [s_mem + 8192];\n\
         \x20       setp.ne.u32 %p6, %r40, 15; @%p6 bra {pfx}_P1_DONE;\n\
         \x20       ld.param.f32 %fsc2_dn, [p_scale2_dn]; ld.param.f32 %finv, [p_inv_hc];\n\
         \x20       @%p_inj bra {pfx}_RINJ;\n\
         \x20       shr.u32 %r41, %r0, 5; and.b32 %r42, %r0, 31;\n\
         \x20       shl.b32 %r43, %r_gx, 5; add.u32 %r43, %r43, %r42;\n\
         \x20       setp.lt.u32 %p2, %r41, %r24;\n\
         \x20       setp.gt.f32 %p_inv, %finv, 0.0;\n\
         \x20       mov.f32 %fv0, 0.0;\n\
         \x20       @!%p2 bra {pfx}_PACK;\n\
         \x20       mul.lo.u32 %r13, %r41, %r33; add.u32 %r13, %r13, %r43;\n\
         \x20       cvt.u64.u32 %rd14, %r13; shl.b64 %rd14, %rd14, 6; add.u64 %rd14, %rd3, %rd14;\n\
         \x20       ld.global.cg.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd14 +  0];\n\
         \x20       ld.global.cg.v4.f32 {{%fb0, %fb1, %fb2, %fb3}}, [%rd14 + 16];\n\
         \x20       ld.global.cg.v4.f32 {{%fc0, %fc1, %fc2, %fc3}}, [%rd14 + 32];\n\
         \x20       ld.global.cg.v4.f32 {{%fd0, %fd1, %fd2, %fd3}}, [%rd14 + 48];\n\
         \x20       add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
         \x20       add.rn.f32 %fb0, %fb0, %fb1; add.rn.f32 %fb2, %fb2, %fb3;\n\
         \x20       add.rn.f32 %fc0, %fc0, %fc1; add.rn.f32 %fc2, %fc2, %fc3;\n\
         \x20       add.rn.f32 %fd0, %fd0, %fd1; add.rn.f32 %fd2, %fd2, %fd3;\n\
         \x20       add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fb0, %fb0, %fb2;\n\
         \x20       add.rn.f32 %fc0, %fc0, %fc2; add.rn.f32 %fd0, %fd0, %fd2;\n\
         \x20       add.rn.f32 %fa0, %fa0, %fb0; add.rn.f32 %fc0, %fc0, %fd0;\n\
         \x20       add.rn.f32 %fv0, %fa0, %fc0;\n\
         \x20       mul.rn.f32 %fv0, %fv0, %fsc2_dn;\n\
         \x20       @%p_inv mul.rn.f32 %fv0, %fv0, %finv;\n\
         \x20       @%p_inv mul.rn.f32 %ft0, %fv0, 0fBFB8AA3B;\n\
         \x20       @%p_inv ex2.approx.f32 %ft0, %ft0;\n\
         \x20       @%p_inv add.rn.f32 %ft0, %ft0, 1.0;\n\
         \x20       @%p_inv rcp.rn.f32 %ft0, %ft0;\n\
         \x20       @%p_inv mul.rn.f32 %fv0, %fv0, %ft0;\n\
         \x20   {pfx}_PACK:\n\
         \x20       shfl.sync.down.b32 %fv1, %fv0, 1, 0x1f, 0xffffffff;\n\
         \x20       and.b32 %r14, %r42, 1; setp.ne.u32 %p3, %r14, 0; @%p3 bra {pfx}_P1_DONE;\n\
         \x20       cvt.rn.f16x2.f32 %mb0, %fv1, %fv0;\n\
         \x20       shl.b32 %r15, %r41, 9; shl.b32 %r14, %r43, 1; add.u32 %r14, %r15, %r14;\n\
         \x20       ld.param.u64 %rd15, [p_out_f16]; cvt.u64.u32 %rd16, %r14; add.u64 %rd15, %rd15, %rd16;\n\
         \x20       st.global.b32 [%rd15], %mb0;\n\
         \x20       bra {pfx}_P1_DONE;\n\
         \x20   {pfx}_RINJ:\n\
         \x20       setp.ge.u32 %p2, %r0, 32; @%p2 bra {pfx}_P1_DONE;\n\
         \x20       shr.u32 %r41, %r0, 2; and.b32 %r42, %r0, 3;\n\
         \x20       setp.ge.u32 %p3, %r41, %r24; @%p3 bra {pfx}_P1_DONE;\n\
         \x20       setp.ge.u32 %p4, %r42, %r30; @%p4 bra {pfx}_P1_DONE;\n\
         \x20       mul.lo.u32 %r13, %r41, %r33; add.u32 %r13, %r13, 256; add.u32 %r13, %r13, %r42;\n\
         \x20       cvt.u64.u32 %rd14, %r13; shl.b64 %rd14, %rd14, 6; add.u64 %rd14, %rd3, %rd14;\n\
         \x20       ld.global.cg.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd14 +  0];\n\
         \x20       ld.global.cg.v4.f32 {{%fb0, %fb1, %fb2, %fb3}}, [%rd14 + 16];\n\
         \x20       ld.global.cg.v4.f32 {{%fc0, %fc1, %fc2, %fc3}}, [%rd14 + 32];\n\
         \x20       ld.global.cg.v4.f32 {{%fd0, %fd1, %fd2, %fd3}}, [%rd14 + 48];\n\
         \x20       add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
         \x20       add.rn.f32 %fb0, %fb0, %fb1; add.rn.f32 %fb2, %fb2, %fb3;\n\
         \x20       add.rn.f32 %fc0, %fc0, %fc1; add.rn.f32 %fc2, %fc2, %fc3;\n\
         \x20       add.rn.f32 %fd0, %fd0, %fd1; add.rn.f32 %fd2, %fd2, %fd3;\n\
         \x20       add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fb0, %fb0, %fb2;\n\
         \x20       add.rn.f32 %fc0, %fc0, %fc2; add.rn.f32 %fd0, %fd0, %fd2;\n\
         \x20       add.rn.f32 %fa0, %fa0, %fb0; add.rn.f32 %fc0, %fc0, %fd0;\n\
         \x20       add.rn.f32 %fv0, %fa0, %fc0;\n\
         \x20       mul.rn.f32 %fv0, %fv0, %finv;\n\
         \x20       mul.rn.f32 %ft0, %fv0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
         \x20       add.rn.f32 %fv0, %ft0, %ft0;\n\
         \x20       ld.param.u64 %rd15, [p_out_inj];\n\
         \x20       mul.lo.u32 %r14, %r41, %r30; add.u32 %r14, %r14, %r42;\n\
         \x20       cvt.u64.u32 %rd16, %r14; shl.b64 %rd16, %rd16, 2; add.u64 %rd15, %rd15, %rd16;\n\
         \x20       st.global.f32 [%rd15], %fv0;\n\
         \x20   {pfx}_P1_DONE:\n\
         \x20   }}"
    );
}

/// Phase 2 (CTAs `0..63`): exact `sm86_nvfp4_hc_up_gate_mix_bn32_bm8_f32` (`H=2048, M<=8`).
fn emit_hc_mega3_phase2_up_gate_mix(out: &mut String, pfx: &str) {
    let _ = writeln!(
        out,
        "    {{\n\
         \x20       .reg .pred %p<10>, %p_v0, %p_v1;\n\
         \x20       .reg .b16  %hsa0, %hsa1, %hsb0, %hsb1;\n\
         \x20       .reg .b32  %ma<4>, %mb<4>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
         \x20       .reg .u32  %r<42>, %rw<16>, %rt<3>;\n\
         \x20       .reg .u64  %rd<26>, %rd_sd0;\n\
         \x20       .reg .f32  %fa<4>, %fx<8>, %ft<4>, %fsc2, %fxv;\n\
         \x20       mov.u32 %r5, %ctaid.x;\n\
         \x20       setp.ge.u32 %p0, %r5, 64; @%p0 bra {pfx}_P2_EXIT;\n\
         \x20       ld.param.u64 %rd0, [p_out_f16];\n\
         \x20       ld.param.u64 %rd1, [p_wu_u8];\n\
         \x20       ld.param.u64 %rd2, [p_su_e4m3];\n\
         \x20       ld.param.f32 %fsc2, [p_scale2_up];\n\
         \x20       ld.param.u64 %rd3, [p_xn];\n\
         \x20       ld.param.u64 %rd4, [p_out];\n\
         \x20       ld.param.u32 %r10, [p_M]; mov.u32 %r11, 2048; mov.u32 %r12, 4;\n\
         \x20       mov.u32 %r6, 0; mov.u32 %r24, %r10;\n\
         \x20       mov.u32 %r0, %tid.x;\n\
         \x20       shr.u32 %r38, %r0, 7;\n\
         \x20       shr.u32 %r1, %r0, 5; and.b32 %r1, %r1, 3;\n\
         \x20       and.b32 %r2, %r0, 31;\n\
         \x20       shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
         \x20       shl.b32 %r5, %r5, 5;\n\
         \x20       shl.b32 %r39, %r38, 4; add.u32 %r5, %r5, %r39;\n\
         \x20       add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
         \x20       setp.lt.u32 %p_v0, %r7, %r11; setp.lt.u32 %p_v1, %r8, %r11;\n\
         \x20       mul.lo.u32 %r18, %r1, %r11; add.u32 %r18, %r18, %r7;\n\
         \x20       shl.b32 %r19, %r4, 4;\n\
         \x20       cvt.u64.u32 %rd8, %r18; shl.b64 %rd8, %rd8, 7; cvt.u64.u32 %rd9, %r19; add.u64 %rd8, %rd1, %rd8; add.u64 %rd8, %rd8, %rd9;\n\
         \x20       shl.b32 %r20, %r4, 1;\n\
         \x20       cvt.u64.u32 %rd10, %r18; shl.b64 %rd10, %rd10, 4; cvt.u64.u32 %rd9, %r20; add.u64 %rd10, %rd2, %rd10; add.u64 %rd10, %rd10, %rd9;\n\
         \x20       mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
         \x20       mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
         \x20       mov.u32 %rw8, 0; mov.u32 %rw9, 0; mov.u32 %rw10, 0; mov.u32 %rw11, 0;\n\
         \x20       mov.u32 %rw12, 0; mov.u32 %rw13, 0; mov.u32 %rw14, 0; mov.u32 %rw15, 0;\n\
         \x20       mov.b16 %hsa0, 0; mov.b16 %hsa1, 0; mov.b16 %hsb0, 0; mov.b16 %hsb1, 0;\n\
         \x20       @%p_v0 ld.global.nc.v4.u32 {{%rw0,  %rw1,  %rw2,  %rw3}},  [%rd8 +    0];\n\
         \x20       @%p_v0 ld.global.nc.v4.u32 {{%rw4,  %rw5,  %rw6,  %rw7}},  [%rd8 +   64];\n\
         \x20       @%p_v1 ld.global.nc.v4.u32 {{%rw8,  %rw9,  %rw10, %rw11}}, [%rd8 + 1024];\n\
         \x20       @%p_v1 ld.global.nc.v4.u32 {{%rw12, %rw13, %rw14, %rw15}}, [%rd8 + 1088];\n\
         \x20       @%p_v0 ld.global.nc.b16 %hsa0, [%rd10 +   0];\n\
         \x20       @%p_v0 ld.global.nc.b16 %hsa1, [%rd10 +   8];\n\
         \x20       @%p_v1 ld.global.nc.b16 %hsb0, [%rd10 + 128];\n\
         \x20       @%p_v1 ld.global.nc.b16 %hsb1, [%rd10 + 136];\n\
         \x20       shr.u32 %r14, %r0, 5; and.b32 %r15, %r0, 31;\n\
         \x20       shl.b32 %r16, %r14, 9; shl.b32 %r17, %r15, 4; add.u32 %r16, %r16, %r17;\n\
         \x20       cvt.u64.u32 %rd5, %r16; add.u64 %rd5, %rd0, %rd5;\n\
         \x20       mov.u64 %rd6, s_mem; shl.b32 %r23, %r14, 9;\n\
         \x20       ld.global.nc.v4.b32 {{%mb0, %mb1, %mb2, %mb3}}, [%rd5];\n\
         \x20       shl.b32 %r16, %r15, 1; xor.b32 %r17, %r16, %r14; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r23;\n\
         \x20       cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.v2.b32 [%rd7], {{%mb0, %mb1}};\n\
         \x20       add.u32 %r16, %r16, 1; xor.b32 %r17, %r16, %r14; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r23;\n\
         \x20       cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.v2.b32 [%rd7], {{%mb2, %mb3}};\n\
         \x20       bar.sync 0;\n\
         \x20       shl.b32 %r21, %r3, 9; cvt.u64.u32 %rd_sd0, %r21; add.u64 %rd_sd0, %rd6, %rd_sd0;\n\
         \x20       shl.b32 %r22, %r4, 3;\n\
         \x20       mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;"
    );
    for ch in 0..2usize {
        let hsa = if ch == 0 { "%hsa0" } else { "%hsa1" };
        let hsb = if ch == 0 { "%hsb0" } else { "%hsb1" };
        let wa_base = ch * 4;
        let wb_base = 8 + ch * 4;
        let sl_base = ch * 32;
        let _ = writeln!(
            out,
            "        // @E4M3X2_F16X2 {hsa} %sca\n\
             \x20       // @E4M3X2_F16X2 {hsb} %scb\n\
             \x20       prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             \x20       prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;"
        );
        for sub in 0..8usize {
            let wa = format!("%rw{}", wa_base + (sub >> 1));
            let wb = format!("%rw{}", wb_base + (sub >> 1));
            let is_hi = (sub & 1) != 0;
            let sca = if sub < 4 { "%sca0" } else { "%sca1" };
            let scb = if sub < 4 { "%scb0" } else { "%scb1" };
            let sl_c = sl_base + sub;
            if is_hi {
                let _ = writeln!(
                    out,
                    "        shr.u32 %r36, {wa}, 16;\n\
                     \x20       // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                     \x20       mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20       shr.u32 %r36, {wb}, 16;\n\
                     \x20       // @SM120_E2M1X4_F16X2 %r36 %ma1 %ma3\n\
                     \x20       mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
                );
            } else {
                let _ = writeln!(
                    out,
                    "        // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                     \x20       mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20       // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                     \x20       mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
                );
            }
            let _ = writeln!(
                out,
                "        add.u32 %r36, %r22, {sl_c}; xor.b32 %r36, %r36, %r3; shl.b32 %r36, %r36, 3;\n\
                 \x20       cvt.u64.u32 %rd12, %r36; add.u64 %rd12, %rd_sd0, %rd12;\n\
                 \x20       ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd12];\n\
                 \x20       mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
            );
        }
    }
    let _ = writeln!(
        out,
        "        shl.b32 %r28, %r4, 1;\n\
         \x20       setp.lt.u32 %p2, %r28, %r24;\n\
         \x20       and.pred %p4, %p2, %p_v0; and.pred %p5, %p2, %p_v1;\n\
         \x20       shl.b32 %r25, %r11, 2;\n\
         \x20       mul.wide.u32 %rd14, %r28, %r25; cvt.u64.u32 %rd15, %r18; add.u64 %rd14, %rd14, %rd15;\n\
         \x20       shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd3, %rd14;\n\
         \x20       mul.rn.f32 %fa0, %fa0, %fsc2;\n\
         \x20       mul.rn.f32 %ft0, %fa0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
         \x20       mov.f32 %fxv, 0.0; @%p4 ld.global.nc.f32 %fxv, [%rd14 +  0];\n\
         \x20       mul.rn.f32 %fa0, %ft0, %fxv;\n\
         \x20       mul.rn.f32 %fa2, %fa2, %fsc2;\n\
         \x20       mul.rn.f32 %ft2, %fa2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.rn.f32 %ft2, %ft2;\n\
         \x20       mov.f32 %fxv, 0.0; @%p5 ld.global.nc.f32 %fxv, [%rd14 + 32];\n\
         \x20       mul.rn.f32 %fa2, %ft2, %fxv;\n\
         \x20       add.u32 %r28, %r28, 1;\n\
         \x20       setp.lt.u32 %p3, %r28, %r24;\n\
         \x20       and.pred %p6, %p3, %p_v0; and.pred %p7, %p3, %p_v1;\n\
         \x20       cvt.u64.u32 %rd16, %r25; shl.b64 %rd16, %rd16, 2; add.u64 %rd14, %rd14, %rd16;\n\
         \x20       mul.rn.f32 %fa1, %fa1, %fsc2;\n\
         \x20       mul.rn.f32 %ft1, %fa1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1;\n\
         \x20       mov.f32 %fxv, 0.0; @%p6 ld.global.nc.f32 %fxv, [%rd14 +  0];\n\
         \x20       mul.rn.f32 %fa1, %ft1, %fxv;\n\
         \x20       mul.rn.f32 %fa3, %fa3, %fsc2;\n\
         \x20       mul.rn.f32 %ft3, %fa3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.rn.f32 %ft3, %ft3;\n\
         \x20       mov.f32 %fxv, 0.0; @%p7 ld.global.nc.f32 %fxv, [%rd14 + 32];\n\
         \x20       mul.rn.f32 %fa3, %ft3, %fxv;\n\
         \x20       mov.u64 %rd18, s_mem; add.u64 %rd18, %rd18, 4096;\n\
         \x20       shl.b32 %r40, %r38, 11; shl.b32 %r26, %r1, 9; add.u32 %r26, %r40, %r26;\n\
         \x20       shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
         \x20       cvt.u64.u32 %rd19, %r26; add.u64 %rd19, %rd18, %rd19;\n\
         \x20       st.shared.v4.f32 [%rd19], {{%fa0, %fa1, %fa2, %fa3}};\n\
         \x20       bar.sync 0;\n\
         \x20       setp.ne.u32 %p8, %r1, 0; @%p8 bra {pfx}_P2_EXIT;\n\
         \x20       add.u32 %r40, %r40, %r27; cvt.u64.u32 %rd20, %r40; add.u64 %rd20, %rd18, %rd20;"
    );
    emit_sk4_tree_reduce_v4(out, "%rd20", "%fa0", "%fa1", "%fa2", "%fa3");
    let _ = writeln!(
        out,
        "        mul.rn.f32 %fa0, %fa0, 0.25; mul.rn.f32 %fa1, %fa1, 0.25;\n\
         \x20       mul.rn.f32 %fa2, %fa2, 0.25; mul.rn.f32 %fa3, %fa3, 0.25;\n\
         \x20       shl.b32 %r28, %r4, 1;\n\
         \x20       setp.lt.u32 %p2, %r28, %r24; @!%p2 bra {pfx}_P2_EXIT;\n\
         \x20       mul.wide.u32 %rd21, %r28, %r11; cvt.u64.u32 %rd22, %r7; add.u64 %rd21, %rd21, %rd22;\n\
         \x20       shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;\n\
         \x20       @%p_v0 st.global.f32 [%rd21 +  0], %fa0;\n\
         \x20       @%p_v1 st.global.f32 [%rd21 + 32], %fa2;\n\
         \x20       add.u32 %r28, %r28, 1;\n\
         \x20       setp.lt.u32 %p3, %r28, %r24; @!%p3 bra {pfx}_P2_EXIT;\n\
         \x20       cvt.u64.u32 %rd22, %r11; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
         \x20       @%p_v0 st.global.f32 [%rd21 +  0], %fa1;\n\
         \x20       @%p_v1 st.global.f32 [%rd21 + 32], %fa3;\n\
         \x20   {pfx}_P2_EXIT:\n\
         \x20   }}"
    );
}

fn build_body() -> String {
    let mut out = String::with_capacity(140 * 1024);

    // ========================================================================
    // 1. sm86_hc_mega3_res_f32
    //    3-phase single-launch fused HC (res_rmsnorm_h2048 + hc_down_inj_bn32_sk16 + hc_up_gate_mix_bn32).
    //    Grid=(144,1,1) for n_inj=4 or (128,1,1) for n_inj=0, Block=(256,1,1), H=2048, hc_c=4, M=1..8.
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_hc_mega3_res_f32(\n\
             .param .u64 p_h, .param .u64 p_blk, .param .u64 p_inj_in, .param .u64 p_w_norm_bf16, .param .u64 p_xn,\n\
             .param .f32 p_eps, .param .u32 p_do_combine, .param .u32 p_has_inj,\n\
             .param .u64 p_wd_u8, .param .u64 p_sd_e4m3, .param .f32 p_scale2_dn,\n\
             .param .u64 p_w_inj_bf16, .param .u64 p_out_inj, .param .u32 p_N_inj, .param .f32 p_inv_hc,\n\
             .param .u64 p_wu_u8, .param .u64 p_su_e4m3, .param .f32 p_scale2_up, .param .u64 p_out,\n\
             .param .u64 p_part, .param .u64 p_ctr, .param .u64 p_out_f16, .param .u64 p_sync,\n\
             .param .u32 p_M\n\
         )\n\
         .maxntid 256, 1, 1\n\
         {\n\
             .shared .align 16 .b8 s_mem[8196];\n\
             // --- Phase 0: exact sm86_q38_res_rmsnorm_h2048_reg_f32 on CTAs 0..4*M-1 (threads 0..127) ---\n\
             {\n\
                 .reg .pred %p<6>, %p_hi;\n\
                 .reg .u32 %r<16>;\n\
                 .reg .u64 %rd<20>;\n\
                 .reg .f32 %f<18>, %fv<16>;\n\
                 ld.param.u32 %r15, [p_M];\n\
                 shl.b32 %r15, %r15, 2;\n\
                 mov.u32 %r4, %ctaid.x;\n\
                 setp.ge.u32 %p0, %r4, %r15; @%p0 bra L_MR_P0_DONE;\n\
                 mov.u32 %r6, %tid.x;\n\
                 setp.ge.u32 %p_hi, %r6, 128;\n\
                 @%p_hi bra L_MR_RN_SYNC;\n\
                 ld.param.u64 %rd0, [p_h];\n\
                 ld.param.u64 %rd1, [p_blk];\n\
                 ld.param.u64 %rd2, [p_inj_in];\n\
                 ld.param.u64 %rd3, [p_w_norm_bf16];\n\
                 ld.param.u64 %rd4, [p_xn];\n\
                 mov.u32 %r0, 2048;\n\
                 mov.u32 %r1, 4;\n\
                 ld.param.f32 %f9, [p_eps];\n\
                 ld.param.u32 %r2, [p_do_combine];\n\
                 ld.param.u32 %r3, [p_has_inj];\n\
                 mov.u32 %r9, %r4;\n\
                 shr.u32 %r5, %r4, 2; and.b32 %r4, %r4, 3;\n\
                 shr.u32 %r7, %r6, 5; and.b32 %r8, %r6, 31;\n\
                 mul.wide.u32 %rd5, %r9, %r0; shl.b64 %rd5, %rd5, 2;\n\
                 add.u64 %rd6, %rd0, %rd5;\n\
                 add.u64 %rd7, %rd4, %rd5;\n\
                 mul.wide.u32 %rd8, %r5, %r0; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd1, %rd8;\n\
                 mul.wide.u32 %rd9, %r4, %r0; shl.b64 %rd9, %rd9, 1; add.u64 %rd9, %rd3, %rd9;\n\
                 mov.f32 %f8, 1.0;\n\
                 setp.ne.u32 %p0, %r2, 0;\n\
                 setp.ne.u32 %p1, %r3, 0;\n\
                 @!%p0 bra L_MR_NOINJ;\n\
                 @!%p1 bra L_MR_NOINJ;\n\
                 cvt.u64.u32 %rd10, %r9; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd2, %rd10;\n\
                 ld.global.nc.f32 %f8, [%rd10];\n\
             L_MR_NOINJ:\n\
                 cvt.u64.u32 %rd11, %r6; shl.b64 %rd12, %rd11, 2;\n\
                 add.u64 %rd13, %rd6, %rd12;\n\
                 add.u64 %rd14, %rd8, %rd12;\n\
                 mov.f32 %f0, 0.0;\n\
                 @!%p0 bra L_MR_NC;\n",
    );
    for c in 0..4usize {
        let base = c * 2048;
        let (v0, v1, v2, v3) = (c * 4, c * 4 + 1, c * 4 + 2, c * 4 + 3);
        let _ = writeln!(
            out,
            "        ld.global.f32 %fv{v0}, [%rd13 + {}]; ld.global.nc.f32 %f14, [%rd14 + {}];\n\
             \x20       ld.global.f32 %fv{v1}, [%rd13 + {}]; ld.global.nc.f32 %f15, [%rd14 + {}];\n\
             \x20       ld.global.f32 %fv{v2}, [%rd13 + {}]; ld.global.nc.f32 %f16, [%rd14 + {}];\n\
             \x20       ld.global.f32 %fv{v3}, [%rd13 + {}]; ld.global.nc.f32 %f17, [%rd14 + {}];\n\
             \x20       fma.rn.f32 %fv{v0}, %f8, %f14, %fv{v0}; st.global.f32 [%rd13 + {}], %fv{v0}; fma.rn.f32 %f0, %fv{v0}, %fv{v0}, %f0;\n\
             \x20       fma.rn.f32 %fv{v1}, %f8, %f15, %fv{v1}; st.global.f32 [%rd13 + {}], %fv{v1}; fma.rn.f32 %f0, %fv{v1}, %fv{v1}, %f0;\n\
             \x20       fma.rn.f32 %fv{v2}, %f8, %f16, %fv{v2}; st.global.f32 [%rd13 + {}], %fv{v2}; fma.rn.f32 %f0, %fv{v2}, %fv{v2}, %f0;\n\
             \x20       fma.rn.f32 %fv{v3}, %f8, %f17, %fv{v3}; st.global.f32 [%rd13 + {}], %fv{v3}; fma.rn.f32 %f0, %fv{v3}, %fv{v3}, %f0;",
            base, base, base + 512, base + 512, base + 1024, base + 1024, base + 1536, base + 1536,
            base, base + 512, base + 1024, base + 1536
        );
    }
    out.push_str("        bra L_MR_RN_RED;\n    L_MR_NC:\n");
    for c in 0..4usize {
        let base = c * 2048;
        let (v0, v1, v2, v3) = (c * 4, c * 4 + 1, c * 4 + 2, c * 4 + 3);
        let _ = writeln!(
            out,
            "        ld.global.nc.f32 %fv{v0}, [%rd13 + {}];\n\
             \x20       ld.global.nc.f32 %fv{v1}, [%rd13 + {}];\n\
             \x20       ld.global.nc.f32 %fv{v2}, [%rd13 + {}];\n\
             \x20       ld.global.nc.f32 %fv{v3}, [%rd13 + {}];\n\
             \x20       fma.rn.f32 %f0, %fv{v0}, %fv{v0}, %f0;\n\
             \x20       fma.rn.f32 %f0, %fv{v1}, %fv{v1}, %f0;\n\
             \x20       fma.rn.f32 %f0, %fv{v2}, %fv{v2}, %f0;\n\
             \x20       fma.rn.f32 %f0, %fv{v3}, %fv{v3}, %f0;",
            base, base + 512, base + 1024, base + 1536
        );
    }
    emit_rmsnorm_h2048_epilogue_256(&mut out, "L_MR_RN", "L_MR_P0_DONE");
    out.push_str("    }\n");
    emit_grid_sense_barrier(&mut out, "MR0", 0);
    emit_hc_mega3_phase1_down_inj(&mut out, "L_MR_P1");
    emit_grid_sense_barrier(&mut out, "MR1", 8);
    emit_hc_mega3_phase2_up_gate_mix(&mut out, "L_MR_P2");
    out.push_str("    ret;\n}\n\n");

    // ========================================================================
    // 2. sm86_hc_mega3_moe_f32
    //    3-phase single-launch fused MoE HC (hc_combine_moe8_sh_norm_h2048 + hc_down_inj_bn32_sk16 + hc_up_gate_mix_bn32).
    //    Grid=(144,1,1) for n_inj=4 or (128,1,1) for n_inj=0, Block=(256,1,1), H=2048, hc_c=4, M=1..8.
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_hc_mega3_moe_f32(\n\
             .param .u64 p_h, .param .u64 p_tmp, .param .u64 p_sh_out, .param .u64 p_sh_scalar,\n\
             .param .u64 p_inj_in, .param .u64 p_w_norm_bf16, .param .u64 p_xn,\n\
             .param .f32 p_eps, .param .u32 p_has_inj,\n\
             .param .u64 p_wd_u8, .param .u64 p_sd_e4m3, .param .f32 p_scale2_dn,\n\
             .param .u64 p_w_inj_bf16, .param .u64 p_out_inj, .param .u32 p_N_inj, .param .f32 p_inv_hc,\n\
             .param .u64 p_wu_u8, .param .u64 p_su_e4m3, .param .f32 p_scale2_up, .param .u64 p_out,\n\
             .param .u64 p_part, .param .u64 p_ctr, .param .u64 p_out_f16, .param .u64 p_sync,\n\
             .param .u32 p_M\n\
         )\n\
         .maxntid 256, 1, 1\n\
         {\n\
             .shared .align 16 .b8 s_mem[8196];\n\
             // --- Phase 0: exact sm86_q4_hc_combine_moe8_sh_norm_h2048_f32 on CTAs 0..4*M-1 (threads 0..127) ---\n\
             {\n\
                 .reg .pred %p<6>, %p_sh, %p_hi;\n\
                 .reg .u32 %r<16>;\n\
                 .reg .u64 %rd<22>;\n\
                 .reg .f32 %f<18>, %fv<16>, %fs, %fb0;\n\
                 ld.param.u32 %r15, [p_M];\n\
                 shl.b32 %r15, %r15, 2;\n\
                 mov.u32 %r4, %ctaid.x;\n\
                 setp.ge.u32 %p0, %r4, %r15; @%p0 bra L_MM_P0_DONE;\n\
                 mov.u32 %r6, %tid.x;\n\
                 setp.ge.u32 %p_hi, %r6, 128;\n\
                 @%p_hi bra L_MM_RN_SYNC;\n\
                 ld.param.u64 %rd0, [p_h];\n\
                 ld.param.u64 %rd1, [p_tmp];\n\
                 ld.param.u64 %rd19, [p_sh_out];\n\
                 ld.param.u64 %rd20, [p_sh_scalar];\n\
                 ld.param.u64 %rd2, [p_inj_in];\n\
                 ld.param.u64 %rd3, [p_w_norm_bf16];\n\
                 ld.param.u64 %rd4, [p_xn];\n\
                 mov.u32 %r0, 2048;\n\
                 mov.u32 %r1, 4;\n\
                 ld.param.f32 %f9, [p_eps];\n\
                 ld.param.u32 %r3, [p_has_inj];\n\
                 mov.u32 %r9, %r4;\n\
                 shr.u32 %r5, %r4, 2; and.b32 %r4, %r4, 3;\n\
                 shr.u32 %r7, %r6, 5; and.b32 %r8, %r6, 31;\n\
                 mul.wide.u32 %rd5, %r9, %r0; shl.b64 %rd5, %rd5, 2;\n\
                 add.u64 %rd6, %rd0, %rd5;\n\
                 add.u64 %rd7, %rd4, %rd5;\n\
                 mul.wide.u32 %rd9, %r4, %r0; shl.b64 %rd9, %rd9, 1; add.u64 %rd9, %rd3, %rd9;\n\
                 mov.f32 %f8, 1.0;\n\
                 setp.ne.u32 %p1, %r3, 0;\n\
                 @!%p1 bra L_MM_NOINJ;\n\
                 cvt.u64.u32 %rd10, %r9; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd2, %rd10;\n\
                 ld.global.nc.f32 %f8, [%rd10];\n\
             L_MM_NOINJ:\n\
                 setp.ne.u64 %p_sh, %rd19, 0;\n\
                 mov.f32 %fs, 0.0;\n\
                 @!%p_sh bra L_MM_NOSH;\n\
                 cvt.u64.u32 %rd21, %r5; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd20, %rd21;\n\
                 ld.global.nc.f32 %fs, [%rd21];\n\
             L_MM_NOSH:\n\
                 cvt.u64.u32 %rd11, %r6; shl.b64 %rd12, %rd11, 2;\n\
                 add.u64 %rd13, %rd6, %rd12;\n\
                 shl.b32 %r10, %r5, 3;\n\
                 mul.wide.u32 %rd14, %r10, %r0; add.u64 %rd14, %rd14, %rd11; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd1, %rd14;\n\
                 mul.wide.u32 %rd18, %r5, %r0; add.u64 %rd18, %rd18, %rd11; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd19, %rd18;\n\
                 mov.f32 %f0, 0.0;\n",
    );
    for i in 0..16usize {
        let byte_off = (i / 4) * 2048 + (i % 4) * 512;
        let _ = writeln!(out, "        ld.global.nc.f32 %f14, [%rd14 + {}];", byte_off);
        for e in 1..8usize {
            let _ = writeln!(
                out,
                "        ld.global.nc.f32 %fb0, [%rd14 + {}]; add.rn.f32 %f14, %f14, %fb0;",
                byte_off + e * 8192
            );
        }
        let _ = writeln!(
            out,
            "        @%p_sh ld.global.nc.f32 %fb0, [%rd18 + {}];\n\
             \x20       @%p_sh fma.rn.f32 %f14, %fb0, %fs, %f14;\n\
             \x20       ld.global.f32 %fv{i}, [%rd13 + {}];\n\
             \x20       fma.rn.f32 %fv{i}, %f8, %f14, %fv{i};\n\
             \x20       st.global.f32 [%rd13 + {}], %fv{i};\n\
             \x20       fma.rn.f32 %f0, %fv{i}, %fv{i}, %f0;",
            byte_off, byte_off, byte_off
        );
    }
    emit_rmsnorm_h2048_epilogue_256(&mut out, "L_MM_RN", "L_MM_P0_DONE");
    out.push_str("    }\n");
    emit_grid_sense_barrier(&mut out, "MM0", 0);
    emit_hc_mega3_phase1_down_inj(&mut out, "L_MM_P1");
    emit_grid_sense_barrier(&mut out, "MM1", 8);
    emit_hc_mega3_phase2_up_gate_mix(&mut out, "L_MM_P2");
    out.push_str("    ret;\n}\n\n");

    // ========================================================================
    // 3. sm86_fp8_rtr_shgu_shs_par8_rtrfirst_f32
    //    1D Grid=((nr/32 + ish/32 + 1) * 4, ceil(M/8), 1) with tile=ctaid.x>>2, z=ctaid.x&3:
    //    ALL 32 Router CTAs (0..31) launch FIRST in Wave 1 -> `par8` runs overlapped with SHGU!
    //    Strict 0-ULP == `sm86_fp8_rtr_shgu_shs_par8_fused_f32`!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_fp8_rtr_shgu_shs_par8_rtrfirst_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wr_fp8, .param .u64 p_sr_f32, .param .u64 p_outr, .param .u32 p_nr,\n\
             .param .u64 p_wg, .param .u64 p_sg, .param .f32 p_s2g,\n\
             .param .u64 p_wu, .param .u64 p_su, .param .f32 p_s2u,\n\
             .param .u64 p_outsh, .param .u32 p_ish,\n\
             .param .u64 p_wsc_bf16, .param .u64 p_outsc,\n\
             .param .u64 p_part, .param .u64 p_ctr,\n\
             .param .u32 p_M, .param .u32 p_K,\n\
             .param .u64 p_eids, .param .u64 p_weights,\n\
             .param .u64 p_bucket_pairs, .param .u64 p_bucket_wts, .param .u64 p_bucket_cnt,\n\
             .param .u32 p_max_m, .param .u32 p_norm_topk, .param .u64 p_rtr_done_ctr\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .shared .align 4 .u32 s_done[1];\n\
             .reg .pred %p<12>, %p_ld;\n\
             .reg .b16  %hsa, %hsb, %hsan, %hsbn, %hs<2>, %he0, %he1;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<48>, %rw<8>, %rwn<8>, %rt<3>, %r_swz, %r_ntiles;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs0, %rd_sx0;\n\
             .reg .f32  %fg<4>, %fu<4>, %fs<8>, %fw<8>, %fx<8>, %fv<8>, %ft<8>, %fsc_b, %fsg, %fsu;\n\
             ld.param.u64 %rd0, [p_x]; ld.param.u64 %rd3, [p_part];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r30, [p_nr]; ld.param.u32 %r31, [p_ish];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r44, %r0, 7;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r1, %r1, 3;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_RF_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             // Router-first CTA remap: tile r32 = ctaid.x >> 2, z r25 = ctaid.x & 3, ntiles = nctaid.x >> 2\n\
             mov.u32 %r32, %ctaid.x; shr.u32 %r32, %r32, 2;\n\
             mov.u32 %r25, %ctaid.x; and.b32 %r25, %r25, 3;\n\
             mov.u32 %r_ntiles, %nctaid.x; shr.u32 %r_ntiles, %r_ntiles, 2;\n\
             shr.u32 %r33, %r30, 5; shr.u32 %r38, %r31, 5; add.u32 %r39, %r33, %r38;\n\
             shl.b32 %r40, %r31, 1; add.u32 %r40, %r40, %r30; add.u32 %r40, %r40, 1;\n\
             mul.lo.u32 %r41, %r25, %r10;\n\
             setp.lt.u32 %p1, %r32, %r33; @%p1 bra L_RF_RTR;\n\
             setp.lt.u32 %p2, %r32, %r39; @%p2 bra L_RF_SHGU;\n\
             bra L_RF_SCALAR;\n\
         L_RF_RTR:\n\
             ld.param.u64 %rd1, [p_wr_fp8]; ld.param.u64 %rd2, [p_sr_f32];\n\
             shl.b32 %r5, %r32, 5; shl.b32 %r45, %r44, 4; add.u32 %r46, %r5, %r45;\n\
             add.u32 %r7, %r46, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r30; setp.lt.u32 %p10, %r8, %r30;\n\
             shl.b32 %r14, %r25, 2; add.u32 %r14, %r14, %r1;\n\
             shl.b32 %r9, %r14, 7; shl.b32 %r18, %r4, 5; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd5, %r7, %r12; cvt.u64.u32 %rd8, %r9; add.u64 %rd5, %rd5, %rd8; add.u64 %rd5, %rd1, %rd5;\n\
             shl.b32 %r18, %r12, 3; cvt.u64.u32 %rd16, %r18; add.u64 %rd17, %rd5, %rd16;\n\
             shr.u32 %r15, %r12, 7; shr.u32 %r13, %r7, 7;\n\
             mul.lo.u32 %r16, %r13, %r15; add.u32 %r16, %r16, %r14;\n\
             cvt.u64.u32 %rd6, %r16; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.u32 %rwn0, 0; mov.u32 %rwn1, 0; mov.u32 %rwn2, 0; mov.u32 %rwn3, 0;\n\
             mov.u32 %rwn4, 0; mov.u32 %rwn5, 0; mov.u32 %rwn6, 0; mov.u32 %rwn7, 0;\n\
             mov.f32 %fsc_b, 0.0;\n\
             @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd5 +  0];\n\
             @%p9  ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd5 + 16];\n\
             @%p10 ld.global.nc.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd17 +  0];\n\
             @%p10 ld.global.nc.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd17 + 16];\n\
             @%p9  ld.global.nc.f32 %fsc_b, [%rd6];\n",
    );
    emit_smem_sx256_setup_base(&mut out, "s_x");
    emit_smem_sx256_load(&mut out, "%r25", "cvt.rn.bf16x2.f32", true);
    out.push_str("    mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n");
    for sub in 0..8usize {
        let _ = writeln!(
            out,
            "    mov.b32 {{%he0, %he1}}, %rw{sub};\n    // @E4M3X2_F16X2 %he0 %ma0\n    // @E4M3X2_F16X2 %he1 %ma2"
        );
        emit_f16x2_to_bf16x2(&mut out, "%ma0", "%ma0");
        emit_f16x2_to_bf16x2(&mut out, "%ma2", "%ma2");
        let _ = writeln!(
            out,
            "    mov.b32 {{%he0, %he1}}, %rwn{sub};\n    // @E4M3X2_F16X2 %he0 %ma1\n    // @E4M3X2_F16X2 %he1 %ma3"
        );
        emit_f16x2_to_bf16x2(&mut out, "%ma1", "%ma1");
        emit_f16x2_to_bf16x2(&mut out, "%ma3", "%ma3");
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fg0, %fg1, %fg2, %fg3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fg0, %fg1, %fg2, %fg3}};"
        );
    }
    out.push_str(
        "    mul.rn.f32 %fg0, %fg0, %fsc_b; mul.rn.f32 %fg1, %fg1, %fsc_b;\n\
             mul.rn.f32 %fg2, %fg2, %fsc_b; mul.rn.f32 %fg3, %fg3, %fsc_b;\n\
             bar.sync 0; mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r44, 11; shl.b32 %r47, %r1, 9; add.u32 %r26, %r26, %r47;\n\
             shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9], {%fg0, %fg1, %fg2, %fg3}; bar.sync 0;\n\
             setp.ne.u32 %p3, %r1, 0; @%p3 bra L_RF_RTR_S;\n\
             shl.b32 %r47, %r44, 11; add.u32 %r47, %r47, %r27;\n\
             cvt.u64.u32 %rd10, %r47; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fg0", "%fg1", "%fg2", "%fg3");
    out.push_str(
        "    shl.b32 %r28, %r4, 1; setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_RF_RTR_W0;\n\
             add.u32 %r29, %r6, %r28; add.u32 %r29, %r29, %r41;\n\
             mul.wide.u32 %rd11, %r29, %r40; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fg0;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fg2;\n\
             add.u32 %r28, %r28, 1; setp.lt.u32 %p5, %r28, %r24; @!%p5 bra L_RF_RTR_W0;\n\
             cvt.u64.u32 %rd13, %r40; shl.b64 %rd13, %rd13, 2; add.u64 %rd11, %rd11, %rd13;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fg1;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fg3;\n\
         L_RF_RTR_W0:\n\
             membar.gl;\n\
         L_RF_RTR_S:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p5, %r0, 0; @%p5 bra L_RF_RTR_CHK;\n\
             ld.param.u64 %rd21, [p_ctr];\n\
             mov.u32 %r43, %ctaid.y; mad.lo.u32 %r42, %r43, %r_ntiles, %r32;\n\
             cvt.u64.u32 %rd22, %r42; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
             atom.global.add.u32 %r43, [%rd21], 1; st.shared.u32 [s_done], %r43;\n\
             setp.eq.u32 %p6, %r43, 3; @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_RF_RTR_CHK:\n\
             bar.sync 0; ld.shared.u32 %r43, [s_done]; setp.ne.u32 %p6, %r43, 3; @%p6 bra L_RF_EXIT;\n\
             shr.u32 %r14, %r0, 5; and.b32 %r15, %r0, 31;\n\
             setp.lt.u32 %p7, %r14, %r24; add.u32 %r16, %r5, %r15; setp.lt.u32 %p8, %r16, %r30; and.pred %p7, %p7, %p8;\n\
             @!%p7 bra L_RF_RTR_BUMP;\n\
             add.u32 %r17, %r6, %r14;\n\
             mul.wide.u32 %rd14, %r10, %r40; shl.b64 %rd14, %rd14, 2;\n\
             mul.wide.u32 %rd15, %r17, %r40; cvt.u64.u32 %rd16, %r16; add.u64 %rd15, %rd15, %rd16; shl.b64 %rd15, %rd15, 2;\n\
             add.u64 %rd15, %rd3, %rd15;\n\
             ld.global.cg.f32 %fg0, [%rd15]; add.u64 %rd15, %rd15, %rd14;\n\
             ld.global.cg.f32 %fg1, [%rd15]; add.u64 %rd15, %rd15, %rd14;\n\
             ld.global.cg.f32 %fg2, [%rd15]; add.u64 %rd15, %rd15, %rd14;\n\
             ld.global.cg.f32 %fg3, [%rd15];\n\
             add.rn.f32 %fg0, %fg0, %fg1; add.rn.f32 %fg2, %fg2, %fg3; add.rn.f32 %fg0, %fg0, %fg2;\n\
             ld.param.u64 %rd18, [p_outr];\n\
             mul.wide.u32 %rd19, %r17, %r30; add.u64 %rd19, %rd19, %rd16; shl.b64 %rd19, %rd19, 2; add.u64 %rd18, %rd18, %rd19;\n\
             st.global.f32 [%rd18], %fg0;\n\
         L_RF_RTR_BUMP:\n\
             membar.gl;\n\
             bar.sync 0;\n\
             ld.param.u64 %rd21, [p_rtr_done_ctr];\n\
             setp.eq.u64 %p6, %rd21, 0; @%p6 bra L_RF_EXIT;\n\
             setp.ne.u32 %p5, %r0, 0; @%p5 bra L_RF_PAR8_CHK;\n\
             atom.global.add.u32 %r43, [%rd21], 1; st.shared.u32 [s_done], %r43;\n\
             sub.u32 %r42, %r33, 1;\n\
             setp.eq.u32 %p6, %r43, %r42; @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_RF_PAR8_CHK:\n\
             bar.sync 0; ld.shared.u32 %r43, [s_done]; sub.u32 %r42, %r33, 1;\n\
             setp.ne.u32 %p6, %r43, %r42; @%p6 bra L_RF_EXIT;\n\
             ld.param.u64 %rd0,  [p_outr];\n\
             ld.param.u64 %rd14, [p_eids];\n\
             ld.param.u64 %rd15, [p_weights];\n\
             ld.param.u64 %rd1,  [p_bucket_pairs];\n\
             ld.param.u64 %rd2,  [p_bucket_wts];\n\
             ld.param.u64 %rd3,  [p_bucket_cnt];\n\
             ld.param.u32 %r14,  [p_M];\n\
             ld.param.u32 %r15,  [p_max_m];\n\
             ld.param.u32 %r35,  [p_norm_topk];\n\
             mov.u32 %r2, %tid.x; shr.u32 %r3, %r2, 5; and.b32 %r4, %r2, 31;\n\
             setp.eq.u32 %p0, %r4, 0;\n\
             cvt.u64.u32 %rd5, %r3; shl.b64 %rd5, %rd5, 2;\n\
             mul.wide.u32 %rd10, %r2, %r15; shl.b64 %rd10, %rd10, 2;\n\
             add.u64 %rd11, %rd1, %rd10; add.u64 %rd12, %rd2, %rd10;\n\
             mov.u32 %r16, 0;\n\
             setp.ge.u32 %p1, %r3, %r14; @%p1 bra L_RFP_SYNC1;\n\
             shl.b32 %r5, %r3, 8; add.u32 %r5, %r5, %r4;\n\
             cvt.u64.u32 %rd8, %r5; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd0, %rd8;\n",
    );
    for g in 0..8usize {
        let off = g * 128;
        let _ = writeln!(out, "    ld.global.cg.f32 %fv{g}, [%rd8 + {off}];");
    }
    out.push_str("    mov.f32 %ft0, %fv0;\n");
    for g in 1..8usize {
        let _ = writeln!(out, "    max.f32 %ft0, %ft0, %fv{g};");
    }
    for d in [16u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft2, %ft0, {d}, 0x1f, 0xffffffff; max.f32 %ft0, %ft0, %ft2;"
        );
    }
    for g in 0..8usize {
        let _ = writeln!(
            out,
            "    sub.f32 %fv{g}, %fv{g}, %ft0; mul.f32 %fv{g}, %fv{g}, 0f3FB8AA3B; ex2.approx.f32 %fv{g}, %fv{g};\n\
             \x20   mov.f32 %ft1, %fv{g};"
        );
        for d in [16u32, 8, 4, 2, 1] {
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %ft2, %ft1, {d}, 0x1f, 0xffffffff; add.f32 %ft1, %ft1, %ft2;"
            );
        }
        if g == 0 {
            out.push_str("    mov.f32 %ft3, %ft1;\n");
        } else {
            out.push_str("    add.f32 %ft3, %ft3, %ft1;\n");
        }
    }
    for g in 0..8usize {
        let _ = writeln!(out, "    div.rn.f32 %fv{g}, %fv{g}, %ft3;");
    }
    out.push_str(
        "    shl.b32 %r26, %r3, 5; cvt.u64.u32 %rd18, %r26;\n\
             mov.u64 %rd19, s_x; add.u64 %rd19, %rd19, %rd18;\n\
             add.u64 %rd20, %rd19, 256;\n",
    );
    for k in 0..8usize {
        let ko = k * 4;
        out.push_str("    mov.f32 %ft4, %fv0; mov.u32 %r7, %r4;\n");
        for g in 1..8usize {
            let go = g * 32;
            let _ = writeln!(
                out,
                "    add.u32 %r8, %r4, {go}; setp.gt.f32 %p2, %fv{g}, %ft4;\n\
                 \x20   selp.f32 %ft4, %fv{g}, %ft4, %p2; selp.u32 %r7, %r8, %r7, %p2;"
            );
        }
        for d in [16u32, 8, 4, 2, 1] {
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %ft5, %ft4, {d}, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r7, {d}, 0x1f, 0xffffffff;\n\
                 \x20   setp.gt.f32 %p2, %ft5, %ft4; setp.eq.f32 %p3, %ft5, %ft4; setp.lt.u32 %p4, %r8, %r7; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;\n\
                 \x20   selp.f32 %ft4, %ft5, %ft4, %p2; selp.u32 %r7, %r8, %r7, %p2;"
            );
        }
        for g in 0..8usize {
            let go = g * 32;
            let _ = writeln!(
                out,
                "    add.u32 %r8, %r4, {go}; setp.eq.u32 %p2, %r8, %r7; selp.f32 %fv{g}, -1.0, %fv{g}, %p2;"
            );
        }
        let _ = writeln!(
            out,
            "    @%p0 st.shared.u32 [%rd19 + {ko}], %r7; @%p0 st.shared.f32 [%rd20 + {ko}], %ft4;"
        );
    }
    out.push_str(
        "    @!%p0 bra L_RFP_SYNC1;\n\
             ld.shared.f32 %fv0, [%rd20 +  0]; ld.shared.f32 %fv1, [%rd20 +  4];\n\
             ld.shared.f32 %fv2, [%rd20 +  8]; ld.shared.f32 %fv3, [%rd20 + 12];\n\
             ld.shared.f32 %fv4, [%rd20 + 16]; ld.shared.f32 %fv5, [%rd20 + 20];\n\
             ld.shared.f32 %fv6, [%rd20 + 24]; ld.shared.f32 %fv7, [%rd20 + 28];\n\
             setp.eq.u32 %p2, %r35, 0; @%p2 bra L_RFP_WRT;\n\
             add.f32 %ft7, %fv0, %fv1; add.f32 %ft7, %ft7, %fv2; add.f32 %ft7, %ft7, %fv3;\n\
             add.f32 %ft7, %ft7, %fv4; add.f32 %ft7, %ft7, %fv5; add.f32 %ft7, %ft7, %fv6; add.f32 %ft7, %ft7, %fv7;\n",
    );
    for k in 0..8usize {
        let ko = k * 4;
        let _ = writeln!(
            out,
            "    div.rn.f32 %fv{k}, %fv{k}, %ft7; st.shared.f32 [%rd20 + {ko}], %fv{k};"
        );
    }
    out.push_str(
        "L_RFP_WRT:\n\
             setp.eq.u64 %p3, %rd14, 0; @%p3 bra L_RFP_SYNC1;\n\
             shl.b32 %r27, %r3, 3; cvt.u64.u32 %rd8, %r27; shl.b64 %rd8, %rd8, 2;\n\
             add.u64 %rd9, %rd14, %rd8; add.u64 %rd21, %rd15, %rd8;\n",
    );
    for k in 0..8usize {
        let ko = k * 4;
        let _ = writeln!(
            out,
            "    ld.shared.u32 %r12, [%rd19 + {ko}]; st.global.u32 [%rd9 + {ko}], %r12; st.global.f32 [%rd21 + {ko}], %fv{k};"
        );
    }
    out.push_str(
        "L_RFP_SYNC1:\n\
             bar.sync 0;\n\
             shl.b32 %r28, %r14, 3;\n\
             mov.u32 %r17, 0;\n\
             mov.u64 %rd22, s_x; add.u64 %rd23, %rd22, 256;\n\
         L_RFP_SC:\n\
             setp.ge.u32 %p1, %r17, %r28; @%p1 bra L_RFP_FIN;\n\
             cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2;\n\
             add.u64 %rd8, %rd22, %rd9; ld.shared.u32 %r18, [%rd8];\n\
             setp.ne.u32 %p2, %r18, %r2; @%p2 bra L_RFP_SCN;\n\
             add.u64 %rd8, %rd23, %rd9; ld.shared.f32 %ft6, [%rd8];\n\
             st.global.u32 [%rd11], %r17; st.global.f32 [%rd12], %ft6;\n\
             add.u64 %rd11, %rd11, 4; add.u64 %rd12, %rd12, 4;\n\
             add.u32 %r16, %r16, 1;\n\
         L_RFP_SCN:\n\
             add.u32 %r17, %r17, 1; bra L_RFP_SC;\n\
         L_RFP_FIN:\n\
             cvt.u64.u32 %rd13, %r2; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd3, %rd13;\n\
             st.global.u32 [%rd13], %r16;\n\
             mov.u64 %rd8, s_x; add.u64 %rd8, %rd8, 512;\n\
             cvt.u64.u32 %rd9, %r2; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd8, %rd9;\n\
             mov.u32 %r20, 0xffffffff; st.shared.u32 [%rd9], %r20;\n\
             setp.gt.u32 %p1, %r16, 0;\n\
             vote.sync.ballot.b32 %r20, %p1, 0xffffffff;\n\
             popc.b32 %r21, %r20;\n\
             mov.u32 %r22, 1; shl.b32 %r22, %r22, %r4; sub.u32 %r22, %r22, 1;\n\
             and.b32 %r22, %r20, %r22; popc.b32 %r22, %r22;\n\
             add.u64 %rd16, %rd8, 1024; add.u64 %rd16, %rd16, %rd5;\n\
             @%p0 st.shared.u32 [%rd16], %r21;\n\
             bar.sync 0;\n\
             mov.u32 %r23, 0; mov.u32 %r17, 0;\n\
         L_RFP_WS:\n\
             setp.ge.u32 %p2, %r17, %r3; @%p2 bra L_RFP_SCAT;\n\
             add.u64 %rd16, %rd8, 1024; cvt.u64.u32 %rd17, %r17; shl.b64 %rd17, %rd17, 2; add.u64 %rd16, %rd16, %rd17;\n\
             ld.shared.u32 %r18, [%rd16]; add.u32 %r23, %r23, %r18;\n\
             add.u32 %r17, %r17, 1; bra L_RFP_WS;\n\
         L_RFP_SCAT:\n\
             add.u32 %r23, %r23, %r22;\n\
             @!%p1 bra L_RFP_WRA;\n\
             cvt.u64.u32 %rd17, %r23; shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd8, %rd17;\n\
             st.shared.u32 [%rd17], %r2;\n\
         L_RFP_WRA:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r18, [%rd9];\n\
             st.global.u32 [%rd13 + 1024], %r18;\n\
             ret;\n\
         L_RF_SHGU:\n\
             ld.param.u64 %rd1, [p_wg]; ld.param.u64 %rd2, [p_sg];\n\
             ld.param.u64 %rd21, [p_wu]; ld.param.u64 %rd22, [p_su];\n\
             sub.u32 %r5, %r32, %r33; shl.b32 %r5, %r5, 5;\n\
             shl.b32 %r45, %r44, 4; add.u32 %r46, %r5, %r45;\n\
             add.u32 %r7, %r46, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r31; setp.lt.u32 %p10, %r8, %r31;\n\
             shr.u32 %r14, %r12, 1;\n\
             shl.b32 %r9, %r25, 8; shl.b32 %r18, %r1, 6; add.u32 %r9, %r9, %r18; shl.b32 %r18, %r4, 4; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd14, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd14, %rd14, %rd8;\n\
             shl.b32 %r18, %r14, 3; cvt.u64.u32 %rd16, %r18;\n\
             add.u64 %rd5, %rd1, %rd14; add.u64 %rd25, %rd21, %rd14;\n\
             shr.u32 %r13, %r12, 4;\n\
             shl.b32 %r16, %r25, 5; shl.b32 %r18, %r1, 3; add.u32 %r16, %r16, %r18; shl.b32 %r18, %r4, 1; add.u32 %r16, %r16, %r18;\n\
             mul.wide.u32 %rd15, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd15, %rd15, %rd8;\n\
             shl.b32 %r18, %r13, 3; cvt.u64.u32 %rd17, %r18;\n\
             add.u64 %rd6, %rd2, %rd15; add.u64 %rd20, %rd22, %rd15;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.u32 %rwn0, 0; mov.u32 %rwn1, 0; mov.u32 %rwn2, 0; mov.u32 %rwn3, 0;\n\
             mov.u32 %rwn4, 0; mov.u32 %rwn5, 0; mov.u32 %rwn6, 0; mov.u32 %rwn7, 0;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0; mov.b16 %hsan, 0; mov.b16 %hsbn, 0;\n\
             @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd5];\n\
             add.u64 %rd18, %rd5, %rd16;\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd18];\n\
             @%p9  ld.global.nc.b16 %hsa, [%rd6];\n\
             add.u64 %rd18, %rd6, %rd17;\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd18];\n\
             @%p9  ld.global.nc.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd25];\n\
             add.u64 %rd18, %rd25, %rd16;\n\
             @%p10 ld.global.nc.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd18];\n\
             @%p9  ld.global.nc.b16 %hsan, [%rd20];\n\
             add.u64 %rd18, %rd20, %rd17;\n\
             @%p10 ld.global.nc.b16 %hsbn, [%rd18];\n",
    );
    emit_smem_sx256_setup_base(&mut out, "s_x");
    emit_smem_sx256_load(&mut out, "%r25", "cvt.rn.f16x2.f32", true);
    out.push_str(
        "    mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
             mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;\n",
    );
    emit_smem_bn16_substeps_at(&mut out, "%rw", "%hsa", "%hsb", "%rd_sx0", "{%fg0, %fg1, %fg2, %fg3}");
    emit_smem_bn16_substeps_at(&mut out, "%rwn", "%hsan", "%hsbn", "%rd_sx0", "{%fu0, %fu1, %fu2, %fu3}");
    out.push_str(
        "    bar.sync 0; mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r44, 11; shl.b32 %r47, %r1, 9; add.u32 %r26, %r26, %r47;\n\
             shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9 +    0], {%fg0, %fg1, %fg2, %fg3};\n\
             st.shared.v4.f32 [%rd9 + 4096], {%fu0, %fu1, %fu2, %fu3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p3, %r1, 0; @%p3 bra L_RF_SH_S;\n\
             shl.b32 %r47, %r44, 11; add.u32 %r47, %r47, %r27;\n\
             cvt.u64.u32 %rd10, %r47; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fg0", "%fg1", "%fg2", "%fg3");
    out.push_str("    add.u64 %rd10, %rd10, 4096;\n");
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fu0", "%fu1", "%fu2", "%fu3");
    out.push_str(
        "    shl.b32 %r28, %r4, 1; setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_RF_SH_W0;\n\
             add.u32 %r29, %r6, %r28; add.u32 %r29, %r29, %r41;\n\
             add.u32 %r18, %r30, %r7;\n\
             mul.wide.u32 %rd11, %r29, %r40; cvt.u64.u32 %rd12, %r18; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             cvt.u64.u32 %rd14, %r31; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd11, %rd14;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fg0; @%p10 st.global.f32 [%rd11 + 32], %fg2;\n\
             @%p9  st.global.f32 [%rd15 +  0], %fu0; @%p10 st.global.f32 [%rd15 + 32], %fu2;\n\
             add.u32 %r28, %r28, 1; setp.lt.u32 %p5, %r28, %r24; @!%p5 bra L_RF_SH_W0;\n\
             cvt.u64.u32 %rd13, %r40; shl.b64 %rd13, %rd13, 2; add.u64 %rd11, %rd11, %rd13; add.u64 %rd15, %rd15, %rd13;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fg1; @%p10 st.global.f32 [%rd11 + 32], %fg3;\n\
             @%p9  st.global.f32 [%rd15 +  0], %fu1; @%p10 st.global.f32 [%rd15 + 32], %fu3;\n\
         L_RF_SH_W0:\n\
             membar.gl;\n\
         L_RF_SH_S:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p5, %r0, 0; @%p5 bra L_RF_SH_CHK;\n\
             ld.param.u64 %rd21, [p_ctr];\n\
             mov.u32 %r43, %ctaid.y; mad.lo.u32 %r42, %r43, %r_ntiles, %r32;\n\
             cvt.u64.u32 %rd22, %r42; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
             atom.global.add.u32 %r43, [%rd21], 1; st.shared.u32 [s_done], %r43;\n\
             setp.eq.u32 %p6, %r43, 3; @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_RF_SH_CHK:\n\
             bar.sync 0; ld.shared.u32 %r43, [s_done]; setp.ne.u32 %p6, %r43, 3; @%p6 bra L_RF_EXIT;\n\
             shr.u32 %r14, %r0, 5; and.b32 %r15, %r0, 31;\n\
             setp.ge.u32 %p7, %r14, %r24; @%p7 bra L_RF_EXIT;\n\
             add.u32 %r16, %r5, %r15; setp.ge.u32 %p8, %r16, %r31; @%p8 bra L_RF_EXIT;\n\
             add.u32 %r17, %r6, %r14; add.u32 %r18, %r30, %r16;\n\
             mul.wide.u32 %rd14, %r10, %r40; shl.b64 %rd14, %rd14, 2;\n\
             mul.wide.u32 %rd15, %r17, %r40; cvt.u64.u32 %rd16, %r18; add.u64 %rd15, %rd15, %rd16; shl.b64 %rd15, %rd15, 2;\n\
             add.u64 %rd15, %rd3, %rd15;\n\
             cvt.u64.u32 %rd17, %r31; shl.b64 %rd17, %rd17, 2; add.u64 %rd18, %rd15, %rd17;\n\
             ld.global.cg.f32 %fg0, [%rd15]; add.u64 %rd15, %rd15, %rd14;\n\
             ld.global.cg.f32 %fg1, [%rd15]; add.u64 %rd15, %rd15, %rd14;\n\
             ld.global.cg.f32 %fg2, [%rd15]; add.u64 %rd15, %rd15, %rd14;\n\
             ld.global.cg.f32 %fg3, [%rd15];\n\
             ld.global.cg.f32 %fu0, [%rd18]; add.u64 %rd18, %rd18, %rd14;\n\
             ld.global.cg.f32 %fu1, [%rd18]; add.u64 %rd18, %rd18, %rd14;\n\
             ld.global.cg.f32 %fu2, [%rd18]; add.u64 %rd18, %rd18, %rd14;\n\
             ld.global.cg.f32 %fu3, [%rd18];\n\
             add.rn.f32 %fg0, %fg0, %fg1; add.rn.f32 %fg2, %fg2, %fg3; add.rn.f32 %fg0, %fg0, %fg2;\n\
             add.rn.f32 %fu0, %fu0, %fu1; add.rn.f32 %fu2, %fu2, %fu3; add.rn.f32 %fu0, %fu0, %fu2;\n\
             ld.param.f32 %fsg, [p_s2g]; ld.param.f32 %fsu, [p_s2u];\n\
             mul.rn.f32 %fg0, %fg0, %fsg; mul.rn.f32 %fu0, %fu0, %fsu;\n\
             mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0;\n\
             mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;\n\
             ld.param.u64 %rd19, [p_outsh];\n\
             mul.wide.u32 %rd20, %r17, %r31; cvt.u64.u32 %rd16, %r16; add.u64 %rd20, %rd20, %rd16; shl.b64 %rd20, %rd20, 2;\n\
             add.u64 %rd19, %rd19, %rd20; st.global.f32 [%rd19], %fg0;\n\
             ret;\n\
         L_RF_SCALAR:\n\
             ld.param.u64 %rd4, [p_wsc_bf16]; setp.eq.u64 %p0, %rd4, 0; @%p0 bra L_RF_EXIT;\n\
             setp.ne.u32 %p1, %r44, 0; @%p1 bra L_RF_SCSYNC;\n\
             shl.b32 %r18, %r25, 9; shl.b32 %r19, %r0, 2; add.u32 %r18, %r18, %r19;\n\
             cvt.u64.u32 %rd14, %r18; shl.b64 %rd15, %rd14, 1; add.u64 %rd15, %rd4, %rd15;\n\
             ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd15];\n\
             shl.b32 %r26, %rw0, 16; mov.b32 %fw0, %r26; and.b32 %r26, %rw0, 0xFFFF0000; mov.b32 %fw1, %r26;\n\
             shl.b32 %r26, %rw1, 16; mov.b32 %fw2, %r26; and.b32 %r26, %rw1, 0xFFFF0000; mov.b32 %fw3, %r26;\n\
             cvt.u64.u32 %rd16, %r12; shl.b64 %rd16, %rd16, 2;\n\
             mul.wide.u32 %rd7, %r6, %r12; add.u64 %rd7, %rd7, %rd14; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n",
    );
    for r in 0..8usize {
        let _ = writeln!(out, "    mov.f32 %fs{r}, 0.0;");
    }
    for r in 0..8usize {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p2, {r}, %r24; @!%p2 bra L_RF_SCRED;\n    add.u64 %rd7, %rd7, %rd16;");
        }
        let _ = writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd7];\n\
             \x20   fma.rn.f32 %fs{r}, %fw0, %fx0, %fs{r}; fma.rn.f32 %fs{r}, %fw1, %fx1, %fs{r};\n\
             \x20   fma.rn.f32 %fs{r}, %fw2, %fx2, %fs{r}; fma.rn.f32 %fs{r}, %fw3, %fx3, %fs{r};"
        );
    }
    out.push_str("L_RF_SCRED:\n    mov.u64 %rd8, s_x; setp.eq.u32 %p3, %r2, 0;\n");
    for r in 0..8usize {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p2, {r}, %r24; @!%p2 bra L_RF_SCSYNC;");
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
        "L_RF_SCSYNC:\n\
             bar.sync 0;\n\
             setp.ge.u32 %p4, %r0, %r24; @%p4 bra L_RF_SC_W0;\n\
             mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r0, 4; cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9];\n\
             add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;\n\
             add.u32 %r29, %r6, %r0; add.u32 %r29, %r29, %r41; sub.u32 %r18, %r40, 1;\n\
             mul.wide.u32 %rd11, %r29, %r40; cvt.u64.u32 %rd12, %r18; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             st.global.f32 [%rd11], %fx0;\n\
         L_RF_SC_W0:\n\
             membar.gl;\n\
             bar.sync 0;\n\
             setp.ne.u32 %p5, %r0, 0; @%p5 bra L_RF_SC_CHK;\n\
             ld.param.u64 %rd21, [p_ctr];\n\
             mov.u32 %r43, %ctaid.y; mad.lo.u32 %r42, %r43, %r_ntiles, %r32;\n\
             cvt.u64.u32 %rd22, %r42; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
             atom.global.add.u32 %r43, [%rd21], 1; st.shared.u32 [s_done], %r43;\n\
             setp.eq.u32 %p6, %r43, 3; @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_RF_SC_CHK:\n\
             bar.sync 0; ld.shared.u32 %r43, [s_done]; setp.ne.u32 %p6, %r43, 3; @%p6 bra L_RF_EXIT;\n\
             setp.ge.u32 %p7, %r0, %r24; @%p7 bra L_RF_EXIT;\n\
             add.u32 %r17, %r6, %r0; sub.u32 %r18, %r40, 1;\n\
             mul.wide.u32 %rd14, %r10, %r40; shl.b64 %rd14, %rd14, 2;\n\
             mul.wide.u32 %rd15, %r17, %r40; cvt.u64.u32 %rd16, %r18; add.u64 %rd15, %rd15, %rd16; shl.b64 %rd15, %rd15, 2;\n\
             add.u64 %rd15, %rd3, %rd15;\n\
             ld.global.cg.f32 %fg0, [%rd15]; add.u64 %rd15, %rd15, %rd14;\n\
             ld.global.cg.f32 %fg1, [%rd15]; add.u64 %rd15, %rd15, %rd14;\n\
             ld.global.cg.f32 %fg2, [%rd15]; add.u64 %rd15, %rd15, %rd14;\n\
             ld.global.cg.f32 %fg3, [%rd15];\n\
             add.rn.f32 %fg0, %fg0, %fg1; add.rn.f32 %fg2, %fg2, %fg3; add.rn.f32 %fg0, %fg0, %fg2;\n\
             mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0;\n\
             ld.param.u64 %rd19, [p_outsc];\n\
             cvt.u64.u32 %rd20, %r17; shl.b64 %rd20, %rd20, 2; add.u64 %rd19, %rd19, %rd20;\n\
             st.global.f32 [%rd19], %ft0;\n\
         L_RF_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 4. sm86_gdn_step_batched_bf16s_v4_cs
    //    Exact clone of `sm86_gdn_step_batched_bf16s_v4` with `.cs` streaming
    //    loads/stores on the 503 MB GDN BF16 state to protect Ampere's 6 MiB L2!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_gdn_step_batched_bf16s_v4_cs(\n\
             .param .u64 p_qkv, .param .u64 p_a, .param .u64 p_b,\n\
             .param .u64 p_A_log, .param .u64 p_dt_bias,\n\
             .param .u64 p_states, .param .u64 p_out, .param .u64 p_slot_ids,\n\
             .param .u32 p_nk, .param .u32 p_nv, .param .u64 p_slot_stride\n\
         )\n\
         .maxntid 128, 1, 1\n\
         {\n\
             .shared .align 16 .f32 s_q[128];\n\
             .shared .align 16 .f32 s_k[128];\n\
             .shared .align 16 .f32 s_v[64];\n\
             .shared .align 16 .f32 s_wsum[8];\n\
             .shared .align 16 .f32 s_meta[2];\n\
             .shared .align 16 .f32 s_red[256];\n\
             .shared .align 16 .f32 s_red2[256];\n\
             .reg .pred %p0, %p1, %p2, %p3, %p4;\n\
             .reg .u32 %r<32>;\n\
             .reg .u64 %rd<18>;\n\
             .reg .b32 %pk<32>, %t0;\n\
             .reg .f32 %fs<64>, %fp<8>, %fd<8>, %f<20>;\n\
             ld.param.u64 %rd0,[p_qkv]; ld.param.u64 %rd1,[p_a]; ld.param.u64 %rd2,[p_b];\n\
             ld.param.u64 %rd3,[p_A_log]; ld.param.u64 %rd4,[p_dt_bias];\n\
             ld.param.u64 %rd5,[p_states]; ld.param.u64 %rd6,[p_out]; ld.param.u64 %rd7,[p_slot_ids];\n\
             ld.param.u32 %r20,[p_nk]; ld.param.u32 %r21,[p_nv]; ld.param.u64 %rd8,[p_slot_stride];\n\
             mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ctaid.y; mov.u32 %r13, %ctaid.z;\n\
             div.u32 %r26, %r21, %r20; div.u32 %r3, %r1, %r26;\n\
             shl.b32 %r22, %r20, 7; shl.b32 %r23, %r21, 7; shl.b32 %r24, %r22, 1; add.u32 %r24, %r24, %r23;\n\
             mov.u32 %r4, %tid.x; shr.u32 %r5, %r4, 5; and.b32 %r6, %r4, 31;\n\
             shr.u32 %r7, %r6, 3; and.b32 %r8, %r6, 7;\n\
             shl.b32 %r9, %r5, 2; add.u32 %r9, %r9, %r7;\n\
             shl.b32 %r10, %r2, 6; shl.b32 %r11, %r8, 3; add.u32 %r10, %r10, %r11;\n\
             setp.eq.u32 %p1, %r6, 0; setp.eq.u32 %p2, %r5, 0;\n\
             cvt.u64.u32 %rd9, %r13; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd7, %rd9; ld.global.nc.u32 %r12, [%rd9];\n\
             cvt.u64.u32 %rd9, %r12; mul.lo.u64 %rd9, %rd9, %rd8; add.u64 %rd9, %rd5, %rd9;\n\
             shl.b32 %r14, %r1, 15; cvt.u64.u32 %rd10, %r14; add.u64 %rd9, %rd9, %rd10;\n\
             shl.b32 %r14, %r9, 8; shl.b32 %r15, %r10, 1; add.u32 %r14, %r14, %r15;\n\
             cvt.u64.u32 %rd10, %r14; add.u64 %rd9, %rd9, %rd10;\n\
             ld.global.cs.v4.b32 {%pk0,%pk1,%pk2,%pk3}, [%rd9 + 0];\n\
             ld.global.cs.v4.b32 {%pk4,%pk5,%pk6,%pk7}, [%rd9 + 4096];\n\
             ld.global.cs.v4.b32 {%pk8,%pk9,%pk10,%pk11}, [%rd9 + 8192];\n\
             ld.global.cs.v4.b32 {%pk12,%pk13,%pk14,%pk15}, [%rd9 + 12288];\n\
             ld.global.cs.v4.b32 {%pk16,%pk17,%pk18,%pk19}, [%rd9 + 16384];\n\
             ld.global.cs.v4.b32 {%pk20,%pk21,%pk22,%pk23}, [%rd9 + 20480];\n\
             ld.global.cs.v4.b32 {%pk24,%pk25,%pk26,%pk27}, [%rd9 + 24576];\n\
             ld.global.cs.v4.b32 {%pk28,%pk29,%pk30,%pk31}, [%rd9 + 28672];\n\
             cvt.u64.u32 %rd10, %r1; shl.b64 %rd10, %rd10, 1;\n\
             add.u64 %rd11, %rd3, %rd10; ld.global.nc.u16 %r14, [%rd11]; shl.b32 %r14, %r14, 16; mov.b32 %f12, %r14;\n\
             mul.rn.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12; neg.f32 %f12, %f12;\n\
             add.u64 %rd11, %rd4, %rd10; ld.global.nc.u16 %r14, [%rd11]; shl.b32 %r14, %r14, 16; mov.b32 %f13, %r14;\n\
             mul.lo.u32 %r14, %r13, %r24;\n\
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
             setp.lt.u32 %p4, %r4, 64; @!%p4 bra L_G86CS_META;\n\
             shl.b32 %r25, %r22, 1; add.u32 %r16, %r14, %r25;\n\
             shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17;\n\
             shl.b32 %r29, %r2, 6; add.u32 %r16, %r16, %r29; add.u32 %r16, %r16, %r4;\n\
             cvt.u64.u32 %rd13, %r16; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;\n\
             ld.global.nc.f32 %f6, [%rd13];\n\
             mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r4; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;\n\
             st.shared.f32 [%rd14], %f6;\n\
         L_G86CS_META:\n\
             setp.ne.u32 %p3, %r4, 0; @%p3 bra L_G86CS_S1;\n\
             mul.lo.u32 %r18, %r13, %r21; add.u32 %r18, %r18, %r1;\n\
             cvt.u64.u32 %rd13, %r18; shl.b64 %rd13, %rd13, 2;\n\
             add.u64 %rd14, %rd1, %rd13; ld.global.nc.f32 %f6, [%rd14];\n\
             add.u64 %rd14, %rd2, %rd13; ld.global.nc.f32 %f7, [%rd14];\n\
             mul.rn.f32 %f8, %f7, 0fBFB8AA3B; ex2.approx.f32 %f8, %f8; add.rn.f32 %f8, %f8, 1.0; rcp.approx.f32 %f8, %f8;\n\
             add.rn.f32 %f9, %f6, %f13; setp.gt.f32 %p4, %f9, 20.0; @%p4 bra L_G86CS_SP;\n\
             mul.rn.f32 %f10, %f9, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10; add.rn.f32 %f10, %f10, 1.0;\n\
             lg2.approx.f32 %f10, %f10; mul.rn.f32 %f9, %f10, 0f3F317218;\n\
         L_G86CS_SP:\n\
             mul.rn.f32 %f9, %f12, %f9; mul.rn.f32 %f9, %f9, 0f3FB8AA3B; ex2.approx.f32 %f9, %f9;\n\
             st.shared.f32 [s_meta], %f9; st.shared.f32 [s_meta + 4], %f8;\n\
         L_G86CS_S1:\n\
             bar.sync 0;\n\
             ld.shared.f32 %f2,[s_wsum]; ld.shared.f32 %f3,[s_wsum+4]; ld.shared.f32 %f4,[s_wsum+8]; ld.shared.f32 %f5,[s_wsum+12];\n\
             add.rn.f32 %f2,%f2,%f3; add.rn.f32 %f4,%f4,%f5; add.rn.f32 %f2,%f2,%f4;\n\
             add.rn.f32 %f2,%f2,0f358637BD; rsqrt.approx.f32 %f2,%f2; mul.rn.f32 %f2,%f2,0f3DB504F3; mul.rn.f32 %f0,%f0,%f2;\n\
             mov.u64 %rd11, s_q; cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12; st.shared.f32 [%rd11], %f0;\n\
             ld.shared.f32 %f2,[s_wsum+16]; ld.shared.f32 %f3,[s_wsum+20]; ld.shared.f32 %f4,[s_wsum+24]; ld.shared.f32 %f5,[s_wsum+28];\n\
             add.rn.f32 %f2,%f2,%f3; add.rn.f32 %f4,%f4,%f5; add.rn.f32 %f2,%f2,%f4;\n\
             add.rn.f32 %f2,%f2,0f358637BD; rsqrt.approx.f32 %f2,%f2; mul.rn.f32 %f1,%f1,%f2;\n\
             mov.u64 %rd11, s_k; add.u64 %rd11, %rd11, %rd12; st.shared.f32 [%rd11], %f1;\n\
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
            let s0 = blk * 8 + j * 2;
            let s1 = s0 + 1;
            let p0 = j * 2;
            let p1 = p0 + 1;
            let _ = writeln!(
                out,
                "    shl.b32 %t0, %pk{pk}, 16; mov.b32 %fs{s0}, %t0; mul.rn.f32 %fs{s0}, %fs{s0}, %f14; fma.rn.f32 %fp{p0}, %fs{s0}, %f1, %fp{p0};\n\
                 \x20   and.b32 %t0, %pk{pk}, 0xFFFF0000; mov.b32 %fs{s1}, %t0; mul.rn.f32 %fs{s1}, %fs{s1}, %f14; fma.rn.f32 %fp{p1}, %fs{s1}, %f1, %fp{p1};"
            );
        }
    }
    for j in 0..8usize {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f18, %fp{j}, 16, 0x1f, 0xffffffff; add.rn.f32 %fp{j}, %fp{j}, %f18;\n\
             \x20   shfl.sync.bfly.b32 %f18, %fp{j},  8, 0x1f, 0xffffffff; add.rn.f32 %fp{j}, %fp{j}, %f18;"
        );
    }
    out.push_str(
        "    setp.ne.u32 %p0, %r7, 0; @%p0 bra L_G86CS_R1;\n\
             shl.b32 %r14, %r5, 6; add.u32 %r14, %r14, %r11;\n\
             mov.u64 %rd12, s_red; cvt.u64.u32 %rd13, %r14; shl.b64 %rd13, %rd13, 2; add.u64 %rd12, %rd12, %rd13;\n\
             st.shared.v4.f32 [%rd12 +  0], {%fp0,%fp1,%fp2,%fp3};\n\
             st.shared.v4.f32 [%rd12 + 16], {%fp4,%fp5,%fp6,%fp7};\n\
         L_G86CS_R1:\n\
             bar.sync 0;\n\
             mov.u64 %rd12, s_red; cvt.u64.u32 %rd13, %r11; shl.b64 %rd13, %rd13, 2; add.u64 %rd12, %rd12, %rd13;\n\
             mov.u64 %rd14, s_v; add.u64 %rd14, %rd14, %rd13;\n",
    );
    for j in 0..8usize {
        let o0 = j * 4;
        let _ = writeln!(
            out,
            "    ld.shared.f32 %f2, [%rd12 + {}]; ld.shared.f32 %f3, [%rd12 + {}];\n\
             \x20   ld.shared.f32 %f4, [%rd12 + {}]; ld.shared.f32 %f5, [%rd12 + {}];\n\
             \x20   add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;\n\
             \x20   ld.shared.f32 %f6, [%rd14 + {o0}]; sub.rn.f32 %f6, %f6, %f2; mul.rn.f32 %fd{j}, %f6, %f15;",
            o0, o0 + 256, o0 + 512, o0 + 768
        );
    }
    out.push_str(
        "    mov.u64 %rd14, s_q; cvt.u64.u32 %rd13, %r9; shl.b64 %rd13, %rd13, 2; add.u64 %rd14, %rd14, %rd13;\n\
             mov.f32 %fp0,0.0; mov.f32 %fp1,0.0; mov.f32 %fp2,0.0; mov.f32 %fp3,0.0;\n\
             mov.f32 %fp4,0.0; mov.f32 %fp5,0.0; mov.f32 %fp6,0.0; mov.f32 %fp7,0.0;\n",
    );
    for blk in 0..8usize {
        let off = blk * 64;
        let _ = writeln!(
            out,
            "    ld.shared.f32 %f1, [%rd11 + {off}]; ld.shared.f32 %f0, [%rd14 + {off}];"
        );
        for j in 0..4usize {
            let pk = blk * 4 + j;
            let s0 = blk * 8 + j * 2;
            let s1 = s0 + 1;
            let p0 = j * 2;
            let p1 = p0 + 1;
            let _ = writeln!(
                out,
                "    fma.rn.f32 %fs{s0}, %f1, %fd{p0}, %fs{s0}; fma.rn.f32 %fp{p0}, %fs{s0}, %f0, %fp{p0};\n\
                 \x20   fma.rn.f32 %fs{s1}, %f1, %fd{p1}, %fs{s1}; fma.rn.f32 %fp{p1}, %fs{s1}, %f0, %fp{p1};\n\
                 \x20   cvt.rn.bf16x2.f32 %pk{pk}, %fs{s1}, %fs{s0};"
            );
        }
        let goff = blk * 4096;
        let pk0 = blk * 4;
        let _ = writeln!(
            out,
            "    st.global.cs.v4.b32 [%rd9 + {goff}], {{%pk{pk0},%pk{},%pk{},%pk{}}};",
            pk0 + 1, pk0 + 2, pk0 + 3
        );
    }
    for j in 0..8usize {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f18, %fp{j}, 16, 0x1f, 0xffffffff; add.rn.f32 %fp{j}, %fp{j}, %f18;\n\
             \x20   shfl.sync.bfly.b32 %f18, %fp{j},  8, 0x1f, 0xffffffff; add.rn.f32 %fp{j}, %fp{j}, %f18;"
        );
    }
    out.push_str(
        "    setp.ne.u32 %p0, %r7, 0; @%p0 bra L_G86CS_R2;\n\
             shl.b32 %r14, %r5, 6; add.u32 %r14, %r14, %r11;\n\
             mov.u64 %rd12, s_red2; cvt.u64.u32 %rd13, %r14; shl.b64 %rd13, %rd13, 2; add.u64 %rd12, %rd12, %rd13;\n\
             st.shared.v4.f32 [%rd12 +  0], {%fp0,%fp1,%fp2,%fp3};\n\
             st.shared.v4.f32 [%rd12 + 16], {%fp4,%fp5,%fp6,%fp7};\n\
         L_G86CS_R2:\n\
             bar.sync 0;\n\
             setp.ge.u32 %p4, %r4, 64; @%p4 bra L_G86CS_EXIT;\n\
             mov.u64 %rd12, s_red2; cvt.u64.u32 %rd13, %r4; shl.b64 %rd13, %rd13, 2; add.u64 %rd12, %rd12, %rd13;\n\
             ld.shared.f32 %f2, [%rd12 +   0]; ld.shared.f32 %f3, [%rd12 + 256];\n\
             ld.shared.f32 %f4, [%rd12 + 512]; ld.shared.f32 %f5, [%rd12 + 768];\n\
             add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;\n\
             mul.lo.u32 %r15, %r13, %r23; shl.b32 %r16, %r1, 7; add.u32 %r15, %r15, %r16;\n\
             shl.b32 %r16, %r2, 6; add.u32 %r15, %r15, %r16; add.u32 %r15, %r15, %r4;\n\
             cvt.u64.u32 %rd14, %r15; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd6, %rd14;\n\
             st.global.f32 [%rd14], %f2;\n\
         L_G86CS_EXIT:\n\
             ret;\n}\n\n",
    );

    out
}

/// Build Ampere `sm_86` fast39 PTX with software FP8/E4M3 & E2M1 macros expanded.
pub fn build_sm86_fast39_ptx(cc_major: u32, cc_minor: u32) -> String {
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
