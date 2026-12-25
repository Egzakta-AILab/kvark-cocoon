//! `cycle3-r83` Frozen-Safe High-Throughput PTX Module (`ptx_sm120_fast19.rs`).
//!
//! Strictly additive module (leaves `ptx_sm120_fast2..fast18` byte-for-byte frozen so all
//! prior evidence hashes remain valid with zero stale findings).
//!
//! Contains the cross-architecture zero-unpack INT8 Tensor Core dense prefill family
//! (portable across Ampere `sm_86`, Ada `sm_89`, and Blackwell `sm_120`/`sm_121`):
//!
//! - `sm86_f32_to_s8_row_vec`                     - per-row F32 -> S8 + F32 scale (`K % 128 == 0`)
//! - `sm86_nvfp4_unpack_to_s8_row_vec`            - one-shot NVFP4 -> S8 + F32 row scale (`K % 32 == 0`)
//! - `sm86_s8_row_gemm_128m128n_k64_2s_f32`       - zero-unpack `ldmatrix.x4` + `mma.m16n8k32.s32.s8.s8.s32`
//!                                                  (`Swizzle<2,4,3>` 0-bank-conflict SMEM, L2 `GROUP_M=8` swizzle,
//!                                                  pure S32 inner loop, single F32 epilogue, 32 KiB SMEM)
//! - `sm86_s8_row_swiglu_gu_64x128_k64_2s_f32`    - fused zero-unpack Gate+Up+SwiGLU INT8-TC (`64I x 128M x 64K`)

use std::fmt::Write as _;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_fast19.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

/// Emit inline decode of one `u32` (8 packed E2M1 nibbles) using a pre-scaled float `sc_reg`
/// (`sc = s_e4m3_f32 * (127.0 / (12.0 * row_smax))`) into 2 packed `u32`s of 4 `s8` bytes each.
fn emit_unpack_8nib_to_2s8x4(
    out: &mut String,
    w_reg: &str,
    sc_reg: &str,
    dst0: &str,
    dst1: &str,
) {
    // Low 4 nibbles (bits 0..15) -> dst0; high 4 nibbles (bits 16..31) -> dst1.
    // E2M1 doubled magnitude LUT via prmt: {0,1,2,3,4,6,8,12} in %rc_m0/%rc_m1.
    for (half, dst) in [(0usize, dst0), (1usize, dst1)] {
        if half == 0 {
            let _ = writeln!(out, "    and.b32 %r_hw, {w_reg}, 0xffff;");
        } else {
            let _ = writeln!(out, "    shr.u32 %r_hw, {w_reg}, 16;");
        }
        let _ = writeln!(
            out,
            "    and.b32 %r_hm, %r_hw, 0x7777;\n\
             \x20   prmt.b32 %r_hm, %rc_m0, %rc_m1, %r_hm;\n\
             \x20   and.b32 %r_t0, %r_hm, 0xff; cvt.rn.f32.u32 %fv0, %r_t0;\n\
             \x20   bfe.u32 %r_t1, %r_hm,  8, 8; cvt.rn.f32.u32 %fv1, %r_t1;\n\
             \x20   bfe.u32 %r_t2, %r_hm, 16, 8; cvt.rn.f32.u32 %fv2, %r_t2;\n\
             \x20   shr.u32 %r_t3, %r_hm, 24;    cvt.rn.f32.u32 %fv3, %r_t3;\n\
             \x20   and.b32 %r_t0, %r_hw, 0x0008; shl.b32 %r_t0, %r_t0, 28; mov.b32 %r_b0, %fv0; xor.b32 %r_b0, %r_b0, %r_t0; mov.b32 %fv0, %r_b0;\n\
             \x20   and.b32 %r_t1, %r_hw, 0x0080; shl.b32 %r_t1, %r_t1, 24; mov.b32 %r_b0, %fv1; xor.b32 %r_b0, %r_b0, %r_t1; mov.b32 %fv1, %r_b0;\n\
             \x20   and.b32 %r_t2, %r_hw, 0x0800; shl.b32 %r_t2, %r_t2, 20; mov.b32 %r_b0, %fv2; xor.b32 %r_b0, %r_b0, %r_t2; mov.b32 %fv2, %r_b0;\n\
             \x20   and.b32 %r_t3, %r_hw, 0x8000; shl.b32 %r_t3, %r_t3, 16; mov.b32 %r_b0, %fv3; xor.b32 %r_b0, %r_b0, %r_t3; mov.b32 %fv3, %r_b0;\n\
             \x20   mul.rn.f32 %fv0, %fv0, {sc_reg}; mul.rn.f32 %fv1, %fv1, {sc_reg};\n\
             \x20   mul.rn.f32 %fv2, %fv2, {sc_reg}; mul.rn.f32 %fv3, %fv3, {sc_reg};\n\
             \x20   cvt.rni.s32.f32 %i0, %fv0; max.s32 %i0, %i0, -127; min.s32 %i0, %i0, 127;\n\
             \x20   cvt.rni.s32.f32 %i1, %fv1; max.s32 %i1, %i1, -127; min.s32 %i1, %i1, 127;\n\
             \x20   cvt.rni.s32.f32 %i2, %fv2; max.s32 %i2, %i2, -127; min.s32 %i2, %i2, 127;\n\
             \x20   cvt.rni.s32.f32 %i3, %fv3; max.s32 %i3, %i3, -127; min.s32 %i3, %i3, 127;\n\
             \x20   and.b32 {dst}, %i0, 0xff;\n\
             \x20   and.b32 %r_t1, %i1, 0xff; shl.b32 %r_t1, %r_t1,  8; or.b32 {dst}, {dst}, %r_t1;\n\
             \x20   and.b32 %r_t2, %i2, 0xff; shl.b32 %r_t2, %r_t2, 16; or.b32 {dst}, {dst}, %r_t2;\n\
             \x20   and.b32 %r_t3, %i3, 0xff; shl.b32 %r_t3, %r_t3, 24; or.b32 {dst}, {dst}, %r_t3;"
        );
    }
}

fn emit_s8row_gemm_cp_async(out: &mut String, kb_reg: &str, stg_bytes_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r40, {kb_reg}, 6; cvt.u64.u32 %rd12, %r40;\n\
         \x20   add.u64 %rd13, %rd6, %rd12; add.u32 %r42, %r_sx_st, {stg_bytes_reg};\n\
         \x20   cp.async.cg.shared.global [%r42 +    0], [%rd13], 16, %r_szx0;\n\
         \x20   add.u64 %rd13, %rd13, %rd_x64;\n\
         \x20   cp.async.cg.shared.global [%r42 + 4096], [%rd13], 16, %r_szx1;\n\
         \x20   add.u64 %rd13, %rd7, %rd12; add.u32 %r42, %r_sw_st, {stg_bytes_reg};\n\
         \x20   cp.async.cg.shared.global [%r42 +    0], [%rd13], 16, %r_szw0;\n\
         \x20   add.u64 %rd13, %rd13, %rd_w64;\n\
         \x20   cp.async.cg.shared.global [%r42 + 4096], [%rd13], 16, %r_szw1;\n\
         \x20   cp.async.commit_group;"
    );
}

fn emit_s8row_swiglu_cp_async(out: &mut String, kb_reg: &str, stg_x_reg: &str, stg_w_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r40, {kb_reg}, 6; cvt.u64.u32 %rd12, %r40;\n\
         \x20   add.u64 %rd13, %rd6, %rd12; add.u32 %r42, %r_sx_st, {stg_x_reg};\n\
         \x20   cp.async.cg.shared.global [%r42 +    0], [%rd13], 16, %r_szx0;\n\
         \x20   add.u64 %rd13, %rd13, %rd_x64;\n\
         \x20   cp.async.cg.shared.global [%r42 + 4096], [%rd13], 16, %r_szx1;\n\
         \x20   add.u64 %rd13, %rd7, %rd12; add.u32 %r42, %r_swg_st, {stg_w_reg};\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
         \x20   add.u64 %rd13, %rd8, %rd12; add.u32 %r42, %r_swu_st, {stg_w_reg};\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
         \x20   cp.async.commit_group;"
    );
}

fn build_part1_s8_row_prefill_ptx() -> String {
    let mut out = String::with_capacity(64_000);
    let inv_127_hex = format!("0f{:08X}", (1.0f32 / 127.0f32).to_bits());
    let f127_hex = format!("0f{:08X}", 127.0f32.to_bits());
    let ws_mul_hex = format!("0f{:08X}", (6.0f32 / 127.0f32).to_bits());
    let inv_half_mul_hex = format!("0f{:08X}", (127.0f32 / 12.0f32).to_bits());

    // ========================================================================
    // 1a. sm86_f32_to_s8_row_vec
    //     Per-row F32 -> S8 + F32 scale (1 warp per row, 8 warps/CTA).
    //     Grid: (ceil(M / 8), 1, 1), Block: (256, 1, 1), K % 128 == 0.
    // ========================================================================
    let _ = writeln!(
        out,
        "// ============================================================================\n\
         // Part 1a: sm86_f32_to_s8_row_vec (per-row F32 -> S8 + F32 scale)\n\
         // ============================================================================\n\
         .visible .entry sm86_f32_to_s8_row_vec(\n\
             .param .u64 p_in,\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u32 p_M,\n\
             .param .u32 p_K\n\
         )\n\
         {{\n\
             .reg .pred %p<4>;\n\
             .reg .u32 %r<16>, %ru0;\n\
             .reg .s32 %i<4>;\n\
             .reg .u64 %rd<10>;\n\
             .reg .f32 %f<10>;\n\
             ld.param.u64 %rd0, [p_in];\n\
             ld.param.u64 %rd1, [p_xq];\n\
             ld.param.u64 %rd2, [p_xs];\n\
             ld.param.u32 %r0, [p_M];\n\
             ld.param.u32 %r1, [p_K];\n\
             mov.u32 %r2, %tid.x; shr.u32 %r3, %r2, 5; and.b32 %r4, %r2, 31;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3; add.u32 %r5, %r5, %r3;\n\
             setp.ge.u32 %p0, %r5, %r0; @%p0 bra L_F2S8R_EXIT;\n\
             mul.wide.u32 %rd3, %r5, %r1;\n\
             shl.b64 %rd4, %rd3, 2; add.u64 %rd4, %rd0, %rd4;\n\
             add.u64 %rd5, %rd1, %rd3;\n\
             mov.f32 %f4, 0.0;\n\
             shl.b32 %r6, %r4, 2;\n\
         L_F2S8R_P1:\n\
             setp.ge.u32 %p1, %r6, %r1; @%p1 bra L_F2S8R_P1D;\n\
             cvt.u64.u32 %rd6, %r6; shl.b64 %rd7, %rd6, 2; add.u64 %rd7, %rd4, %rd7;\n\
             ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd7];\n\
             abs.f32 %f0, %f0; abs.f32 %f1, %f1; max.f32 %f0, %f0, %f1;\n\
             abs.f32 %f2, %f2; abs.f32 %f3, %f3; max.f32 %f2, %f2, %f3;\n\
             max.f32 %f0, %f0, %f2; max.f32 %f4, %f4, %f0;\n\
             add.u32 %r6, %r6, 128;\n\
             bra L_F2S8R_P1;\n\
         L_F2S8R_P1D:\n\
             shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             setp.gt.f32 %p2, %f4, 0.0;\n\
             mov.f32 %f8, 0.0; mov.f32 %f9, 0.0;\n\
             @%p2 mul.rn.f32 %f8, %f4, {inv_127_hex};\n\
             @%p2 rcp.approx.f32 %f9, %f4;\n\
             mul.rn.f32 %f9, %f9, {f127_hex};\n\
             setp.eq.u32 %p3, %r4, 0;\n\
             @!%p3 bra L_F2S8R_P2S;\n\
             cvt.u64.u32 %rd8, %r5; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;\n\
             st.global.f32 [%rd8], %f8;\n\
         L_F2S8R_P2S:\n\
             shl.b32 %r6, %r4, 2;\n\
         L_F2S8R_P2:\n\
             setp.ge.u32 %p1, %r6, %r1; @%p1 bra L_F2S8R_EXIT;\n\
             cvt.u64.u32 %rd6, %r6; shl.b64 %rd7, %rd6, 2; add.u64 %rd7, %rd4, %rd7;\n\
             ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd7];\n\
             mul.rn.f32 %f0, %f0, %f9; mul.rn.f32 %f1, %f1, %f9;\n\
             mul.rn.f32 %f2, %f2, %f9; mul.rn.f32 %f3, %f3, %f9;\n\
             cvt.rni.s32.f32 %i0, %f0; max.s32 %i0, %i0, -127; min.s32 %i0, %i0, 127;\n\
             cvt.rni.s32.f32 %i1, %f1; max.s32 %i1, %i1, -127; min.s32 %i1, %i1, 127;\n\
             cvt.rni.s32.f32 %i2, %f2; max.s32 %i2, %i2, -127; min.s32 %i2, %i2, 127;\n\
             cvt.rni.s32.f32 %i3, %f3; max.s32 %i3, %i3, -127; min.s32 %i3, %i3, 127;\n\
             and.b32 %ru0, %i0, 0xff;\n\
             and.b32 %r7,  %i1, 0xff; shl.b32 %r7, %r7,  8; or.b32 %ru0, %ru0, %r7;\n\
             and.b32 %r7,  %i2, 0xff; shl.b32 %r7, %r7, 16; or.b32 %ru0, %ru0, %r7;\n\
             and.b32 %r7,  %i3, 0xff; shl.b32 %r7, %r7, 24; or.b32 %ru0, %ru0, %r7;\n\
             add.u64 %rd8, %rd5, %rd6;\n\
             st.global.u32 [%rd8], %ru0;\n\
             add.u32 %r6, %r6, 128;\n\
             bra L_F2S8R_P2;\n\
         L_F2S8R_EXIT:\n\
             ret;\n\
         }}\n"
    );

    // ========================================================================
    // 1b. sm86_nvfp4_unpack_to_s8_row_vec
    //     One-shot unpack of NVFP4 weight matrix W[N, K] into S8 W_s8[N, K] + F32 W_s[N].
    //     1 warp per row, 8 warps/CTA. Grid: (ceil(N/8), 1, 1), Block: (256, 1, 1), K % 32 == 0.
    // ========================================================================
    let _ = writeln!(
        out,
        "// ============================================================================\n\
         // Part 1b: sm86_nvfp4_unpack_to_s8_row_vec (NVFP4 -> S8 + F32 row scale)\n\
         // ============================================================================\n\
         .visible .entry sm86_nvfp4_unpack_to_s8_row_vec(\n\
             .param .u64 p_w_u8,\n\
             .param .u64 p_s_e4m3,\n\
             .param .u64 p_w_s8,\n\
             .param .u64 p_ws_f32,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K\n\
         )\n\
         {{\n\
             .reg .pred %p<4>;\n\
             .reg .b16 %he0, %he1;\n\
             .reg .b32 %hw0, %r_b0;\n\
             .reg .u32 %r<16>, %rc_m0, %rc_m1, %r_hw, %r_hm, %r_t<4>, %rw<4>, %ro<8>;\n\
             .reg .s32 %i<4>;\n\
             .reg .u64 %rd<14>;\n\
             .reg .f32 %fs0, %fs1, %fmx, %ft, %finv, %fws, %fsc0, %fsc1, %fv<4>;\n\
             mov.u32 %rc_m0, 0x03020100; mov.u32 %rc_m1, 0x0C080604;\n\
             ld.param.u64 %rd0, [p_w_u8];\n\
             ld.param.u64 %rd1, [p_s_e4m3];\n\
             ld.param.u64 %rd2, [p_w_s8];\n\
             ld.param.u64 %rd3, [p_ws_f32];\n\
             ld.param.u32 %r0, [p_N];\n\
             ld.param.u32 %r1, [p_K];\n\
             mov.u32 %r2, %tid.x; shr.u32 %r3, %r2, 5; and.b32 %r4, %r2, 31;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3; add.u32 %r5, %r5, %r3;\n\
             setp.ge.u32 %p0, %r5, %r0; @%p0 bra L_UNPS8_EXIT;\n\
             shr.u32 %r6, %r1, 5; // ng_pairs = K / 32\n\
             shr.u32 %r7, %r1, 4; // ng = K / 16\n\
             shr.u32 %r8, %r1, 1; // K / 2\n\
             mul.wide.u32 %rd4, %r5, %r8; add.u64 %rd4, %rd0, %rd4;\n\
             mul.wide.u32 %rd5, %r5, %r7; add.u64 %rd5, %rd1, %rd5;\n\
             mul.wide.u32 %rd6, %r5, %r1; add.u64 %rd6, %rd2, %rd6;\n\
             // Pass 1: find row_smax = max_g |s_e4m3[n, g]|\n\
             mov.f32 %fmx, 0.0;\n\
             mov.u32 %r9, %r4;\n\
         L_UNPS8_P1:\n\
             setp.ge.u32 %p1, %r9, %r6; @%p1 bra L_UNPS8_P1D;\n\
             shl.b32 %r10, %r9, 1; cvt.u64.u32 %rd7, %r10; add.u64 %rd7, %rd5, %rd7;\n\
             ld.global.nc.u16 %he0, [%rd7];\n\
             // @E4M3X2_F16X2 %he0 %hw0\n\
             mov.b32 {{%he0, %he1}}, %hw0; cvt.f32.f16 %fs0, %he0; cvt.f32.f16 %fs1, %he1;\n\
             abs.f32 %fs0, %fs0; abs.f32 %fs1, %fs1;\n\
             max.f32 %fs0, %fs0, %fs1; max.f32 %fmx, %fmx, %fs0;\n\
             add.u32 %r9, %r9, 32;\n\
             bra L_UNPS8_P1;\n\
         L_UNPS8_P1D:\n\
             shfl.sync.bfly.b32 %ft, %fmx, 16, 0x1f, 0xffffffff; max.f32 %fmx, %fmx, %ft;\n\
             shfl.sync.bfly.b32 %ft, %fmx,  8, 0x1f, 0xffffffff; max.f32 %fmx, %fmx, %ft;\n\
             shfl.sync.bfly.b32 %ft, %fmx,  4, 0x1f, 0xffffffff; max.f32 %fmx, %fmx, %ft;\n\
             shfl.sync.bfly.b32 %ft, %fmx,  2, 0x1f, 0xffffffff; max.f32 %fmx, %fmx, %ft;\n\
             shfl.sync.bfly.b32 %ft, %fmx,  1, 0x1f, 0xffffffff; max.f32 %fmx, %fmx, %ft;\n\
             setp.gt.f32 %p2, %fmx, 0.0;\n\
             mov.f32 %fws, 0.0; mov.f32 %finv, 0.0;\n\
             @%p2 mul.rn.f32 %fws, %fmx, {ws_mul_hex};\n\
             @%p2 rcp.approx.f32 %finv, %fmx;\n\
             mul.rn.f32 %finv, %finv, {inv_half_mul_hex};\n\
             setp.eq.u32 %p3, %r4, 0;\n\
             @!%p3 bra L_UNPS8_P2S;\n\
             cvt.u64.u32 %rd8, %r5; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd3, %rd8;\n\
             st.global.f32 [%rd8], %fws;\n\
         L_UNPS8_P2S:\n\
             mov.u32 %r9, %r4;\n\
         L_UNPS8_P2:\n\
             setp.ge.u32 %p1, %r9, %r6; @%p1 bra L_UNPS8_EXIT;\n\
             shl.b32 %r10, %r9, 1; cvt.u64.u32 %rd7, %r10; add.u64 %rd7, %rd5, %rd7;\n\
             ld.global.nc.u16 %he0, [%rd7];\n\
             // @E4M3X2_F16X2 %he0 %hw0\n\
             mov.b32 {{%he0, %he1}}, %hw0; cvt.f32.f16 %fs0, %he0; cvt.f32.f16 %fs1, %he1;\n\
             mul.rn.f32 %fsc0, %fs0, %finv; mul.rn.f32 %fsc1, %fs1, %finv;\n\
             shl.b32 %r11, %r9, 4; cvt.u64.u32 %rd8, %r11; add.u64 %rd8, %rd4, %rd8;\n\
             ld.global.nc.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd8];"
    );
    emit_unpack_8nib_to_2s8x4(&mut out, "%rw0", "%fsc0", "%ro0", "%ro1");
    emit_unpack_8nib_to_2s8x4(&mut out, "%rw1", "%fsc0", "%ro2", "%ro3");
    emit_unpack_8nib_to_2s8x4(&mut out, "%rw2", "%fsc1", "%ro4", "%ro5");
    emit_unpack_8nib_to_2s8x4(&mut out, "%rw3", "%fsc1", "%ro6", "%ro7");
    out.push_str(
        "    shl.b32 %r12, %r9, 5; cvt.u64.u32 %rd9, %r12; add.u64 %rd9, %rd6, %rd9;\n\
             st.global.v4.u32 [%rd9 +  0], {%ro0, %ro1, %ro2, %ro3};\n\
             st.global.v4.u32 [%rd9 + 16], {%ro4, %ro5, %ro6, %ro7};\n\
             add.u32 %r9, %r9, 32;\n\
             bra L_UNPS8_P2;\n\
         L_UNPS8_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    // ========================================================================
    // 1c. sm86_s8_row_gemm_128m128n_k64_2s_f32
    //     Zero-unpack ldmatrix.x4 + mma.m16n8k32.s32.s8.s8.s32 GEMM (128M x 128N x 64K, 2-stage).
    //     Grid: (ceil(M/128), ceil(N/128), 1), Block: (256, 1, 1), SMEM: 32 KiB, K % 64 == 0.
    // ========================================================================
    out.push_str(
        "// ============================================================================\n\
         // Part 1c: sm86_s8_row_gemm_128m128n_k64_2s_f32 (zero-unpack ldmatrix.x4 + S32)\n\
         // ============================================================================\n\
         .visible .entry sm86_s8_row_gemm_128m128n_k64_2s_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_wq,\n\
             .param .u64 p_ws,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_out,\n\
             .param .u64 p_accum_scale,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K,\n\
             .param .u32 p_out_stride\n\
         )\n\
         {\n\
             .shared .align 64 .b8 s_x[16384];\n\
             .shared .align 64 .b8 s_w[16384];\n\
             .reg .pred %p<14>;\n\
             .reg .u32 %r<48>, %r_szx<2>, %r_szw<2>;\n\
             .reg .u32 %r_sx_st, %r_sw_st, %r_sx_rd0, %r_sx_rd1, %r_sw_rd0, %r_sw_rd1;\n\
             .reg .u32 %r_cur_x0, %r_cur_x1, %r_cur_w0, %r_cur_w1, %r_stg, %r_stg_n;\n\
             .reg .s32 %id<64>;\n\
             .reg .u64 %rd<16>, %rd_x64, %rd_w64;\n\
             .reg .f32 %fsc2, %fws<8>, %fxs<8>, %fd<4>, %fx<4>;\n\
             .reg .b32 %ma<4>, %mb<8>;\n\
             ld.param.u64 %rd0, [p_xq];\n\
             ld.param.u64 %rd5, [p_xs];\n\
             ld.param.u64 %rd1, [p_wq];\n\
             ld.param.u64 %rd2, [p_ws];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K]; ld.param.u32 %r13, [p_out_stride];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shr.u32 %r34, %r1, 2; // wn in 0..1 (owns 64 N-rows)\n\
             and.b32 %r35, %r1, 3; // wm in 0..3 (owns 32 M-rows)\n\
             // L2 Tile Swizzle (GROUP_M=8)\n\
             mov.u32 %r36, %nctaid.x; mov.u32 %r37, %nctaid.y;\n\
             mov.u32 %r38, %ctaid.y; mul.lo.u32 %r38, %r38, %r36; mov.u32 %r39, %ctaid.x; add.u32 %r38, %r38, %r39;\n\
             shl.b32 %r39, %r37, 3;\n\
             div.u32 %r40, %r38, %r39;\n\
             mul.lo.u32 %r41, %r40, %r39; sub.u32 %r42, %r38, %r41;\n\
             shl.b32 %r43, %r40, 3;\n\
             sub.u32 %r44, %r36, %r43; min.u32 %r44, %r44, 8;\n\
             rem.u32 %r46, %r42, %r44; add.u32 %r6, %r43, %r46; shl.b32 %r6, %r6, 7; // cta_m\n\
             div.u32 %r5, %r42, %r44; shl.b32 %r5, %r5, 7;                          // cta_n\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_S8RG_EXIT;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_S8RG_EXIT;\n\
             // cp.async store layout: Swizzle<2,4,3>: off(r, c) = (r << 6) | ((c ^ ((r >> 1) & 3)) << 4)\n\
             shr.u32 %r14, %r0, 2; and.b32 %r15, %r0, 3;\n\
             shl.b32 %r17, %r12, 6; cvt.u64.u32 %rd_x64, %r17; mov.u64 %rd_w64, %rd_x64;\n\
             shr.u32 %r20, %r14, 1; and.b32 %r20, %r20, 3; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 6; add.u32 %r20, %r20, %r21;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             mov.u32 %r22, s_w; add.u32 %r_sw_st, %r22, %r20;\n\
             // Global pointers for X (2 rows per thread: r0 and r0+64)\n\
             add.u32 %r18, %r6, %r14;\n\
             setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx0, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 64; setp.lt.u32 %p1, %r21, %r10; selp.u32 %r_szx1, 16, 0, %p1;\n\
             sub.u32 %r25, %r10, 1; min.u32 %r18, %r18, %r25;\n\
             mul.wide.u32 %rd6, %r18, %r12; shl.b32 %r19, %r15, 4; cvt.u64.u32 %rd10, %r19;\n\
             add.u64 %rd6, %rd6, %rd10; add.u64 %rd6, %rd0, %rd6;\n\
             // Global pointers for W (2 rows per thread: r0 and r0+64)\n\
             add.u32 %r18, %r5, %r14;\n\
             setp.lt.u32 %p1, %r18, %r11; selp.u32 %r_szw0, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 64; setp.lt.u32 %p1, %r21, %r11; selp.u32 %r_szw1, 16, 0, %p1;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r18, %r18, %r25;\n\
             mul.wide.u32 %rd7, %r18, %r12; add.u64 %rd7, %rd7, %rd10; add.u64 %rd7, %rd1, %rd7;\n\
             // ldmatrix.x4 base addresses for A (W: 16 rows x 32 cols per ldmatrix)\n\
             // mat = lane >> 3 (0..3), sub = lane & 7 (0..7)\n\
             // r_off = ((mat & 1) << 3) + sub; c0 = mat >> 1 (0..1); c1 = c0 ^ 2 (2..3)\n\
             shr.u32 %r26, %r2, 3; and.b32 %r27, %r2, 7;\n\
             and.b32 %r28, %r26, 1; shl.b32 %r28, %r28, 3; add.u32 %r28, %r28, %r27; // r_off_a\n\
             shr.u32 %r29, %r26, 1;                                                  // c0_a\n\
             shr.u32 %r30, %r28, 1; and.b32 %r30, %r30, 3;                           // (r_off_a >> 1) & 3\n\
             shl.b32 %r31, %r34, 6; add.u32 %r31, %r31, %r28; shl.b32 %r31, %r31, 6; // (wn*64 + r_off_a) << 6\n\
             xor.b32 %r32, %r29, %r30; shl.b32 %r32, %r32, 4;\n\
             mov.u32 %r22, s_w; add.u32 %r_sw_rd0, %r22, %r31; add.u32 %r_sw_rd0, %r_sw_rd0, %r32;\n\
             xor.b32 %r33, %r29, 2; xor.b32 %r33, %r33, %r30; shl.b32 %r33, %r33, 4;\n\
             add.u32 %r_sw_rd1, %r22, %r31; add.u32 %r_sw_rd1, %r_sw_rd1, %r33;\n\
             // ldmatrix.x4 base addresses for B (X: 2 tiles = 16 rows x 32 cols per ldmatrix)\n\
             // r_off = ((mat & 2) << 2) + sub; c0 = mat & 1 (0..1); c1 = c0 ^ 2 (2..3)\n\
             and.b32 %r28, %r26, 2; shl.b32 %r28, %r28, 2; add.u32 %r28, %r28, %r27; // r_off_b\n\
             and.b32 %r29, %r26, 1;                                                  // c0_b\n\
             shr.u32 %r30, %r28, 1; and.b32 %r30, %r30, 3;\n\
             shl.b32 %r31, %r35, 5; add.u32 %r31, %r31, %r28; shl.b32 %r31, %r31, 6; // (wm*32 + r_off_b) << 6\n\
             xor.b32 %r32, %r29, %r30; shl.b32 %r32, %r32, 4;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_rd0, %r22, %r31; add.u32 %r_sx_rd0, %r_sx_rd0, %r32;\n\
             xor.b32 %r33, %r29, 2; xor.b32 %r33, %r33, %r30; shl.b32 %r33, %r33, 4;\n\
             add.u32 %r_sx_rd1, %r22, %r31; add.u32 %r_sx_rd1, %r_sx_rd1, %r33;\n",
    );
    for i in 0..64usize {
        let _ = writeln!(out, "    mov.s32 %id{i}, 0;");
    }
    out.push_str(
        "    shr.u32 %r31, %r12, 6; // n_k64 = K / 64\n\
             mov.u32 %r30, 0;\n\
             mov.u32 %r_stg, 0;\n",
    );
    emit_s8row_gemm_cp_async(&mut out, "%r30", "%r_stg");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_S8RG_KL:\n\
             add.u32 %r32, %r30, 1;\n\
             setp.lt.u32 %p12, %r32, %r31;\n\
             xor.b32 %r_stg_n, %r_stg, 8192;\n\
             @!%p12 bra L_S8RG_NOCP;\n",
    );
    emit_s8row_gemm_cp_async(&mut out, "%r32", "%r_stg_n");
    out.push_str(
        "L_S8RG_NOCP:\n\
             add.u32 %r_cur_w0, %r_sw_rd0, %r_stg; add.u32 %r_cur_w1, %r_sw_rd1, %r_stg;\n\
             add.u32 %r_cur_x0, %r_sx_rd0, %r_stg; add.u32 %r_cur_x1, %r_sx_rd1, %r_stg;\n",
    );
    // Two k_half slices (k=0..31 then k=32..63): pure ldmatrix.x4 + mma.m16n8k32.s32.s8.s8.s32!
    for (kh, w_ptr, x_ptr) in [(0, "%r_cur_w0", "%r_cur_x0"), (1, "%r_cur_w1", "%r_cur_x1")] {
        let _ = kh;
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0, %mb1, %mb2, %mb3}}, [{x_ptr} +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb4, %mb5, %mb6, %mb7}}, [{x_ptr} + 1024];"
        );
        for ni in 0..4usize {
            let w_off = ni * 1024;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%ma0, %ma1, %ma2, %ma3}}, [{w_ptr} + {w_off}];"
            );
            for mi in 0..4usize {
                let d0 = (ni * 4 + mi) * 4;
                let d1 = d0 + 1;
                let d2 = d0 + 2;
                let d3 = d0 + 3;
                let b0 = mi * 2;
                let b1 = b0 + 1;
                let _ = writeln!(
                    out,
                    "    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%id{d0}, %id{d1}, %id{d2}, %id{d3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb{b0}, %mb{b1}}}, {{%id{d0}, %id{d1}, %id{d2}, %id{d3}}};"
                );
            }
        }
    }
    out.push_str(
        "    @!%p12 bra L_S8RG_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             mov.u32 %r_stg, %r_stg_n;\n\
             bra L_S8RG_KL;\n\
         L_S8RG_EPI:\n\
             setp.ne.u64 %p5, %rd4, 0;\n\
             shl.b32 %r36, %r35, 5; add.u32 %r36, %r6, %r36; // warp_m_base = cta_m + wm*32\n\
             shl.b32 %r37, %r34, 6; add.u32 %r37, %r5, %r37; add.u32 %r37, %r37, %r3; // warp_n0 + g\n",
    );
    // Load the 8 ws[n] values (with fsc2 baked in) and 8 xs[m] values ONCE!
    for ni in 0..4usize {
        let off = ni * 16;
        let w0 = ni * 2;
        let w1 = w0 + 1;
        let _ = writeln!(
            out,
            "    add.u32 %r38, %r37, {off}; add.u32 %r39, %r38, 8;\n\
             \x20   setp.lt.u32 %p6, %r38, %r11; setp.lt.u32 %p7, %r39, %r11;\n\
             \x20   mov.f32 %fws{w0}, 0.0; mov.f32 %fws{w1}, 0.0;\n\
             \x20   cvt.u64.u32 %rd12, %r38; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd2, %rd12;\n\
             \x20   @%p6 ld.global.nc.f32 %fws{w0}, [%rd12]; mul.rn.f32 %fws{w0}, %fws{w0}, %fsc2;\n\
             \x20   cvt.u64.u32 %rd12, %r39; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd2, %rd12;\n\
             \x20   @%p7 ld.global.nc.f32 %fws{w1}, [%rd12]; mul.rn.f32 %fws{w1}, %fws{w1}, %fsc2;"
        );
    }
    for mi in 0..4usize {
        let m_off = mi * 8;
        let x0 = mi * 2;
        let x1 = x0 + 1;
        let _ = writeln!(
            out,
            "    shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off};\n\
             \x20   add.u32 %r41, %r40, 1;\n\
             \x20   setp.lt.u32 %p8, %r40, %r10; setp.lt.u32 %p9, %r41, %r10;\n\
             \x20   mov.f32 %fxs{x0}, 0.0; mov.f32 %fxs{x1}, 0.0;\n\
             \x20   cvt.u64.u32 %rd12, %r40; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd5, %rd12;\n\
             \x20   @%p8 ld.global.nc.f32 %fxs{x0}, [%rd12];\n\
             \x20   cvt.u64.u32 %rd12, %r41; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd5, %rd12;\n\
             \x20   @%p9 ld.global.nc.f32 %fxs{x1}, [%rd12];"
        );
    }
    for ni in 0..4usize {
        let n_off = ni * 16;
        let w0 = ni * 2;
        let w1 = w0 + 1;
        let _ = writeln!(
            out,
            "    add.u32 %r38, %r37, {n_off}; add.u32 %r39, %r38, 8;\n\
             \x20   setp.lt.u32 %p6, %r38, %r11; setp.lt.u32 %p7, %r39, %r11;"
        );
        for mi in 0..4usize {
            let m_off = mi * 8;
            let d0 = (ni * 4 + mi) * 4;
            let d1 = d0 + 1;
            let d2 = d0 + 2;
            let d3 = d0 + 3;
            let x0 = mi * 2;
            let x1 = x0 + 1;
            let _ = writeln!(
                out,
                "    shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off};\n\
                 \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_S8RG_W_{ni}_{mi}_DN;\n\
                 \x20   cvt.rn.f32.s32 %fd0, %id{d0}; mul.rn.f32 %fx0, %fws{w0}, %fxs{x0}; mul.rn.f32 %fd0, %fd0, %fx0;\n\
                 \x20   cvt.rn.f32.s32 %fd2, %id{d2}; mul.rn.f32 %fx1, %fws{w1}, %fxs{x0}; mul.rn.f32 %fd2, %fd2, %fx1;\n\
                 \x20   mul.wide.u32 %rd12, %r40, %r13; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
                 \x20   @!%p5 bra L_S8RG_S0_{ni}_{mi};\n\
                 \x20   cvt.u64.u32 %rd14, %r40; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd4, %rd14; ld.global.nc.f32 %fx0, [%rd14];\n\
                 \x20   @%p6 ld.global.f32 %fx1, [%rd12 +  0]; @%p6 fma.rn.f32 %fd0, %fd0, %fx0, %fx1;\n\
                 \x20   @%p7 ld.global.f32 %fx2, [%rd12 + 32]; @%p7 fma.rn.f32 %fd2, %fd2, %fx0, %fx2;\n\
                 L_S8RG_S0_{ni}_{mi}:\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fd0; @%p7 st.global.f32 [%rd12 + 32], %fd2;\n\
                 \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_S8RG_W_{ni}_{mi}_DN;\n\
                 \x20   cvt.rn.f32.s32 %fd1, %id{d1}; mul.rn.f32 %fx0, %fws{w0}, %fxs{x1}; mul.rn.f32 %fd1, %fd1, %fx0;\n\
                 \x20   cvt.rn.f32.s32 %fd3, %id{d3}; mul.rn.f32 %fx1, %fws{w1}, %fxs{x1}; mul.rn.f32 %fd3, %fd3, %fx1;\n\
                 \x20   mul.wide.u32 %rd12, %r40, %r13; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
                 \x20   @!%p5 bra L_S8RG_S1_{ni}_{mi};\n\
                 \x20   cvt.u64.u32 %rd14, %r40; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd4, %rd14; ld.global.nc.f32 %fx0, [%rd14];\n\
                 \x20   @%p6 ld.global.f32 %fx1, [%rd12 +  0]; @%p6 fma.rn.f32 %fd1, %fd1, %fx0, %fx1;\n\
                 \x20   @%p7 ld.global.f32 %fx2, [%rd12 + 32]; @%p7 fma.rn.f32 %fd3, %fd3, %fx0, %fx2;\n\
                 L_S8RG_S1_{ni}_{mi}:\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fd1; @%p7 st.global.f32 [%rd12 + 32], %fd3;\n\
                 L_S8RG_W_{ni}_{mi}_DN:"
            );
        }
    }
    out.push_str("L_S8RG_EXIT:\n    ret;\n}\n\n");

    // ========================================================================
    // 1d. sm86_s8_row_swiglu_gu_64x128_k64_2s_f32
    //     Fused zero-unpack Gate+Up+SwiGLU INT8-TC (`64I x 128M x 64K`, 2-stage, 32 KiB SMEM).
    //     Grid: (ceil(M/128), ceil(I/64), 1), Block: (256, 1, 1), K % 64 == 0.
    //     Each warp owns 32 I-rows (2 Gate + 2 Up tiles) x 32 M-rows (4 M-tiles) = 64 s32 accs.
    // ========================================================================
    out.push_str(
        "// ============================================================================\n\
         // Part 1d: sm86_s8_row_swiglu_gu_64x128_k64_2s_f32 (fused Gate+Up+SwiGLU)\n\
         // ============================================================================\n\
         .visible .entry sm86_s8_row_swiglu_gu_64x128_k64_2s_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_wg, .param .u64 p_wgs, .param .f32 p_s2g,\n\
             .param .u64 p_wu, .param .u64 p_wus, .param .f32 p_s2u,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_I,\n\
             .param .u32 p_K,\n\
             .param .u32 p_out_stride\n\
         )\n\
         {\n\
             .shared .align 64 .b8 s_x[16384];\n\
             .shared .align 64 .b8 s_wg[8192];\n\
             .shared .align 64 .b8 s_wu[8192];\n\
             .reg .pred %p<14>;\n\
             .reg .u32 %r<48>, %r_szx<2>, %r_szw;\n\
             .reg .u32 %r_sx_st, %r_swg_st, %r_swu_st;\n\
             .reg .u32 %r_sx_rd0, %r_sx_rd1, %r_swg_rd0, %r_swg_rd1, %r_swu_rd0, %r_swu_rd1;\n\
             .reg .u32 %r_cur_x0, %r_cur_x1, %r_cur_wg0, %r_cur_wg1, %r_cur_wu0, %r_cur_wu1;\n\
             .reg .u32 %r_stgx, %r_stgx_n, %r_stgw, %r_stgw_n;\n\
             .reg .s32 %ig<32>, %iu<32>;\n\
             .reg .u64 %rd<16>, %rd_x64;\n\
             .reg .f32 %fs2g, %fs2u, %fwg<4>, %fwu<4>, %fxs<8>, %fg<4>, %fu<4>, %ft<4>;\n\
             .reg .b32 %ma<4>, %mb<8>;\n\
             ld.param.u64 %rd0, [p_xq];\n\
             ld.param.u64 %rd5, [p_xs];\n\
             ld.param.u64 %rd1, [p_wg]; ld.param.u64 %rd9, [p_wgs]; ld.param.f32 %fs2g, [p_s2g];\n\
             ld.param.u64 %rd2, [p_wu]; ld.param.u64 %rd10, [p_wus]; ld.param.f32 %fs2u, [p_s2u];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K]; ld.param.u32 %r13, [p_out_stride];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shr.u32 %r34, %r1, 2; // wn in 0..1 (owns 32 I-rows)\n\
             and.b32 %r35, %r1, 3; // wm in 0..3 (owns 32 M-rows)\n\
             // L2 Tile Swizzle (GROUP_M=8)\n\
             mov.u32 %r36, %nctaid.x; mov.u32 %r37, %nctaid.y;\n\
             mov.u32 %r38, %ctaid.y; mul.lo.u32 %r38, %r38, %r36; mov.u32 %r39, %ctaid.x; add.u32 %r38, %r38, %r39;\n\
             shl.b32 %r39, %r37, 3;\n\
             div.u32 %r40, %r38, %r39;\n\
             mul.lo.u32 %r41, %r40, %r39; sub.u32 %r42, %r38, %r41;\n\
             shl.b32 %r43, %r40, 3;\n\
             sub.u32 %r44, %r36, %r43; min.u32 %r44, %r44, 8;\n\
             rem.u32 %r46, %r42, %r44; add.u32 %r6, %r43, %r46; shl.b32 %r6, %r6, 7; // cta_m\n\
             div.u32 %r5, %r42, %r44; shl.b32 %r5, %r5, 6;                          // cta_i\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_S8RSW_EXIT;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_S8RSW_EXIT;\n\
             shr.u32 %r14, %r0, 2; and.b32 %r15, %r0, 3;\n\
             shl.b32 %r17, %r12, 6; cvt.u64.u32 %rd_x64, %r17;\n\
             shr.u32 %r20, %r14, 1; and.b32 %r20, %r20, 3; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 6; add.u32 %r20, %r20, %r21;\n\
             mov.u32 %r22, s_x;  add.u32 %r_sx_st,  %r22, %r20;\n\
             mov.u32 %r22, s_wg; add.u32 %r_swg_st, %r22, %r20;\n\
             mov.u32 %r22, s_wu; add.u32 %r_swu_st, %r22, %r20;\n\
             add.u32 %r18, %r6, %r14;\n\
             setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx0, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 64; setp.lt.u32 %p1, %r21, %r10; selp.u32 %r_szx1, 16, 0, %p1;\n\
             sub.u32 %r25, %r10, 1; min.u32 %r18, %r18, %r25;\n\
             mul.wide.u32 %rd6, %r18, %r12; shl.b32 %r19, %r15, 4; cvt.u64.u32 %rd11, %r19;\n\
             add.u64 %rd6, %rd6, %rd11; add.u64 %rd6, %rd0, %rd6;\n\
             add.u32 %r18, %r5, %r14;\n\
             setp.lt.u32 %p1, %r18, %r11; selp.u32 %r_szw, 16, 0, %p1;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r18, %r18, %r25;\n\
             mul.wide.u32 %rd7, %r18, %r12; add.u64 %rd7, %rd7, %rd11;\n\
             add.u64 %rd8, %rd2, %rd7; add.u64 %rd7, %rd1, %rd7;\n\
             // ldmatrix.x4 base addresses for Gate & Up (32 I-rows per wn)\n\
             shr.u32 %r26, %r2, 3; and.b32 %r27, %r2, 7;\n\
             and.b32 %r28, %r26, 1; shl.b32 %r28, %r28, 3; add.u32 %r28, %r28, %r27;\n\
             shr.u32 %r29, %r26, 1;\n\
             shr.u32 %r30, %r28, 1; and.b32 %r30, %r30, 3;\n\
             shl.b32 %r31, %r34, 5; add.u32 %r31, %r31, %r28; shl.b32 %r31, %r31, 6;\n\
             xor.b32 %r32, %r29, %r30; shl.b32 %r32, %r32, 4;\n\
             xor.b32 %r33, %r29, 2; xor.b32 %r33, %r33, %r30; shl.b32 %r33, %r33, 4;\n\
             mov.u32 %r22, s_wg; add.u32 %r_swg_rd0, %r22, %r31; add.u32 %r_swg_rd0, %r_swg_rd0, %r32;\n\
             add.u32 %r_swg_rd1, %r22, %r31; add.u32 %r_swg_rd1, %r_swg_rd1, %r33;\n\
             mov.u32 %r22, s_wu; add.u32 %r_swu_rd0, %r22, %r31; add.u32 %r_swu_rd0, %r_swu_rd0, %r32;\n\
             add.u32 %r_swu_rd1, %r22, %r31; add.u32 %r_swu_rd1, %r_swu_rd1, %r33;\n\
             // ldmatrix.x4 base addresses for X (32 M-rows per wm)\n\
             and.b32 %r28, %r26, 2; shl.b32 %r28, %r28, 2; add.u32 %r28, %r28, %r27;\n\
             and.b32 %r29, %r26, 1;\n\
             shr.u32 %r30, %r28, 1; and.b32 %r30, %r30, 3;\n\
             shl.b32 %r31, %r35, 5; add.u32 %r31, %r31, %r28; shl.b32 %r31, %r31, 6;\n\
             xor.b32 %r32, %r29, %r30; shl.b32 %r32, %r32, 4;\n\
             xor.b32 %r33, %r29, 2; xor.b32 %r33, %r33, %r30; shl.b32 %r33, %r33, 4;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_rd0, %r22, %r31; add.u32 %r_sx_rd0, %r_sx_rd0, %r32;\n\
             add.u32 %r_sx_rd1, %r22, %r31; add.u32 %r_sx_rd1, %r_sx_rd1, %r33;\n",
    );
    for i in 0..32usize {
        let _ = writeln!(out, "    mov.s32 %ig{i}, 0; mov.s32 %iu{i}, 0;");
    }
    out.push_str(
        "    shr.u32 %r31, %r12, 6;\n\
             mov.u32 %r30, 0;\n\
             mov.u32 %r_stgx, 0; mov.u32 %r_stgw, 0;\n",
    );
    emit_s8row_swiglu_cp_async(&mut out, "%r30", "%r_stgx", "%r_stgw");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_S8RSW_KL:\n\
             add.u32 %r32, %r30, 1;\n\
             setp.lt.u32 %p12, %r32, %r31;\n\
             xor.b32 %r_stgx_n, %r_stgx, 8192;\n\
             xor.b32 %r_stgw_n, %r_stgw, 4096;\n\
             @!%p12 bra L_S8RSW_NOCP;\n",
    );
    emit_s8row_swiglu_cp_async(&mut out, "%r32", "%r_stgx_n", "%r_stgw_n");
    out.push_str(
        "L_S8RSW_NOCP:\n\
             add.u32 %r_cur_x0,  %r_sx_rd0,  %r_stgx; add.u32 %r_cur_x1,  %r_sx_rd1,  %r_stgx;\n\
             add.u32 %r_cur_wg0, %r_swg_rd0, %r_stgw; add.u32 %r_cur_wg1, %r_swg_rd1, %r_stgw;\n\
             add.u32 %r_cur_wu0, %r_swu_rd0, %r_stgw; add.u32 %r_cur_wu1, %r_swu_rd1, %r_stgw;\n",
    );
    for (wg_ptr, wu_ptr, x_ptr) in [
        ("%r_cur_wg0", "%r_cur_wu0", "%r_cur_x0"),
        ("%r_cur_wg1", "%r_cur_wu1", "%r_cur_x1"),
    ] {
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0, %mb1, %mb2, %mb3}}, [{x_ptr} +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb4, %mb5, %mb6, %mb7}}, [{x_ptr} + 1024];"
        );
        for ni in 0..2usize {
            let w_off = ni * 1024;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%ma0, %ma1, %ma2, %ma3}}, [{wg_ptr} + {w_off}];"
            );
            for mi in 0..4usize {
                let d0 = (ni * 4 + mi) * 4;
                let (d1, d2, d3) = (d0 + 1, d0 + 2, d0 + 3);
                let (b0, b1) = (mi * 2, mi * 2 + 1);
                let _ = writeln!(
                    out,
                    "    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%ig{d0}, %ig{d1}, %ig{d2}, %ig{d3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb{b0}, %mb{b1}}}, {{%ig{d0}, %ig{d1}, %ig{d2}, %ig{d3}}};"
                );
            }
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%ma0, %ma1, %ma2, %ma3}}, [{wu_ptr} + {w_off}];"
            );
            for mi in 0..4usize {
                let d0 = (ni * 4 + mi) * 4;
                let (d1, d2, d3) = (d0 + 1, d0 + 2, d0 + 3);
                let (b0, b1) = (mi * 2, mi * 2 + 1);
                let _ = writeln!(
                    out,
                    "    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%iu{d0}, %iu{d1}, %iu{d2}, %iu{d3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb{b0}, %mb{b1}}}, {{%iu{d0}, %iu{d1}, %iu{d2}, %iu{d3}}};"
                );
            }
        }
    }
    out.push_str(
        "    @!%p12 bra L_S8RSW_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             mov.u32 %r_stgx, %r_stgx_n; mov.u32 %r_stgw, %r_stgw_n;\n\
             bra L_S8RSW_KL;\n\
         L_S8RSW_EPI:\n\
             shl.b32 %r36, %r35, 5; add.u32 %r36, %r6, %r36;\n\
             shl.b32 %r37, %r34, 5; add.u32 %r37, %r5, %r37; add.u32 %r37, %r37, %r3;\n",
    );
    for ni in 0..2usize {
        let off = ni * 16;
        let (w0, w1) = (ni * 2, ni * 2 + 1);
        let _ = writeln!(
            out,
            "    add.u32 %r38, %r37, {off}; add.u32 %r39, %r38, 8;\n\
             \x20   setp.lt.u32 %p6, %r38, %r11; setp.lt.u32 %p7, %r39, %r11;\n\
             \x20   mov.f32 %fwg{w0}, 0.0; mov.f32 %fwg{w1}, 0.0; mov.f32 %fwu{w0}, 0.0; mov.f32 %fwu{w1}, 0.0;\n\
             \x20   cvt.u64.u32 %rd12, %r38; shl.b64 %rd12, %rd12, 2;\n\
             \x20   add.u64 %rd13, %rd9,  %rd12; @%p6 ld.global.nc.f32 %fwg{w0}, [%rd13]; mul.rn.f32 %fwg{w0}, %fwg{w0}, %fs2g;\n\
             \x20   add.u64 %rd13, %rd10, %rd12; @%p6 ld.global.nc.f32 %fwu{w0}, [%rd13]; mul.rn.f32 %fwu{w0}, %fwu{w0}, %fs2u;\n\
             \x20   cvt.u64.u32 %rd12, %r39; shl.b64 %rd12, %rd12, 2;\n\
             \x20   add.u64 %rd13, %rd9,  %rd12; @%p7 ld.global.nc.f32 %fwg{w1}, [%rd13]; mul.rn.f32 %fwg{w1}, %fwg{w1}, %fs2g;\n\
             \x20   add.u64 %rd13, %rd10, %rd12; @%p7 ld.global.nc.f32 %fwu{w1}, [%rd13]; mul.rn.f32 %fwu{w1}, %fwu{w1}, %fs2u;"
        );
    }
    for mi in 0..4usize {
        let m_off = mi * 8;
        let (x0, x1) = (mi * 2, mi * 2 + 1);
        let _ = writeln!(
            out,
            "    shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off};\n\
             \x20   add.u32 %r41, %r40, 1;\n\
             \x20   setp.lt.u32 %p8, %r40, %r10; setp.lt.u32 %p9, %r41, %r10;\n\
             \x20   mov.f32 %fxs{x0}, 0.0; mov.f32 %fxs{x1}, 0.0;\n\
             \x20   cvt.u64.u32 %rd12, %r40; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd5, %rd12;\n\
             \x20   @%p8 ld.global.nc.f32 %fxs{x0}, [%rd12];\n\
             \x20   cvt.u64.u32 %rd12, %r41; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd5, %rd12;\n\
             \x20   @%p9 ld.global.nc.f32 %fxs{x1}, [%rd12];"
        );
    }
    // log2(e) * -1 = -1.44269504 = 0fBFB8AA3B
    for ni in 0..2usize {
        let i_off = ni * 16;
        let (w0, w1) = (ni * 2, ni * 2 + 1);
        let _ = writeln!(
            out,
            "    add.u32 %r38, %r37, {i_off}; add.u32 %r39, %r38, 8;\n\
             \x20   setp.lt.u32 %p6, %r38, %r11; setp.lt.u32 %p7, %r39, %r11;"
        );
        for mi in 0..4usize {
            let m_off = mi * 8;
            let d0 = (ni * 4 + mi) * 4;
            let (d1, d2, d3) = (d0 + 1, d0 + 2, d0 + 3);
            let (x0, x1) = (mi * 2, mi * 2 + 1);
            let _ = writeln!(
                out,
                "    shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off};\n\
                 \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_S8RSW_W_{ni}_{mi}_DN;\n\
                 \x20   cvt.rn.f32.s32 %fg0, %ig{d0}; mul.rn.f32 %ft0, %fwg{w0}, %fxs{x0}; mul.rn.f32 %fg0, %fg0, %ft0;\n\
                 \x20   cvt.rn.f32.s32 %fu0, %iu{d0}; mul.rn.f32 %ft1, %fwu{w0}, %fxs{x0}; mul.rn.f32 %fu0, %fu0, %ft1;\n\
                 \x20   mul.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;\n\
                 \x20   cvt.rn.f32.s32 %fg2, %ig{d2}; mul.rn.f32 %ft0, %fwg{w1}, %fxs{x0}; mul.rn.f32 %fg2, %fg2, %ft0;\n\
                 \x20   cvt.rn.f32.s32 %fu2, %iu{d2}; mul.rn.f32 %ft1, %fwu{w1}, %fxs{x0}; mul.rn.f32 %fu2, %fu2, %ft1;\n\
                 \x20   mul.f32 %ft0, %fg2, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg2, %fg2, %ft0; mul.rn.f32 %fg2, %fg2, %fu2;\n\
                 \x20   mul.wide.u32 %rd12, %r40, %r13; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fg0; @%p7 st.global.f32 [%rd12 + 32], %fg2;\n\
                 \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_S8RSW_W_{ni}_{mi}_DN;\n\
                 \x20   cvt.rn.f32.s32 %fg1, %ig{d1}; mul.rn.f32 %ft0, %fwg{w0}, %fxs{x1}; mul.rn.f32 %fg1, %fg1, %ft0;\n\
                 \x20   cvt.rn.f32.s32 %fu1, %iu{d1}; mul.rn.f32 %ft1, %fwu{w0}, %fxs{x1}; mul.rn.f32 %fu1, %fu1, %ft1;\n\
                 \x20   mul.f32 %ft0, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg1, %fg1, %ft0; mul.rn.f32 %fg1, %fg1, %fu1;\n\
                 \x20   cvt.rn.f32.s32 %fg3, %ig{d3}; mul.rn.f32 %ft0, %fwg{w1}, %fxs{x1}; mul.rn.f32 %fg3, %fg3, %ft0;\n\
                 \x20   cvt.rn.f32.s32 %fu3, %iu{d3}; mul.rn.f32 %ft1, %fwu{w1}, %fxs{x1}; mul.rn.f32 %fu3, %fu3, %ft1;\n\
                 \x20   mul.f32 %ft0, %fg3, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg3, %fg3, %ft0; mul.rn.f32 %fg3, %fg3, %fu3;\n\
                 \x20   mul.wide.u32 %rd12, %r40, %r13; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fg1; @%p7 st.global.f32 [%rd12 + 32], %fg3;\n\
                 L_S8RSW_W_{ni}_{mi}_DN:"
            );
        }
    }
    out.push_str("L_S8RSW_EXIT:\n    ret;\n}\n\n");

    // ========================================================================
    // 1e. sm86_s8_row_hc_up_gate_mix_128m32h_k64_2s_f32
    //     Fused zero-unpack S8 hc.up [4*H, K] + sigmoid + 0.25*sum_c(g * xn) -> d_out [M, H].
    //     Eliminates d_hc_up [M, 4*H] HBM traffic and all 81 hc_gate_mix launches in prefill!
    //     Grid: (ceil(M/128), ceil(H/32), 1), Block: (256, 1, 1), SMEM: 32 KiB, K % 64 == 0.
    // ========================================================================
    out.push_str(
        "// ============================================================================\n\
         // Part 1e: sm86_s8_row_hc_up_gate_mix_128m32h_k64_2s_f32 (fused hc.up+gate+mix)\n\
         // ============================================================================\n\
         .visible .entry sm86_s8_row_hc_up_gate_mix_128m32h_k64_2s_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_wq,\n\
             .param .u64 p_ws,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_xn,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_H,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 64 .b8 s_x[16384];\n\
             .shared .align 64 .b8 s_w[16384];\n\
             .reg .pred %p<14>;\n\
             .reg .u32 %r<48>, %r_szx<2>, %r_szw<2>;\n\
             .reg .u32 %r_sx_st, %r_sw_st, %r_sx_rd0, %r_sx_rd1, %r_sw_rd0, %r_sw_rd1;\n\
             .reg .u32 %r_cur_x0, %r_cur_x1, %r_cur_w0, %r_cur_w1, %r_stg, %r_stg_n;\n\
             .reg .s32 %id<64>;\n\
             .reg .u64 %rd<16>, %rd_x64, %rd_w64, %rd_h4;\n\
             .reg .f32 %fsc2, %fws<8>, %fxs<8>, %fa<4>, %fg<2>, %fx<2>, %ft<2>;\n\
             .reg .b32 %ma<4>, %mb<8>;\n\
             ld.param.u64 %rd0, [p_xq];\n\
             ld.param.u64 %rd5, [p_xs];\n\
             ld.param.u64 %rd1, [p_wq];\n\
             ld.param.u64 %rd2, [p_ws];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd4, [p_xn];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_H]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shr.u32 %r34, %r1, 2; // wn in 0..1 (owns 16 H-cols across all 4 streams)\n\
             and.b32 %r35, %r1, 3; // wm in 0..3 (owns 32 M-rows)\n\
             // L2 Tile Swizzle (GROUP_M=8)\n\
             mov.u32 %r36, %nctaid.x; mov.u32 %r37, %nctaid.y;\n\
             mov.u32 %r38, %ctaid.y; mul.lo.u32 %r38, %r38, %r36; mov.u32 %r39, %ctaid.x; add.u32 %r38, %r38, %r39;\n\
             shl.b32 %r39, %r37, 3;\n\
             div.u32 %r40, %r38, %r39;\n\
             mul.lo.u32 %r41, %r40, %r39; sub.u32 %r42, %r38, %r41;\n\
             shl.b32 %r43, %r40, 3;\n\
             sub.u32 %r44, %r36, %r43; min.u32 %r44, %r44, 8;\n\
             rem.u32 %r46, %r42, %r44; add.u32 %r6, %r43, %r46; shl.b32 %r6, %r6, 7; // cta_m\n\
             div.u32 %r5, %r42, %r44; shl.b32 %r5, %r5, 5;                          // cta_h (step 32)\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_S8HC_EXIT;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_S8HC_EXIT;\n\
             shr.u32 %r14, %r0, 2; and.b32 %r15, %r0, 3;\n\
             shl.b32 %r17, %r12, 6; cvt.u64.u32 %rd_x64, %r17;\n\
             shl.b32 %r17, %r12, 4; cvt.u64.u32 %rd_w64, %r17; // +16 rows of W for wn=1!\n\
             shr.u32 %r20, %r14, 1; and.b32 %r20, %r20, 3; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 6; add.u32 %r20, %r20, %r21;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             mov.u32 %r22, s_w; add.u32 %r_sw_st, %r22, %r20;\n\
             // Global pointers for X (2 rows per thread: r0 and r0+64)\n\
             add.u32 %r18, %r6, %r14;\n\
             setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx0, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 64; setp.lt.u32 %p1, %r21, %r10; selp.u32 %r_szx1, 16, 0, %p1;\n\
             sub.u32 %r25, %r10, 1; min.u32 %r18, %r18, %r25;\n\
             mul.wide.u32 %rd6, %r18, %r12; shl.b32 %r19, %r15, 4; cvt.u64.u32 %rd10, %r19;\n\
             add.u64 %rd6, %rd6, %rd10; add.u64 %rd6, %rd0, %rd6;\n\
             // Global pointers for stacked W_up: r0 -> (c = r0>>4, h16 = r0&15), r1 = r0+64 -> h16+16\n\
             shr.u32 %r23, %r14, 4; and.b32 %r24, %r14, 15;\n\
             add.u32 %r18, %r5, %r24;\n\
             setp.lt.u32 %p1, %r18, %r11; selp.u32 %r_szw0, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 16; setp.lt.u32 %p1, %r21, %r11; selp.u32 %r_szw1, 16, 0, %p1;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r18, %r18, %r25;\n\
             mad.lo.u32 %r18, %r23, %r11, %r18; // c * H + h\n\
             mul.wide.u32 %rd7, %r18, %r12; add.u64 %rd7, %rd7, %rd10; add.u64 %rd7, %rd1, %rd7;\n\
             // ldmatrix.x4 base addresses (identical to 1c)\n\
             shr.u32 %r26, %r2, 3; and.b32 %r27, %r2, 7;\n\
             and.b32 %r28, %r26, 1; shl.b32 %r28, %r28, 3; add.u32 %r28, %r28, %r27;\n\
             shr.u32 %r29, %r26, 1;\n\
             shr.u32 %r30, %r28, 1; and.b32 %r30, %r30, 3;\n\
             shl.b32 %r31, %r34, 6; add.u32 %r31, %r31, %r28; shl.b32 %r31, %r31, 6;\n\
             xor.b32 %r32, %r29, %r30; shl.b32 %r32, %r32, 4;\n\
             mov.u32 %r22, s_w; add.u32 %r_sw_rd0, %r22, %r31; add.u32 %r_sw_rd0, %r_sw_rd0, %r32;\n\
             xor.b32 %r33, %r29, 2; xor.b32 %r33, %r33, %r30; shl.b32 %r33, %r33, 4;\n\
             add.u32 %r_sw_rd1, %r22, %r31; add.u32 %r_sw_rd1, %r_sw_rd1, %r33;\n\
             and.b32 %r28, %r26, 2; shl.b32 %r28, %r28, 2; add.u32 %r28, %r28, %r27;\n\
             and.b32 %r29, %r26, 1;\n\
             shr.u32 %r30, %r28, 1; and.b32 %r30, %r30, 3;\n\
             shl.b32 %r31, %r35, 5; add.u32 %r31, %r31, %r28; shl.b32 %r31, %r31, 6;\n\
             xor.b32 %r32, %r29, %r30; shl.b32 %r32, %r32, 4;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_rd0, %r22, %r31; add.u32 %r_sx_rd0, %r_sx_rd0, %r32;\n\
             xor.b32 %r33, %r29, 2; xor.b32 %r33, %r33, %r30; shl.b32 %r33, %r33, 4;\n\
             add.u32 %r_sx_rd1, %r22, %r31; add.u32 %r_sx_rd1, %r_sx_rd1, %r33;\n",
    );
    for i in 0..64usize {
        let _ = writeln!(out, "    mov.s32 %id{i}, 0;");
    }
    out.push_str(
        "    shr.u32 %r31, %r12, 6;\n\
             mov.u32 %r30, 0;\n\
             mov.u32 %r_stg, 0;\n",
    );
    emit_s8row_gemm_cp_async(&mut out, "%r30", "%r_stg");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_S8HC_KL:\n\
             add.u32 %r32, %r30, 1;\n\
             setp.lt.u32 %p12, %r32, %r31;\n\
             xor.b32 %r_stg_n, %r_stg, 8192;\n\
             @!%p12 bra L_S8HC_NOCP;\n",
    );
    emit_s8row_gemm_cp_async(&mut out, "%r32", "%r_stg_n");
    out.push_str(
        "L_S8HC_NOCP:\n\
             add.u32 %r_cur_w0, %r_sw_rd0, %r_stg; add.u32 %r_cur_w1, %r_sw_rd1, %r_stg;\n\
             add.u32 %r_cur_x0, %r_sx_rd0, %r_stg; add.u32 %r_cur_x1, %r_sx_rd1, %r_stg;\n",
    );
    for (w_ptr, x_ptr) in [("%r_cur_w0", "%r_cur_x0"), ("%r_cur_w1", "%r_cur_x1")] {
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0, %mb1, %mb2, %mb3}}, [{x_ptr} +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb4, %mb5, %mb6, %mb7}}, [{x_ptr} + 1024];"
        );
        for c in 0..4usize {
            let w_off = c * 1024;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%ma0, %ma1, %ma2, %ma3}}, [{w_ptr} + {w_off}];"
            );
            for mi in 0..4usize {
                let d0 = (c * 4 + mi) * 4;
                let (d1, d2, d3) = (d0 + 1, d0 + 2, d0 + 3);
                let (b0, b1) = (mi * 2, mi * 2 + 1);
                let _ = writeln!(
                    out,
                    "    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%id{d0}, %id{d1}, %id{d2}, %id{d3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb{b0}, %mb{b1}}}, {{%id{d0}, %id{d1}, %id{d2}, %id{d3}}};"
                );
            }
        }
    }
    out.push_str(
        "    @!%p12 bra L_S8HC_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             mov.u32 %r_stg, %r_stg_n;\n\
             bra L_S8HC_KL;\n\
         L_S8HC_EPI:\n\
             shl.b32 %r36, %r35, 5; add.u32 %r36, %r6, %r36; // warp_m_base\n\
             shl.b32 %r37, %r34, 4; add.u32 %r37, %r5, %r37; add.u32 %r37, %r37, %r3; // h0 = cta_h + wn*16 + g\n\
             add.u32 %r38, %r37, 8;                                                    // h1 = h0 + 8\n\
             setp.lt.u32 %p6, %r37, %r11; setp.lt.u32 %p7, %r38, %r11;\n\
             cvt.u64.u32 %rd_h4, %r11; shl.b64 %rd_h4, %rd_h4, 2; // H * 4 bytes per HC stream\n",
    );
    for c in 0..4usize {
        let (w0, w1) = (c * 2, c * 2 + 1);
        let _ = writeln!(
            out,
            "    mad.lo.u32 %r39, {c}, %r11, %r37; add.u32 %r40, %r39, 8;\n\
             \x20   mov.f32 %fws{w0}, 0.0; mov.f32 %fws{w1}, 0.0;\n\
             \x20   cvt.u64.u32 %rd12, %r39; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd2, %rd12;\n\
             \x20   @%p6 ld.global.nc.f32 %fws{w0}, [%rd12]; mul.rn.f32 %fws{w0}, %fws{w0}, %fsc2;\n\
             \x20   cvt.u64.u32 %rd12, %r40; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd2, %rd12;\n\
             \x20   @%p7 ld.global.nc.f32 %fws{w1}, [%rd12]; mul.rn.f32 %fws{w1}, %fws{w1}, %fsc2;"
        );
    }
    for mi in 0..4usize {
        let m_off = mi * 8;
        let (x0, x1) = (mi * 2, mi * 2 + 1);
        let _ = writeln!(
            out,
            "    shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off};\n\
             \x20   add.u32 %r41, %r40, 1;\n\
             \x20   setp.lt.u32 %p8, %r40, %r10; setp.lt.u32 %p9, %r41, %r10;\n\
             \x20   mov.f32 %fxs{x0}, 0.0; mov.f32 %fxs{x1}, 0.0;\n\
             \x20   cvt.u64.u32 %rd12, %r40; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd5, %rd12;\n\
             \x20   @%p8 ld.global.nc.f32 %fxs{x0}, [%rd12];\n\
             \x20   cvt.u64.u32 %rd12, %r41; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd5, %rd12;\n\
             \x20   @%p9 ld.global.nc.f32 %fxs{x1}, [%rd12];"
        );
    }
    for mi in 0..4usize {
        let m_off = mi * 8;
        let (x0, x1) = (mi * 2, mi * 2 + 1);
        // Row m0 = warp_m + mi*8 + 2*t
        let _ = writeln!(
            out,
            "    shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off};\n\
             \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_S8HC_M_{mi}_DN;\n\
             \x20   shl.b32 %r41, %r40, 2; mul.wide.u32 %rd12, %r41, %r11; cvt.u64.u32 %rd13, %r37; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd4, %rd12;\n\
             \x20   mov.f32 %fa0, 0.0; mov.f32 %fa2, 0.0;"
        );
        for c in 0..4usize {
            let d0 = (c * 4 + mi) * 4;
            let d2 = d0 + 2;
            let (w0, w1) = (c * 2, c * 2 + 1);
            if c > 0 {
                out.push_str("    add.u64 %rd12, %rd12, %rd_h4;\n");
            }
            let _ = writeln!(
                out,
                "    cvt.rn.f32.s32 %fg0, %id{d0}; mul.rn.f32 %ft0, %fws{w0}, %fxs{x0}; mul.rn.f32 %fg0, %fg0, %ft0;\n\
                 \x20   mul.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0;\n\
                 \x20   mov.f32 %fx0, 0.0; @%p6 ld.global.nc.f32 %fx0, [%rd12 +  0]; fma.rn.f32 %fa0, %ft0, %fx0, %fa0;\n\
                 \x20   cvt.rn.f32.s32 %fg1, %id{d2}; mul.rn.f32 %ft1, %fws{w1}, %fxs{x0}; mul.rn.f32 %fg1, %fg1, %ft1;\n\
                 \x20   mul.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1;\n\
                 \x20   mov.f32 %fx1, 0.0; @%p7 ld.global.nc.f32 %fx1, [%rd12 + 32]; fma.rn.f32 %fa2, %ft1, %fx1, %fa2;"
            );
        }
        let _ = writeln!(
            out,
            "    mul.rn.f32 %fa0, %fa0, 0.25; mul.rn.f32 %fa2, %fa2, 0.25;\n\
             \x20   mul.wide.u32 %rd14, %r40, %r11; add.u64 %rd14, %rd14, %rd13; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd3, %rd14;\n\
             \x20   @%p6 st.global.f32 [%rd14 +  0], %fa0; @%p7 st.global.f32 [%rd14 + 32], %fa2;\n\
             \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_S8HC_M_{mi}_DN;\n\
             \x20   shl.b32 %r41, %r40, 2; mul.wide.u32 %rd12, %r41, %r11; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd4, %rd12;\n\
             \x20   mov.f32 %fa1, 0.0; mov.f32 %fa3, 0.0;"
        );
        for c in 0..4usize {
            let d1 = (c * 4 + mi) * 4 + 1;
            let d3 = d1 + 2;
            let (w0, w1) = (c * 2, c * 2 + 1);
            if c > 0 {
                out.push_str("    add.u64 %rd12, %rd12, %rd_h4;\n");
            }
            let _ = writeln!(
                out,
                "    cvt.rn.f32.s32 %fg0, %id{d1}; mul.rn.f32 %ft0, %fws{w0}, %fxs{x1}; mul.rn.f32 %fg0, %fg0, %ft0;\n\
                 \x20   mul.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0;\n\
                 \x20   mov.f32 %fx0, 0.0; @%p6 ld.global.nc.f32 %fx0, [%rd12 +  0]; fma.rn.f32 %fa1, %ft0, %fx0, %fa1;\n\
                 \x20   cvt.rn.f32.s32 %fg1, %id{d3}; mul.rn.f32 %ft1, %fws{w1}, %fxs{x1}; mul.rn.f32 %fg1, %fg1, %ft1;\n\
                 \x20   mul.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1;\n\
                 \x20   mov.f32 %fx1, 0.0; @%p7 ld.global.nc.f32 %fx1, [%rd12 + 32]; fma.rn.f32 %fa3, %ft1, %fx1, %fa3;"
            );
        }
        let _ = writeln!(
            out,
            "    mul.rn.f32 %fa1, %fa1, 0.25; mul.rn.f32 %fa3, %fa3, 0.25;\n\
             \x20   mul.wide.u32 %rd14, %r40, %r11; add.u64 %rd14, %rd14, %rd13; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd3, %rd14;\n\
             \x20   @%p6 st.global.f32 [%rd14 +  0], %fa1; @%p7 st.global.f32 [%rd14 + 32], %fa3;\n\
             L_S8HC_M_{mi}_DN:"
        );
    }
    out.push_str("L_S8HC_EXIT:\n    ret;\n}\n\n");

    // ========================================================================
    // Part 2: Per-K=128 Block-Scaled Zero-Unpack S8 Prefill (16x-64x finer
    //         scale granularity than per-row -> preserves 88/100 tool_calling,
    //         single-pass 0-reread quant/unpack, 48.0 KiB SMEM Swizzle<3,4,3>,
    //         4x mma.m16n8k32 per single F32 rescale!)
    // ========================================================================

    // 2a. sm86_f32_to_s8_g128_vec (1-pass in-register per-128 F32 -> S8 + F32 scale)
    //     Grid: (ceil(n_g128 / 4), 1, 1), Block: (128, 1, 1) (4 warps = 4 groups/CTA).
    let _ = writeln!(
        out,
        "// ============================================================================\n\
         // Part 2a: sm86_f32_to_s8_g128_vec (single-pass per-128 F32 -> S8 + F32 scale)\n\
         // ============================================================================\n\
         .visible .entry sm86_f32_to_s8_g128_vec(\n\
             .param .u64 p_in,\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u32 p_n_g128\n\
         )\n\
         {{\n\
             .reg .pred %p<4>;\n\
             .reg .u32 %r<12>, %ru0;\n\
             .reg .s32 %i<4>;\n\
             .reg .u64 %rd<8>;\n\
             .reg .f32 %f<10>;\n\
             ld.param.u64 %rd0, [p_in];\n\
             ld.param.u64 %rd1, [p_xq];\n\
             ld.param.u64 %rd2, [p_xs];\n\
             ld.param.u32 %r0, [p_n_g128];\n\
             mov.u32 %r1, %tid.x; shr.u32 %r2, %r1, 5; and.b32 %r3, %r1, 31;\n\
             mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 2; add.u32 %r4, %r4, %r2;\n\
             setp.ge.u32 %p0, %r4, %r0; @%p0 bra L_F2S8G128_EXIT;\n\
             shl.b32 %r5, %r4, 7; shl.b32 %r6, %r3, 2; add.u32 %r5, %r5, %r6;\n\
             cvt.u64.u32 %rd3, %r5; shl.b64 %rd4, %rd3, 2; add.u64 %rd4, %rd0, %rd4;\n\
             ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd4];\n\
             abs.f32 %f4, %f0; abs.f32 %f5, %f1; max.f32 %f4, %f4, %f5;\n\
             abs.f32 %f6, %f2; abs.f32 %f7, %f3; max.f32 %f6, %f6, %f7;\n\
             max.f32 %f4, %f4, %f6;\n\
             shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             setp.gt.f32 %p1, %f4, 0.0;\n\
             mov.f32 %f8, 0.0; mov.f32 %f9, 0.0;\n\
             @%p1 mul.rn.f32 %f8, %f4, {inv_127_hex};\n\
             @%p1 rcp.approx.f32 %f9, %f4;\n\
             mul.rn.f32 %f9, %f9, {f127_hex};\n\
             mul.rn.f32 %f0, %f0, %f9; mul.rn.f32 %f1, %f1, %f9;\n\
             mul.rn.f32 %f2, %f2, %f9; mul.rn.f32 %f3, %f3, %f9;\n\
             cvt.rni.s32.f32 %i0, %f0; max.s32 %i0, %i0, -127; min.s32 %i0, %i0, 127;\n\
             cvt.rni.s32.f32 %i1, %f1; max.s32 %i1, %i1, -127; min.s32 %i1, %i1, 127;\n\
             cvt.rni.s32.f32 %i2, %f2; max.s32 %i2, %i2, -127; min.s32 %i2, %i2, 127;\n\
             cvt.rni.s32.f32 %i3, %f3; max.s32 %i3, %i3, -127; min.s32 %i3, %i3, 127;\n\
             and.b32 %ru0, %i0, 0xff;\n\
             and.b32 %r7,  %i1, 0xff; shl.b32 %r7, %r7,  8; or.b32 %ru0, %ru0, %r7;\n\
             and.b32 %r7,  %i2, 0xff; shl.b32 %r7, %r7, 16; or.b32 %ru0, %ru0, %r7;\n\
             and.b32 %r7,  %i3, 0xff; shl.b32 %r7, %r7, 24; or.b32 %ru0, %ru0, %r7;\n\
             add.u64 %rd5, %rd1, %rd3;\n\
             st.global.u32 [%rd5], %ru0;\n\
             setp.eq.u32 %p2, %r3, 0; @!%p2 bra L_F2S8G128_EXIT;\n\
             cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n\
             st.global.f32 [%rd6], %f8;\n\
         L_F2S8G128_EXIT:\n\
             ret;\n\
         }}\n"
    );

    // 2b. sm86_nvfp4_unpack_to_s8_g128_vec (single-pass 4-thread-per-g128 NVFP4 -> S8 + F32 scale)
    //     Grid: (ceil(n_g128 / 32), 1, 1), Block: (128, 1, 1) (32 groups of 128/CTA, 4 threads/group).
    let _ = writeln!(
        out,
        "// ============================================================================\n\
         // Part 2b: sm86_nvfp4_unpack_to_s8_g128_vec (1-pass 4T/g128 NVFP4 -> S8)\n\
         // ============================================================================\n\
         .visible .entry sm86_nvfp4_unpack_to_s8_g128_vec(\n\
             .param .u64 p_w_u8,\n\
             .param .u64 p_s_e4m3,\n\
             .param .u64 p_w_s8,\n\
             .param .u64 p_ws_f32,\n\
             .param .u32 p_n_g128\n\
         )\n\
         {{\n\
             .reg .pred %p<4>;\n\
             .reg .b16 %he0, %he1;\n\
             .reg .b32 %hw0, %r_b0;\n\
             .reg .u32 %r<12>, %rc_m0, %rc_m1, %r_hw, %r_hm, %r_t<4>, %rw<4>, %ro<8>;\n\
             .reg .s32 %i<4>;\n\
             .reg .u64 %rd<10>;\n\
             .reg .f32 %fs0, %fs1, %fmx, %ft, %finv, %fws, %fsc0, %fsc1, %fv<4>;\n\
             mov.u32 %rc_m0, 0x03020100; mov.u32 %rc_m1, 0x0C080604;\n\
             ld.param.u64 %rd0, [p_w_u8];\n\
             ld.param.u64 %rd1, [p_s_e4m3];\n\
             ld.param.u64 %rd2, [p_w_s8];\n\
             ld.param.u64 %rd3, [p_ws_f32];\n\
             ld.param.u32 %r0, [p_n_g128];\n\
             mov.u32 %r1, %tid.x; shr.u32 %r2, %r1, 2; and.b32 %r3, %r1, 3;\n\
             mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 5; add.u32 %r4, %r4, %r2;\n\
             setp.ge.u32 %p0, %r4, %r0; @%p0 bra L_UNPG128_EXIT;\n\
             // Each of 4 threads loads 2 E4M3 scales (1 u16) + 16 B W_u8 (32 nibbles)\n\
             shl.b32 %r5, %r4, 3; shl.b32 %r6, %r3, 1; add.u32 %r5, %r5, %r6;\n\
             cvt.u64.u32 %rd4, %r5; add.u64 %rd4, %rd1, %rd4;\n\
             ld.global.nc.u16 %he0, [%rd4];\n\
             // @E4M3X2_F16X2 %he0 %hw0\n\
             mov.b32 {{%he0, %he1}}, %hw0; cvt.f32.f16 %fs0, %he0; cvt.f32.f16 %fs1, %he1;\n\
             abs.f32 %fmx, %fs0; abs.f32 %ft, %fs1; max.f32 %fmx, %fmx, %ft;\n\
             shfl.sync.bfly.b32 %ft, %fmx, 2, 0x1f, 0xffffffff; max.f32 %fmx, %fmx, %ft;\n\
             shfl.sync.bfly.b32 %ft, %fmx, 1, 0x1f, 0xffffffff; max.f32 %fmx, %fmx, %ft;\n\
             setp.gt.f32 %p1, %fmx, 0.0;\n\
             mov.f32 %fws, 0.0; mov.f32 %finv, 0.0;\n\
             @%p1 mul.rn.f32 %fws, %fmx, {ws_mul_hex};\n\
             @%p1 rcp.approx.f32 %finv, %fmx;\n\
             mul.rn.f32 %finv, %finv, {inv_half_mul_hex};\n\
             mul.rn.f32 %fsc0, %fs0, %finv; mul.rn.f32 %fsc1, %fs1, %finv;\n\
             setp.eq.u32 %p2, %r3, 0; @!%p2 bra L_UNPG128_W;\n\
             cvt.u64.u32 %rd5, %r4; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd3, %rd5;\n\
             st.global.f32 [%rd5], %fws;\n\
         L_UNPG128_W:\n\
             shl.b32 %r7, %r4, 6; shl.b32 %r8, %r3, 4; add.u32 %r7, %r7, %r8;\n\
             cvt.u64.u32 %rd6, %r7; add.u64 %rd6, %rd0, %rd6;\n\
             ld.global.nc.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd6];"
    );
    emit_unpack_8nib_to_2s8x4(&mut out, "%rw0", "%fsc0", "%ro0", "%ro1");
    emit_unpack_8nib_to_2s8x4(&mut out, "%rw1", "%fsc0", "%ro2", "%ro3");
    emit_unpack_8nib_to_2s8x4(&mut out, "%rw2", "%fsc1", "%ro4", "%ro5");
    emit_unpack_8nib_to_2s8x4(&mut out, "%rw3", "%fsc1", "%ro6", "%ro7");
    out.push_str(
        "    shl.b32 %r9, %r4, 7; shl.b32 %r10, %r3, 5; add.u32 %r9, %r9, %r10;\n\
             cvt.u64.u32 %rd7, %r9; add.u64 %rd7, %rd2, %rd7;\n\
             st.global.v4.u32 [%rd7 +  0], {%ro0, %ro1, %ro2, %ro3};\n\
             st.global.v4.u32 [%rd7 + 16], {%ro4, %ro5, %ro6, %ro7};\n\
         L_UNPG128_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    // 2c. sm86_s8_g128_gemm_128m64n_k128_2s_f32
    //     Zero-unpack ldmatrix.x4 + 4x mma.m16n8k32 per single g128 F32 rescale!
    //     48.0 KiB SMEM (s_x[32768] + s_w[16384]), Swizzle<3,4,3> 0-bank-conflict.
    //     Grid: (ceil(M/128), ceil(N/64), 1), Block: (256, 1, 1), K % 128 == 0.
    out.push_str(
        "// ============================================================================\n\
         // Part 2c: sm86_s8_g128_gemm_128m64n_k128_2s_f32 (48 KiB SMEM, 0-conflict)\n\
         // ============================================================================\n\
         .visible .entry sm86_s8_g128_gemm_128m64n_k128_2s_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_wq,\n\
             .param .u64 p_ws,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_out,\n\
             .param .u64 p_accum_scale,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K,\n\
             .param .u32 p_out_stride\n\
         )\n\
         {\n\
             .shared .align 128 .b8 s_x[32768];\n\
             .shared .align 128 .b8 s_w[16384];\n\
             .reg .pred %p<14>;\n\
             .reg .u32 %r<48>, %r_szx<4>, %r_szw<2>;\n\
             .reg .u32 %r_sx_st, %r_sw_st, %r_sx_rd<4>, %r_sw_rd<4>;\n\
             .reg .u32 %r_cx, %r_cw, %r_stgx, %r_stgx_n, %r_stgw, %r_stgw_n, %r_ngk;\n\
             .reg .s32 %id<32>;\n\
             .reg .u64 %rd<16>, %rd_x32, %rd_w32;\n\
             .reg .f32 %fa<32>, %fsc2, %fws<4>, %fxs<8>, %fd<4>, %fx<4>;\n\
             .reg .b32 %ma<4>, %mb<8>;\n\
             ld.param.u64 %rd0, [p_xq];\n\
             ld.param.u64 %rd5, [p_xs];\n\
             ld.param.u64 %rd1, [p_wq];\n\
             ld.param.u64 %rd2, [p_ws];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K]; ld.param.u32 %r13, [p_out_stride];\n\
             shr.u32 %r_ngk, %r12, 7; // K / 128\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shr.u32 %r34, %r1, 2; // wn in 0..1 (owns 32 N-rows)\n\
             and.b32 %r35, %r1, 3; // wm in 0..3 (owns 32 M-rows)\n\
             // L2 Tile Swizzle (GROUP_M=8)\n\
             mov.u32 %r36, %nctaid.x; mov.u32 %r37, %nctaid.y;\n\
             mov.u32 %r38, %ctaid.y; mul.lo.u32 %r38, %r38, %r36; mov.u32 %r39, %ctaid.x; add.u32 %r38, %r38, %r39;\n\
             shl.b32 %r39, %r37, 3;\n\
             div.u32 %r40, %r38, %r39;\n\
             mul.lo.u32 %r41, %r40, %r39; sub.u32 %r42, %r38, %r41;\n\
             shl.b32 %r43, %r40, 3;\n\
             sub.u32 %r44, %r36, %r43; min.u32 %r44, %r44, 8;\n\
             rem.u32 %r46, %r42, %r44; add.u32 %r6, %r43, %r46; shl.b32 %r6, %r6, 7; // cta_m\n\
             div.u32 %r5, %r42, %r44; shl.b32 %r5, %r5, 6;                          // cta_n (step 64)\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_S8G128_EXIT;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_S8G128_EXIT;\n\
             // Swizzle<3,4,3> for BK=128: r0=tid>>3 (0..31), c=tid&7 (0..7), swz_c = c ^ (r0 & 7)\n\
             shr.u32 %r14, %r0, 3; and.b32 %r15, %r0, 7;\n\
             shl.b32 %r17, %r12, 5; cvt.u64.u32 %rd_x32, %r17; mov.u64 %rd_w32, %rd_x32;\n\
             and.b32 %r20, %r14, 7; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 7; add.u32 %r20, %r20, %r21;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             mov.u32 %r22, s_w; add.u32 %r_sw_st, %r22, %r20;\n\
             // Global pointers for X (4 rows/thread: r0, r0+32, r0+64, r0+96)\n\
             add.u32 %r18, %r6, %r14;\n\
             setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx0, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 32; setp.lt.u32 %p1, %r21, %r10; selp.u32 %r_szx1, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 64; setp.lt.u32 %p1, %r21, %r10; selp.u32 %r_szx2, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 96; setp.lt.u32 %p1, %r21, %r10; selp.u32 %r_szx3, 16, 0, %p1;\n\
             sub.u32 %r25, %r10, 1; min.u32 %r18, %r18, %r25;\n\
             mul.wide.u32 %rd6, %r18, %r12; shl.b32 %r19, %r15, 4; cvt.u64.u32 %rd10, %r19;\n\
             add.u64 %rd6, %rd6, %rd10; add.u64 %rd6, %rd0, %rd6;\n\
             // Global pointers for W (2 rows/thread: r0, r0+32)\n\
             add.u32 %r18, %r5, %r14;\n\
             setp.lt.u32 %p1, %r18, %r11; selp.u32 %r_szw0, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 32; setp.lt.u32 %p1, %r21, %r11; selp.u32 %r_szw1, 16, 0, %p1;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r18, %r18, %r25;\n\
             mul.wide.u32 %rd7, %r18, %r12; add.u64 %rd7, %rd7, %rd10; add.u64 %rd7, %rd1, %rd7;\n\
             // ldmatrix.x4 read bases for A (4 k-slices) and B (4 k-slices)\n\
             shr.u32 %r26, %r2, 3; and.b32 %r27, %r2, 7;\n\
             and.b32 %r28, %r26, 1; shl.b32 %r28, %r28, 3; add.u32 %r28, %r28, %r27; // r_off_a\n\
             shr.u32 %r29, %r26, 1; and.b32 %r30, %r28, 7;\n\
             shl.b32 %r31, %r34, 5; add.u32 %r31, %r31, %r28; shl.b32 %r31, %r31, 7; // (wn*32 + r_off_a)<<7\n\
             mov.u32 %r22, s_w; add.u32 %r31, %r22, %r31;\n",
    );
    for ks in 0..4usize {
        let c_xor = ks * 2;
        let _ = writeln!(
            out,
            "    xor.b32 %r32, %r29, {c_xor}; xor.b32 %r32, %r32, %r30; shl.b32 %r32, %r32, 4; add.u32 %r_sw_rd{ks}, %r31, %r32;"
        );
    }
    out.push_str(
        "    and.b32 %r28, %r26, 2; shl.b32 %r28, %r28, 2; add.u32 %r28, %r28, %r27; // r_off_b\n\
             and.b32 %r29, %r26, 1; and.b32 %r30, %r28, 7;\n\
             shl.b32 %r31, %r35, 5; add.u32 %r31, %r31, %r28; shl.b32 %r31, %r31, 7; // (wm*32 + r_off_b)<<7\n\
             mov.u32 %r22, s_x; add.u32 %r31, %r22, %r31;\n",
    );
    for ks in 0..4usize {
        let c_xor = ks * 2;
        let _ = writeln!(
            out,
            "    xor.b32 %r32, %r29, {c_xor}; xor.b32 %r32, %r32, %r30; shl.b32 %r32, %r32, 4; add.u32 %r_sx_rd{ks}, %r31, %r32;"
        );
    }
    for i in 0..32usize {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    // Precompute warp_m_base (%r36) and warp_n_base+g (%r37) for fast scale loads inside loop
    out.push_str(
        "    shl.b32 %r36, %r35, 5; add.u32 %r36, %r6, %r36;\n\
             shl.b32 %r37, %r34, 5; add.u32 %r37, %r5, %r37; add.u32 %r37, %r37, %r3;\n\
             mov.u32 %r30, 0;\n\
             mov.u32 %r_stgx, 0; mov.u32 %r_stgw, 0;\n",
    );
    let emit_cp128 = |out: &mut String, kb: &str, sx: &str, sw: &str| {
        let _ = writeln!(
            out,
            "    shl.b32 %r40, {kb}, 7; cvt.u64.u32 %rd12, %r40;\n\
             \x20   add.u64 %rd13, %rd6, %rd12; add.u32 %r42, %r_sx_st, {sx};\n\
             \x20   cp.async.cg.shared.global [%r42 +     0], [%rd13], 16, %r_szx0;\n\
             \x20   add.u64 %rd13, %rd13, %rd_x32;\n\
             \x20   cp.async.cg.shared.global [%r42 +  4096], [%rd13], 16, %r_szx1;\n\
             \x20   add.u64 %rd13, %rd13, %rd_x32;\n\
             \x20   cp.async.cg.shared.global [%r42 +  8192], [%rd13], 16, %r_szx2;\n\
             \x20   add.u64 %rd13, %rd13, %rd_x32;\n\
             \x20   cp.async.cg.shared.global [%r42 + 12288], [%rd13], 16, %r_szx3;\n\
             \x20   add.u64 %rd13, %rd7, %rd12; add.u32 %r42, %r_sw_st, {sw};\n\
             \x20   cp.async.cg.shared.global [%r42 +     0], [%rd13], 16, %r_szw0;\n\
             \x20   add.u64 %rd13, %rd13, %rd_w32;\n\
             \x20   cp.async.cg.shared.global [%r42 +  4096], [%rd13], 16, %r_szw1;\n\
             \x20   cp.async.commit_group;"
        );
    };
    emit_cp128(&mut out, "%r30", "%r_stgx", "%r_stgw");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_S8G128_KL:\n\
             add.u32 %r32, %r30, 1;\n\
             setp.lt.u32 %p12, %r32, %r_ngk;\n\
             xor.b32 %r_stgx_n, %r_stgx, 16384;\n\
             xor.b32 %r_stgw_n, %r_stgw, 8192;\n\
             @!%p12 bra L_S8G128_NOCP;\n",
    );
    emit_cp128(&mut out, "%r32", "%r_stgx_n", "%r_stgw_n");
    out.push_str("L_S8G128_NOCP:\n");
    for i in 0..32usize {
        let _ = writeln!(out, "    mov.s32 %id{i}, 0;");
    }
    for ks in 0..4usize {
        let _ = writeln!(
            out,
            "    add.u32 %r_cx, %r_sx_rd{ks}, %r_stgx;\n\
             \x20   add.u32 %r_cw, %r_sw_rd{ks}, %r_stgw;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0, %mb1, %mb2, %mb3}}, [%r_cx +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb4, %mb5, %mb6, %mb7}}, [%r_cx + 2048];"
        );
        for ni in 0..2usize {
            let w_off = ni * 2048;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%ma0, %ma1, %ma2, %ma3}}, [%r_cw + {w_off}];"
            );
            for mi in 0..4usize {
                let d0 = (ni * 4 + mi) * 4;
                let (d1, d2, d3) = (d0 + 1, d0 + 2, d0 + 3);
                let (b0, b1) = (mi * 2, mi * 2 + 1);
                let _ = writeln!(
                    out,
                    "    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%id{d0}, %id{d1}, %id{d2}, %id{d3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb{b0}, %mb{b1}}}, {{%id{d0}, %id{d1}, %id{d2}, %id{d3}}};"
                );
            }
        }
    }
    // Load 4 ws[n, kb] and 8 xs[m, kb] from L1/L2 and flush %id0..31 -> %fa0..31 ONCE per K=128!
    for ni in 0..2usize {
        let off = ni * 16;
        let (w0, w1) = (ni * 2, ni * 2 + 1);
        let _ = writeln!(
            out,
            "    add.u32 %r38, %r37, {off}; add.u32 %r39, %r38, 8;\n\
             \x20   setp.lt.u32 %p6, %r38, %r11; setp.lt.u32 %p7, %r39, %r11;\n\
             \x20   mov.f32 %fws{w0}, 0.0; mov.f32 %fws{w1}, 0.0;\n\
             \x20   mad.lo.u32 %r40, %r38, %r_ngk, %r30; cvt.u64.u32 %rd12, %r40; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd2, %rd12;\n\
             \x20   @%p6 ld.global.nc.f32 %fws{w0}, [%rd12];\n\
             \x20   mad.lo.u32 %r40, %r39, %r_ngk, %r30; cvt.u64.u32 %rd12, %r40; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd2, %rd12;\n\
             \x20   @%p7 ld.global.nc.f32 %fws{w1}, [%rd12];"
        );
    }
    for mi in 0..4usize {
        let m_off = mi * 8;
        let (x0, x1) = (mi * 2, mi * 2 + 1);
        let _ = writeln!(
            out,
            "    shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off}; add.u32 %r41, %r40, 1;\n\
             \x20   setp.lt.u32 %p8, %r40, %r10; setp.lt.u32 %p9, %r41, %r10;\n\
             \x20   mov.f32 %fxs{x0}, 0.0; mov.f32 %fxs{x1}, 0.0;\n\
             \x20   mad.lo.u32 %r42, %r40, %r_ngk, %r30; cvt.u64.u32 %rd12, %r42; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd5, %rd12;\n\
             \x20   @%p8 ld.global.nc.f32 %fxs{x0}, [%rd12];\n\
             \x20   mad.lo.u32 %r42, %r41, %r_ngk, %r30; cvt.u64.u32 %rd12, %r42; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd5, %rd12;\n\
             \x20   @%p9 ld.global.nc.f32 %fxs{x1}, [%rd12];"
        );
    }
    for ni in 0..2usize {
        let (w0, w1) = (ni * 2, ni * 2 + 1);
        for mi in 0..4usize {
            let d0 = (ni * 4 + mi) * 4;
            let (d1, d2, d3) = (d0 + 1, d0 + 2, d0 + 3);
            let (x0, x1) = (mi * 2, mi * 2 + 1);
            let _ = writeln!(
                out,
                "    cvt.rn.f32.s32 %fd0, %id{d0}; cvt.rn.f32.s32 %fd1, %id{d1}; cvt.rn.f32.s32 %fd2, %id{d2}; cvt.rn.f32.s32 %fd3, %id{d3};\n\
                 \x20   mul.rn.f32 %fx0, %fws{w0}, %fxs{x0}; fma.rn.f32 %fa{d0}, %fd0, %fx0, %fa{d0};\n\
                 \x20   mul.rn.f32 %fx1, %fws{w0}, %fxs{x1}; fma.rn.f32 %fa{d1}, %fd1, %fx1, %fa{d1};\n\
                 \x20   mul.rn.f32 %fx2, %fws{w1}, %fxs{x0}; fma.rn.f32 %fa{d2}, %fd2, %fx2, %fa{d2};\n\
                 \x20   mul.rn.f32 %fx3, %fws{w1}, %fxs{x1}; fma.rn.f32 %fa{d3}, %fd3, %fx3, %fa{d3};"
            );
        }
    }
    out.push_str(
        "    @!%p12 bra L_S8G128_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             mov.u32 %r_stgx, %r_stgx_n; mov.u32 %r_stgw, %r_stgw_n;\n\
             bra L_S8G128_KL;\n\
         L_S8G128_EPI:\n\
             setp.ne.u64 %p5, %rd4, 0;\n",
    );
    for ni in 0..2usize {
        let n_off = ni * 16;
        let _ = writeln!(
            out,
            "    add.u32 %r38, %r37, {n_off}; add.u32 %r39, %r38, 8;\n\
             \x20   setp.lt.u32 %p6, %r38, %r11; setp.lt.u32 %p7, %r39, %r11;"
        );
        for mi in 0..4usize {
            let m_off = mi * 8;
            let d0 = (ni * 4 + mi) * 4;
            let (d1, d2, d3) = (d0 + 1, d0 + 2, d0 + 3);
            let _ = writeln!(
                out,
                "    mul.rn.f32 %fa{d0}, %fa{d0}, %fsc2; mul.rn.f32 %fa{d1}, %fa{d1}, %fsc2;\n\
                 \x20   mul.rn.f32 %fa{d2}, %fa{d2}, %fsc2; mul.rn.f32 %fa{d3}, %fa{d3}, %fsc2;\n\
                 \x20   shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off};\n\
                 \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_S8G128_W_{ni}_{mi}_DN;\n\
                 \x20   mul.wide.u32 %rd12, %r40, %r13; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
                 \x20   @!%p5 bra L_S8G128_S0_{ni}_{mi};\n\
                 \x20   cvt.u64.u32 %rd14, %r40; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd4, %rd14; ld.global.nc.f32 %fx0, [%rd14];\n\
                 \x20   @%p6 ld.global.f32 %fx1, [%rd12 +  0]; @%p6 fma.rn.f32 %fa{d0}, %fa{d0}, %fx0, %fx1;\n\
                 \x20   @%p7 ld.global.f32 %fx2, [%rd12 + 32]; @%p7 fma.rn.f32 %fa{d2}, %fa{d2}, %fx0, %fx2;\n\
                 L_S8G128_S0_{ni}_{mi}:\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fa{d0}; @%p7 st.global.f32 [%rd12 + 32], %fa{d2};\n\
                 \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_S8G128_W_{ni}_{mi}_DN;\n\
                 \x20   mul.wide.u32 %rd12, %r40, %r13; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
                 \x20   @!%p5 bra L_S8G128_S1_{ni}_{mi};\n\
                 \x20   cvt.u64.u32 %rd14, %r40; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd4, %rd14; ld.global.nc.f32 %fx0, [%rd14];\n\
                 \x20   @%p6 ld.global.f32 %fx1, [%rd12 +  0]; @%p6 fma.rn.f32 %fa{d1}, %fa{d1}, %fx0, %fx1;\n\
                 \x20   @%p7 ld.global.f32 %fx2, [%rd12 + 32]; @%p7 fma.rn.f32 %fa{d3}, %fa{d3}, %fx0, %fx2;\n\
                 L_S8G128_S1_{ni}_{mi}:\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fa{d1}; @%p7 st.global.f32 [%rd12 + 32], %fa{d3};\n\
                 L_S8G128_W_{ni}_{mi}_DN:"
            );
        }
    }
    out.push_str("L_S8G128_EXIT:\n    ret;\n}\n\n");

    // 2d. sm86_s8_g128_swiglu_gu_64x64_k128_2s_f32
    //     Fused Gate+Up+SwiGLU per-K=128 zero-unpack ldmatrix.x4 (48.0 KiB SMEM: s_x[16K]+s_wg[16K]+s_wu[16K]).
    //     Grid: (ceil(M/64), ceil(I/64), 1), Block: (256, 1, 1), K % 128 == 0.
    //     Each warp: wn in 0..1 (32 I-rows = 2 Gate + 2 Up), wm in 0..3 (16 M-rows = 2 M-tiles) -> 32 F32 + 32 S32 accs!
    out.push_str(
        "// ============================================================================\n\
         // Part 2d: sm86_s8_g128_swiglu_gu_64x64_k128_2s_f32 (48 KiB SMEM, 0-conflict)\n\
         // ============================================================================\n\
         .visible .entry sm86_s8_g128_swiglu_gu_64x64_k128_2s_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_wg, .param .u64 p_wgs, .param .f32 p_s2g,\n\
             .param .u64 p_wu, .param .u64 p_wus, .param .f32 p_s2u,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_I,\n\
             .param .u32 p_K,\n\
             .param .u32 p_out_stride\n\
         )\n\
         {\n\
             .shared .align 128 .b8 s_x[16384];\n\
             .shared .align 128 .b8 s_wg[16384];\n\
             .shared .align 128 .b8 s_wu[16384];\n\
             .reg .pred %p<14>;\n\
             .reg .u32 %r<48>, %r_szx<2>, %r_szw<2>;\n\
             .reg .u32 %r_sx_st, %r_swg_st, %r_swu_st, %r_sx_rd<4>, %r_swg_rd<4>, %r_swu_rd<4>;\n\
             .reg .u32 %r_cx, %r_cwg, %r_cwu, %r_stg, %r_stg_n, %r_ngk;\n\
             .reg .s32 %ig<16>, %iu<16>;\n\
             .reg .u64 %rd<16>, %rd_32;\n\
             .reg .f32 %fg<16>, %fu<16>, %fs2g, %fs2u, %fwg<4>, %fwu<4>, %fxs<4>, %fd<4>, %fx<4>;\n\
             .reg .b32 %ma<4>, %mb<4>;\n\
             ld.param.u64 %rd0, [p_xq];\n\
             ld.param.u64 %rd5, [p_xs];\n\
             ld.param.u64 %rd1, [p_wg]; ld.param.u64 %rd9, [p_wgs]; ld.param.f32 %fs2g, [p_s2g];\n\
             ld.param.u64 %rd2, [p_wu]; ld.param.u64 %rd10, [p_wus]; ld.param.f32 %fs2u, [p_s2u];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K]; ld.param.u32 %r13, [p_out_stride];\n\
             shr.u32 %r_ngk, %r12, 7;\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shr.u32 %r34, %r1, 2; // wn in 0..1 (32 I-rows)\n\
             and.b32 %r35, %r1, 3; // wm in 0..3 (16 M-rows)\n\
             // L2 Tile Swizzle (GROUP_M=8)\n\
             mov.u32 %r36, %nctaid.x; mov.u32 %r37, %nctaid.y;\n\
             mov.u32 %r38, %ctaid.y; mul.lo.u32 %r38, %r38, %r36; mov.u32 %r39, %ctaid.x; add.u32 %r38, %r38, %r39;\n\
             shl.b32 %r39, %r37, 3;\n\
             div.u32 %r40, %r38, %r39;\n\
             mul.lo.u32 %r41, %r40, %r39; sub.u32 %r42, %r38, %r41;\n\
             shl.b32 %r43, %r40, 3;\n\
             sub.u32 %r44, %r36, %r43; min.u32 %r44, %r44, 8;\n\
             rem.u32 %r46, %r42, %r44; add.u32 %r6, %r43, %r46; shl.b32 %r6, %r6, 6; // cta_m (step 64)\n\
             div.u32 %r5, %r42, %r44; shl.b32 %r5, %r5, 6;                          // cta_i (step 64)\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_S8GSW_EXIT;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_S8GSW_EXIT;\n\
             shr.u32 %r14, %r0, 3; and.b32 %r15, %r0, 7;\n\
             shl.b32 %r17, %r12, 5; cvt.u64.u32 %rd_32, %r17;\n\
             and.b32 %r20, %r14, 7; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 7; add.u32 %r20, %r20, %r21;\n\
             mov.u32 %r22, s_x;  add.u32 %r_sx_st,  %r22, %r20;\n\
             mov.u32 %r22, s_wg; add.u32 %r_swg_st, %r22, %r20;\n\
             mov.u32 %r22, s_wu; add.u32 %r_swu_st, %r22, %r20;\n\
             add.u32 %r18, %r6, %r14;\n\
             setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx0, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 32; setp.lt.u32 %p1, %r21, %r10; selp.u32 %r_szx1, 16, 0, %p1;\n\
             sub.u32 %r25, %r10, 1; min.u32 %r18, %r18, %r25;\n\
             mul.wide.u32 %rd6, %r18, %r12; shl.b32 %r19, %r15, 4; cvt.u64.u32 %rd11, %r19;\n\
             add.u64 %rd6, %rd6, %rd11; add.u64 %rd6, %rd0, %rd6;\n\
             add.u32 %r18, %r5, %r14;\n\
             setp.lt.u32 %p1, %r18, %r11; selp.u32 %r_szw0, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 32; setp.lt.u32 %p1, %r21, %r11; selp.u32 %r_szw1, 16, 0, %p1;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r18, %r18, %r25;\n\
             mul.wide.u32 %rd7, %r18, %r12; add.u64 %rd7, %rd7, %rd11;\n\
             add.u64 %rd8, %rd2, %rd7; add.u64 %rd7, %rd1, %rd7;\n\
             // ldmatrix.x4 read bases\n\
             shr.u32 %r26, %r2, 3; and.b32 %r27, %r2, 7;\n\
             and.b32 %r28, %r26, 1; shl.b32 %r28, %r28, 3; add.u32 %r28, %r28, %r27;\n\
             shr.u32 %r29, %r26, 1; and.b32 %r30, %r28, 7;\n\
             shl.b32 %r31, %r34, 5; add.u32 %r31, %r31, %r28; shl.b32 %r31, %r31, 7;\n\
             mov.u32 %r22, s_wg; add.u32 %r23, %r22, %r31;\n\
             mov.u32 %r22, s_wu; add.u32 %r24, %r22, %r31;\n",
    );
    for ks in 0..4usize {
        let c_xor = ks * 2;
        let _ = writeln!(
            out,
            "    xor.b32 %r32, %r29, {c_xor}; xor.b32 %r32, %r32, %r30; shl.b32 %r32, %r32, 4;\n\
             \x20   add.u32 %r_swg_rd{ks}, %r23, %r32; add.u32 %r_swu_rd{ks}, %r24, %r32;"
        );
    }
    out.push_str(
        "    and.b32 %r28, %r26, 2; shl.b32 %r28, %r28, 2; add.u32 %r28, %r28, %r27;\n\
             and.b32 %r29, %r26, 1; and.b32 %r30, %r28, 7;\n\
             shl.b32 %r31, %r35, 4; add.u32 %r31, %r31, %r28; shl.b32 %r31, %r31, 7; // (wm*16 + r_off_b)<<7\n\
             mov.u32 %r22, s_x; add.u32 %r31, %r22, %r31;\n",
    );
    for ks in 0..4usize {
        let c_xor = ks * 2;
        let _ = writeln!(
            out,
            "    xor.b32 %r32, %r29, {c_xor}; xor.b32 %r32, %r32, %r30; shl.b32 %r32, %r32, 4; add.u32 %r_sx_rd{ks}, %r31, %r32;"
        );
    }
    for i in 0..16usize {
        let _ = writeln!(out, "    mov.f32 %fg{i}, 0.0; mov.f32 %fu{i}, 0.0;");
    }
    out.push_str(
        "    shl.b32 %r36, %r35, 4; add.u32 %r36, %r6, %r36; // warp_m_base\n\
             shl.b32 %r37, %r34, 5; add.u32 %r37, %r5, %r37; add.u32 %r37, %r37, %r3; // warp_i0 + g\n\
             mov.u32 %r30, 0;\n\
             mov.u32 %r_stg, 0;\n",
    );
    let emit_cpsw128 = |out: &mut String, kb: &str, stg: &str| {
        let _ = writeln!(
            out,
            "    shl.b32 %r40, {kb}, 7; cvt.u64.u32 %rd12, %r40;\n\
             \x20   add.u64 %rd13, %rd6, %rd12; add.u32 %r42, %r_sx_st, {stg};\n\
             \x20   cp.async.cg.shared.global [%r42 +    0], [%rd13], 16, %r_szx0;\n\
             \x20   add.u64 %rd13, %rd13, %rd_32;\n\
             \x20   cp.async.cg.shared.global [%r42 + 4096], [%rd13], 16, %r_szx1;\n\
             \x20   add.u64 %rd13, %rd7, %rd12; add.u32 %r42, %r_swg_st, {stg};\n\
             \x20   cp.async.cg.shared.global [%r42 +    0], [%rd13], 16, %r_szw0;\n\
             \x20   add.u64 %rd13, %rd13, %rd_32;\n\
             \x20   cp.async.cg.shared.global [%r42 + 4096], [%rd13], 16, %r_szw1;\n\
             \x20   add.u64 %rd13, %rd8, %rd12; add.u32 %r42, %r_swu_st, {stg};\n\
             \x20   cp.async.cg.shared.global [%r42 +    0], [%rd13], 16, %r_szw0;\n\
             \x20   add.u64 %rd13, %rd13, %rd_32;\n\
             \x20   cp.async.cg.shared.global [%r42 + 4096], [%rd13], 16, %r_szw1;\n\
             \x20   cp.async.commit_group;"
        );
    };
    emit_cpsw128(&mut out, "%r30", "%r_stg");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_S8GSW_KL:\n\
             add.u32 %r32, %r30, 1;\n\
             setp.lt.u32 %p12, %r32, %r_ngk;\n\
             xor.b32 %r_stg_n, %r_stg, 8192;\n\
             @!%p12 bra L_S8GSW_NOCP;\n",
    );
    emit_cpsw128(&mut out, "%r32", "%r_stg_n");
    out.push_str("L_S8GSW_NOCP:\n");
    for i in 0..16usize {
        let _ = writeln!(out, "    mov.s32 %ig{i}, 0; mov.s32 %iu{i}, 0;");
    }
    for ks in 0..4usize {
        let _ = writeln!(
            out,
            "    add.u32 %r_cx,  %r_sx_rd{ks},  %r_stg;\n\
             \x20   add.u32 %r_cwg, %r_swg_rd{ks}, %r_stg;\n\
             \x20   add.u32 %r_cwu, %r_swu_rd{ks}, %r_stg;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0, %mb1, %mb2, %mb3}}, [%r_cx];"
        );
        for ni in 0..2usize {
            let w_off = ni * 2048;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%ma0, %ma1, %ma2, %ma3}}, [%r_cwg + {w_off}];"
            );
            for mi in 0..2usize {
                let d0 = (ni * 2 + mi) * 4;
                let (d1, d2, d3) = (d0 + 1, d0 + 2, d0 + 3);
                let (b0, b1) = (mi * 2, mi * 2 + 1);
                let _ = writeln!(
                    out,
                    "    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%ig{d0}, %ig{d1}, %ig{d2}, %ig{d3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb{b0}, %mb{b1}}}, {{%ig{d0}, %ig{d1}, %ig{d2}, %ig{d3}}};"
                );
            }
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%ma0, %ma1, %ma2, %ma3}}, [%r_cwu + {w_off}];"
            );
            for mi in 0..2usize {
                let d0 = (ni * 2 + mi) * 4;
                let (d1, d2, d3) = (d0 + 1, d0 + 2, d0 + 3);
                let (b0, b1) = (mi * 2, mi * 2 + 1);
                let _ = writeln!(
                    out,
                    "    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%iu{d0}, %iu{d1}, %iu{d2}, %iu{d3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb{b0}, %mb{b1}}}, {{%iu{d0}, %iu{d1}, %iu{d2}, %iu{d3}}};"
                );
            }
        }
    }
    for ni in 0..2usize {
        let off = ni * 16;
        let (w0, w1) = (ni * 2, ni * 2 + 1);
        let _ = writeln!(
            out,
            "    add.u32 %r38, %r37, {off}; add.u32 %r39, %r38, 8;\n\
             \x20   setp.lt.u32 %p6, %r38, %r11; setp.lt.u32 %p7, %r39, %r11;\n\
             \x20   mov.f32 %fwg{w0}, 0.0; mov.f32 %fwg{w1}, 0.0; mov.f32 %fwu{w0}, 0.0; mov.f32 %fwu{w1}, 0.0;\n\
             \x20   mad.lo.u32 %r40, %r38, %r_ngk, %r30; cvt.u64.u32 %rd12, %r40; shl.b64 %rd12, %rd12, 2;\n\
             \x20   add.u64 %rd13, %rd9,  %rd12; @%p6 ld.global.nc.f32 %fwg{w0}, [%rd13];\n\
             \x20   add.u64 %rd13, %rd10, %rd12; @%p6 ld.global.nc.f32 %fwu{w0}, [%rd13];\n\
             \x20   mad.lo.u32 %r40, %r39, %r_ngk, %r30; cvt.u64.u32 %rd12, %r40; shl.b64 %rd12, %rd12, 2;\n\
             \x20   add.u64 %rd13, %rd9,  %rd12; @%p7 ld.global.nc.f32 %fwg{w1}, [%rd13];\n\
             \x20   add.u64 %rd13, %rd10, %rd12; @%p7 ld.global.nc.f32 %fwu{w1}, [%rd13];"
        );
    }
    for mi in 0..2usize {
        let m_off = mi * 8;
        let (x0, x1) = (mi * 2, mi * 2 + 1);
        let _ = writeln!(
            out,
            "    shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off}; add.u32 %r41, %r40, 1;\n\
             \x20   setp.lt.u32 %p8, %r40, %r10; setp.lt.u32 %p9, %r41, %r10;\n\
             \x20   mov.f32 %fxs{x0}, 0.0; mov.f32 %fxs{x1}, 0.0;\n\
             \x20   mad.lo.u32 %r42, %r40, %r_ngk, %r30; cvt.u64.u32 %rd12, %r42; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd5, %rd12;\n\
             \x20   @%p8 ld.global.nc.f32 %fxs{x0}, [%rd12];\n\
             \x20   mad.lo.u32 %r42, %r41, %r_ngk, %r30; cvt.u64.u32 %rd12, %r42; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd5, %rd12;\n\
             \x20   @%p9 ld.global.nc.f32 %fxs{x1}, [%rd12];"
        );
    }
    for ni in 0..2usize {
        let (w0, w1) = (ni * 2, ni * 2 + 1);
        for mi in 0..2usize {
            let d0 = (ni * 2 + mi) * 4;
            let (d1, d2, d3) = (d0 + 1, d0 + 2, d0 + 3);
            let (x0, x1) = (mi * 2, mi * 2 + 1);
            let _ = writeln!(
                out,
                "    cvt.rn.f32.s32 %fd0, %ig{d0}; cvt.rn.f32.s32 %fd1, %ig{d1}; cvt.rn.f32.s32 %fd2, %ig{d2}; cvt.rn.f32.s32 %fd3, %ig{d3};\n\
                 \x20   mul.rn.f32 %fx0, %fwg{w0}, %fxs{x0}; fma.rn.f32 %fg{d0}, %fd0, %fx0, %fg{d0};\n\
                 \x20   mul.rn.f32 %fx1, %fwg{w0}, %fxs{x1}; fma.rn.f32 %fg{d1}, %fd1, %fx1, %fg{d1};\n\
                 \x20   mul.rn.f32 %fx2, %fwg{w1}, %fxs{x0}; fma.rn.f32 %fg{d2}, %fd2, %fx2, %fg{d2};\n\
                 \x20   mul.rn.f32 %fx3, %fwg{w1}, %fxs{x1}; fma.rn.f32 %fg{d3}, %fd3, %fx3, %fg{d3};\n\
                 \x20   cvt.rn.f32.s32 %fd0, %iu{d0}; cvt.rn.f32.s32 %fd1, %iu{d1}; cvt.rn.f32.s32 %fd2, %iu{d2}; cvt.rn.f32.s32 %fd3, %iu{d3};\n\
                 \x20   mul.rn.f32 %fx0, %fwu{w0}, %fxs{x0}; fma.rn.f32 %fu{d0}, %fd0, %fx0, %fu{d0};\n\
                 \x20   mul.rn.f32 %fx1, %fwu{w0}, %fxs{x1}; fma.rn.f32 %fu{d1}, %fd1, %fx1, %fu{d1};\n\
                 \x20   mul.rn.f32 %fx2, %fwu{w1}, %fxs{x0}; fma.rn.f32 %fu{d2}, %fd2, %fx2, %fu{d2};\n\
                 \x20   mul.rn.f32 %fx3, %fwu{w1}, %fxs{x1}; fma.rn.f32 %fu{d3}, %fd3, %fx3, %fu{d3};"
            );
        }
    }
    out.push_str(
        "    @!%p12 bra L_S8GSW_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             mov.u32 %r_stg, %r_stg_n;\n\
             bra L_S8GSW_KL;\n\
         L_S8GSW_EPI:\n",
    );
    for ni in 0..2usize {
        let i_off = ni * 16;
        let _ = writeln!(
            out,
            "    add.u32 %r38, %r37, {i_off}; add.u32 %r39, %r38, 8;\n\
             \x20   setp.lt.u32 %p6, %r38, %r11; setp.lt.u32 %p7, %r39, %r11;"
        );
        for mi in 0..2usize {
            let m_off = mi * 8;
            let d0 = (ni * 2 + mi) * 4;
            let (d1, d2, d3) = (d0 + 1, d0 + 2, d0 + 3);
            let _ = writeln!(
                out,
                "    shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off};\n\
                 \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_S8GSW_W_{ni}_{mi}_DN;\n\
                 \x20   mul.rn.f32 %fd0, %fg{d0}, %fs2g; mul.rn.f32 %fx0, %fu{d0}, %fs2u;\n\
                 \x20   mul.f32 %fx1, %fd0, 0fBFB8AA3B; ex2.approx.f32 %fx1, %fx1; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.rn.f32 %fd0, %fd0, %fx1; mul.rn.f32 %fd0, %fd0, %fx0;\n\
                 \x20   mul.rn.f32 %fd2, %fg{d2}, %fs2g; mul.rn.f32 %fx2, %fu{d2}, %fs2u;\n\
                 \x20   mul.f32 %fx3, %fd2, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3; mul.rn.f32 %fd2, %fd2, %fx3; mul.rn.f32 %fd2, %fd2, %fx2;\n\
                 \x20   mul.wide.u32 %rd12, %r40, %r13; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fd0; @%p7 st.global.f32 [%rd12 + 32], %fd2;\n\
                 \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_S8GSW_W_{ni}_{mi}_DN;\n\
                 \x20   mul.rn.f32 %fd1, %fg{d1}, %fs2g; mul.rn.f32 %fx0, %fu{d1}, %fs2u;\n\
                 \x20   mul.f32 %fx1, %fd1, 0fBFB8AA3B; ex2.approx.f32 %fx1, %fx1; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.rn.f32 %fd1, %fd1, %fx1; mul.rn.f32 %fd1, %fd1, %fx0;\n\
                 \x20   mul.rn.f32 %fd3, %fg{d3}, %fs2g; mul.rn.f32 %fx2, %fu{d3}, %fs2u;\n\
                 \x20   mul.f32 %fx3, %fd3, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3; mul.rn.f32 %fd3, %fd3, %fx3; mul.rn.f32 %fd3, %fd3, %fx2;\n\
                 \x20   mul.wide.u32 %rd12, %r40, %r13; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fd1; @%p7 st.global.f32 [%rd12 + 32], %fd3;\n\
                 L_S8GSW_W_{ni}_{mi}_DN:"
            );
        }
    }
    out.push_str("L_S8GSW_EXIT:\n    ret;\n}\n\n");

    // 2e. sm86_s8_g128_hc_up_gate_mix_128m16h_k128_2s_f32
    //     Fused Qwen4 HC-up (4*H x K, K % 128 == 0) + sigmoid + mean_c(g * xn) per-K=128 zero-unpack!
    //     Eliminates d_hc_up (67 MB/layer write+read) and 81 hc_gate_mix launches!
    //     0-ULP bit-identical to sm86_s8_g128_gemm_128m64n_k128_2s_f32 + q4_hc_gate_mix_f32!
    //     48.0 KiB SMEM (s_x[32768] + s_w[16384]), Swizzle<3,4,3> 0-bank-conflict.
    //     Grid: (ceil(M/128), ceil(H/16), 1), Block: (256, 1, 1) (8 warps along M, 16 M-rows/warp).
    out.push_str(
        "// ============================================================================\n\
         // Part 2e: sm86_s8_g128_hc_up_gate_mix_128m16h_k128_2s_f32 (48 KiB SMEM)\n\
         // ============================================================================\n\
         .visible .entry sm86_s8_g128_hc_up_gate_mix_128m16h_k128_2s_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_wq,\n\
             .param .u64 p_ws,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_xn,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_H,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 128 .b8 s_x[32768];\n\
             .shared .align 128 .b8 s_w[16384];\n\
             .reg .pred %p<14>;\n\
             .reg .u32 %r<48>, %r_szx<4>, %r_szw0;\n\
             .reg .u32 %r_sx_st, %r_sw_st, %r_sx_rd<4>, %r_sw_rd<4>;\n\
             .reg .u32 %r_cx, %r_cw, %r_stgx, %r_stgx_n, %r_stgw, %r_stgw_n, %r_ngk;\n\
             .reg .s32 %id<32>;\n\
             .reg .u64 %rd<16>, %rd_x32, %rd_w2h, %rd_h4;\n\
             .reg .f32 %fa<32>, %fsc2, %fws<8>, %fxs<4>, %fd<4>, %fx<4>, %fs<4>, %fg<2>, %ft<2>;\n\
             .reg .b32 %ma<4>, %mb<4>;\n\
             ld.param.u64 %rd0, [p_xq];\n\
             ld.param.u64 %rd5, [p_xs];\n\
             ld.param.u64 %rd1, [p_wq];\n\
             ld.param.u64 %rd2, [p_ws];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd4, [p_xn];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_H]; ld.param.u32 %r12, [p_K];\n\
             shr.u32 %r_ngk, %r12, 7; // K / 128\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             // wm = %r1 in 0..7 (each warp owns 16 M-rows x 16 H-cols x 4 HC streams)\n\
             // L2 Tile Swizzle (GROUP_M=8)\n\
             mov.u32 %r36, %nctaid.x; mov.u32 %r37, %nctaid.y;\n\
             mov.u32 %r38, %ctaid.y; mul.lo.u32 %r38, %r38, %r36; mov.u32 %r39, %ctaid.x; add.u32 %r38, %r38, %r39;\n\
             shl.b32 %r39, %r37, 3;\n\
             div.u32 %r40, %r38, %r39;\n\
             mul.lo.u32 %r41, %r40, %r39; sub.u32 %r42, %r38, %r41;\n\
             shl.b32 %r43, %r40, 3;\n\
             sub.u32 %r44, %r36, %r43; min.u32 %r44, %r44, 8;\n\
             rem.u32 %r46, %r42, %r44; add.u32 %r6, %r43, %r46; shl.b32 %r6, %r6, 7; // cta_m (step 128)\n\
             div.u32 %r5, %r42, %r44; shl.b32 %r5, %r5, 4;                          // cta_h (step 16)\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_S8GHC_EXIT;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_S8GHC_EXIT;\n\
             // Swizzle<3,4,3> for BK=128\n\
             shr.u32 %r14, %r0, 3; and.b32 %r15, %r0, 7;\n\
             shl.b32 %r17, %r12, 5; cvt.u64.u32 %rd_x32, %r17;           // 32 * K bytes\n\
             shl.b32 %r17, %r11, 1; mul.wide.u32 %rd_w2h, %r17, %r12;    // 2 * H * K bytes\n\
             cvt.u64.u32 %rd_h4, %r11; shl.b64 %rd_h4, %rd_h4, 2;        // H * 4 bytes\n\
             and.b32 %r20, %r14, 7; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 7; add.u32 %r20, %r20, %r21;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             mov.u32 %r22, s_w; add.u32 %r_sw_st, %r22, %r20;\n\
             // Global pointers for X (4 rows/thread: r0, r0+32, r0+64, r0+96)\n\
             add.u32 %r18, %r6, %r14;\n\
             setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx0, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 32; setp.lt.u32 %p1, %r21, %r10; selp.u32 %r_szx1, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 64; setp.lt.u32 %p1, %r21, %r10; selp.u32 %r_szx2, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 96; setp.lt.u32 %p1, %r21, %r10; selp.u32 %r_szx3, 16, 0, %p1;\n\
             sub.u32 %r25, %r10, 1; min.u32 %r18, %r18, %r25;\n\
             mul.wide.u32 %rd6, %r18, %r12; shl.b32 %r19, %r15, 4; cvt.u64.u32 %rd10, %r19;\n\
             add.u64 %rd6, %rd6, %rd10; add.u64 %rd6, %rd0, %rd6;\n\
             // Global pointers for stacked W_up (r0 -> c0=r0>>4 in 0..1, h_loc=r0&15; r0+32 -> c0+2)\n\
             shr.u32 %r23, %r14, 4; and.b32 %r24, %r14, 15;\n\
             add.u32 %r18, %r5, %r24;\n\
             setp.lt.u32 %p1, %r18, %r11; selp.u32 %r_szw0, 16, 0, %p1;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r18, %r18, %r25;\n\
             mad.lo.u32 %r18, %r23, %r11, %r18; // c0 * H + h_clamped\n\
             mul.wide.u32 %rd7, %r18, %r12; add.u64 %rd7, %rd7, %rd10; add.u64 %rd7, %rd1, %rd7;\n\
             // ldmatrix.x4 read bases for A (s_w, all 8 warps broadcast rows 0..15 + c*16)\n\
             shr.u32 %r26, %r2, 3; and.b32 %r27, %r2, 7;\n\
             and.b32 %r28, %r26, 1; shl.b32 %r28, %r28, 3; add.u32 %r28, %r28, %r27;\n\
             shr.u32 %r29, %r26, 1; and.b32 %r30, %r28, 7;\n\
             shl.b32 %r31, %r28, 7; mov.u32 %r22, s_w; add.u32 %r31, %r22, %r31;\n",
    );
    for ks in 0..4usize {
        let c_xor = ks * 2;
        let _ = writeln!(
            out,
            "    xor.b32 %r32, %r29, {c_xor}; xor.b32 %r32, %r32, %r30; shl.b32 %r32, %r32, 4; add.u32 %r_sw_rd{ks}, %r31, %r32;"
        );
    }
    out.push_str(
        "    and.b32 %r28, %r26, 2; shl.b32 %r28, %r28, 2; add.u32 %r28, %r28, %r27;\n\
             and.b32 %r29, %r26, 1; and.b32 %r30, %r28, 7;\n\
             shl.b32 %r31, %r1, 4; add.u32 %r31, %r31, %r28; shl.b32 %r31, %r31, 7; // (wm*16 + r_off_b)<<7\n\
             mov.u32 %r22, s_x; add.u32 %r31, %r22, %r31;\n",
    );
    for ks in 0..4usize {
        let c_xor = ks * 2;
        let _ = writeln!(
            out,
            "    xor.b32 %r32, %r29, {c_xor}; xor.b32 %r32, %r32, %r30; shl.b32 %r32, %r32, 4; add.u32 %r_sx_rd{ks}, %r31, %r32;"
        );
    }
    for i in 0..32usize {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str(
        "    shl.b32 %r36, %r1, 4; add.u32 %r36, %r6, %r36; // warp_m_base = cta_m + wm*16\n\
             add.u32 %r37, %r5, %r3; add.u32 %r38, %r37, 8;  // h0 = cta_h + g, h1 = h0 + 8\n\
             setp.lt.u32 %p6, %r37, %r11; setp.lt.u32 %p7, %r38, %r11;\n\
             mov.u32 %r30, 0;\n\
             mov.u32 %r_stgx, 0; mov.u32 %r_stgw, 0;\n",
    );
    let emit_cphc128 = |out: &mut String, kb: &str, sx: &str, sw: &str| {
        let _ = writeln!(
            out,
            "    shl.b32 %r40, {kb}, 7; cvt.u64.u32 %rd12, %r40;\n\
             \x20   add.u64 %rd13, %rd6, %rd12; add.u32 %r42, %r_sx_st, {sx};\n\
             \x20   cp.async.cg.shared.global [%r42 +     0], [%rd13], 16, %r_szx0;\n\
             \x20   add.u64 %rd13, %rd13, %rd_x32;\n\
             \x20   cp.async.cg.shared.global [%r42 +  4096], [%rd13], 16, %r_szx1;\n\
             \x20   add.u64 %rd13, %rd13, %rd_x32;\n\
             \x20   cp.async.cg.shared.global [%r42 +  8192], [%rd13], 16, %r_szx2;\n\
             \x20   add.u64 %rd13, %rd13, %rd_x32;\n\
             \x20   cp.async.cg.shared.global [%r42 + 12288], [%rd13], 16, %r_szx3;\n\
             \x20   add.u64 %rd13, %rd7, %rd12; add.u32 %r42, %r_sw_st, {sw};\n\
             \x20   cp.async.cg.shared.global [%r42 +     0], [%rd13], 16, %r_szw0;\n\
             \x20   add.u64 %rd13, %rd13, %rd_w2h;\n\
             \x20   cp.async.cg.shared.global [%r42 +  4096], [%rd13], 16, %r_szw0;\n\
             \x20   cp.async.commit_group;"
        );
    };
    emit_cphc128(&mut out, "%r30", "%r_stgx", "%r_stgw");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_S8GHC_KL:\n\
             add.u32 %r32, %r30, 1;\n\
             setp.lt.u32 %p12, %r32, %r_ngk;\n\
             xor.b32 %r_stgx_n, %r_stgx, 16384;\n\
             xor.b32 %r_stgw_n, %r_stgw, 8192;\n\
             @!%p12 bra L_S8GHC_NOCP;\n",
    );
    emit_cphc128(&mut out, "%r32", "%r_stgx_n", "%r_stgw_n");
    out.push_str("L_S8GHC_NOCP:\n");
    for i in 0..32usize {
        let _ = writeln!(out, "    mov.s32 %id{i}, 0;");
    }
    for ks in 0..4usize {
        let _ = writeln!(
            out,
            "    add.u32 %r_cx, %r_sx_rd{ks}, %r_stgx;\n\
             \x20   add.u32 %r_cw, %r_sw_rd{ks}, %r_stgw;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0, %mb1, %mb2, %mb3}}, [%r_cx];"
        );
        for c in 0..4usize {
            let w_off = c * 2048;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%ma0, %ma1, %ma2, %ma3}}, [%r_cw + {w_off}];"
            );
            for mi in 0..2usize {
                let d0 = (c * 2 + mi) * 4;
                let (d1, d2, d3) = (d0 + 1, d0 + 2, d0 + 3);
                let (b0, b1) = (mi * 2, mi * 2 + 1);
                let _ = writeln!(
                    out,
                    "    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%id{d0}, %id{d1}, %id{d2}, %id{d3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb{b0}, %mb{b1}}}, {{%id{d0}, %id{d1}, %id{d2}, %id{d3}}};"
                );
            }
        }
    }
    for c in 0..4usize {
        let (w0, w1) = (c * 2, c * 2 + 1);
        let _ = writeln!(
            out,
            "    mad.lo.u32 %r39, {c}, %r11, %r37; add.u32 %r40, %r39, 8;\n\
             \x20   mov.f32 %fws{w0}, 0.0; mov.f32 %fws{w1}, 0.0;\n\
             \x20   mad.lo.u32 %r41, %r39, %r_ngk, %r30; cvt.u64.u32 %rd12, %r41; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd2, %rd12;\n\
             \x20   @%p6 ld.global.nc.f32 %fws{w0}, [%rd12];\n\
             \x20   mad.lo.u32 %r41, %r40, %r_ngk, %r30; cvt.u64.u32 %rd12, %r41; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd2, %rd12;\n\
             \x20   @%p7 ld.global.nc.f32 %fws{w1}, [%rd12];"
        );
    }
    for mi in 0..2usize {
        let m_off = mi * 8;
        let (x0, x1) = (mi * 2, mi * 2 + 1);
        let _ = writeln!(
            out,
            "    shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off}; add.u32 %r41, %r40, 1;\n\
             \x20   setp.lt.u32 %p8, %r40, %r10; setp.lt.u32 %p9, %r41, %r10;\n\
             \x20   mov.f32 %fxs{x0}, 0.0; mov.f32 %fxs{x1}, 0.0;\n\
             \x20   mad.lo.u32 %r42, %r40, %r_ngk, %r30; cvt.u64.u32 %rd12, %r42; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd5, %rd12;\n\
             \x20   @%p8 ld.global.nc.f32 %fxs{x0}, [%rd12];\n\
             \x20   mad.lo.u32 %r42, %r41, %r_ngk, %r30; cvt.u64.u32 %rd12, %r42; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd5, %rd12;\n\
             \x20   @%p9 ld.global.nc.f32 %fxs{x1}, [%rd12];"
        );
    }
    for c in 0..4usize {
        let (w0, w1) = (c * 2, c * 2 + 1);
        for mi in 0..2usize {
            let d0 = (c * 2 + mi) * 4;
            let (d1, d2, d3) = (d0 + 1, d0 + 2, d0 + 3);
            let (x0, x1) = (mi * 2, mi * 2 + 1);
            let _ = writeln!(
                out,
                "    cvt.rn.f32.s32 %fd0, %id{d0}; cvt.rn.f32.s32 %fd1, %id{d1}; cvt.rn.f32.s32 %fd2, %id{d2}; cvt.rn.f32.s32 %fd3, %id{d3};\n\
                 \x20   mul.rn.f32 %fx0, %fws{w0}, %fxs{x0}; fma.rn.f32 %fa{d0}, %fd0, %fx0, %fa{d0};\n\
                 \x20   mul.rn.f32 %fx1, %fws{w0}, %fxs{x1}; fma.rn.f32 %fa{d1}, %fd1, %fx1, %fa{d1};\n\
                 \x20   mul.rn.f32 %fx2, %fws{w1}, %fxs{x0}; fma.rn.f32 %fa{d2}, %fd2, %fx2, %fa{d2};\n\
                 \x20   mul.rn.f32 %fx3, %fws{w1}, %fxs{x1}; fma.rn.f32 %fa{d3}, %fd3, %fx3, %fa{d3};"
            );
        }
    }
    out.push_str(
        "    @!%p12 bra L_S8GHC_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             mov.u32 %r_stgx, %r_stgx_n; mov.u32 %r_stgw, %r_stgw_n;\n\
             bra L_S8GHC_KL;\n\
         L_S8GHC_EPI:\n",
    );
    for mi in 0..2usize {
        let m_off = mi * 8;
        let _ = writeln!(
            out,
            "    shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off};\n\
             \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_S8GHC_M_{mi}_DN;\n\
             \x20   shl.b32 %r41, %r40, 2; mul.wide.u32 %rd12, %r41, %r11; cvt.u64.u32 %rd13, %r37; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd4, %rd12;\n\
             \x20   mov.f32 %fs0, 0.0; mov.f32 %fs2, 0.0;"
        );
        for c in 0..4usize {
            let d0 = (c * 2 + mi) * 4;
            let d2 = d0 + 2;
            if c > 0 {
                out.push_str("    add.u64 %rd12, %rd12, %rd_h4;\n");
            }
            let _ = writeln!(
                out,
                "    mul.rn.f32 %fg0, %fa{d0}, %fsc2; mul.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0;\n\
                 \x20   mov.f32 %fx0, 0.0; @%p6 ld.global.nc.f32 %fx0, [%rd12 +  0]; fma.rn.f32 %fs0, %ft0, %fx0, %fs0;\n\
                 \x20   mul.rn.f32 %fg1, %fa{d2}, %fsc2; mul.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1;\n\
                 \x20   mov.f32 %fx1, 0.0; @%p7 ld.global.nc.f32 %fx1, [%rd12 + 32]; fma.rn.f32 %fs2, %ft1, %fx1, %fs2;"
            );
        }
        let _ = writeln!(
            out,
            "    mul.rn.f32 %fs0, %fs0, 0.25; mul.rn.f32 %fs2, %fs2, 0.25;\n\
             \x20   mul.wide.u32 %rd14, %r40, %r11; add.u64 %rd14, %rd14, %rd13; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd3, %rd14;\n\
             \x20   @%p6 st.global.f32 [%rd14 +  0], %fs0; @%p7 st.global.f32 [%rd14 + 32], %fs2;\n\
             \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_S8GHC_M_{mi}_DN;\n\
             \x20   shl.b32 %r41, %r40, 2; mul.wide.u32 %rd12, %r41, %r11; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd4, %rd12;\n\
             \x20   mov.f32 %fs1, 0.0; mov.f32 %fs3, 0.0;"
        );
        for c in 0..4usize {
            let d1 = (c * 2 + mi) * 4 + 1;
            let d3 = d1 + 2;
            if c > 0 {
                out.push_str("    add.u64 %rd12, %rd12, %rd_h4;\n");
            }
            let _ = writeln!(
                out,
                "    mul.rn.f32 %fg0, %fa{d1}, %fsc2; mul.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0;\n\
                 \x20   mov.f32 %fx0, 0.0; @%p6 ld.global.nc.f32 %fx0, [%rd12 +  0]; fma.rn.f32 %fs1, %ft0, %fx0, %fs1;\n\
                 \x20   mul.rn.f32 %fg1, %fa{d3}, %fsc2; mul.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1;\n\
                 \x20   mov.f32 %fx1, 0.0; @%p7 ld.global.nc.f32 %fx1, [%rd12 + 32]; fma.rn.f32 %fs3, %ft1, %fx1, %fs3;"
            );
        }
        let _ = writeln!(
            out,
            "    mul.rn.f32 %fs1, %fs1, 0.25; mul.rn.f32 %fs3, %fs3, 0.25;\n\
             \x20   mul.wide.u32 %rd14, %r40, %r11; add.u64 %rd14, %rd14, %rd13; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd3, %rd14;\n\
             \x20   @%p6 st.global.f32 [%rd14 +  0], %fs1; @%p7 st.global.f32 [%rd14 + 32], %fs3;\n\
             L_S8GHC_M_{mi}_DN:"
        );
    }
    out.push_str("L_S8GHC_EXIT:\n    ret;\n}\n\n");

    // ========================================================================
    // Part 3: sm120_nvfp4_hc_up_gate_mix_from_sk8_zstc_bm8_f32
    //         0-ULP fusion of sm120_hc_down_inj_sk8_reduce_post_f32 directly
    //         into sm120_nvfp4_hc_up_gate_mix_zstc_bm8_f32!
    //         Eliminates 81 kernel launches/token and ALL d_hc_down DRAM traffic
    //         across M=1..64 on sm_86, sm_89, sm_120, sm_121!
    // ========================================================================
    out.push_str(
        "// ============================================================================\n\
         // Part 3: sm120_nvfp4_hc_up_gate_mix_from_sk8_zstc_bm8_f32 (0-ULP fused)\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_hc_up_gate_mix_from_sk8_zstc_bm8_f32(\n\
             .param .u64 p_part,\n\
             .param .f32 p_scale2_dn,\n\
             .param .f32 p_inv_hc,\n\
             .param .u64 p_out_inj,\n\
             .param .u32 p_n_inj,\n\
             .param .u64 p_w_u8,\n\
             .param .u64 p_s_e4m3,\n\
             .param .f32 p_scale2_up,\n\
             .param .u64 p_xn,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_H,\n\
             .param .u32 p_hc_count\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_d[4096];\n\
             .shared .align 16 .b8 s_mix[1024];\n\
             .reg .pred %p<12>, %p_v, %p_inv;\n\
             .reg .b16  %hsa, %hs<2>;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1;\n\
             .reg .u32  %r<38>, %rw<4>, %rt<3>;\n\
             .reg .u64  %rd<26>, %rd_sd0;\n\
             .reg .f32  %fa<4>, %fx<4>, %ft<2>, %fsc2, %fsc2_dn, %finv, %fxv, %fd0, %fd1;\n\
             ld.param.u64 %rd0, [p_part];\n\
             ld.param.f32 %fsc2_dn, [p_scale2_dn];\n\
             ld.param.f32 %finv, [p_inv_hc];\n\
             ld.param.u64 %rd23, [p_out_inj];\n\
             ld.param.u32 %r13, [p_n_inj];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.f32 %fsc2, [p_scale2_up];\n\
             ld.param.u64 %rd3, [p_xn];\n\
             ld.param.u64 %rd4, [p_out];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_H];\n\
             ld.param.u32 %r12, [p_hc_count];\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_HCU19_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r0, %tid.x;\n\
             setp.gt.f32 %p_inv, %finv, 0.0;\n\
             // stride_cols = 256 + n_inj; stride_bytes = stride_cols * 32\n\
             add.u32 %r25, %r13, 256;\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 5;\n\
             // Cooperative sk8 reduce + silu + f16x2 pack into s_d[8][64 x 8B] with XOR swizzle slot^r\n\
             mul.lo.u32 %r14, %r6, %r25; add.u32 %r14, %r14, %r0; add.u32 %r14, %r14, %r0;\n\
             cvt.u64.u32 %rd5, %r14; shl.b64 %rd5, %rd5, 5; add.u64 %rd5, %rd0, %rd5;\n\
             shr.u32 %r15, %r0, 1; and.b32 %r16, %r0, 1; shl.b32 %r16, %r16, 2;\n\
             mov.u64 %rd6, s_d;\n",
    );
    for r in 0..8usize {
        let row_off = r * 512;
        let _ = writeln!(
            out,
            "    setp.lt.u32 %p1, {r}, %r24; mov.b32 %mb0, 0;\n\
             \x20   @!%p1 bra L_HCU19_SD_{r};\n\
             \x20   ld.global.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd5 +  0];\n\
             \x20   ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd5 + 16];\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3;\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fx0, %fx0, %fx2;\n\
             \x20   add.rn.f32 %fd0, %fa0, %fx0;\n\
             \x20   mul.rn.f32 %fd0, %fd0, %fsc2_dn;\n\
             \x20   @%p_inv mul.rn.f32 %fd0, %fd0, %finv;\n\
             \x20   @%p_inv mul.rn.f32 %ft0, %fd0, 0fBFB8AA3B;\n\
             \x20   @%p_inv ex2.approx.f32 %ft0, %ft0;\n\
             \x20   @%p_inv add.rn.f32 %ft0, %ft0, 1.0;\n\
             \x20   @%p_inv rcp.rn.f32 %ft0, %ft0;\n\
             \x20   @%p_inv mul.rn.f32 %fd0, %fd0, %ft0;\n\
             \x20   ld.global.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd5 + 32];\n\
             \x20   ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd5 + 48];\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3;\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fx0, %fx0, %fx2;\n\
             \x20   add.rn.f32 %fd1, %fa0, %fx0;\n\
             \x20   mul.rn.f32 %fd1, %fd1, %fsc2_dn;\n\
             \x20   @%p_inv mul.rn.f32 %fd1, %fd1, %finv;\n\
             \x20   @%p_inv mul.rn.f32 %ft1, %fd1, 0fBFB8AA3B;\n\
             \x20   @%p_inv ex2.approx.f32 %ft1, %ft1;\n\
             \x20   @%p_inv add.rn.f32 %ft1, %ft1, 1.0;\n\
             \x20   @%p_inv rcp.rn.f32 %ft1, %ft1;\n\
             \x20   @%p_inv mul.rn.f32 %fd1, %fd1, %ft1;\n\
             \x20   cvt.rn.f16x2.f32 %mb0, %fd1, %fd0;\n\
             \x20   add.u64 %rd5, %rd5, %rd24;\n\
             L_HCU19_SD_{r}:\n\
             \x20   xor.b32 %r17, %r15, {r}; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r16; add.u32 %r17, %r17, {row_off};\n\
             \x20   cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.b32 [%rd7], %mb0;"
        );
    }
    // CTA 0 threads 0..n_inj-1 also reduce & write d_out_inj (0-ULP identical to sk8_reduce_post!)
    out.push_str(
        "    mov.u32 %r14, %ctaid.x;\n\
             setp.eq.u32 %p5, %r14, 0; setp.lt.u32 %p6, %r0, %r13; and.pred %p5, %p5, %p6;\n\
             @!%p5 bra L_HCU19_NOINJ;\n\
             mul.lo.u32 %r14, %r6, %r25; add.u32 %r14, %r14, 256; add.u32 %r14, %r14, %r0;\n\
             cvt.u64.u32 %rd5, %r14; shl.b64 %rd5, %rd5, 5; add.u64 %rd5, %rd0, %rd5;\n\
             mul.lo.u32 %r14, %r6, %r13; add.u32 %r14, %r14, %r0;\n\
             cvt.u64.u32 %rd7, %r14; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd23, %rd7;\n\
             cvt.u64.u32 %rd25, %r13; shl.b64 %rd25, %rd25, 2;\n",
    );
    for r in 0..8usize {
        let _ = writeln!(
            out,
            "    setp.lt.u32 %p1, {r}, %r24; @!%p1 bra L_HCU19_NOINJ;\n\
             \x20   ld.global.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd5 +  0];\n\
             \x20   ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd5 + 16];\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3;\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fx0, %fx0, %fx2;\n\
             \x20   add.rn.f32 %fd0, %fa0, %fx0;\n\
             \x20   mul.rn.f32 %fd0, %fd0, %finv;\n\
             \x20   mul.rn.f32 %ft0, %fd0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             \x20   add.rn.f32 %fd0, %ft0, %ft0;\n\
             \x20   st.global.f32 [%rd7], %fd0;\n\
             \x20   add.u64 %rd5, %rd5, %rd24; add.u64 %rd7, %rd7, %rd25;"
        );
    }
    out.push_str(
        "L_HCU19_NOINJ:\n\
             bar.sync 0;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3; add.u32 %r7, %r5, %r3;\n\
             setp.lt.u32 %p_v, %r7, %r11;\n\
             mul.lo.u32 %r18, %r1, %r11; add.u32 %r18, %r18, %r7;\n\
             shl.b32 %r19, %r4, 4;\n\
             cvt.u64.u32 %rd8, %r18; shl.b64 %rd8, %rd8, 7; cvt.u64.u32 %rd9, %r19; add.u64 %rd8, %rd1, %rd8; add.u64 %rd8, %rd8, %rd9;\n\
             shl.b32 %r20, %r4, 1;\n\
             cvt.u64.u32 %rd10, %r18; shl.b64 %rd10, %rd10, 4; cvt.u64.u32 %rd9, %r20; add.u64 %rd10, %rd2, %rd10; add.u64 %rd10, %rd10, %rd9;\n\
             shl.b32 %r21, %r3, 9; cvt.u64.u32 %rd_sd0, %r21; add.u64 %rd_sd0, %rd6, %rd_sd0;\n\
             shl.b32 %r22, %r4, 3;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n",
    );
    for ch in 0..2usize {
        let w_off = ch * 64;
        let s_off = ch * 8;
        let sl_base = ch * 32;
        let _ = writeln!(
            out,
            "    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             \x20   @%p_v ld.global.nc.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd8 + {w_off}];\n\
             \x20   mov.b16 %hsa, 0;\n\
             \x20   @%p_v ld.global.nc.b16 %hsa, [%rd10 + {s_off}];\n\
             \x20   // @E4M3X2_F16X2 %hsa %sca\n\
             \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;"
        );
        for sub in 0..8usize {
            let w_idx = sub >> 1;
            let is_hi = (sub & 1) != 0;
            let wa = format!("%rw{w_idx}");
            let sca = if sub < 4 { "%sca0" } else { "%sca1" };
            let sl_c = sl_base + sub;
            if is_hi {
                let _ = writeln!(
                    out,
                    "    shr.u32 %r36, {wa}, 16;\n\
                     \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};"
                );
            }
            let _ = writeln!(
                out,
                "    add.u32 %r36, %r22, {sl_c}; xor.b32 %r36, %r36, %r3; shl.b32 %r36, %r36, 3;\n\
                 \x20   cvt.u64.u32 %rd12, %r36; add.u64 %rd12, %rd_sd0, %rd12;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd12];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
            );
        }
    }
    out.push_str(
        "    shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p2, %r28, %r24; and.pred %p2, %p2, %p_v;\n\
             shl.b32 %r25, %r11, 2;\n\
             mul.rn.f32 %fa0, %fa0, %fsc2;\n\
             mul.rn.f32 %ft0, %fa0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd14, %r29, %r25; cvt.u64.u32 %rd15, %r18; add.u64 %rd14, %rd14, %rd15;\n\
             shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd3, %rd14;\n\
             mov.f32 %fxv, 0.0; @%p2 ld.global.nc.f32 %fxv, [%rd14];\n\
             mul.rn.f32 %fa0, %ft0, %fxv;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; and.pred %p3, %p3, %p_v;\n\
             mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %ft1, %fa1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1;\n\
             cvt.u64.u32 %rd16, %r25; shl.b64 %rd16, %rd16, 2; add.u64 %rd14, %rd14, %rd16;\n\
             mov.f32 %fxv, 0.0; @%p3 ld.global.nc.f32 %fxv, [%rd14];\n\
             mul.rn.f32 %fa1, %ft1, %fxv;\n\
             mov.u64 %rd18, s_mix;\n\
             shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd19, %r26; add.u64 %rd19, %rd18, %rd19;\n\
             st.shared.v2.f32 [%rd19], {%fa0, %fa1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p4, %r1, 0; @%p4 bra L_HCU19_EXIT;\n\
             cvt.u64.u32 %rd20, %r27; add.u64 %rd20, %rd18, %rd20;\n\
             ld.shared.v2.f32 {%fa0, %fa1}, [%rd20 +   0];\n\
             ld.shared.v2.f32 {%fx0, %fx1}, [%rd20 + 256];\n\
             add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
             ld.shared.v2.f32 {%fx0, %fx1}, [%rd20 + 512];\n\
             ld.shared.v2.f32 {%fx2, %fx3}, [%rd20 + 768];\n\
             add.rn.f32 %fx0, %fx0, %fx2; add.rn.f32 %fx1, %fx1, %fx3;\n\
             add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
             mul.rn.f32 %fa0, %fa0, 0.25; mul.rn.f32 %fa1, %fa1, 0.25;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p2, %r28, %r24; @!%p2 bra L_HCU19_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd21, %r29, %r11; cvt.u64.u32 %rd22, %r7; add.u64 %rd21, %rd21, %rd22;\n\
             shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;\n\
             @%p_v st.global.f32 [%rd21], %fa0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_HCU19_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd21, %r29, %r11; cvt.u64.u32 %rd22, %r7; add.u64 %rd21, %rd21, %rd22;\n\
             shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;\n\
             @%p_v st.global.f32 [%rd21], %fa1;\n\
         L_HCU19_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    out
}

fn emit_unpack_8nib_to_2fp8x4(out: &mut String, w_reg: &str, scale_reg: &str, dst0: &str, dst1: &str) {
    for (half, dst) in [(0usize, dst0), (1usize, dst1)] {
        let shift = half * 16;
        if shift == 0 {
            let _ = writeln!(out, "    mov.u32 %r_b0, {w_reg};");
        } else {
            let _ = writeln!(out, "    shr.u32 %r_b0, {w_reg}, {shift};");
        }
        let _ = writeln!(
            out,
            "    and.b32 %r_t0, %r_b0, 7; shr.u32 %r_t1, %r_b0, 4; and.b32 %r_t1, %r_t1, 7;\n\
             \x20   shr.u32 %r_t2, %r_b0, 8; and.b32 %r_t2, %r_t2, 7; shr.u32 %r_t3, %r_b0, 12; and.b32 %r_t3, %r_t3, 7;\n\
             \x20   shl.b32 %r_t1, %r_t1, 4; or.b32 %r_hw, %r_t0, %r_t1;\n\
             \x20   shl.b32 %r_t2, %r_t2, 8; or.b32 %r_hw, %r_hw, %r_t2;\n\
             \x20   shl.b32 %r_t3, %r_t3, 12; or.b32 %r_hw, %r_hw, %r_t3;\n\
             \x20   prmt.b32 %r_hm, %rc_m0, %rc_m1, %r_hw;\n\
             \x20   and.b32 %r_t0, %r_hm, 0xff; cvt.rn.f32.u32 %fv0, %r_t0;\n\
             \x20   bfe.u32 %r_t1, %r_hm, 8, 8; cvt.rn.f32.u32 %fv1, %r_t1;\n\
             \x20   bfe.u32 %r_t2, %r_hm, 16, 8; cvt.rn.f32.u32 %fv2, %r_t2;\n\
             \x20   shr.u32 %r_t3, %r_hm, 24; cvt.rn.f32.u32 %fv3, %r_t3;\n\
             \x20   and.b32 %r_t0, %r_b0, 8; setp.ne.u32 %p3, %r_t0, 0; @%p3 neg.f32 %fv0, %fv0;\n\
             \x20   and.b32 %r_t1, %r_b0, 128; setp.ne.u32 %p3, %r_t1, 0; @%p3 neg.f32 %fv1, %fv1;\n\
             \x20   and.b32 %r_t2, %r_b0, 2048; setp.ne.u32 %p3, %r_t2, 0; @%p3 neg.f32 %fv2, %fv2;\n\
             \x20   and.b32 %r_t3, %r_b0, 32768; setp.ne.u32 %p3, %r_t3, 0; @%p3 neg.f32 %fv3, %fv3;\n\
             \x20   mul.rn.f32 %fv0, %fv0, {scale_reg}; mul.rn.f32 %fv1, %fv1, {scale_reg};\n\
             \x20   mul.rn.f32 %fv2, %fv2, {scale_reg}; mul.rn.f32 %fv3, %fv3, {scale_reg};\n\
             \x20   cvt.rn.satfinite.e4m3x2.f32 %hf0, %fv1, %fv0;\n\
             \x20   cvt.rn.satfinite.e4m3x2.f32 %hf1, %fv3, %fv2;\n\
             \x20   mov.b32 {dst}, {{%hf0, %hf1}};"
        );
    }
}

/// Part 4 (sm_89 / sm_120 / sm_121): Zero-Unpack, Zero-Spill Group-128 Hardware FP8 E4M3 Prefill Suite.
/// Every GEMM/SwiGLU/HC-up kernel fits in exactly 24 KiB SMEM (3-4 CTAs/SM) and 48 accumulator regs
/// (zero register spills!), runs full-rate `.f16.e4m3.e4m3.f16` MMA ([-16,+16] -> max |acc| <= 32,768 < 65,504),
/// and flushes once per K=128 in F32 FMA overlapped with double-buffered BK=64 `cp.async`.
fn build_part4_fp8_g128_prefill_ptx() -> String {
    let mut out = String::with_capacity(72_000);
    // Scale each g128 group to [-16.0, +16.0] so K=128 dot products satisfy |acc| <= 128*16*16 = 32,768 < 65,504
    // (mathematically zero FP16 overflow!) unlocking FULL 2.0x GeForce .f16.e4m3.e4m3.f16 Tensor Core rate!
    let inv_160_hex = format!("0f{:08X}", (1.0f32 / 16.0f32).to_bits());
    let f160_hex = format!("0f{:08X}", 16.0f32.to_bits());
    let ws_mul_hex = format!("0f{:08X}", (6.0f32 / 16.0f32).to_bits());
    let inv_half_mul_hex = format!("0f{:08X}", (16.0f32 / 12.0f32).to_bits());

    // 4a. sm89_f32_to_fp8_g128_f16_vec: single-pass g128 F32 -> FP8 E4M3 in [-16,+16] + F32 scale
    //     Grid: ceil(ng128 / 4), Block: 128 (32 threads/group, 4 floats/thread, 1-pass coalesced!)
    let _ = writeln!(
        out,
        "// ============================================================================\n\
         // Part 4a: sm89_f32_to_fp8_g128_f16_vec (single-pass g128 F32 -> FP8 [-16,+16])\n\
         // ============================================================================\n\
         .visible .entry sm89_f32_to_fp8_g128_f16_vec(\n\
             .param .u64 p_in,\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u32 p_ng128\n\
         )\n\
         {{\n\
             .reg .pred %p<4>;\n\
             .reg .b16 %he0, %he1;\n\
             .reg .u32 %r<10>, %ru0;\n\
             .reg .u64 %rd<10>;\n\
             .reg .f32 %f<10>;\n\
             ld.param.u64 %rd0, [p_in];\n\
             ld.param.u64 %rd1, [p_xq];\n\
             ld.param.u64 %rd2, [p_xs];\n\
             ld.param.u32 %r0, [p_ng128];\n\
             mov.u32 %r1, %tid.x; shr.u32 %r2, %r1, 5; and.b32 %r3, %r1, 31;\n\
             mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 2; add.u32 %r4, %r4, %r2;\n\
             setp.ge.u32 %p0, %r4, %r0; @%p0 bra L_F2FP8G128_EXIT;\n\
             shl.b32 %r5, %r3, 2;\n\
             cvt.u64.u32 %rd3, %r4; shl.b64 %rd3, %rd3, 7;\n\
             cvt.u64.u32 %rd4, %r5; add.u64 %rd3, %rd3, %rd4;\n\
             shl.b64 %rd5, %rd3, 2; add.u64 %rd5, %rd0, %rd5;\n\
             ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd5];\n\
             abs.f32 %f4, %f0;\n\
             abs.f32 %f5, %f1; max.f32 %f4, %f4, %f5;\n\
             abs.f32 %f5, %f2; max.f32 %f4, %f4, %f5;\n\
             abs.f32 %f5, %f3; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             setp.gt.f32 %p1, %f4, 0.0;\n\
             mov.f32 %f8, 0.0; mov.f32 %f9, 0.0;\n\
             @%p1 mul.rn.f32 %f8, %f4, {inv_160_hex};\n\
             @%p1 rcp.approx.f32 %f9, %f4;\n\
             mul.rn.f32 %f9, %f9, {f160_hex};\n\
             setp.eq.u32 %p2, %r3, 0;\n\
             @!%p2 bra L_F2FP8G128_ST;\n\
             cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n\
             st.global.f32 [%rd6], %f8;\n\
         L_F2FP8G128_ST:\n\
             mul.rn.f32 %f0, %f0, %f9; mul.rn.f32 %f1, %f1, %f9;\n\
             mul.rn.f32 %f2, %f2, %f9; mul.rn.f32 %f3, %f3, %f9;\n\
             cvt.rn.satfinite.e4m3x2.f32 %he0, %f1, %f0;\n\
             cvt.rn.satfinite.e4m3x2.f32 %he1, %f3, %f2;\n\
             mov.b32 %ru0, {{%he0, %he1}};\n\
             add.u64 %rd7, %rd1, %rd3;\n\
             st.global.u32 [%rd7], %ru0;\n\
         L_F2FP8G128_EXIT:\n\
             ret;\n\
         }}\n"
    );

    // 4b. sm89_nvfp4_unpack_to_fp8_g128_f16_vec: single-pass g128 NVFP4 -> FP8 [-16,+16] + F32 scale
    //     Grid: ceil(ng128 / 32), Block: 128 (4 threads/group, 32 weights/thread, 1-pass coalesced!)
    let _ = writeln!(
        out,
        "// ============================================================================\n\
         // Part 4b: sm89_nvfp4_unpack_to_fp8_g128_f16_vec (single-pass g128 NVFP4 -> FP8)\n\
         // ============================================================================\n\
         .visible .entry sm89_nvfp4_unpack_to_fp8_g128_f16_vec(\n\
             .param .u64 p_w_u8,\n\
             .param .u64 p_s_e4m3,\n\
             .param .u64 p_w_fp8,\n\
             .param .u64 p_ws_f32,\n\
             .param .u32 p_ng128\n\
         )\n\
         {{\n\
             .reg .pred %p<4>;\n\
             .reg .b16 %he0, %he1, %hf0, %hf1;\n\
             .reg .b32 %hw0, %r_b0;\n\
             .reg .u32 %r<10>, %rc_m0, %rc_m1, %r_hw, %r_hm, %r_t<4>, %rw<4>, %ro<8>;\n\
             .reg .u64 %rd<12>;\n\
             .reg .f32 %fmx, %fs0, %fs1, %ft, %finv, %fws, %fsc0, %fsc1, %fv<4>;\n\
             mov.u32 %rc_m0, 0x03020100; mov.u32 %rc_m1, 0x0C080604;\n\
             ld.param.u64 %rd0, [p_w_u8];\n\
             ld.param.u64 %rd1, [p_s_e4m3];\n\
             ld.param.u64 %rd2, [p_w_fp8];\n\
             ld.param.u64 %rd3, [p_ws_f32];\n\
             ld.param.u32 %r0, [p_ng128];\n\
             mov.u32 %r1, %tid.x; shr.u32 %r2, %r1, 2; and.b32 %r3, %r1, 3;\n\
             mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 5; add.u32 %r4, %r4, %r2;\n\
             setp.ge.u32 %p0, %r4, %r0; @%p0 bra L_UNPFP8G128_EXIT;\n\
             cvt.u64.u32 %rd4, %r4; shl.b64 %rd5, %rd4, 3;\n\
             shl.b32 %r5, %r3, 1; cvt.u64.u32 %rd6, %r5; add.u64 %rd6, %rd5, %rd6; add.u64 %rd6, %rd1, %rd6;\n\
             ld.global.nc.u16 %he0, [%rd6];\n\
             cvt.rn.f16x2.e4m3x2 %hw0, %he0;\n\
             mov.b32 {{%he0, %he1}}, %hw0;\n\
             cvt.f32.f16 %fs0, %he0; cvt.f32.f16 %fs1, %he1;\n\
             abs.f32 %fmx, %fs0; abs.f32 %ft, %fs1; max.f32 %fmx, %fmx, %ft;\n\
             shfl.sync.bfly.b32 %ft, %fmx, 2, 0x1f, 0xffffffff; max.f32 %fmx, %fmx, %ft;\n\
             shfl.sync.bfly.b32 %ft, %fmx, 1, 0x1f, 0xffffffff; max.f32 %fmx, %fmx, %ft;\n\
             setp.gt.f32 %p1, %fmx, 0.0;\n\
             mov.f32 %fws, 0.0; mov.f32 %finv, 0.0;\n\
             @%p1 mul.rn.f32 %fws, %fmx, {ws_mul_hex};\n\
             @%p1 rcp.approx.f32 %finv, %fmx;\n\
             mul.rn.f32 %finv, %finv, {inv_half_mul_hex};\n\
             setp.eq.u32 %p2, %r3, 0;\n\
             @!%p2 bra L_UNPFP8G128_W;\n\
             shl.b64 %rd7, %rd4, 2; add.u64 %rd7, %rd3, %rd7;\n\
             st.global.f32 [%rd7], %fws;\n\
         L_UNPFP8G128_W:\n\
             mul.rn.f32 %fsc0, %fs0, %finv; mul.rn.f32 %fsc1, %fs1, %finv;\n\
             shl.b64 %rd8, %rd4, 6; shl.b32 %r5, %r3, 4; cvt.u64.u32 %rd9, %r5;\n\
             add.u64 %rd8, %rd8, %rd9; add.u64 %rd8, %rd0, %rd8;\n\
             ld.global.nc.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd8];"
    );
    emit_unpack_8nib_to_2fp8x4(&mut out, "%rw0", "%fsc0", "%ro0", "%ro1");
    emit_unpack_8nib_to_2fp8x4(&mut out, "%rw1", "%fsc0", "%ro2", "%ro3");
    emit_unpack_8nib_to_2fp8x4(&mut out, "%rw2", "%fsc1", "%ro4", "%ro5");
    emit_unpack_8nib_to_2fp8x4(&mut out, "%rw3", "%fsc1", "%ro6", "%ro7");
    out.push_str(
        "    shl.b64 %rd10, %rd4, 7; shl.b32 %r5, %r3, 5; cvt.u64.u32 %rd11, %r5;\n\
             add.u64 %rd10, %rd10, %rd11; add.u64 %rd10, %rd2, %rd10;\n\
             st.global.v4.u32 [%rd10 +  0], {%ro0, %ro1, %ro2, %ro3};\n\
             st.global.v4.u32 [%rd10 + 16], {%ro4, %ro5, %ro6, %ro7};\n\
         L_UNPFP8G128_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    // Helper for 128M x 64N x BK=64 cp.async (2 rows X + 1 row W per thread = 24 KiB SMEM!)
    let emit_cp_128m64n = |out: &mut String, k64_reg: &str, stgx: &str, stgw: &str| {
        let _ = writeln!(
            out,
            "    shl.b32 %r40, {k64_reg}, 6; cvt.u64.u32 %rd12, %r40;\n\
             \x20   add.u64 %rd13, %rd6, %rd12; add.u32 %r42, %r_sx_st, {stgx};\n\
             \x20   cp.async.cg.shared.global [%r42 +    0], [%rd13], 16, %r_szx0;\n\
             \x20   add.u64 %rd13, %rd13, %rd_x64;\n\
             \x20   cp.async.cg.shared.global [%r42 + 4096], [%rd13], 16, %r_szx1;\n\
             \x20   add.u64 %rd13, %rd7, %rd12; add.u32 %r42, %r_sw_st, {stgw};\n\
             \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
             \x20   cp.async.commit_group;"
        );
    };

    // 4c. sm89_fp8_g128_gemm_128m64n_k64_2s_f32 (24 KiB SMEM, 48 acc regs, ZERO spill, g128 flush!)
    out.push_str(
        "// ============================================================================\n\
         // Part 4c: sm89_fp8_g128_gemm_128m64n_k64_2s_f32 (24 KiB SMEM, 0-spill, g128)\n\
         // ============================================================================\n\
         .visible .entry sm89_fp8_g128_gemm_128m64n_k64_2s_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_wq,\n\
             .param .u64 p_ws,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_out,\n\
             .param .u64 p_accum_scale,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K,\n\
             .param .u32 p_out_stride\n\
         )\n\
         {\n\
             .shared .align 64 .b8 s_x[16384];\n\
             .shared .align 64 .b8 s_w[8192];\n\
             .reg .pred %p<14>;\n\
             .reg .u32 %r<48>, %r_szx<2>, %r_szw, %r_mb, %r_nb, %r_k64;\n\
             .reg .u32 %r_sx_st, %r_sw_st, %r_sx_rd0, %r_sx_rd1, %r_sw_rd0, %r_sw_rd1;\n\
             .reg .u32 %r_cur_x0, %r_cur_x1, %r_cur_w0, %r_cur_w1, %r_stgx, %r_stgx_n, %r_stgw, %r_stgw_n;\n\
             .reg .u64 %rd<16>, %rd_x64;\n\
             .reg .f32 %fa<32>, %fsc2, %fws<4>, %fxs<8>, %fd<4>, %fx<4>;\n\
             .reg .b16 %he0, %he1;\n\
             .reg .b32 %ma<4>, %mb<8>, %hd<16>, %hz0;\n\
             mov.b32 %hz0, 0;\n\
             ld.param.u64 %rd0, [p_xq];\n\
             ld.param.u64 %rd5, [p_xs];\n\
             ld.param.u64 %rd1, [p_wq];\n\
             ld.param.u64 %rd2, [p_ws];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K]; ld.param.u32 %r13, [p_out_stride];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shr.u32 %r34, %r1, 2; and.b32 %r35, %r1, 3;\n\
             mov.u32 %r36, %nctaid.x; mov.u32 %r37, %nctaid.y;\n\
             mov.u32 %r38, %ctaid.y; mul.lo.u32 %r38, %r38, %r36; mov.u32 %r39, %ctaid.x; add.u32 %r38, %r38, %r39;\n\
             shl.b32 %r39, %r37, 3;\n\
             div.u32 %r40, %r38, %r39;\n\
             mul.lo.u32 %r41, %r40, %r39; sub.u32 %r42, %r38, %r41;\n\
             shl.b32 %r43, %r40, 3;\n\
             sub.u32 %r44, %r36, %r43; min.u32 %r44, %r44, 8;\n\
             rem.u32 %r46, %r42, %r44; add.u32 %r6, %r43, %r46; shl.b32 %r6, %r6, 7;\n\
             div.u32 %r5, %r42, %r44; shl.b32 %r5, %r5, 6;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_FP8G_EXIT;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_FP8G_EXIT;\n\
             shr.u32 %r14, %r0, 2; and.b32 %r15, %r0, 3;\n\
             shl.b32 %r17, %r12, 6; cvt.u64.u32 %rd_x64, %r17;\n\
             shr.u32 %r20, %r14, 1; and.b32 %r20, %r20, 3; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 6; add.u32 %r20, %r20, %r21;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             mov.u32 %r22, s_w; add.u32 %r_sw_st, %r22, %r20;\n\
             add.u32 %r18, %r6, %r14;\n\
             setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx0, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 64; setp.lt.u32 %p1, %r21, %r10; selp.u32 %r_szx1, 16, 0, %p1;\n\
             sub.u32 %r25, %r10, 1; min.u32 %r18, %r18, %r25;\n\
             mul.wide.u32 %rd6, %r18, %r12; shl.b32 %r19, %r15, 4; cvt.u64.u32 %rd10, %r19;\n\
             add.u64 %rd6, %rd6, %rd10; add.u64 %rd6, %rd0, %rd6;\n\
             add.u32 %r18, %r5, %r14;\n\
             setp.lt.u32 %p1, %r18, %r11; selp.u32 %r_szw, 16, 0, %p1;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r18, %r18, %r25;\n\
             mul.wide.u32 %rd7, %r18, %r12; add.u64 %rd7, %rd7, %rd10; add.u64 %rd7, %rd1, %rd7;\n\
             shr.u32 %r26, %r2, 3; and.b32 %r27, %r2, 7;\n\
             and.b32 %r28, %r26, 1; shl.b32 %r28, %r28, 3; add.u32 %r28, %r28, %r27;\n\
             shr.u32 %r29, %r26, 1; shr.u32 %r30, %r28, 1; and.b32 %r30, %r30, 3;\n\
             shl.b32 %r31, %r34, 5; add.u32 %r31, %r31, %r28; shl.b32 %r31, %r31, 6;\n\
             xor.b32 %r32, %r29, %r30; shl.b32 %r32, %r32, 4;\n\
             mov.u32 %r22, s_w; add.u32 %r_sw_rd0, %r22, %r31; add.u32 %r_sw_rd0, %r_sw_rd0, %r32;\n\
             xor.b32 %r33, %r29, 2; xor.b32 %r33, %r33, %r30; shl.b32 %r33, %r33, 4;\n\
             add.u32 %r_sw_rd1, %r22, %r31; add.u32 %r_sw_rd1, %r_sw_rd1, %r33;\n\
             and.b32 %r28, %r26, 2; shl.b32 %r28, %r28, 2; add.u32 %r28, %r28, %r27;\n\
             and.b32 %r29, %r26, 1; shr.u32 %r30, %r28, 1; and.b32 %r30, %r30, 3;\n\
             shl.b32 %r31, %r35, 5; add.u32 %r31, %r31, %r28; shl.b32 %r31, %r31, 6;\n\
             xor.b32 %r32, %r29, %r30; shl.b32 %r32, %r32, 4;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_rd0, %r22, %r31; add.u32 %r_sx_rd0, %r_sx_rd0, %r32;\n\
             xor.b32 %r33, %r29, 2; xor.b32 %r33, %r33, %r30; shl.b32 %r33, %r33, 4;\n\
             add.u32 %r_sx_rd1, %r22, %r31; add.u32 %r_sx_rd1, %r_sx_rd1, %r33;\n\
             shl.b32 %r_mb, %r35, 5; add.u32 %r_mb, %r6, %r_mb; shl.b32 %r36, %r4, 1; add.u32 %r_mb, %r_mb, %r36;\n\
             shl.b32 %r_nb, %r34, 5; add.u32 %r_nb, %r5, %r_nb; add.u32 %r_nb, %r_nb, %r3;\n",
    );
    for i in 0..32usize {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str(
        "    shr.u32 %r31, %r12, 7;\n\
             mov.u32 %r30, 0;\n\
             mov.u32 %r_k64, 0;\n\
             mov.u32 %r_stgx, 0; mov.u32 %r_stgw, 0;\n",
    );
    emit_cp_128m64n(&mut out, "%r_k64", "%r_stgx", "%r_stgw");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_FP8G_KL:\n\
             // Half 0 (even K=64): prefetch odd K=64, compute kh=0..1\n\
             shl.b32 %r_k64, %r30, 1; add.u32 %r_k64, %r_k64, 1;\n\
             xor.b32 %r_stgx_n, %r_stgx, 8192;\n\
             xor.b32 %r_stgw_n, %r_stgw, 4096;\n",
    );
    emit_cp_128m64n(&mut out, "%r_k64", "%r_stgx_n", "%r_stgw_n");
    out.push_str(
        "    add.u32 %r_cur_w0, %r_sw_rd0, %r_stgw; add.u32 %r_cur_w1, %r_sw_rd1, %r_stgw;\n\
             add.u32 %r_cur_x0, %r_sx_rd0, %r_stgx; add.u32 %r_cur_x1, %r_sx_rd1, %r_stgx;\n",
    );
    for (kh, (w_ptr, x_ptr)) in [("%r_cur_w0", "%r_cur_x0"), ("%r_cur_w1", "%r_cur_x1")].iter().enumerate() {
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0, %mb1, %mb2, %mb3}}, [{x_ptr} +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb4, %mb5, %mb6, %mb7}}, [{x_ptr} + 1024];"
        );
        for ni in 0..2usize {
            let w_off = ni * 1024;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%ma0, %ma1, %ma2, %ma3}}, [{w_ptr} + {w_off}];"
            );
            for mi in 0..4usize {
                let h0 = (ni * 4 + mi) * 2;
                let h1 = h0 + 1;
                let (b0, b1) = (mi * 2, mi * 2 + 1);
                if kh == 0 {
                    let _ = writeln!(
                        out,
                        "    mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {{%hd{h0}, %hd{h1}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb{b0}, %mb{b1}}}, {{%hz0, %hz0}};"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "    mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {{%hd{h0}, %hd{h1}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb{b0}, %mb{b1}}}, {{%hd{h0}, %hd{h1}}};"
                    );
                }
            }
        }
    }
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r_stgx, %r_stgx_n; mov.u32 %r_stgw, %r_stgw_n;\n\
             // Half 1 (odd K=64): prefetch next k128's even K=64, compute kh=2..3, flush g128!\n\
             add.u32 %r32, %r30, 1;\n\
             setp.lt.u32 %p12, %r32, %r31;\n\
             xor.b32 %r_stgx_n, %r_stgx, 8192;\n\
             xor.b32 %r_stgw_n, %r_stgw, 4096;\n\
             @!%p12 bra L_FP8G_NOCP;\n\
             shl.b32 %r_k64, %r32, 1;\n",
    );
    emit_cp_128m64n(&mut out, "%r_k64", "%r_stgx_n", "%r_stgw_n");
    out.push_str(
        "L_FP8G_NOCP:\n\
             add.u32 %r_cur_w0, %r_sw_rd0, %r_stgw; add.u32 %r_cur_w1, %r_sw_rd1, %r_stgw;\n\
             add.u32 %r_cur_x0, %r_sx_rd0, %r_stgx; add.u32 %r_cur_x1, %r_sx_rd1, %r_stgx;\n",
    );
    for (w_ptr, x_ptr) in [("%r_cur_w0", "%r_cur_x0"), ("%r_cur_w1", "%r_cur_x1")] {
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0, %mb1, %mb2, %mb3}}, [{x_ptr} +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb4, %mb5, %mb6, %mb7}}, [{x_ptr} + 1024];"
        );
        for ni in 0..2usize {
            let w_off = ni * 1024;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%ma0, %ma1, %ma2, %ma3}}, [{w_ptr} + {w_off}];"
            );
            for mi in 0..4usize {
                let h0 = (ni * 4 + mi) * 2;
                let h1 = h0 + 1;
                let (b0, b1) = (mi * 2, mi * 2 + 1);
                let _ = writeln!(
                    out,
                    "    mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {{%hd{h0}, %hd{h1}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb{b0}, %mb{b1}}}, {{%hd{h0}, %hd{h1}}};"
                );
            }
        }
    }
    // Flush ONCE per K=128 (overlapped with next K=64 cp.async!): 4 ws + 8 xs + 32 FMAs!
    for ni in 0..2usize {
        let off = ni * 16;
        let (w0, w1) = (ni * 2, ni * 2 + 1);
        let _ = writeln!(
            out,
            "    add.u32 %r38, %r_nb, {off}; add.u32 %r39, %r38, 8;\n\
             \x20   setp.lt.u32 %p6, %r38, %r11; setp.lt.u32 %p7, %r39, %r11;\n\
             \x20   mov.f32 %fws{w0}, 0.0; mov.f32 %fws{w1}, 0.0;\n\
             \x20   mad.lo.u32 %r40, %r38, %r31, %r30; cvt.u64.u32 %rd12, %r40; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd2, %rd12;\n\
             \x20   @%p6 ld.global.nc.f32 %fws{w0}, [%rd12];\n\
             \x20   mad.lo.u32 %r41, %r39, %r31, %r30; cvt.u64.u32 %rd12, %r41; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd2, %rd12;\n\
             \x20   @%p7 ld.global.nc.f32 %fws{w1}, [%rd12];"
        );
    }
    for mi in 0..4usize {
        let off = mi * 8;
        let (x0, x1) = (mi * 2, mi * 2 + 1);
        let _ = writeln!(
            out,
            "    add.u32 %r38, %r_mb, {off}; add.u32 %r39, %r38, 1;\n\
             \x20   setp.lt.u32 %p8, %r38, %r10; setp.lt.u32 %p9, %r39, %r10;\n\
             \x20   mov.f32 %fxs{x0}, 0.0; mov.f32 %fxs{x1}, 0.0;\n\
             \x20   mad.lo.u32 %r40, %r38, %r31, %r30; cvt.u64.u32 %rd12, %r40; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd5, %rd12;\n\
             \x20   @%p8 ld.global.nc.f32 %fxs{x0}, [%rd12];\n\
             \x20   mad.lo.u32 %r41, %r39, %r31, %r30; cvt.u64.u32 %rd12, %r41; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd5, %rd12;\n\
             \x20   @%p9 ld.global.nc.f32 %fxs{x1}, [%rd12];"
        );
    }
    for ni in 0..2usize {
        let (w0, w1) = (ni * 2, ni * 2 + 1);
        for mi in 0..4usize {
            let (x0, x1) = (mi * 2, mi * 2 + 1);
            let t = ni * 4 + mi;
            let (h0, h1) = (t * 2, t * 2 + 1);
            let d0 = t * 4;
            let (d1, d2, d3) = (d0 + 1, d0 + 2, d0 + 3);
            let _ = writeln!(
                out,
                "    mov.b32 {{%he0, %he1}}, %hd{h0}; cvt.f32.f16 %fd0, %he0; cvt.f32.f16 %fd1, %he1;\n\
                 \x20   mul.rn.f32 %fx0, %fws{w0}, %fxs{x0}; fma.rn.f32 %fa{d0}, %fd0, %fx0, %fa{d0};\n\
                 \x20   mul.rn.f32 %fx1, %fws{w0}, %fxs{x1}; fma.rn.f32 %fa{d1}, %fd1, %fx1, %fa{d1};\n\
                 \x20   mov.b32 {{%he0, %he1}}, %hd{h1}; cvt.f32.f16 %fd2, %he0; cvt.f32.f16 %fd3, %he1;\n\
                 \x20   mul.rn.f32 %fx2, %fws{w1}, %fxs{x0}; fma.rn.f32 %fa{d2}, %fd2, %fx2, %fa{d2};\n\
                 \x20   mul.rn.f32 %fx3, %fws{w1}, %fxs{x1}; fma.rn.f32 %fa{d3}, %fd3, %fx3, %fa{d3};"
            );
        }
    }
    out.push_str(
        "    @!%p12 bra L_FP8G_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             mov.u32 %r_stgx, %r_stgx_n; mov.u32 %r_stgw, %r_stgw_n;\n\
             bra L_FP8G_KL;\n\
         L_FP8G_EPI:\n\
             setp.ne.u64 %p5, %rd4, 0;\n",
    );
    for ni in 0..2usize {
        let n_off = ni * 16;
        let _ = writeln!(
            out,
            "    add.u32 %r38, %r_nb, {n_off}; add.u32 %r39, %r38, 8;\n\
             \x20   setp.lt.u32 %p6, %r38, %r11; setp.lt.u32 %p7, %r39, %r11;"
        );
        for mi in 0..4usize {
            let m_off = mi * 8;
            let d0 = (ni * 4 + mi) * 4;
            let (d1, d2, d3) = (d0 + 1, d0 + 2, d0 + 3);
            let _ = writeln!(
                out,
                "    mul.rn.f32 %fd0, %fa{d0}, %fsc2; mul.rn.f32 %fd1, %fa{d1}, %fsc2;\n\
                 \x20   mul.rn.f32 %fd2, %fa{d2}, %fsc2; mul.rn.f32 %fd3, %fa{d3}, %fsc2;\n\
                 \x20   add.u32 %r40, %r_mb, {m_off};\n\
                 \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_FP8G_W_{ni}_{mi}_DN;\n\
                 \x20   mul.wide.u32 %rd12, %r40, %r13; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
                 \x20   @!%p5 bra L_FP8G_S0_{ni}_{mi};\n\
                 \x20   cvt.u64.u32 %rd14, %r40; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd4, %rd14; ld.global.nc.f32 %fx0, [%rd14];\n\
                 \x20   @%p6 ld.global.f32 %fx1, [%rd12 +  0]; @%p6 fma.rn.f32 %fd0, %fd0, %fx0, %fx1;\n\
                 \x20   @%p7 ld.global.f32 %fx2, [%rd12 + 32]; @%p7 fma.rn.f32 %fd2, %fd2, %fx0, %fx2;\n\
                 L_FP8G_S0_{ni}_{mi}:\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fd0; @%p7 st.global.f32 [%rd12 + 32], %fd2;\n\
                 \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_FP8G_W_{ni}_{mi}_DN;\n\
                 \x20   mul.wide.u32 %rd12, %r40, %r13; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
                 \x20   @!%p5 bra L_FP8G_S1_{ni}_{mi};\n\
                 \x20   cvt.u64.u32 %rd14, %r40; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd4, %rd14; ld.global.nc.f32 %fx0, [%rd14];\n\
                 \x20   @%p6 ld.global.f32 %fx1, [%rd12 +  0]; @%p6 fma.rn.f32 %fd1, %fd1, %fx0, %fx1;\n\
                 \x20   @%p7 ld.global.f32 %fx2, [%rd12 + 32]; @%p7 fma.rn.f32 %fd3, %fd3, %fx0, %fx2;\n\
                 L_FP8G_S1_{ni}_{mi}:\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fd1; @%p7 st.global.f32 [%rd12 + 32], %fd3;\n\
                 L_FP8G_W_{ni}_{mi}_DN:"
            );
        }
    }
    out.push_str("L_FP8G_EXIT:\n    ret;\n}\n\n");

    // Helper for 64M x 64I x BK=64 SwiGLU cp.async (3 cp.async/thread = 24 KiB SMEM!)
    let emit_cp_sw64 = |out: &mut String, k64_reg: &str, stg: &str| {
        let _ = writeln!(
            out,
            "    shl.b32 %r40, {k64_reg}, 6; cvt.u64.u32 %rd12, %r40;\n\
             \x20   add.u64 %rd13, %rd6, %rd12; add.u32 %r42, %r_sx_st, {stg};\n\
             \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szx;\n\
             \x20   add.u64 %rd13, %rd7, %rd12; add.u32 %r42, %r_swg_st, {stg};\n\
             \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
             \x20   add.u64 %rd13, %rd8, %rd12; add.u32 %r42, %r_swu_st, {stg};\n\
             \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
             \x20   cp.async.commit_group;"
        );
    };

    // 4d. sm89_fp8_g128_swiglu_gu_64x64_k64_2s_f32 (64 M x 64 I, 24 KiB SMEM, 48 acc regs, g128!)
    out.push_str(
        "// ============================================================================\n\
         // Part 4d: sm89_fp8_g128_swiglu_gu_64x64_k64_2s_f32 (24 KiB SMEM, 0-spill)\n\
         // ============================================================================\n\
         .visible .entry sm89_fp8_g128_swiglu_gu_64x64_k64_2s_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_wg, .param .u64 p_wgs, .param .f32 p_s2g,\n\
             .param .u64 p_wu, .param .u64 p_wus, .param .f32 p_s2u,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_I,\n\
             .param .u32 p_K,\n\
             .param .u32 p_out_stride\n\
         )\n\
         {\n\
             .shared .align 64 .b8 s_x[8192];\n\
             .shared .align 64 .b8 s_wg[8192];\n\
             .shared .align 64 .b8 s_wu[8192];\n\
             .reg .pred %p<14>;\n\
             .reg .u32 %r<48>, %r_szx, %r_szw, %r_mb, %r_nb, %r_k64;\n\
             .reg .u32 %r_sx_st, %r_swg_st, %r_swu_st, %r_sx_rd0, %r_sx_rd1, %r_swg_rd0, %r_swg_rd1, %r_swu_rd0, %r_swu_rd1;\n\
             .reg .u32 %r_cur_x0, %r_cur_x1, %r_cur_wg0, %r_cur_wg1, %r_cur_wu0, %r_cur_wu1, %r_stg, %r_stg_n;\n\
             .reg .u64 %rd<16>;\n\
             .reg .f32 %fg<16>, %fu<16>, %fs2g, %fs2u, %fwg<4>, %fwu<4>, %fxs<4>, %fd<4>, %fx<4>;\n\
             .reg .b16 %he0, %he1;\n\
             .reg .b32 %ma<4>, %mb<4>, %hdg<8>, %hdu<8>, %hz0;\n\
             mov.b32 %hz0, 0;\n\
             ld.param.u64 %rd0, [p_xq];\n\
             ld.param.u64 %rd5, [p_xs];\n\
             ld.param.u64 %rd1, [p_wg]; ld.param.u64 %rd9, [p_wgs]; ld.param.f32 %fs2g, [p_s2g];\n\
             ld.param.u64 %rd2, [p_wu]; ld.param.u64 %rd10, [p_wus]; ld.param.f32 %fs2u, [p_s2u];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K]; ld.param.u32 %r13, [p_out_stride];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shr.u32 %r34, %r1, 2; and.b32 %r35, %r1, 3;\n\
             mov.u32 %r36, %nctaid.x; mov.u32 %r37, %nctaid.y;\n\
             mov.u32 %r38, %ctaid.y; mul.lo.u32 %r38, %r38, %r36; mov.u32 %r39, %ctaid.x; add.u32 %r38, %r38, %r39;\n\
             shl.b32 %r39, %r37, 3;\n\
             div.u32 %r40, %r38, %r39;\n\
             mul.lo.u32 %r41, %r40, %r39; sub.u32 %r42, %r38, %r41;\n\
             shl.b32 %r43, %r40, 3;\n\
             sub.u32 %r44, %r36, %r43; min.u32 %r44, %r44, 8;\n\
             rem.u32 %r46, %r42, %r44; add.u32 %r6, %r43, %r46; shl.b32 %r6, %r6, 6;\n\
             div.u32 %r5, %r42, %r44; shl.b32 %r5, %r5, 6;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_FP8SWG_EXIT;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_FP8SWG_EXIT;\n\
             shr.u32 %r14, %r0, 2; and.b32 %r15, %r0, 3;\n\
             shr.u32 %r20, %r14, 1; and.b32 %r20, %r20, 3; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 6; add.u32 %r20, %r20, %r21;\n\
             mov.u32 %r22, s_x;  add.u32 %r_sx_st,  %r22, %r20;\n\
             mov.u32 %r22, s_wg; add.u32 %r_swg_st, %r22, %r20;\n\
             mov.u32 %r22, s_wu; add.u32 %r_swu_st, %r22, %r20;\n\
             add.u32 %r18, %r6, %r14;\n\
             setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx, 16, 0, %p1;\n\
             sub.u32 %r25, %r10, 1; min.u32 %r18, %r18, %r25;\n\
             mul.wide.u32 %rd6, %r18, %r12; shl.b32 %r19, %r15, 4; cvt.u64.u32 %rd11, %r19;\n\
             add.u64 %rd6, %rd6, %rd11; add.u64 %rd6, %rd0, %rd6;\n\
             add.u32 %r18, %r5, %r14;\n\
             setp.lt.u32 %p1, %r18, %r11; selp.u32 %r_szw, 16, 0, %p1;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r18, %r18, %r25;\n\
             mul.wide.u32 %rd7, %r18, %r12; add.u64 %rd7, %rd7, %rd11;\n\
             add.u64 %rd8, %rd2, %rd7; add.u64 %rd7, %rd1, %rd7;\n\
             shr.u32 %r26, %r2, 3; and.b32 %r27, %r2, 7;\n\
             and.b32 %r28, %r26, 1; shl.b32 %r28, %r28, 3; add.u32 %r28, %r28, %r27;\n\
             shr.u32 %r29, %r26, 1; shr.u32 %r30, %r28, 1; and.b32 %r30, %r30, 3;\n\
             shl.b32 %r31, %r34, 5; add.u32 %r31, %r31, %r28; shl.b32 %r31, %r31, 6;\n\
             xor.b32 %r32, %r29, %r30; shl.b32 %r32, %r32, 4;\n\
             xor.b32 %r33, %r29, 2; xor.b32 %r33, %r33, %r30; shl.b32 %r33, %r33, 4;\n\
             mov.u32 %r22, s_wg; add.u32 %r_swg_rd0, %r22, %r31; add.u32 %r_swg_rd0, %r_swg_rd0, %r32;\n\
             add.u32 %r_swg_rd1, %r22, %r31; add.u32 %r_swg_rd1, %r_swg_rd1, %r33;\n\
             mov.u32 %r22, s_wu; add.u32 %r_swu_rd0, %r22, %r31; add.u32 %r_swu_rd0, %r_swu_rd0, %r32;\n\
             add.u32 %r_swu_rd1, %r22, %r31; add.u32 %r_swu_rd1, %r_swu_rd1, %r33;\n\
             and.b32 %r28, %r26, 2; shl.b32 %r28, %r28, 2; add.u32 %r28, %r28, %r27;\n\
             and.b32 %r29, %r26, 1; shr.u32 %r30, %r28, 1; and.b32 %r30, %r30, 3;\n\
             shl.b32 %r31, %r35, 4; add.u32 %r31, %r31, %r28; shl.b32 %r31, %r31, 6;\n\
             xor.b32 %r32, %r29, %r30; shl.b32 %r32, %r32, 4;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_rd0, %r22, %r31; add.u32 %r_sx_rd0, %r_sx_rd0, %r32;\n\
             xor.b32 %r33, %r29, 2; xor.b32 %r33, %r33, %r30; shl.b32 %r33, %r33, 4;\n\
             add.u32 %r_sx_rd1, %r22, %r31; add.u32 %r_sx_rd1, %r_sx_rd1, %r33;\n\
             shl.b32 %r_mb, %r35, 4; add.u32 %r_mb, %r6, %r_mb; shl.b32 %r36, %r4, 1; add.u32 %r_mb, %r_mb, %r36;\n\
             shl.b32 %r_nb, %r34, 5; add.u32 %r_nb, %r5, %r_nb; add.u32 %r_nb, %r_nb, %r3;\n",
    );
    for i in 0..16usize {
        let _ = writeln!(out, "    mov.f32 %fg{i}, 0.0; mov.f32 %fu{i}, 0.0;");
    }
    out.push_str(
        "    shr.u32 %r31, %r12, 7;\n\
             mov.u32 %r30, 0; mov.u32 %r_k64, 0; mov.u32 %r_stg, 0;\n",
    );
    emit_cp_sw64(&mut out, "%r_k64", "%r_stg");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_FP8SWG_KL:\n\
             shl.b32 %r_k64, %r30, 1; add.u32 %r_k64, %r_k64, 1;\n\
             xor.b32 %r_stg_n, %r_stg, 4096;\n",
    );
    emit_cp_sw64(&mut out, "%r_k64", "%r_stg_n");
    out.push_str(
        "    add.u32 %r_cur_x0,  %r_sx_rd0,  %r_stg; add.u32 %r_cur_x1,  %r_sx_rd1,  %r_stg;\n\
             add.u32 %r_cur_wg0, %r_swg_rd0, %r_stg; add.u32 %r_cur_wg1, %r_swg_rd1, %r_stg;\n\
             add.u32 %r_cur_wu0, %r_swu_rd0, %r_stg; add.u32 %r_cur_wu1, %r_swu_rd1, %r_stg;\n",
    );
    for (kh, (wg_ptr, wu_ptr, x_ptr)) in [
        ("%r_cur_wg0", "%r_cur_wu0", "%r_cur_x0"),
        ("%r_cur_wg1", "%r_cur_wu1", "%r_cur_x1"),
    ].iter().enumerate() {
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0, %mb1, %mb2, %mb3}}, [{x_ptr}];"
        );
        for ni in 0..2usize {
            let w_off = ni * 1024;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%ma0, %ma1, %ma2, %ma3}}, [{wg_ptr} + {w_off}];"
            );
            for mi in 0..2usize {
                let h0 = (ni * 2 + mi) * 2;
                let h1 = h0 + 1;
                let (b0, b1) = (mi * 2, mi * 2 + 1);
                if kh == 0 {
                    let _ = writeln!(
                        out,
                        "    mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {{%hdg{h0}, %hdg{h1}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb{b0}, %mb{b1}}}, {{%hz0, %hz0}};"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "    mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {{%hdg{h0}, %hdg{h1}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb{b0}, %mb{b1}}}, {{%hdg{h0}, %hdg{h1}}};"
                    );
                }
            }
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%ma0, %ma1, %ma2, %ma3}}, [{wu_ptr} + {w_off}];"
            );
            for mi in 0..2usize {
                let h0 = (ni * 2 + mi) * 2;
                let h1 = h0 + 1;
                let (b0, b1) = (mi * 2, mi * 2 + 1);
                if kh == 0 {
                    let _ = writeln!(
                        out,
                        "    mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {{%hdu{h0}, %hdu{h1}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb{b0}, %mb{b1}}}, {{%hz0, %hz0}};"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "    mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {{%hdu{h0}, %hdu{h1}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb{b0}, %mb{b1}}}, {{%hdu{h0}, %hdu{h1}}};"
                    );
                }
            }
        }
    }
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r_stg, %r_stg_n;\n\
             add.u32 %r32, %r30, 1;\n\
             setp.lt.u32 %p12, %r32, %r31;\n\
             xor.b32 %r_stg_n, %r_stg, 4096;\n\
             @!%p12 bra L_FP8SWG_NOCP;\n\
             shl.b32 %r_k64, %r32, 1;\n",
    );
    emit_cp_sw64(&mut out, "%r_k64", "%r_stg_n");
    out.push_str(
        "L_FP8SWG_NOCP:\n\
             add.u32 %r_cur_x0,  %r_sx_rd0,  %r_stg; add.u32 %r_cur_x1,  %r_sx_rd1,  %r_stg;\n\
             add.u32 %r_cur_wg0, %r_swg_rd0, %r_stg; add.u32 %r_cur_wg1, %r_swg_rd1, %r_stg;\n\
             add.u32 %r_cur_wu0, %r_swu_rd0, %r_stg; add.u32 %r_cur_wu1, %r_swu_rd1, %r_stg;\n",
    );
    for (wg_ptr, wu_ptr, x_ptr) in [
        ("%r_cur_wg0", "%r_cur_wu0", "%r_cur_x0"),
        ("%r_cur_wg1", "%r_cur_wu1", "%r_cur_x1"),
    ] {
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0, %mb1, %mb2, %mb3}}, [{x_ptr}];"
        );
        for ni in 0..2usize {
            let w_off = ni * 1024;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%ma0, %ma1, %ma2, %ma3}}, [{wg_ptr} + {w_off}];"
            );
            for mi in 0..2usize {
                let h0 = (ni * 2 + mi) * 2;
                let h1 = h0 + 1;
                let (b0, b1) = (mi * 2, mi * 2 + 1);
                let _ = writeln!(
                    out,
                    "    mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {{%hdg{h0}, %hdg{h1}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb{b0}, %mb{b1}}}, {{%hdg{h0}, %hdg{h1}}};"
                );
            }
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%ma0, %ma1, %ma2, %ma3}}, [{wu_ptr} + {w_off}];"
            );
            for mi in 0..2usize {
                let h0 = (ni * 2 + mi) * 2;
                let h1 = h0 + 1;
                let (b0, b1) = (mi * 2, mi * 2 + 1);
                let _ = writeln!(
                    out,
                    "    mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {{%hdu{h0}, %hdu{h1}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb{b0}, %mb{b1}}}, {{%hdu{h0}, %hdu{h1}}};"
                );
            }
        }
    }
    for ni in 0..2usize {
        let off = ni * 16;
        let (w0, w1) = (ni * 2, ni * 2 + 1);
        let _ = writeln!(
            out,
            "    add.u32 %r38, %r_nb, {off}; add.u32 %r39, %r38, 8;\n\
             \x20   setp.lt.u32 %p6, %r38, %r11; setp.lt.u32 %p7, %r39, %r11;\n\
             \x20   mov.f32 %fwg{w0}, 0.0; mov.f32 %fwg{w1}, 0.0; mov.f32 %fwu{w0}, 0.0; mov.f32 %fwu{w1}, 0.0;\n\
             \x20   mad.lo.u32 %r40, %r38, %r31, %r30; cvt.u64.u32 %rd12, %r40; shl.b64 %rd12, %rd12, 2;\n\
             \x20   add.u64 %rd13, %rd9, %rd12;  @%p6 ld.global.nc.f32 %fwg{w0}, [%rd13];\n\
             \x20   add.u64 %rd13, %rd10, %rd12; @%p6 ld.global.nc.f32 %fwu{w0}, [%rd13];\n\
             \x20   mad.lo.u32 %r41, %r39, %r31, %r30; cvt.u64.u32 %rd12, %r41; shl.b64 %rd12, %rd12, 2;\n\
             \x20   add.u64 %rd13, %rd9, %rd12;  @%p7 ld.global.nc.f32 %fwg{w1}, [%rd13];\n\
             \x20   add.u64 %rd13, %rd10, %rd12; @%p7 ld.global.nc.f32 %fwu{w1}, [%rd13];"
        );
    }
    for mi in 0..2usize {
        let off = mi * 8;
        let (x0, x1) = (mi * 2, mi * 2 + 1);
        let _ = writeln!(
            out,
            "    add.u32 %r38, %r_mb, {off}; add.u32 %r39, %r38, 1;\n\
             \x20   setp.lt.u32 %p8, %r38, %r10; setp.lt.u32 %p9, %r39, %r10;\n\
             \x20   mov.f32 %fxs{x0}, 0.0; mov.f32 %fxs{x1}, 0.0;\n\
             \x20   mad.lo.u32 %r40, %r38, %r31, %r30; cvt.u64.u32 %rd12, %r40; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd5, %rd12;\n\
             \x20   @%p8 ld.global.nc.f32 %fxs{x0}, [%rd12];\n\
             \x20   mad.lo.u32 %r41, %r39, %r31, %r30; cvt.u64.u32 %rd12, %r41; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd5, %rd12;\n\
             \x20   @%p9 ld.global.nc.f32 %fxs{x1}, [%rd12];"
        );
    }
    for ni in 0..2usize {
        let (w0, w1) = (ni * 2, ni * 2 + 1);
        for mi in 0..2usize {
            let (x0, x1) = (mi * 2, mi * 2 + 1);
            let t = ni * 2 + mi;
            let (h0, h1) = (t * 2, t * 2 + 1);
            let d0 = t * 4;
            let (d1, d2, d3) = (d0 + 1, d0 + 2, d0 + 3);
            let _ = writeln!(
                out,
                "    mov.b32 {{%he0, %he1}}, %hdg{h0}; cvt.f32.f16 %fd0, %he0; cvt.f32.f16 %fd1, %he1;\n\
                 \x20   mul.rn.f32 %fx0, %fwg{w0}, %fxs{x0}; fma.rn.f32 %fg{d0}, %fd0, %fx0, %fg{d0};\n\
                 \x20   mul.rn.f32 %fx1, %fwg{w0}, %fxs{x1}; fma.rn.f32 %fg{d1}, %fd1, %fx1, %fg{d1};\n\
                 \x20   mov.b32 {{%he0, %he1}}, %hdg{h1}; cvt.f32.f16 %fd2, %he0; cvt.f32.f16 %fd3, %he1;\n\
                 \x20   mul.rn.f32 %fx2, %fwg{w1}, %fxs{x0}; fma.rn.f32 %fg{d2}, %fd2, %fx2, %fg{d2};\n\
                 \x20   mul.rn.f32 %fx3, %fwg{w1}, %fxs{x1}; fma.rn.f32 %fg{d3}, %fd3, %fx3, %fg{d3};\n\
                 \x20   mov.b32 {{%he0, %he1}}, %hdu{h0}; cvt.f32.f16 %fd0, %he0; cvt.f32.f16 %fd1, %he1;\n\
                 \x20   mul.rn.f32 %fx0, %fwu{w0}, %fxs{x0}; fma.rn.f32 %fu{d0}, %fd0, %fx0, %fu{d0};\n\
                 \x20   mul.rn.f32 %fx1, %fwu{w0}, %fxs{x1}; fma.rn.f32 %fu{d1}, %fd1, %fx1, %fu{d1};\n\
                 \x20   mov.b32 {{%he0, %he1}}, %hdu{h1}; cvt.f32.f16 %fd2, %he0; cvt.f32.f16 %fd3, %he1;\n\
                 \x20   mul.rn.f32 %fx2, %fwu{w1}, %fxs{x0}; fma.rn.f32 %fu{d2}, %fd2, %fx2, %fu{d2};\n\
                 \x20   mul.rn.f32 %fx3, %fwu{w1}, %fxs{x1}; fma.rn.f32 %fu{d3}, %fd3, %fx3, %fu{d3};"
            );
        }
    }
    out.push_str(
        "    @!%p12 bra L_FP8SWG_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             mov.u32 %r_stg, %r_stg_n;\n\
             bra L_FP8SWG_KL;\n\
         L_FP8SWG_EPI:\n",
    );
    for ni in 0..2usize {
        let i_off = ni * 16;
        let _ = writeln!(
            out,
            "    add.u32 %r38, %r_nb, {i_off}; add.u32 %r39, %r38, 8;\n\
             \x20   setp.lt.u32 %p6, %r38, %r11; setp.lt.u32 %p7, %r39, %r11;"
        );
        for mi in 0..2usize {
            let m_off = mi * 8;
            let d0 = (ni * 2 + mi) * 4;
            let (d1, d2, d3) = (d0 + 1, d0 + 2, d0 + 3);
            let _ = writeln!(
                out,
                "    add.u32 %r40, %r_mb, {m_off};\n\
                 \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_FP8SWG_W_{ni}_{mi}_DN;\n\
                 \x20   mul.rn.f32 %fd0, %fg{d0}, %fs2g; mul.rn.f32 %fx1, %fu{d0}, %fs2u;\n\
                 \x20   mul.f32 %fx0, %fd0, 0fBFB8AA3B; ex2.approx.f32 %fx0, %fx0; add.f32 %fx0, %fx0, 1.0; rcp.approx.f32 %fx0, %fx0; mul.rn.f32 %fd0, %fd0, %fx0; mul.rn.f32 %fd0, %fd0, %fx1;\n\
                 \x20   mul.rn.f32 %fd2, %fg{d2}, %fs2g; mul.rn.f32 %fx3, %fu{d2}, %fs2u;\n\
                 \x20   mul.f32 %fx2, %fd2, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2; mul.rn.f32 %fd2, %fd2, %fx2; mul.rn.f32 %fd2, %fd2, %fx3;\n\
                 \x20   mul.wide.u32 %rd12, %r40, %r13; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fd0; @%p7 st.global.f32 [%rd12 + 32], %fd2;\n\
                 \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_FP8SWG_W_{ni}_{mi}_DN;\n\
                 \x20   mul.rn.f32 %fd1, %fg{d1}, %fs2g; mul.rn.f32 %fx1, %fu{d1}, %fs2u;\n\
                 \x20   mul.f32 %fx0, %fd1, 0fBFB8AA3B; ex2.approx.f32 %fx0, %fx0; add.f32 %fx0, %fx0, 1.0; rcp.approx.f32 %fx0, %fx0; mul.rn.f32 %fd1, %fd1, %fx0; mul.rn.f32 %fd1, %fd1, %fx1;\n\
                 \x20   mul.rn.f32 %fd3, %fg{d3}, %fs2g; mul.rn.f32 %fx3, %fu{d3}, %fs2u;\n\
                 \x20   mul.f32 %fx2, %fd3, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2; mul.rn.f32 %fd3, %fd3, %fx2; mul.rn.f32 %fd3, %fd3, %fx3;\n\
                 \x20   mul.wide.u32 %rd12, %r40, %r13; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fd1; @%p7 st.global.f32 [%rd12 + 32], %fd3;\n\
                 L_FP8SWG_W_{ni}_{mi}_DN:"
            );
        }
    }
    out.push_str("L_FP8SWG_EXIT:\n    ret;\n}\n\n");

    // Helper for 64M x 32H (128 W-rows) x BK=64 HC-up cp.async (24 KiB SMEM!)
    let emit_cp_hc64 = |out: &mut String, k64_reg: &str, stgx: &str, stgw: &str| {
        let _ = writeln!(
            out,
            "    shl.b32 %r40, {k64_reg}, 6; cvt.u64.u32 %rd12, %r40;\n\
             \x20   add.u64 %rd13, %rd6, %rd12; add.u32 %r42, %r_sx_st, {stgx};\n\
             \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szx;\n\
             \x20   add.u64 %rd13, %rd7, %rd12; add.u32 %r42, %r_sw_st, {stgw};\n\
             \x20   cp.async.cg.shared.global [%r42 +    0], [%rd13], 16, %r_szw0;\n\
             \x20   add.u64 %rd13, %rd13, %rd_w64;\n\
             \x20   cp.async.cg.shared.global [%r42 + 4096], [%rd13], 16, %r_szw1;\n\
             \x20   cp.async.commit_group;"
        );
    };

    // 4e. sm89_fp8_g128_hc_up_gate_mix_64m32h_k64_2s_f32 (24 KiB SMEM, 48 acc regs, 0-ULP == 4c + gate_mix!)
    out.push_str(
        "// ============================================================================\n\
         // Part 4e: sm89_fp8_g128_hc_up_gate_mix_64m32h_k64_2s_f32 (24 KiB SMEM, g128)\n\
         // ============================================================================\n\
         .visible .entry sm89_fp8_g128_hc_up_gate_mix_64m32h_k64_2s_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_wq,\n\
             .param .u64 p_ws,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_xn,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_H,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 64 .b8 s_x[8192];\n\
             .shared .align 64 .b8 s_w[16384];\n\
             .reg .pred %p<14>;\n\
             .reg .u32 %r<48>, %r_szx, %r_szw<2>, %r_mb, %r_nb, %r_k64;\n\
             .reg .u32 %r_sx_st, %r_sw_st, %r_sx_rd0, %r_sx_rd1, %r_sw_rd0, %r_sw_rd1;\n\
             .reg .u32 %r_cur_x0, %r_cur_x1, %r_cur_w0, %r_cur_w1, %r_stgx, %r_stgx_n, %r_stgw, %r_stgw_n;\n\
             .reg .u64 %rd<16>, %rd_w64, %rd_h4;\n\
             .reg .f32 %fa<32>, %fsc2, %fws<8>, %fxs<4>, %fs<4>, %fg<2>, %fx<2>, %ft<2>;\n\
             .reg .b16 %he0, %he1;\n\
             .reg .b32 %ma<4>, %mb<4>, %hd<16>, %hz0;\n\
             mov.b32 %hz0, 0;\n\
             ld.param.u64 %rd0, [p_xq];\n\
             ld.param.u64 %rd5, [p_xs];\n\
             ld.param.u64 %rd1, [p_wq];\n\
             ld.param.u64 %rd2, [p_ws];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd4, [p_xn];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_H]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shr.u32 %r34, %r1, 2; and.b32 %r35, %r1, 3;\n\
             mov.u32 %r36, %nctaid.x; mov.u32 %r37, %nctaid.y;\n\
             mov.u32 %r38, %ctaid.y; mul.lo.u32 %r38, %r38, %r36; mov.u32 %r39, %ctaid.x; add.u32 %r38, %r38, %r39;\n\
             shl.b32 %r39, %r37, 3;\n\
             div.u32 %r40, %r38, %r39;\n\
             mul.lo.u32 %r41, %r40, %r39; sub.u32 %r42, %r38, %r41;\n\
             shl.b32 %r43, %r40, 3;\n\
             sub.u32 %r44, %r36, %r43; min.u32 %r44, %r44, 8;\n\
             rem.u32 %r46, %r42, %r44; add.u32 %r6, %r43, %r46; shl.b32 %r6, %r6, 6;\n\
             div.u32 %r5, %r42, %r44; shl.b32 %r5, %r5, 5;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_FP8HCG_EXIT;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_FP8HCG_EXIT;\n\
             shr.u32 %r14, %r0, 2; and.b32 %r15, %r0, 3;\n\
             shl.b32 %r17, %r12, 4; cvt.u64.u32 %rd_w64, %r17;\n\
             shr.u32 %r20, %r14, 1; and.b32 %r20, %r20, 3; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 6; add.u32 %r20, %r20, %r21;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             mov.u32 %r22, s_w; add.u32 %r_sw_st, %r22, %r20;\n\
             add.u32 %r18, %r6, %r14;\n\
             setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx, 16, 0, %p1;\n\
             sub.u32 %r25, %r10, 1; min.u32 %r18, %r18, %r25;\n\
             mul.wide.u32 %rd6, %r18, %r12; shl.b32 %r19, %r15, 4; cvt.u64.u32 %rd10, %r19;\n\
             add.u64 %rd6, %rd6, %rd10; add.u64 %rd6, %rd0, %rd6;\n\
             shr.u32 %r23, %r14, 4; and.b32 %r24, %r14, 15;\n\
             add.u32 %r18, %r5, %r24;\n\
             setp.lt.u32 %p1, %r18, %r11; selp.u32 %r_szw0, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 16; setp.lt.u32 %p1, %r21, %r11; selp.u32 %r_szw1, 16, 0, %p1;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r18, %r18, %r25;\n\
             mad.lo.u32 %r18, %r23, %r11, %r18;\n\
             mul.wide.u32 %rd7, %r18, %r12; add.u64 %rd7, %rd7, %rd10; add.u64 %rd7, %rd1, %rd7;\n\
             shr.u32 %r26, %r2, 3; and.b32 %r27, %r2, 7;\n\
             and.b32 %r28, %r26, 1; shl.b32 %r28, %r28, 3; add.u32 %r28, %r28, %r27;\n\
             shr.u32 %r29, %r26, 1; shr.u32 %r30, %r28, 1; and.b32 %r30, %r30, 3;\n\
             shl.b32 %r31, %r34, 6; add.u32 %r31, %r31, %r28; shl.b32 %r31, %r31, 6;\n\
             xor.b32 %r32, %r29, %r30; shl.b32 %r32, %r32, 4;\n\
             mov.u32 %r22, s_w; add.u32 %r_sw_rd0, %r22, %r31; add.u32 %r_sw_rd0, %r_sw_rd0, %r32;\n\
             xor.b32 %r33, %r29, 2; xor.b32 %r33, %r33, %r30; shl.b32 %r33, %r33, 4;\n\
             add.u32 %r_sw_rd1, %r22, %r31; add.u32 %r_sw_rd1, %r_sw_rd1, %r33;\n\
             and.b32 %r28, %r26, 2; shl.b32 %r28, %r28, 2; add.u32 %r28, %r28, %r27;\n\
             and.b32 %r29, %r26, 1; shr.u32 %r30, %r28, 1; and.b32 %r30, %r30, 3;\n\
             shl.b32 %r31, %r35, 4; add.u32 %r31, %r31, %r28; shl.b32 %r31, %r31, 6;\n\
             xor.b32 %r32, %r29, %r30; shl.b32 %r32, %r32, 4;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_rd0, %r22, %r31; add.u32 %r_sx_rd0, %r_sx_rd0, %r32;\n\
             xor.b32 %r33, %r29, 2; xor.b32 %r33, %r33, %r30; shl.b32 %r33, %r33, 4;\n\
             add.u32 %r_sx_rd1, %r22, %r31; add.u32 %r_sx_rd1, %r_sx_rd1, %r33;\n\
             shl.b32 %r_mb, %r35, 4; add.u32 %r_mb, %r6, %r_mb; shl.b32 %r36, %r4, 1; add.u32 %r_mb, %r_mb, %r36;\n\
             shl.b32 %r_nb, %r34, 4; add.u32 %r_nb, %r5, %r_nb; add.u32 %r_nb, %r_nb, %r3;\n\
             add.u32 %r38, %r_nb, 8; setp.lt.u32 %p6, %r_nb, %r11; setp.lt.u32 %p7, %r38, %r11;\n",
    );
    for i in 0..32usize {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str(
        "    shr.u32 %r31, %r12, 7;\n\
             mov.u32 %r30, 0; mov.u32 %r_k64, 0;\n\
             mov.u32 %r_stgx, 0; mov.u32 %r_stgw, 0;\n",
    );
    emit_cp_hc64(&mut out, "%r_k64", "%r_stgx", "%r_stgw");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_FP8HCG_KL:\n\
             shl.b32 %r_k64, %r30, 1; add.u32 %r_k64, %r_k64, 1;\n\
             xor.b32 %r_stgx_n, %r_stgx, 4096;\n\
             xor.b32 %r_stgw_n, %r_stgw, 8192;\n",
    );
    emit_cp_hc64(&mut out, "%r_k64", "%r_stgx_n", "%r_stgw_n");
    out.push_str(
        "    add.u32 %r_cur_w0, %r_sw_rd0, %r_stgw; add.u32 %r_cur_w1, %r_sw_rd1, %r_stgw;\n\
             add.u32 %r_cur_x0, %r_sx_rd0, %r_stgx; add.u32 %r_cur_x1, %r_sx_rd1, %r_stgx;\n",
    );
    for (kh, (w_ptr, x_ptr)) in [("%r_cur_w0", "%r_cur_x0"), ("%r_cur_w1", "%r_cur_x1")].iter().enumerate() {
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0, %mb1, %mb2, %mb3}}, [{x_ptr}];"
        );
        for c in 0..4usize {
            let w_off = c * 1024;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%ma0, %ma1, %ma2, %ma3}}, [{w_ptr} + {w_off}];"
            );
            for mi in 0..2usize {
                let h0 = (c * 2 + mi) * 2;
                let h1 = h0 + 1;
                let (b0, b1) = (mi * 2, mi * 2 + 1);
                if kh == 0 {
                    let _ = writeln!(
                        out,
                        "    mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {{%hd{h0}, %hd{h1}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb{b0}, %mb{b1}}}, {{%hz0, %hz0}};"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "    mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {{%hd{h0}, %hd{h1}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb{b0}, %mb{b1}}}, {{%hd{h0}, %hd{h1}}};"
                    );
                }
            }
        }
    }
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r_stgx, %r_stgx_n; mov.u32 %r_stgw, %r_stgw_n;\n\
             add.u32 %r32, %r30, 1;\n\
             setp.lt.u32 %p12, %r32, %r31;\n\
             xor.b32 %r_stgx_n, %r_stgx, 4096;\n\
             xor.b32 %r_stgw_n, %r_stgw, 8192;\n\
             @!%p12 bra L_FP8HCG_NOCP;\n\
             shl.b32 %r_k64, %r32, 1;\n",
    );
    emit_cp_hc64(&mut out, "%r_k64", "%r_stgx_n", "%r_stgw_n");
    out.push_str(
        "L_FP8HCG_NOCP:\n\
             add.u32 %r_cur_w0, %r_sw_rd0, %r_stgw; add.u32 %r_cur_w1, %r_sw_rd1, %r_stgw;\n\
             add.u32 %r_cur_x0, %r_sx_rd0, %r_stgx; add.u32 %r_cur_x1, %r_sx_rd1, %r_stgx;\n",
    );
    for (w_ptr, x_ptr) in [("%r_cur_w0", "%r_cur_x0"), ("%r_cur_w1", "%r_cur_x1")] {
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0, %mb1, %mb2, %mb3}}, [{x_ptr}];"
        );
        for c in 0..4usize {
            let w_off = c * 1024;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%ma0, %ma1, %ma2, %ma3}}, [{w_ptr} + {w_off}];"
            );
            for mi in 0..2usize {
                let h0 = (c * 2 + mi) * 2;
                let h1 = h0 + 1;
                let (b0, b1) = (mi * 2, mi * 2 + 1);
                let _ = writeln!(
                    out,
                    "    mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {{%hd{h0}, %hd{h1}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb{b0}, %mb{b1}}}, {{%hd{h0}, %hd{h1}}};"
                );
            }
        }
    }
    for c in 0..4usize {
        let (w0, w1) = (c * 2, c * 2 + 1);
        let _ = writeln!(
            out,
            "    mad.lo.u32 %r39, {c}, %r11, %r_nb; add.u32 %r40, %r39, 8;\n\
             \x20   mov.f32 %fws{w0}, 0.0; mov.f32 %fws{w1}, 0.0;\n\
             \x20   mad.lo.u32 %r41, %r39, %r31, %r30; cvt.u64.u32 %rd12, %r41; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd2, %rd12;\n\
             \x20   @%p6 ld.global.nc.f32 %fws{w0}, [%rd12];\n\
             \x20   mad.lo.u32 %r41, %r40, %r31, %r30; cvt.u64.u32 %rd12, %r41; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd2, %rd12;\n\
             \x20   @%p7 ld.global.nc.f32 %fws{w1}, [%rd12];"
        );
    }
    for mi in 0..2usize {
        let off = mi * 8;
        let (x0, x1) = (mi * 2, mi * 2 + 1);
        let _ = writeln!(
            out,
            "    add.u32 %r39, %r_mb, {off}; add.u32 %r40, %r39, 1;\n\
             \x20   setp.lt.u32 %p8, %r39, %r10; setp.lt.u32 %p9, %r40, %r10;\n\
             \x20   mov.f32 %fxs{x0}, 0.0; mov.f32 %fxs{x1}, 0.0;\n\
             \x20   mad.lo.u32 %r41, %r39, %r31, %r30; cvt.u64.u32 %rd12, %r41; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd5, %rd12;\n\
             \x20   @%p8 ld.global.nc.f32 %fxs{x0}, [%rd12];\n\
             \x20   mad.lo.u32 %r41, %r40, %r31, %r30; cvt.u64.u32 %rd12, %r41; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd5, %rd12;\n\
             \x20   @%p9 ld.global.nc.f32 %fxs{x1}, [%rd12];"
        );
    }
    for c in 0..4usize {
        let (w0, w1) = (c * 2, c * 2 + 1);
        for mi in 0..2usize {
            let (x0, x1) = (mi * 2, mi * 2 + 1);
            let t = c * 2 + mi;
            let (h0, h1) = (t * 2, t * 2 + 1);
            let d0 = t * 4;
            let (d1, d2, d3) = (d0 + 1, d0 + 2, d0 + 3);
            let _ = writeln!(
                out,
                "    mov.b32 {{%he0, %he1}}, %hd{h0}; cvt.f32.f16 %fg0, %he0; cvt.f32.f16 %fg1, %he1;\n\
                 \x20   mul.rn.f32 %ft0, %fws{w0}, %fxs{x0}; fma.rn.f32 %fa{d0}, %fg0, %ft0, %fa{d0};\n\
                 \x20   mul.rn.f32 %ft1, %fws{w0}, %fxs{x1}; fma.rn.f32 %fa{d1}, %fg1, %ft1, %fa{d1};\n\
                 \x20   mov.b32 {{%he0, %he1}}, %hd{h1}; cvt.f32.f16 %fx0, %he0; cvt.f32.f16 %fx1, %he1;\n\
                 \x20   mul.rn.f32 %ft0, %fws{w1}, %fxs{x0}; fma.rn.f32 %fa{d2}, %fx0, %ft0, %fa{d2};\n\
                 \x20   mul.rn.f32 %ft1, %fws{w1}, %fxs{x1}; fma.rn.f32 %fa{d3}, %fx1, %ft1, %fa{d3};"
            );
        }
    }
    out.push_str(
        "    @!%p12 bra L_FP8HCG_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             mov.u32 %r_stgx, %r_stgx_n; mov.u32 %r_stgw, %r_stgw_n;\n\
             bra L_FP8HCG_KL;\n\
         L_FP8HCG_EPI:\n\
             cvt.u64.u32 %rd_h4, %r11; shl.b64 %rd_h4, %rd_h4, 2;\n\
             cvt.u64.u32 %rd13, %r_nb;\n",
    );
    for mi in 0..2usize {
        let m_off = mi * 8;
        let _ = writeln!(
            out,
            "    add.u32 %r40, %r_mb, {m_off};\n\
             \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_FP8HCG_M_{mi}_DN;\n\
             \x20   shl.b32 %r41, %r40, 2; mul.wide.u32 %rd12, %r41, %r11; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd4, %rd12;\n\
             \x20   mov.f32 %fs0, 0.0; mov.f32 %fs2, 0.0;"
        );
        for c in 0..4usize {
            let d0 = (c * 2 + mi) * 4;
            let d2 = d0 + 2;
            if c > 0 {
                out.push_str("    add.u64 %rd12, %rd12, %rd_h4;\n");
            }
            let _ = writeln!(
                out,
                "    mul.rn.f32 %fg0, %fa{d0}, %fsc2;\n\
                 \x20   mul.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0;\n\
                 \x20   mov.f32 %fx0, 0.0; @%p6 ld.global.nc.f32 %fx0, [%rd12 +  0]; fma.rn.f32 %fs0, %ft0, %fx0, %fs0;\n\
                 \x20   mul.rn.f32 %fg1, %fa{d2}, %fsc2;\n\
                 \x20   mul.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1;\n\
                 \x20   mov.f32 %fx1, 0.0; @%p7 ld.global.nc.f32 %fx1, [%rd12 + 32]; fma.rn.f32 %fs2, %ft1, %fx1, %fs2;"
            );
        }
        let _ = writeln!(
            out,
            "    mul.rn.f32 %fs0, %fs0, 0.25; mul.rn.f32 %fs2, %fs2, 0.25;\n\
             \x20   mul.wide.u32 %rd14, %r40, %r11; add.u64 %rd14, %rd14, %rd13; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd3, %rd14;\n\
             \x20   @%p6 st.global.f32 [%rd14 +  0], %fs0; @%p7 st.global.f32 [%rd14 + 32], %fs2;\n\
             \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_FP8HCG_M_{mi}_DN;\n\
             \x20   shl.b32 %r41, %r40, 2; mul.wide.u32 %rd12, %r41, %r11; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd4, %rd12;\n\
             \x20   mov.f32 %fs1, 0.0; mov.f32 %fs3, 0.0;"
        );
        for c in 0..4usize {
            let d1 = (c * 2 + mi) * 4 + 1;
            let d3 = d1 + 2;
            if c > 0 {
                out.push_str("    add.u64 %rd12, %rd12, %rd_h4;\n");
            }
            let _ = writeln!(
                out,
                "    mul.rn.f32 %fg0, %fa{d1}, %fsc2;\n\
                 \x20   mul.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0;\n\
                 \x20   mov.f32 %fx0, 0.0; @%p6 ld.global.nc.f32 %fx0, [%rd12 +  0]; fma.rn.f32 %fs1, %ft0, %fx0, %fs1;\n\
                 \x20   mul.rn.f32 %fg1, %fa{d3}, %fsc2;\n\
                 \x20   mul.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1;\n\
                 \x20   mov.f32 %fx1, 0.0; @%p7 ld.global.nc.f32 %fx1, [%rd12 + 32]; fma.rn.f32 %fs3, %ft1, %fx1, %fs3;"
            );
        }
        let _ = writeln!(
            out,
            "    mul.rn.f32 %fs1, %fs1, 0.25; mul.rn.f32 %fs3, %fs3, 0.25;\n\
             \x20   mul.wide.u32 %rd14, %r40, %r11; add.u64 %rd14, %rd14, %rd13; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd3, %rd14;\n\
             \x20   @%p6 st.global.f32 [%rd14 +  0], %fs1; @%p7 st.global.f32 [%rd14 + 32], %fs3;\n\
             L_FP8HCG_M_{mi}_DN:"
        );
    }
    out.push_str("L_FP8HCG_EXIT:\n    ret;\n}\n\n");

    out
}

/// Emit deterministic 4-warp tree reduction matching `ptx_sm120_fast14::emit_sk4_tree_reduce_v2`
/// (`(w0 + w1) + (w2 + w3)`) for exact 0-ULP bit-identity across all split-K kernels.
fn emit_sk4_tree_reduce_v2_f19(out: &mut String, ptr: &str, d0: &str, d1: &str) {
    let _ = writeln!(
        out,
        "    ld.shared.v2.f32 {{{d0}, {d1}}}, [{ptr} +   0];\n\
         \x20   ld.shared.v2.f32 {{%fx0, %fx1}}, [{ptr} + 256];\n\
         \x20   add.rn.f32 {d0}, {d0}, %fx0; add.rn.f32 {d1}, {d1}, %fx1;\n\
         \x20   ld.shared.v2.f32 {{%fx0, %fx1}}, [{ptr} + 512];\n\
         \x20   ld.shared.v2.f32 {{%fx2, %fx3}}, [{ptr} + 768];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx2; add.rn.f32 %fx1, %fx1, %fx3;\n\
         \x20   add.rn.f32 {d0}, {d0}, %fx0; add.rn.f32 {d1}, {d1}, %fx1;"
    );
}

/// Part 5: `sm120_nvfp4_hc_down_inj_zstc_bm8_bn16_sk8_f32`
/// 0-ULP bit-identical BN=16 upgrade of `sm120_nvfp4_hc_down_inj_zstc_bm8_sk8_f32`.
/// Fills BOTH halves (`%ma0/%ma2` = rows 0..7 AND `%ma1/%ma3` = rows 8..15) of every
/// `mma.sync.aligned.m16n8k16`, cutting `d_xn` global reads by 2x and CTA count from
/// 264 (1.55 waves on RTX 5090 170 SMs) to 136 (0.80 single wave, zero wave-tail!).
/// Grid: `(N/16 + (N_inj>0?1:0), ceil(M/8), 8)`, Block: `128`, `N % 16 == 0`, `K % 4096 == 0`.
fn build_part5_hc_down_bn16_sk8_ptx() -> String {
    let mut out = String::with_capacity(16_384);
    out.push_str(
        "// ============================================================================\n\
         // Part 5: sm120_nvfp4_hc_down_inj_zstc_bm8_bn16_sk8_f32 (0-ULP 1-wave BN=16)\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_hc_down_inj_zstc_bm8_bn16_sk8_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w_u8,\n\
             .param .u64 p_s_e4m3,\n\
             .param .u64 p_w_inj_bf16,\n\
             .param .u64 p_part,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_N_inj,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .shared .align 16 .b8 s_red[2048];\n\
             .reg .pred %p<12>, %p_inj, %p_ld;\n\
             .reg .b16  %hsa, %hsb;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<40>, %rw<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs0, %rd_sxs1, %rd_sx0, %rd_w1, %rd_s1;\n\
             .reg .f32  %fa<4>, %fx<4>;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.u64 %rd4, [p_w_inj_bf16];\n\
             ld.param.u64 %rd3, [p_part];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_N];\n\
             ld.param.u32 %r30, [p_N_inj];\n\
             ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_HCD19S_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             setp.ge.u32 %p_inj, %r5, %r11;\n\
             mov.u32 %r31, %ctaid.z;\n\
             shr.u32 %r15, %r12, 12;\n\
             mul.lo.u32 %r25, %r31, %r15;\n\
             add.u32 %r32, %r25, %r15;\n\
             add.u32 %r33, %r11, %r30;\n\
             // 0-bank-conflict SMEM s_x setup (8 rows x 512 f16/bf16 = 8192 B)\n\
             shr.u32 %r34, %r0, 4; and.b32 %r35, %r0, 15;\n\
             setp.lt.u32 %p_ld, %r34, %r24;\n\
             add.u32 %r36, %r6, %r34;\n\
             mul.wide.u32 %rd_xld, %r36, %r12; shl.b32 %r36, %r35, 2; cvt.u64.u32 %rd26, %r36;\n\
             add.u64 %rd_xld, %rd_xld, %rd26; shl.b64 %rd_xld, %rd_xld, 2; add.u64 %rd_xld, %rd0, %rd_xld;\n\
             and.b32 %r36, %r34, 3; shl.b32 %r36, %r36, 1; xor.b32 %r36, %r35, %r36;\n\
             shl.b32 %r34, %r34, 10;\n\
             mov.u64 %rd26, s_x;\n\
             shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs0, %rd26, %rd27;\n\
             xor.b32 %r36, %r36, 1; shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs1, %rd26, %rd27;\n\
             shl.b32 %r34, %r3, 10; shl.b32 %r35, %r1, 8; add.u32 %r34, %r34, %r35;\n\
             shl.b32 %r35, %r4, 6; add.u32 %r34, %r34, %r35;\n\
             cvt.u64.u32 %rd27, %r34; add.u64 %rd_sx0, %rd26, %rd27;\n\
             and.b32 %r35, %r3, 3; shl.b32 %r35, %r35, 1; shr.u32 %r36, %r4, 1; xor.b32 %r_swz, %r35, %r36;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             @%p_inj bra L_HCD19S_INJ_SETUP;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r1, 6; shl.b32 %r16, %r4, 4; add.u32 %r9, %r9, %r16;\n\
             mul.wide.u32 %rd6, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd1, %rd6;\n\
             mul.wide.u32 %rd_w1, %r8, %r14; add.u64 %rd_w1, %rd_w1, %rd8; add.u64 %rd_w1, %rd1, %rd_w1;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r1, 3; shl.b32 %r17, %r4, 1; add.u32 %r16, %r16, %r17;\n\
             mul.wide.u32 %rd7, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd2, %rd7;\n\
             mul.wide.u32 %rd_s1, %r8, %r13; add.u64 %rd_s1, %rd_s1, %rd8; add.u64 %rd_s1, %rd2, %rd_s1;\n\
         L_HCD19S_NV_KB:\n\
             setp.ge.u32 %p1, %r25, %r32; @%p1 bra L_HCD19S_RED;\n\
             shl.b32 %r28, %r25, 8; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd21, %rd6, %rd20; add.u64 %rd22, %rd_w1, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd21];\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd22];\n\
             shl.b32 %r28, %r25, 5; cvt.u64.u32 %rd19, %r28;\n\
             add.u64 %rd21, %rd7, %rd19; add.u64 %rd22, %rd_s1, %rd19;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9  ld.global.nc.b16 %hsa, [%rd21];\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd22];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd_xld, %rd24;\n",
    );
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
    out.push_str(
        "    bar.sync 0;\n\
         // @E4M3X2_F16X2 %hsa %sca\n\
         // @E4M3X2_F16X2 %hsb %scb\n\
         prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
         prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    for sub in 0..8usize {
        let w_idx = sub >> 1;
        let wb_idx = 4 + w_idx;
        let is_hi = (sub & 1) != 0;
        let wa = format!("%rw{w_idx}");
        let wb = format!("%rw{wb_idx}");
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        let scb = if sub < 4 { "%scb0" } else { "%scb1" };
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   shr.u32 %r37, {wb}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r37 %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
            );
        }
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    out.push_str(
        "    bar.sync 0; add.u32 %r25, %r25, 1; bra L_HCD19S_NV_KB;\n\
         L_HCD19S_INJ_SETUP:\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             add.u32 %r7, %r11, %r3; mov.u32 %r8, %r11;\n\
             setp.lt.u32 %p9, %r3, %r30; setp.lt.u32 %p10, %r11, %r11;\n\
             shl.b32 %r9, %r1, 8; shl.b32 %r16, %r4, 6; add.u32 %r9, %r9, %r16;\n\
             mul.wide.u32 %rd6, %r3, %r12; shl.b64 %rd6, %rd6, 1; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd4, %rd6;\n\
         L_HCD19S_BF_KB:\n\
             setp.ge.u32 %p1, %r25, %r32; @%p1 bra L_HCD19S_RED;\n\
             shl.b32 %r28, %r25, 10; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd6, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20 +  0];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20 + 16];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd_xld, %rd24;\n",
    );
    for s in 0..8usize {
        let g_off = s * 256;
        let s_off = s * 128;
        let sptr = if (s & 1) == 0 { "%rd_sxs0" } else { "%rd_sxs1" };
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%p_ld ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {g_off}];\n\
             \x20   @%p_ld cvt.rn.bf16x2.f32 %mb0, %fx1, %fx0;\n\
             \x20   @%p_ld cvt.rn.bf16x2.f32 %mb1, %fx3, %fx2;\n\
             \x20   st.shared.v2.b32 [{sptr} + {s_off}], {{%mb0, %mb1}};"
        );
    }
    out.push_str("    bar.sync 0;\n");
    for loc in 0..4usize {
        let r_lo = loc * 2;
        let r_hi = r_lo + 1;
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {loc}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    out.push_str(
        "    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20 + 32];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20 + 48];\n",
    );
    for loc in 0..4usize {
        let sub = 4 + loc;
        let r_lo = loc * 2;
        let r_hi = r_lo + 1;
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    out.push_str(
        "    bar.sync 0; add.u32 %r25, %r25, 1; bra L_HCD19S_BF_KB;\n\
         L_HCD19S_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v2.f32 [%rd9 +    0], {%fa0, %fa1};\n\
             st.shared.v2.f32 [%rd9 + 1024], {%fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_HCD19S_EXIT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v2_f19(&mut out, "%rd10", "%fa0", "%fa1");
    out.push_str(
        "    shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_HCD19S_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 3; cvt.u64.u32 %rd12, %r31; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fa0;\n\
             add.u32 %r38, %r28, 1;\n\
             setp.lt.u32 %p4, %r38, %r24;\n\
             @%p4 add.u32 %r29, %r6, %r38;\n\
             @%p4 mul.wide.u32 %rd11, %r29, %r33;\n\
             @%p4 cvt.u64.u32 %rd12, %r7;\n\
             @%p4 add.u64 %rd11, %rd11, %rd12;\n\
             @%p4 shl.b64 %rd11, %rd11, 3;\n\
             @%p4 cvt.u64.u32 %rd12, %r31;\n\
             @%p4 add.u64 %rd11, %rd11, %rd12;\n\
             @%p4 shl.b64 %rd11, %rd11, 2;\n\
             @%p4 add.u64 %rd11, %rd3, %rd11;\n\
             and.pred %p5, %p4, %p9;\n\
             @%p5 st.global.f32 [%rd11], %fa1;\n\
             @%p_inj bra L_HCD19S_EXIT;\n\
             add.u64 %rd13, %rd10, 1024;\n",
    );
    emit_sk4_tree_reduce_v2_f19(&mut out, "%rd13", "%fa2", "%fa3");
    out.push_str(
        "    add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 3; cvt.u64.u32 %rd12, %r31; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p10 st.global.f32 [%rd11], %fa2;\n\
             @!%p4 bra L_HCD19S_EXIT;\n\
             add.u32 %r29, %r6, %r38;\n\
             mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 3; cvt.u64.u32 %rd12, %r31; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p10 st.global.f32 [%rd11], %fa3;\n\
         L_HCD19S_EXIT:\n\
             ret;\n}\n\n",
    );
    out
}

/// Part 6: `sm120_nvfp4_moe_ptrtbl_zstc_gu_bn16_p2_f32` & `sm120_nvfp4_moe_ptrtbl_zstc_down_bn16_p2_f32`
/// 0-ULP bit-identical BN=16 upgrade of `fast15` `gu_bn8_p2` & `down_bn8_p2` for M=4..64 (B=8 DFlash2 verify!).
/// Fills BOTH halves (`%ma0/%ma2` = rows 0..7 AND `%ma1/%ma3` = rows 8..15) of every `m16n8k16`,
/// halving `X`/`act` L2 reads, halving MMA instructions, and halving CTA count at M=4..64!
fn build_part6_moe_bn16_p2_ptx() -> String {
    let mut out = String::with_capacity(28_000);
    let emit_sk4_v4 = |out: &mut String, ptr: &str, d0: &str, d1: &str, d2: &str, d3: &str| {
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
    };
    let emit_bn16_substeps_xb = |out: &mut String, acc: &str, wa_base: usize, wb_base: usize| {
        for sub in 0..8usize {
            let wa = format!("%rw{}", wa_base + (sub >> 1));
            let wb = format!("%rw{}", wb_base + (sub >> 1));
            let is_hi = (sub & 1) != 0;
            let sca = if sub < 4 { "%sca0" } else { "%sca1" };
            let scb = if sub < 4 { "%scb0" } else { "%scb1" };
            let (xb0, xb1) = (sub * 2, sub * 2 + 1);
            if is_hi {
                let _ = writeln!(
                    out,
                    "    shr.u32 %r36, {wa}, 16;\n\
                     \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20   shr.u32 %r36, {wb}, 16;\n\
                     \x20   // @SM120_E2M1X4_F16X2 %r36 %ma1 %ma3\n\
                     \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                     \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{xb0}, %xb{xb1}}}, {acc};"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                     \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                     \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{xb0}, %xb{xb1}}}, {acc};"
                );
            }
        }
    };

    // 6a. sm120_nvfp4_moe_ptrtbl_zstc_gu_bn16_p2_f32
    //     Grid: (I/16, min(m*8, 256), 1), Block: (128, 1, 1), SMEM: 4,096 B.
    out.push_str(
        "// ============================================================================\n\
         // Part 6a: sm120_nvfp4_moe_ptrtbl_zstc_gu_bn16_p2_f32 (0-ULP BN=16 GU+SwiGLU)\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_moe_ptrtbl_zstc_gu_bn16_p2_f32(\n\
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
             .shared .align 16 .b8 s_red[4096];\n\
             .reg .pred %p<10>, %pr0, %p_nx;\n\
             .reg .b16  %hsg0, %hsg1, %hsu0, %hsu1;\n\
             .reg .b32  %ma<4>, %xb<16>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<42>, %rw<16>, %rt<3>;\n\
             .reg .u64  %rd<38>;\n\
             .reg .f32  %fg<4>, %fu<4>, %fx<8>, %ft<4>, %fgsc2, %fusc2;\n\
             ld.param.u64 %rd0,  [p_x];\n\
             ld.param.u64 %rd1,  [p_slab];\n\
             ld.param.u64 %rd32, [p_ptrs];\n\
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
             setp.eq.u32 %p0, %r35, 0xffffffff; @%p0 bra L_MGU19_EXIT;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_MGU19_EXIT;\n\
             setp.ne.u64 %p0, %rd32, 0; @%p0 bra L_MGU19_PTRS;\n\
             cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd18; add.u64 %rd8, %rd1, %rd8;\n\
             bra L_MGU19_BASE_OK;\n\
         L_MGU19_PTRS:\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd32, %rd8;\n\
             ld.global.nc.u64 %rd8, [%rd8];\n\
             setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_MGU19_EXIT;\n\
         L_MGU19_BASE_OK:\n\
             mul.lo.u32 %r37, %r35, 3;\n\
             cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;\n\
             ld.global.nc.f32 %fgsc2, [%rd9 + 0];\n\
             ld.global.nc.f32 %fusc2, [%rd9 + 4];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             mul.wide.u32 %rd9,  %r7, %r14; cvt.u64.u32 %rd10, %r9; add.u64 %rd9,  %rd9,  %rd10;\n\
             mul.wide.u32 %rd11, %r8, %r14; add.u64 %rd11, %rd11, %rd10;\n\
             cvt.u64.u32 %rd5,  %r26; add.u64 %rd5,  %rd8, %rd5;  add.u64 %rd28, %rd5,  %rd11; add.u64 %rd5,  %rd5,  %rd9;\n\
             cvt.u64.u32 %rd26, %r32; add.u64 %rd26, %rd8, %rd26; add.u64 %rd30, %rd26, %rd11; add.u64 %rd26, %rd26, %rd9;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             mul.wide.u32 %rd9,  %r7, %r13; cvt.u64.u32 %rd10, %r16; add.u64 %rd9,  %rd9,  %rd10;\n\
             mul.wide.u32 %rd11, %r8, %r13; add.u64 %rd11, %rd11, %rd10;\n\
             cvt.u64.u32 %rd6,  %r27; add.u64 %rd6,  %rd8, %rd6;  add.u64 %rd29, %rd6,  %rd11; add.u64 %rd6,  %rd6,  %rd9;\n\
             cvt.u64.u32 %rd27, %r33; add.u64 %rd27, %rd8, %rd27; add.u64 %rd31, %rd27, %rd11; add.u64 %rd27, %rd27, %rd9;\n\
             mul.wide.u32 %rd9, %r35, %r34; shl.b64 %rd9, %rd9, 2; add.u64 %rd14, %rd3, %rd9;\n\
             shr.u32 %r15, %r12, 7;\n\
             mov.u32 %r6, 0;\n\
         L_MGU19_T0:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_MGU19_EXIT;\n\
             add.u32 %r17, %r6, %r3;\n\
             setp.lt.u32 %pr0, %r17, %r10;\n\
             mov.u64 %rd7, %rd0;\n\
             @!%pr0 bra L_MGU19_XP_OK;\n\
             cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd14, %rd9;\n\
             ld.global.nc.u32 %r17, [%rd9];\n\
             shr.u32 %r17, %r17, 3;\n\
             mul.wide.u32 %rd7, %r17, %r12; shl.b32 %r18, %r4, 5; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         L_MGU19_XP_OK:\n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
             mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;\n\
             mov.u32 %r25, %r1;\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_MGU19_RED;\n\
             shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd19, %rd5,  %rd20; ld.global.nc.v4.u32 {%rw0,  %rw1,  %rw2,  %rw3},  [%rd19];\n\
             add.u64 %rd19, %rd28, %rd20; ld.global.nc.v4.u32 {%rw4,  %rw5,  %rw6,  %rw7},  [%rd19];\n\
             add.u64 %rd19, %rd26, %rd20; ld.global.nc.v4.u32 {%rw8,  %rw9,  %rw10, %rw11}, [%rd19];\n\
             add.u64 %rd19, %rd30, %rd20; ld.global.nc.v4.u32 {%rw12, %rw13, %rw14, %rw15}, [%rd19];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd19, %rd6,  %rd20; ld.global.nc.b16 %hsg0, [%rd19];\n\
             add.u64 %rd19, %rd29, %rd20; ld.global.nc.b16 %hsg1, [%rd19];\n\
             add.u64 %rd19, %rd27, %rd20; ld.global.nc.b16 %hsu0, [%rd19];\n\
             add.u64 %rd19, %rd31, %rd20; ld.global.nc.b16 %hsu1, [%rd19];\n\
         L_MGU19_KB:\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             mov.b32 %xb0,  0; mov.b32 %xb1,  0; mov.b32 %xb2,  0; mov.b32 %xb3,  0;\n\
             mov.b32 %xb4,  0; mov.b32 %xb5,  0; mov.b32 %xb6,  0; mov.b32 %xb7,  0;\n\
             mov.b32 %xb8,  0; mov.b32 %xb9,  0; mov.b32 %xb10, 0; mov.b32 %xb11, 0;\n\
             mov.b32 %xb12, 0; mov.b32 %xb13, 0; mov.b32 %xb14, 0; mov.b32 %xb15, 0;\n\
             @!%pr0 bra L_MGU19_XOK;\n",
    );
    for sub in 0..8usize {
        let off = sub * 16;
        let (b0, b1) = (sub * 2, sub * 2 + 1);
        let _ = writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {off}];\n\
             \x20   cvt.rn.f16x2.f32 %xb{b0}, %fx1, %fx0; cvt.rn.f16x2.f32 %xb{b1}, %fx3, %fx2;"
        );
    }
    out.push_str(
        "L_MGU19_XOK:\n\
         // @E4M3X2_F16X2 %hsg0 %sca\n\
         // @E4M3X2_F16X2 %hsg1 %scb\n\
         prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
         prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_bn16_substeps_xb(&mut out, "{%fg0, %fg1, %fg2, %fg3}", 0, 4);
    out.push_str(
        "    add.u32 %r38, %r25, 4;\n\
             setp.lt.u32 %p_nx, %r38, %r15;\n\
             shl.b32 %r28, %r38, 6; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd19, %rd5,  %rd20; @%p_nx ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd19];\n\
             add.u64 %rd19, %rd28, %rd20; @%p_nx ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];\n\
             shl.b32 %r28, %r38, 3; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd19, %rd6,  %rd20; @%p_nx ld.global.nc.b16 %hsg0, [%rd19];\n\
             add.u64 %rd19, %rd29, %rd20; @%p_nx ld.global.nc.b16 %hsg1, [%rd19];\n\
         // @E4M3X2_F16X2 %hsu0 %sca\n\
         // @E4M3X2_F16X2 %hsu1 %scb\n\
         prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
         prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_bn16_substeps_xb(&mut out, "{%fu0, %fu1, %fu2, %fu3}", 8, 12);
    out.push_str(
        "    @!%p_nx bra L_MGU19_RED;\n\
             shl.b32 %r28, %r38, 6; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd19, %rd26, %rd20; ld.global.nc.v4.u32 {%rw8,  %rw9,  %rw10, %rw11}, [%rd19];\n\
             add.u64 %rd19, %rd30, %rd20; ld.global.nc.v4.u32 {%rw12, %rw13, %rw14, %rw15}, [%rd19];\n\
             shl.b32 %r28, %r38, 3; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd19, %rd27, %rd20; ld.global.nc.b16 %hsu0, [%rd19];\n\
             add.u64 %rd19, %rd31, %rd20; ld.global.nc.b16 %hsu1, [%rd19];\n\
             mov.u32 %r25, %r38;\n\
             bra L_MGU19_KB;\n\
         L_MGU19_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r28, %r1, 9; shl.b32 %r29, %r2, 4; add.u32 %r28, %r28, %r29;\n\
             cvt.u64.u32 %rd9, %r28; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9 +    0], {%fg0, %fg1, %fg2, %fg3};\n\
             st.shared.v4.f32 [%rd9 + 2048], {%fu0, %fu1, %fu2, %fu3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_MGU19_NEXT_T0;\n\
             cvt.u64.u32 %rd10, %r29; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_v4(&mut out, "%rd10", "%fg0", "%fg1", "%fg2", "%fg3");
    out.push_str(
        "    mul.rn.f32 %fg0, %fg0, %fgsc2; mul.rn.f32 %fg1, %fg1, %fgsc2;\n\
             mul.rn.f32 %fg2, %fg2, %fgsc2; mul.rn.f32 %fg3, %fg3, %fgsc2;\n\
             add.u64 %rd10, %rd10, 2048;\n",
    );
    emit_sk4_v4(&mut out, "%rd10", "%fu0", "%fu1", "%fu2", "%fu3");
    out.push_str(
        "    mul.rn.f32 %fu0, %fu0, %fusc2; mul.rn.f32 %fu1, %fu1, %fusc2;\n\
             mul.rn.f32 %fu2, %fu2, %fusc2; mul.rn.f32 %fu3, %fu3, %fusc2;\n\
             mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;\n\
             mul.rn.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fg1, %fg1, %ft1; mul.rn.f32 %fg1, %fg1, %fu1;\n\
             mul.rn.f32 %ft2, %fg2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 %fg2, %fg2, %ft2; mul.rn.f32 %fg2, %fg2, %fu2;\n\
             mul.rn.f32 %ft3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 %fg3, %fg3, %ft3; mul.rn.f32 %fg3, %fg3, %fu3;\n\
             shl.b32 %r28, %r4, 1; add.u32 %r28, %r6, %r28;\n\
             setp.lt.u32 %p3, %r28, %r10; @!%p3 bra L_MGU19_NEXT_T0;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;\n\
             ld.global.nc.u32 %r29, [%rd11];\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fg0;\n\
             st.global.f32 [%rd11 + 32], %fg2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r10; @!%p4 bra L_MGU19_NEXT_T0;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;\n\
             ld.global.nc.u32 %r29, [%rd11];\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fg1;\n\
             st.global.f32 [%rd11 + 32], %fg3;\n\
         L_MGU19_NEXT_T0:\n\
             add.u32 %r6, %r6, 8;\n\
             setp.ge.u32 %p7, %r6, %r10; @%p7 bra L_MGU19_EXIT;\n\
             bar.sync 0;\n\
             bra L_MGU19_T0;\n\
         L_MGU19_EXIT:\n\
             ret;\n}\n\n",
    );

    // 6b. sm120_nvfp4_moe_ptrtbl_zstc_down_bn16_p2_f32
    //     Grid: (H/16, min(m*8, 256), 1), Block: (128, 1, 1), SMEM: 2,048 B.
    out.push_str(
        "// ============================================================================\n\
         // Part 6b: sm120_nvfp4_moe_ptrtbl_zstc_down_bn16_p2_f32 (0-ULP BN=16 Down)\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_moe_ptrtbl_zstc_down_bn16_p2_f32(\n\
             .param .u64 p_act_in,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_ptrs,\n\
             .param .u64 p_scale2,\n\
             .param .u64 p_bucket_pairs,\n\
             .param .u64 p_bucket_wts,\n\
             .param .u64 p_bucket_cnt,\n\
             .param .u64 p_tmp_out,\n\
             .param .u64 p_stride,\n\
             .param .u32 p_off_dw,\n\
             .param .u32 p_off_ds,\n\
             .param .u32 p_H,\n\
             .param .u32 p_I,\n\
             .param .u32 p_max_m\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_red[2048];\n\
             .reg .pred %p<10>, %pr0, %p_nx;\n\
             .reg .b16  %hsa0, %hsa1, %hsb0, %hsb1;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<42>, %rw<16>, %rt<3>;\n\
             .reg .u64  %rd<36>;\n\
             .reg .f32  %fa<4>, %fx<8>, %fsc2, %fw;\n\
             ld.param.u64 %rd0,  [p_act_in];\n\
             ld.param.u64 %rd1,  [p_slab];\n\
             ld.param.u64 %rd32, [p_ptrs];\n\
             ld.param.u64 %rd2,  [p_scale2];\n\
             ld.param.u64 %rd3,  [p_bucket_pairs];\n\
             ld.param.u64 %rd4,  [p_bucket_wts];\n\
             ld.param.u64 %rd13, [p_bucket_cnt];\n\
             ld.param.u64 %rd17, [p_tmp_out];\n\
             ld.param.u64 %rd18, [p_stride];\n\
             ld.param.u32 %r26,  [p_off_dw]; ld.param.u32 %r27, [p_off_ds];\n\
             ld.param.u32 %r11,  [p_H]; ld.param.u32 %r12, [p_I]; ld.param.u32 %r34, [p_max_m];\n\
             mov.u32 %r35, %ctaid.y; add.u32 %r35, %r35, 256;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r35, [%rd8];\n\
             setp.eq.u32 %p0, %r35, 0xffffffff; @%p0 bra L_MDN19_EXIT;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_MDN19_EXIT;\n\
             setp.ne.u64 %p0, %rd32, 0; @%p0 bra L_MDN19_PTRS;\n\
             cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd18; add.u64 %rd8, %rd1, %rd8;\n\
             bra L_MDN19_BASE_OK;\n\
         L_MDN19_PTRS:\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd32, %rd8;\n\
             ld.global.nc.u64 %rd8, [%rd8];\n\
             setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_MDN19_EXIT;\n\
         L_MDN19_BASE_OK:\n\
             mul.lo.u32 %r37, %r35, 3;\n\
             cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;\n\
             ld.global.nc.f32 %fsc2, [%rd9 + 8];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             mul.wide.u32 %rd9,  %r7, %r14; cvt.u64.u32 %rd10, %r9; add.u64 %rd9,  %rd9,  %rd10;\n\
             mul.wide.u32 %rd11, %r8, %r14; add.u64 %rd11, %rd11, %rd10;\n\
             cvt.u64.u32 %rd5, %r26; add.u64 %rd5, %rd8, %rd5; add.u64 %rd28, %rd5, %rd11; add.u64 %rd5, %rd5, %rd9;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             mul.wide.u32 %rd9,  %r7, %r13; cvt.u64.u32 %rd10, %r16; add.u64 %rd9,  %rd9,  %rd10;\n\
             mul.wide.u32 %rd11, %r8, %r13; add.u64 %rd11, %rd11, %rd10;\n\
             cvt.u64.u32 %rd6, %r27; add.u64 %rd6, %rd8, %rd6; add.u64 %rd29, %rd6, %rd11; add.u64 %rd6, %rd6, %rd9;\n\
             mul.wide.u32 %rd9, %r35, %r34; shl.b64 %rd9, %rd9, 2;\n\
             add.u64 %rd14, %rd3, %rd9; add.u64 %rd15, %rd4, %rd9;\n\
             shr.u32 %r15, %r12, 7;\n\
             mov.u32 %r6, 0;\n\
         L_MDN19_T0:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_MDN19_EXIT;\n\
             add.u32 %r17, %r6, %r3;\n\
             setp.lt.u32 %pr0, %r17, %r10;\n\
             mov.u64 %rd7, %rd0;\n\
             @!%pr0 bra L_MDN19_XP_OK;\n\
             cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd14, %rd9;\n\
             ld.global.nc.u32 %r17, [%rd9];\n\
             mul.wide.u32 %rd7, %r17, %r12; shl.b32 %r18, %r4, 5; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         L_MDN19_XP_OK:\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.u32 %r25, %r1;\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_MDN19_RED;\n\
             shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd19, %rd5,  %rd20; ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd19];\n\
             add.u64 %rd19, %rd28, %rd20; ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd19, %rd6,  %rd20; ld.global.nc.b16 %hsa0, [%rd19];\n\
             add.u64 %rd19, %rd29, %rd20; ld.global.nc.b16 %hsa1, [%rd19];\n\
         L_MDN19_KB:\n\
             add.u32 %r38, %r25, 4;\n\
             setp.lt.u32 %p_nx, %r38, %r15;\n\
             shl.b32 %r28, %r38, 6; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd19, %rd5,  %rd20; @%p_nx ld.global.nc.v4.u32 {%rw8,  %rw9,  %rw10, %rw11}, [%rd19];\n\
             add.u64 %rd19, %rd28, %rd20; @%p_nx ld.global.nc.v4.u32 {%rw12, %rw13, %rw14, %rw15}, [%rd19];\n\
             shl.b32 %r28, %r38, 3; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd19, %rd6,  %rd20; @%p_nx ld.global.nc.b16 %hsb0, [%rd19];\n\
             add.u64 %rd19, %rd29, %rd20; @%p_nx ld.global.nc.b16 %hsb1, [%rd19];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
         // @E4M3X2_F16X2 %hsa0 %sca\n\
         // @E4M3X2_F16X2 %hsa1 %scb\n\
         prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
         prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    let emit_bn16_substeps_w = |out: &mut String, wa_base: usize, wb_base: usize| {
        for sub in 0..8usize {
            let wa = format!("%rw{}", wa_base + (sub >> 1));
            let wb = format!("%rw{}", wb_base + (sub >> 1));
            let is_hi = (sub & 1) != 0;
            let sca = if sub < 4 { "%sca0" } else { "%sca1" };
            let scb = if sub < 4 { "%scb0" } else { "%scb1" };
            let x_off = sub * 16;
            let _ = writeln!(
                out,
                "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
                 \x20   @%pr0 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {x_off}];\n\
                 \x20   @%pr0 cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;\n\
                 \x20   @%pr0 cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;"
            );
            if is_hi {
                let _ = writeln!(
                    out,
                    "    shr.u32 %r36, {wa}, 16;\n\
                     \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20   shr.u32 %r36, {wb}, 16;\n\
                     \x20   // @SM120_E2M1X4_F16X2 %r36 %ma1 %ma3\n\
                     \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                     \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                     \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                     \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
                );
            }
        }
    };
    emit_bn16_substeps_w(&mut out, 0, 4);
    out.push_str(
        "    @!%p_nx bra L_MDN19_RED;\n\
             mov.u32 %r25, %r38;\n\
             add.u32 %r38, %r25, 4;\n\
             setp.lt.u32 %p_nx, %r38, %r15;\n\
             shl.b32 %r28, %r38, 6; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd19, %rd5,  %rd20; @%p_nx ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd19];\n\
             add.u64 %rd19, %rd28, %rd20; @%p_nx ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];\n\
             shl.b32 %r28, %r38, 3; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd19, %rd6,  %rd20; @%p_nx ld.global.nc.b16 %hsa0, [%rd19];\n\
             add.u64 %rd19, %rd29, %rd20; @%p_nx ld.global.nc.b16 %hsa1, [%rd19];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
         // @E4M3X2_F16X2 %hsb0 %sca\n\
         // @E4M3X2_F16X2 %hsb1 %scb\n\
         prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
         prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_bn16_substeps_w(&mut out, 8, 12);
    out.push_str(
        "    @!%p_nx bra L_MDN19_RED;\n\
             mov.u32 %r25, %r38;\n\
             bra L_MDN19_KB;\n\
         L_MDN19_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r28, %r1, 9; shl.b32 %r29, %r2, 4; add.u32 %r28, %r28, %r29;\n\
             cvt.u64.u32 %rd9, %r28; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_MDN19_NEXT_T0;\n\
             cvt.u64.u32 %rd10, %r29; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_v4(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             shl.b32 %r28, %r4, 1; add.u32 %r28, %r6, %r28;\n\
             setp.lt.u32 %p3, %r28, %r10; @!%p3 bra L_MDN19_NEXT_T0;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2;\n\
             add.u64 %rd12, %rd14, %rd11; ld.global.nc.u32 %r29, [%rd12];\n\
             add.u64 %rd12, %rd15, %rd11; ld.global.nc.f32 %fw,  [%rd12];\n\
             mul.rn.f32 %fa0, %fa0, %fw; mul.rn.f32 %fa2, %fa2, %fw;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fa0;\n\
             st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r10; @!%p4 bra L_MDN19_NEXT_T0;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2;\n\
             add.u64 %rd12, %rd14, %rd11; ld.global.nc.u32 %r29, [%rd12];\n\
             add.u64 %rd12, %rd15, %rd11; ld.global.nc.f32 %fw,  [%rd12];\n\
             mul.rn.f32 %fa1, %fa1, %fw; mul.rn.f32 %fa3, %fa3, %fw;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fa1;\n\
             st.global.f32 [%rd11 + 32], %fa3;\n\
         L_MDN19_NEXT_T0:\n\
             add.u32 %r6, %r6, 8;\n\
             setp.ge.u32 %p7, %r6, %r10; @%p7 bra L_MDN19_EXIT;\n\
             bar.sync 0;\n\
             bra L_MDN19_T0;\n\
         L_MDN19_EXIT:\n\
             ret;\n}\n\n",
    );
    out
}

/// Build `ptx_sm120_fast19.rs` PTX for any SM80+ target (`sm_80`, `sm_86`, `sm_89`, `sm_120a`, `sm_121a`).
pub fn build_fast19_ptx(cc_major: u32, cc_minor: u32, target_arch: &str) -> String {
    let mut raw = build_part1_s8_row_prefill_ptx();
    raw.push_str(&build_part5_hc_down_bn16_sk8_ptx());
    raw.push_str(&build_part6_moe_bn16_p2_ptx());
    let force_sm80 = std::env::var("COCOON_FORCE_SM80_FP8").ok().as_deref() == Some("1");
    let has_hw_e4m3 = (cc_major > 8 || (cc_major == 8 && cc_minor >= 9)) && !force_sm80;
    let has_hw_e2m1 = cc_major >= 12 && !force_sm80;
    let part4 = if has_hw_e4m3 {
        build_part4_fp8_g128_prefill_ptx()
    } else {
        String::new()
    };
    let ptx_ver = if cc_major >= 12 {
        "8.7"
    } else if cc_major == 8 && cc_minor == 9 {
        "8.4"
    } else {
        "8.0"
    };
    let mut pre = String::with_capacity(raw.len() + part4.len() + 24_576);
    let _ = writeln!(pre, ".version {ptx_ver}\n.target {target_arch}\n.address_size 64\n");
    for line in raw.lines() {
        let trim = line.trim();
        if let Some(rest) = trim.strip_prefix("// @E4M3X2_F16X2 ") {
            if has_hw_e4m3 {
                let t: Vec<&str> = rest.split_whitespace().collect();
                debug_assert_eq!(t.len(), 2);
                let _ = writeln!(pre, "    cvt.rn.f16x2.e4m3x2 {}, {};", t[1], t[0]);
                continue;
            }
        }
        if let Some(rest) = trim.strip_prefix("// @SM120_E2M1X4_F16X2 ") {
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 3);
            if has_hw_e2m1 {
                let (src, dlo, dhi) = (t[0], t[1], t[2]);
                let _ = writeln!(
                    pre,
                    "    {{\n\
                     \x20       .reg .b8 %_b0, %_b1, %_b2, %_b3;\n\
                     \x20       mov.b32 {{%_b0, %_b1, %_b2, %_b3}}, {src};\n\
                     \x20       cvt.rn.f16x2.e2m1x2 {dlo}, %_b0;\n\
                     \x20       cvt.rn.f16x2.e2m1x2 {dhi}, %_b1;\n\
                     \x20   }}"
                );
            } else {
                let _ = writeln!(pre, "    // @E2M1X4_F16X2 {} {} {} %rt0 %rt1 %rt2", t[0], t[1], t[2]);
            }
            continue;
        }
        pre.push_str(line);
        pre.push('\n');
    }
    pre.push_str(&part4);
    if has_hw_e4m3 && has_hw_e2m1 {
        pre
    } else {
        crate::build_sm80_safe_fp8_fp4_ptx(&pre, cc_major, cc_minor)
    }
}
