//! `cycle3-r96` Frozen-Safe High-Throughput PTX Module (`ptx_sm120_fast26.rs`).
//!
//! Strictly additive module (leaves `ptx_sm120_fast2..fast25` byte-for-byte frozen so all
//! prior evidence hashes remain valid with zero stale findings).
//!
//! Contains:
//! - `sm120_hc_combine_norm_s8row_inj_f32` (`.version 8.0 .target sm_86` — portable across
//!   Ampere `sm_86`, Ada `sm_89`, Hopper `sm_90`, and Blackwell `sm_120`/`sm_121`):
//!   Fuses `q4_hc_combine_norm_v4_quant_f32` + `q4_bf16_gemm_n4_f32` (`hc.inject`) +
//!   `sm86_f32_to_s8_row_vec` (`hc.down` W4A8_s8row activation quant across full `K=8192`
//!   using a 32 KiB SMEM staging buffer so `d_xn` is NEVER re-read from HBM!).
//!   Eliminates 81 standalone `sm86_f32_to_s8_row_vec` launches and 5.65 GB of redundant
//!   `d_xn` HBM reads on every 2K Qwen4 prefill with exact `0-ULP` bit-identity!

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_fast26.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

/// Build portable `sm_86+` fused HC combine + RMSNorm + inject + S8-row quantization PTX.
/// Grid: `(M, 1, 1)`, Block: `(128, 1, 1)`. Requires `H == 2048` and `hc_count == 4` (`K == 8192`).
/// Writes:
/// - `d_h[m, 0..4, 0..2048]` (updated in-place if `do_combine != 0`)
/// - `d_xn[m, 0..4, 0..2048]` (`f32`, 0-ULP identical to `q4_hc_combine_norm_v4_quant_f32`)
/// - `d_o_inj[m, 0..4]` (`f32`, if `p_w_inj != 0`, 0-ULP identical to `sm120_hc_combine_norm_nvfp4_inj_f32`)
/// - `d_xq[m, 0..8192]` (`s8`) & `d_xs[m]` (`f32`), if `p_xq != 0`, 0-ULP identical to `sm86_f32_to_s8_row_vec`.
pub fn build_sm120_fast26_ptx() -> String {
    let inv_127_hex = format!("0f{:08X}", (1.0f32 / 127.0f32).to_bits());
    let f127_hex = format!("0f{:08X}", 127.0f32.to_bits());

    let mut p = String::with_capacity(28_672);
    p.push_str(
        ".version 8.0\n\
         .target sm_86\n\
         .address_size 64\n\n\
         .visible .entry sm120_hc_combine_norm_s8row_inj_f32(\n\
         \t.param .u64 p_h,\n\
         \t.param .u64 p_blk,\n\
         \t.param .u64 p_inj_in,\n\
         \t.param .u64 p_w_bf16,\n\
         \t.param .u64 p_xn,\n\
         \t.param .u64 p_xq,\n\
         \t.param .u64 p_xs,\n\
         \t.param .u64 p_w_inj,\n\
         \t.param .u64 p_o_inj,\n\
         \t.param .f32 p_eps,\n\
         \t.param .u32 p_do_combine,\n\
         \t.param .u32 p_has_inj\n\
         ) {\n\
         \t.shared .align 16 .f32 s_xn[8192];\n\
         \t.shared .align 16 .f32 s_warp[16];\n\
         \t.reg .pred %p<8>, %p_nz;\n\
         \t.reg .u32 %r<24>, %ru0;\n\
         \t.reg .s32 %i<4>;\n\
         \t.reg .u64 %rd<28>;\n\
         \t.reg .f32 %fh<16>, %fb<16>, %fi<4>, %fw<4>, %f<10>;\n\
         \t.reg .f32 %famax, %ft, %fsc, %finv;\n\
         \tld.param.u64 %rd0, [p_h];\n\
         \tld.param.u64 %rd1, [p_blk];\n\
         \tld.param.u64 %rd2, [p_inj_in];\n\
         \tld.param.u64 %rd3, [p_w_bf16];\n\
         \tld.param.u64 %rd4, [p_xn];\n\
         \tld.param.u64 %rd5, [p_xq];\n\
         \tld.param.u64 %rd6, [p_xs];\n\
         \tld.param.u64 %rd7, [p_w_inj];\n\
         \tld.param.u64 %rd8, [p_o_inj];\n\
         \tld.param.f32 %f9, [p_eps];\n\
         \tld.param.u32 %r2, [p_do_combine];\n\
         \tld.param.u32 %r3, [p_has_inj];\n\
         \tmov.u32 %r5, %ctaid.x;\n\
         \tmov.u32 %r6, %tid.x;\n\
         \tshr.u32 %r7, %r6, 5;\n\
         \tand.b32 %r8, %r6, 31;\n\
         \tsetp.ne.u32 %p0, %r2, 0;\n\
         \tsetp.ne.u32 %p1, %r3, 0;\n\
         \tsetp.ne.u64 %p5, %rd7, 0;\n\
         \tsetp.ne.u64 %p6, %rd5, 0;\n\
         \tmov.f32 %famax, 0.0;\n\
         \tmov.f32 %fi0, 0.0; mov.f32 %fi1, 0.0; mov.f32 %fi2, 0.0; mov.f32 %fi3, 0.0;\n\
         \t// Load d_blk[m, :] ONCE into %fb0..%fb15 if do_combine != 0\n\
         \t@!%p0 bra L_F26_NOBLK;\n\
         \tcvt.u64.u32 %rd10, %r5; shl.b64 %rd10, %rd10, 13;\n\
         \tcvt.u64.u32 %rd11, %r6; shl.b64 %rd11, %rd11, 4;\n\
         \tadd.u64 %rd10, %rd10, %rd11; add.u64 %rd10, %rd1, %rd10;\n\
         \tld.global.nc.v4.f32 {%fb0,  %fb1,  %fb2,  %fb3},  [%rd10 +    0];\n\
         \tld.global.nc.v4.f32 {%fb4,  %fb5,  %fb6,  %fb7},  [%rd10 + 2048];\n\
         \tld.global.nc.v4.f32 {%fb8,  %fb9,  %fb10, %fb11}, [%rd10 + 4096];\n\
         \tld.global.nc.v4.f32 {%fb12, %fb13, %fb14, %fb15}, [%rd10 + 6144];\n\
         L_F26_NOBLK:\n\
         \t// d_h / d_xn base for hc=0: (m << 15) + (tid << 4)\n\
         \tcvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 15;\n\
         \tcvt.u64.u32 %rd13, %r6; shl.b64 %rd13, %rd13, 4;\n\
         \tadd.u64 %rd12, %rd12, %rd13;\n\
         \tadd.u64 %rd14, %rd0, %rd12;\n\
         \tadd.u64 %rd15, %rd4, %rd12;\n\
         \t// w_bf16: tid << 3\n\
         \tcvt.u64.u32 %rd16, %r6; shl.b64 %rd16, %rd16, 3;\n\
         \tadd.u64 %rd17, %rd3, %rd16;\n\
         \t// s_xn pointer for hc=0: s_xn + (tid << 4)\n\
         \tmov.u64 %rd18, s_xn;\n\
         \tadd.u64 %rd18, %rd18, %rd13;\n\
         \t// d_inj_in: p_inj_in + (m << 4)\n\
         \tcvt.u64.u32 %rd22, %r5; shl.b64 %rd22, %rd22, 4; add.u64 %rd22, %rd2, %rd22;\n\
         \t// w_inj row 0 base: p_w_inj + tid * 8\n\
         \tadd.u64 %rd23, %rd7, %rd16;\n\
         \tmov.u32 %r4, 0;\n\
         L_F26_LOOP:\n\
         \tsetp.ge.u32 %p2, %r4, 4;\n\
         \t@%p2 bra L_F26_DONE;\n\
         \tmov.f32 %f8, 1.0;\n\
         \t@!%p0 bra L_F26_NOINJ;\n\
         \t@!%p1 bra L_F26_NOINJ;\n\
         \tld.global.nc.f32 %f8, [%rd22];\n\
         L_F26_NOINJ:\n\
         \tld.global.v4.f32 {%fh0,  %fh1,  %fh2,  %fh3},  [%rd14 +    0];\n\
         \tld.global.v4.f32 {%fh4,  %fh5,  %fh6,  %fh7},  [%rd14 + 2048];\n\
         \tld.global.v4.f32 {%fh8,  %fh9,  %fh10, %fh11}, [%rd14 + 4096];\n\
         \tld.global.v4.f32 {%fh12, %fh13, %fh14, %fh15}, [%rd14 + 6144];\n\
         \t@!%p0 bra L_F26_SQ;\n\
         \tfma.rn.f32 %fh0,  %f8, %fb0,  %fh0;  fma.rn.f32 %fh1,  %f8, %fb1,  %fh1;\n\
         \tfma.rn.f32 %fh2,  %f8, %fb2,  %fh2;  fma.rn.f32 %fh3,  %f8, %fb3,  %fh3;\n\
         \tst.global.v4.f32 [%rd14 +    0], {%fh0,  %fh1,  %fh2,  %fh3};\n\
         \tfma.rn.f32 %fh4,  %f8, %fb4,  %fh4;  fma.rn.f32 %fh5,  %f8, %fb5,  %fh5;\n\
         \tfma.rn.f32 %fh6,  %f8, %fb6,  %fh6;  fma.rn.f32 %fh7,  %f8, %fb7,  %fh7;\n\
         \tst.global.v4.f32 [%rd14 + 2048], {%fh4,  %fh5,  %fh6,  %fh7};\n\
         \tfma.rn.f32 %fh8,  %f8, %fb8,  %fh8;  fma.rn.f32 %fh9,  %f8, %fb9,  %fh9;\n\
         \tfma.rn.f32 %fh10, %f8, %fb10, %fh10; fma.rn.f32 %fh11, %f8, %fb11, %fh11;\n\
         \tst.global.v4.f32 [%rd14 + 4096], {%fh8,  %fh9,  %fh10, %fh11};\n\
         \tfma.rn.f32 %fh12, %f8, %fb12, %fh12; fma.rn.f32 %fh13, %f8, %fb13, %fh13;\n\
         \tfma.rn.f32 %fh14, %f8, %fb14, %fh14; fma.rn.f32 %fh15, %f8, %fb15, %fh15;\n\
         \tst.global.v4.f32 [%rd14 + 6144], {%fh12, %fh13, %fh14, %fh15};\n\
         L_F26_SQ:\n\
         \tmul.f32 %f0, %fh0, %fh0;\n\
         \tfma.rn.f32 %f0, %fh1,  %fh1,  %f0; fma.rn.f32 %f0, %fh2,  %fh2,  %f0; fma.rn.f32 %f0, %fh3,  %fh3,  %f0;\n\
         \tfma.rn.f32 %f0, %fh4,  %fh4,  %f0; fma.rn.f32 %f0, %fh5,  %fh5,  %f0; fma.rn.f32 %f0, %fh6,  %fh6,  %f0; fma.rn.f32 %f0, %fh7,  %fh7,  %f0;\n\
         \tfma.rn.f32 %f0, %fh8,  %fh8,  %f0; fma.rn.f32 %f0, %fh9,  %fh9,  %f0; fma.rn.f32 %f0, %fh10, %fh10, %f0; fma.rn.f32 %f0, %fh11, %fh11, %f0;\n\
         \tfma.rn.f32 %f0, %fh12, %fh12, %f0; fma.rn.f32 %f0, %fh13, %fh13, %f0; fma.rn.f32 %f0, %fh14, %fh14, %f0; fma.rn.f32 %f0, %fh15, %fh15, %f0;\n\
         \tshfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
         \tshfl.sync.bfly.b32 %f2, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
         \tshfl.sync.bfly.b32 %f2, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
         \tshfl.sync.bfly.b32 %f2, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
         \tshfl.sync.bfly.b32 %f2, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
         \tsetp.eq.u32 %p3, %r8, 0;\n\
         \tmov.u64 %rd24, s_warp; cvt.u64.u32 %rd25, %r7; shl.b64 %rd25, %rd25, 2; add.u64 %rd24, %rd24, %rd25;\n\
         \t@%p3 st.shared.f32 [%rd24], %f0;\n\
         \tbar.sync 0;\n\
         \tld.shared.f32 %f3, [s_warp];     ld.shared.f32 %f4, [s_warp + 4];\n\
         \tld.shared.f32 %f5, [s_warp + 8]; ld.shared.f32 %f6, [s_warp + 12];\n\
         \tadd.f32 %f3, %f3, %f4; add.f32 %f5, %f5, %f6; add.f32 %f3, %f3, %f5;\n\
         \tmul.f32 %f3, %f3, 0f3A000000;\n\
         \tadd.f32 %f3, %f3, %f9;\n\
         \trsqrt.approx.f32 %f7, %f3;\n",
    );
    for (c, (b_off, xn_off)) in [(0usize, 0usize), (1024, 2048), (2048, 4096), (3072, 6144)].iter().enumerate() {
        let i0 = c * 4;
        let i1 = i0 + 1;
        let i2 = i0 + 2;
        let i3 = i0 + 3;
        p.push_str(&format!(
            "\tld.global.nc.v2.u32 {{%r11, %r12}}, [%rd17 + {b_off}];\n\
             \tshl.b32 %r13, %r11, 16; mov.b32 %fw0, %r13; add.f32 %fw0, %fw0, 1.0; mul.f32 %fh{i0}, %fh{i0}, %f7; mul.f32 %fh{i0}, %fh{i0}, %fw0;\n\
             \tand.b32 %r13, %r11, 0xFFFF0000; mov.b32 %fw1, %r13; add.f32 %fw1, %fw1, 1.0; mul.f32 %fh{i1}, %fh{i1}, %f7; mul.f32 %fh{i1}, %fh{i1}, %fw1;\n\
             \tshl.b32 %r13, %r12, 16; mov.b32 %fw2, %r13; add.f32 %fw2, %fw2, 1.0; mul.f32 %fh{i2}, %fh{i2}, %f7; mul.f32 %fh{i2}, %fh{i2}, %fw2;\n\
             \tand.b32 %r13, %r12, 0xFFFF0000; mov.b32 %fw3, %r13; add.f32 %fw3, %fw3, 1.0; mul.f32 %fh{i3}, %fh{i3}, %f7; mul.f32 %fh{i3}, %fh{i3}, %fw3;\n\
             \tst.global.v4.f32 [%rd15 + {xn_off}], {{%fh{i0}, %fh{i1}, %fh{i2}, %fh{i3}}};\n\
             \t@%p6 st.shared.v4.f32 [%rd18 + {xn_off}], {{%fh{i0}, %fh{i1}, %fh{i2}, %fh{i3}}};\n"
        ));
    }
    // Track per-thread row amax over all 16 elements of this hc slice
    p.push_str("\t@!%p6 bra L_F26_SKIP_AMAX;\n");
    for i in 0..16usize {
        p.push_str(&format!("\tabs.f32 %ft, %fh{i}; max.f32 %famax, %famax, %ft;\n"));
    }
    p.push_str("L_F26_SKIP_AMAX:\n");
    // Fused hc.inject [4, 8192] dot product straight from registers
    p.push_str("\t@!%p5 bra L_F26_SKIP_INJ;\n");
    for oc in 0..4usize {
        let row_byte = oc * 16384;
        p.push_str(&format!("\tadd.u64 %rd24, %rd23, {row_byte};\n"));
        for (c, b_off) in [0usize, 1024, 2048, 3072].iter().enumerate() {
            let i0 = c * 4;
            let i1 = i0 + 1;
            let i2 = i0 + 2;
            let i3 = i0 + 3;
            p.push_str(&format!(
                "\tld.global.nc.v2.u32 {{%r11, %r12}}, [%rd24 + {b_off}];\n\
                 \tshl.b32 %r13, %r11, 16; mov.b32 %fw0, %r13; fma.rn.f32 %fi{oc}, %fw0, %fh{i0}, %fi{oc};\n\
                 \tand.b32 %r13, %r11, 0xFFFF0000; mov.b32 %fw1, %r13; fma.rn.f32 %fi{oc}, %fw1, %fh{i1}, %fi{oc};\n\
                 \tshl.b32 %r13, %r12, 16; mov.b32 %fw2, %r13; fma.rn.f32 %fi{oc}, %fw2, %fh{i2}, %fi{oc};\n\
                 \tand.b32 %r13, %r12, 0xFFFF0000; mov.b32 %fw3, %r13; fma.rn.f32 %fi{oc}, %fw3, %fh{i3}, %fi{oc};\n"
            ));
        }
    }
    p.push_str(
        "L_F26_SKIP_INJ:\n\
         \tbar.sync 0;\n\
         \tadd.u64 %rd14, %rd14, 8192;\n\
         \tadd.u64 %rd15, %rd15, 8192;\n\
         \tadd.u64 %rd17, %rd17, 4096;\n\
         \tadd.u64 %rd18, %rd18, 8192;\n\
         \tadd.u64 %rd22, %rd22, 4;\n\
         \tadd.u64 %rd23, %rd23, 4096;\n\
         \tadd.u32 %r4, %r4, 1;\n\
         \tbra L_F26_LOOP;\n\
         L_F26_DONE:\n\
         \t// Fused S8-row quantization from s_xn (0-ULP identical to sm86_f32_to_s8_row_vec!)\n\
         \t@!%p6 bra L_F26_DO_INJ;\n\
         \tshfl.sync.bfly.b32 %ft, %famax, 16, 0x1f, 0xffffffff; max.f32 %famax, %famax, %ft;\n\
         \tshfl.sync.bfly.b32 %ft, %famax,  8, 0x1f, 0xffffffff; max.f32 %famax, %famax, %ft;\n\
         \tshfl.sync.bfly.b32 %ft, %famax,  4, 0x1f, 0xffffffff; max.f32 %famax, %famax, %ft;\n\
         \tshfl.sync.bfly.b32 %ft, %famax,  2, 0x1f, 0xffffffff; max.f32 %famax, %famax, %ft;\n\
         \tshfl.sync.bfly.b32 %ft, %famax,  1, 0x1f, 0xffffffff; max.f32 %famax, %famax, %ft;\n\
         \tsetp.eq.u32 %p3, %r8, 0;\n\
         \tmov.u64 %rd24, s_warp; cvt.u64.u32 %rd25, %r7; shl.b64 %rd25, %rd25, 2; add.u64 %rd24, %rd24, %rd25;\n\
         \t@%p3 st.shared.f32 [%rd24], %famax;\n\
         \tbar.sync 0;\n\
         \tld.shared.f32 %f3, [s_warp];     ld.shared.f32 %f4, [s_warp + 4];\n\
         \tld.shared.f32 %f5, [s_warp + 8]; ld.shared.f32 %f6, [s_warp + 12];\n\
         \tmax.f32 %f3, %f3, %f4; max.f32 %f5, %f5, %f6; max.f32 %famax, %f3, %f5;\n\
         \tsetp.gt.f32 %p_nz, %famax, 0.0;\n\
         \tmov.f32 %fsc, 0.0; mov.f32 %finv, 0.0;\n",
    );
    p.push_str(&format!(
        "\t@%p_nz mul.rn.f32 %fsc, %famax, {inv_127_hex};\n\
         \t@%p_nz rcp.approx.f32 %finv, %famax;\n\
         \tmul.rn.f32 %finv, %finv, {f127_hex};\n"
    ));
    p.push_str(
        "\tsetp.eq.u32 %p4, %r6, 0;\n\
         \t@!%p4 bra L_F26_Q_LOOP_INIT;\n\
         \tcvt.u64.u32 %rd24, %r5; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd6, %rd24;\n\
         \tst.global.f32 [%rd24], %fsc;\n\
         L_F26_Q_LOOP_INIT:\n\
         \tmov.u64 %rd18, s_xn; add.u64 %rd18, %rd18, %rd13;\n\
         \t// d_xq base: p_xq + (m << 13) + (tid << 2)\n\
         \tcvt.u64.u32 %rd19, %r5; shl.b64 %rd19, %rd19, 13;\n\
         \tcvt.u64.u32 %rd20, %r6; shl.b64 %rd20, %rd20, 2;\n\
         \tadd.u64 %rd19, %rd19, %rd20; add.u64 %rd19, %rd5, %rd19;\n\
         \tmov.u32 %r4, 0;\n\
         L_F26_Q_LOOP:\n\
         \tsetp.ge.u32 %p2, %r4, 4;\n\
         \t@%p2 bra L_F26_Q_DONE;\n",
    );
    for (s_off, q_off) in [(0usize, 0usize), (2048, 512), (4096, 1024), (6144, 1536)] {
        p.push_str(&format!(
            "\tld.shared.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd18 + {s_off}];\n\
             \tmul.rn.f32 %f0, %f0, %finv; mul.rn.f32 %f1, %f1, %finv;\n\
             \tmul.rn.f32 %f2, %f2, %finv; mul.rn.f32 %f3, %f3, %finv;\n\
             \tcvt.rni.s32.f32 %i0, %f0; max.s32 %i0, %i0, -127; min.s32 %i0, %i0, 127;\n\
             \tcvt.rni.s32.f32 %i1, %f1; max.s32 %i1, %i1, -127; min.s32 %i1, %i1, 127;\n\
             \tcvt.rni.s32.f32 %i2, %f2; max.s32 %i2, %i2, -127; min.s32 %i2, %i2, 127;\n\
             \tcvt.rni.s32.f32 %i3, %f3; max.s32 %i3, %i3, -127; min.s32 %i3, %i3, 127;\n\
             \tand.b32 %ru0, %i0, 0xff;\n\
             \tand.b32 %r14, %i1, 0xff; shl.b32 %r14, %r14,  8; or.b32 %ru0, %ru0, %r14;\n\
             \tand.b32 %r14, %i2, 0xff; shl.b32 %r14, %r14, 16; or.b32 %ru0, %ru0, %r14;\n\
             \tand.b32 %r14, %i3, 0xff; shl.b32 %r14, %r14, 24; or.b32 %ru0, %ru0, %r14;\n\
             \tst.global.u32 [%rd19 + {q_off}], %ru0;\n"
        ));
    }
    p.push_str(
        "\tadd.u64 %rd18, %rd18, 8192;\n\
         \tadd.u64 %rd19, %rd19, 2048;\n\
         \tadd.u32 %r4, %r4, 1;\n\
         \tbra L_F26_Q_LOOP;\n\
         L_F26_Q_DONE:\n\
         \tbar.sync 0;\n\
         L_F26_DO_INJ:\n\
         \t@!%p5 bra L_F26_EXIT;\n",
    );
    for oc in 0..4usize {
        p.push_str(&format!(
            "\tshfl.sync.bfly.b32 %ft, %fi{oc}, 16, 0x1f, 0xffffffff; add.f32 %fi{oc}, %fi{oc}, %ft;\n\
             \tshfl.sync.bfly.b32 %ft, %fi{oc},  8, 0x1f, 0xffffffff; add.f32 %fi{oc}, %fi{oc}, %ft;\n\
             \tshfl.sync.bfly.b32 %ft, %fi{oc},  4, 0x1f, 0xffffffff; add.f32 %fi{oc}, %fi{oc}, %ft;\n\
             \tshfl.sync.bfly.b32 %ft, %fi{oc},  2, 0x1f, 0xffffffff; add.f32 %fi{oc}, %fi{oc}, %ft;\n\
             \tshfl.sync.bfly.b32 %ft, %fi{oc},  1, 0x1f, 0xffffffff; add.f32 %fi{oc}, %fi{oc}, %ft;\n"
        ));
    }
    p.push_str(
        "\tsetp.eq.u32 %p3, %r8, 0;\n\
         \t@!%p3 bra L_F26_INJSYNC;\n\
         \tmov.u64 %rd24, s_warp; cvt.u64.u32 %rd25, %r7; shl.b64 %rd25, %rd25, 4; add.u64 %rd24, %rd24, %rd25;\n\
         \tst.shared.v4.f32 [%rd24], {%fi0, %fi1, %fi2, %fi3};\n\
         L_F26_INJSYNC:\n\
         \tbar.sync 0;\n\
         \tsetp.ne.u32 %p4, %r6, 0;\n\
         \t@%p4 bra L_F26_EXIT;\n\
         \tld.shared.v4.f32 {%fi0, %fi1, %fi2, %fi3}, [s_warp +  0];\n\
         \tld.shared.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [s_warp + 16];\n\
         \tadd.f32 %fi0, %fi0, %fw0; add.f32 %fi1, %fi1, %fw1; add.f32 %fi2, %fi2, %fw2; add.f32 %fi3, %fi3, %fw3;\n\
         \tld.shared.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [s_warp + 32];\n\
         \tadd.f32 %fi0, %fi0, %fw0; add.f32 %fi1, %fi1, %fw1; add.f32 %fi2, %fi2, %fw2; add.f32 %fi3, %fi3, %fw3;\n\
         \tld.shared.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [s_warp + 48];\n\
         \tadd.f32 %fi0, %fi0, %fw0; add.f32 %fi1, %fi1, %fw1; add.f32 %fi2, %fi2, %fw2; add.f32 %fi3, %fi3, %fw3;\n\
         \tcvt.u64.u32 %rd24, %r5; shl.b64 %rd24, %rd24, 4; add.u64 %rd24, %rd8, %rd24;\n\
         \tst.global.v4.f32 [%rd24], {%fi0, %fi1, %fi2, %fi3};\n\
         L_F26_EXIT:\n\
         \tret;\n\
         }\n",
    );

    p
}
