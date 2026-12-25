//! Arena B V17 Domination Suite (`ptx_sm120_fast17.rs`):
//!   Part 1 — High-Bandwidth Zero-HMMA Vectorized W4A32 NVFP4 Decode (`M = 1..64`, `K % 512 == 0`):
//!     1a. `sm120_nvfp4_w4a32_gemv_m1_f32`    - M=1 fast path: 4 rows/warp (16 rows/CTA), ZERO SMEM,
//!                                               ZERO bar.sync, X loaded once per 4 rows (4x L1TEX cut).
//!     1b. `sm120_nvfp4_w4a32_gemv_bm8_f32`   - M=2..64 path: 2 rows/warp (16 rows/CTA), 16 KiB
//!                                               bank-swizzled SMEM X, unpacks W once across m_tile=1..8.
//!     2a. `sm120_nvfp4_w4a32_swiglu_m1_f32`  - M=1 fused Gate+Up+SwiGLU: 2 rows/warp (4 matrices/warp),
//!                                               ZERO SMEM, X loaded once per 4 weight rows.
//!     2b. `sm120_nvfp4_w4a32_swiglu_bm8_f32` - M=2..64 fused Gate+Up+SwiGLU: 1 row/warp (8 rows/CTA),
//!                                               16 KiB bank-swizzled SMEM X.
//!     3a. `sm120_nvfp4_w4a32_multi3_m1_f32`  - M=1 1-launch 2/3-matrix decode (QKV / QKV+Z+BA).
//!     3b. `sm120_nvfp4_w4a32_multi3_bm8_f32` - M=2..64 1-launch 2/3-matrix decode.
//!
//! All `m1` and `bm8` variants execute the exact same 16-element K-chunk left-to-right FMA order
//! (`lane * 16`, stride `512`) and warp butterfly reduction (`16,8,4,2,1`), guaranteeing 0-ULP
//! bitwise batch invariance across `M = 1..64` while delivering W4A32 precision and >93% HBM BW.
//!
//! Brand-new PTX module (never loaded on Hopper `use_hopper_wgmma`, leaving all frozen
//! Hopper and prior PTX module hashes 0-ULP untouched).

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_fast17.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

/// Unpack 8 E2M1 nibbles in `wreg` into 8 F32 values `%w0..%w7`.
/// Clobbers `%rw_hi, %wf0..%wf3, %hs0, %hs1`.
fn emit_unpack_e2m1x8_f32(out: &mut String, wreg: &str) {
    let _ = writeln!(
        out,
        "    // @SM120_E2M1X4_F16X2 {wreg} %wf0 %wf1\n\
         \x20   shr.u32 %rw_hi, {wreg}, 16;\n\
         \x20   // @SM120_E2M1X4_F16X2 %rw_hi %wf2 %wf3\n\
         \x20   mov.b32 {{%hs0, %hs1}}, %wf0; cvt.f32.f16 %w0, %hs0; cvt.f32.f16 %w1, %hs1;\n\
         \x20   mov.b32 {{%hs0, %hs1}}, %wf1; cvt.f32.f16 %w2, %hs0; cvt.f32.f16 %w3, %hs1;\n\
         \x20   mov.b32 {{%hs0, %hs1}}, %wf2; cvt.f32.f16 %w4, %hs0; cvt.f32.f16 %w5, %hs1;\n\
         \x20   mov.b32 {{%hs0, %hs1}}, %wf3; cvt.f32.f16 %w6, %hs0; cvt.f32.f16 %w7, %hs1;"
    );
}

/// Decode one E4M3 scale byte in `u32` reg `sc_u32` into F32 reg `dst_f32`.
/// Clobbers `%hsa, %wf0, %hs0, %hs1`.
fn emit_e4m3_u8_to_f32(out: &mut String, sc_u32: &str, dst_f32: &str) {
    let _ = writeln!(
        out,
        "    cvt.u16.u32 %hsa, {sc_u32};\n\
         \x20   // @E4M3X2_F16X2 %hsa %wf0\n\
         \x20   mov.b32 {{%hs0, %hs1}}, %wf0; cvt.f32.f16 {dst_f32}, %hs0;"
    );
}

/// 8-element dot product `w0..w7 . fx0..fx7` into `dst`.
fn emit_dot8_from_regs(out: &mut String, dst: &str, init: bool) {
    let first = if init {
        format!("mul.rn.f32 {dst}, %w0, %fx0;")
    } else {
        format!("fma.rn.f32 {dst}, %w0, %fx0, {dst};")
    };
    let _ = writeln!(
        out,
        "    {first}\n\
         \x20   fma.rn.f32 {dst}, %w1, %fx1, {dst};\n\
         \x20   fma.rn.f32 {dst}, %w2, %fx2, {dst};\n\
         \x20   fma.rn.f32 {dst}, %w3, %fx3, {dst};\n\
         \x20   fma.rn.f32 {dst}, %w4, %fx4, {dst};\n\
         \x20   fma.rn.f32 {dst}, %w5, %fx5, {dst};\n\
         \x20   fma.rn.f32 {dst}, %w6, %fx6, {dst};\n\
         \x20   fma.rn.f32 {dst}, %w7, %fx7, {dst};"
    );
}

/// Load 8 floats from swizzled SMEM `s_x` at `(mi * 128 + q_pair * 32 + lane) * 16` into `%fx0..%fx7`
/// and dot with `%w0..%w7` into `dst`.
/// `smem_lane_base` holds `cvta.to.shared(s_x) + lane * 16`.
/// `q0_off` is `0` for lo8 (`q=0,1`) or `1024` for hi8 (`q=2,3`).
fn emit_dot8_from_smem(out: &mut String, base: &str, mi: usize, q0_off: usize, dst: &str, init: bool) {
    let off0 = mi * 2048 + q0_off;
    let off1 = off0 + 512;
    let first = if init {
        format!("mul.rn.f32 {dst}, %w0, %fx0;")
    } else {
        format!("fma.rn.f32 {dst}, %w0, %fx0, {dst};")
    };
    let _ = writeln!(
        out,
        "    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{base} + {off0}];\n\
         \x20   {first}\n\
         \x20   fma.rn.f32 {dst}, %w1, %fx1, {dst};\n\
         \x20   fma.rn.f32 {dst}, %w2, %fx2, {dst};\n\
         \x20   fma.rn.f32 {dst}, %w3, %fx3, {dst};\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{base} + {off1}];\n\
         \x20   fma.rn.f32 {dst}, %w4, %fx0, {dst};\n\
         \x20   fma.rn.f32 {dst}, %w5, %fx1, {dst};\n\
         \x20   fma.rn.f32 {dst}, %w6, %fx2, {dst};\n\
         \x20   fma.rn.f32 {dst}, %w7, %fx3, {dst};"
    );
}

/// Emit cooperative 256-thread load of `[m_tile, 512]` F32 `X` from `%rd_x_base` (`p_x + (m0*K + k_off)*4`)
/// with row byte stride `%rd_x_stride` (`K*4`) into bank-swizzled SMEM `s_x[mi * 2048 + (q*32 + lane)*16]`.
/// Uses `%r_tid` (`0..255`), `%r_mt` (`m_tile` 1..8), `%r_sm_base` (`s_x`), and temporaries `%r14..%r18, %rd14, %fx0..%fx3, %p2`.
fn emit_coop_load_x_to_smem_256(out: &mut String, lbl_prefix: &str) {
    // 256 threads load 2 rows of 128 float4s per iteration (4 iterations max for m_tile <= 8):
    //   tid_row = tid >> 7 (0 or 1), sub_f4 = tid & 127 (0..127)
    //   lane_s = sub_f4 >> 2 (0..31), q_s = sub_f4 & 3 (0..3)
    //   smem_off_in_row = (q_s * 32 + lane_s) * 16 = ((sub_f4 & 3) << 9) | ((sub_f4 >> 2) << 4)
    //   gmem_off_in_row = sub_f4 * 16
    for pair in 0..4usize {
        let mi_base = pair * 2;
        let _ = writeln!(
            out,
            "    add.u32 %r14, %r_tid_row, {mi_base};\n\
             \x20   setp.ge.u32 %p2, %r14, %r_mt; @%p2 bra {lbl_prefix}_S{pair};\n\
             \x20   cvt.u64.u32 %rd14, %r14; mul.lo.u64 %rd14, %rd14, %rd_x_stride;\n\
             \x20   add.u64 %rd14, %rd_x_load, %rd14;\n\
             \x20   ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd14];\n\
             \x20   shl.b32 %r15, %r14, 11; add.u32 %r15, %r_sm_st, %r15;\n\
             \x20   st.shared.v4.f32 [%r15], {{%fx0, %fx1, %fx2, %fx3}};\n\
             {lbl_prefix}_S{pair}:"
        );
    }
    out.push_str("    bar.sync 0;\n");
}

/// Deterministic 32-lane warp butterfly sum into `reg`.
fn emit_warp_reduce_f32(out: &mut String, reg: &str) {
    for d in [16u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft0, {reg}, {d}, 0x1f, 0xffffffff; add.rn.f32 {reg}, {reg}, %ft0;"
        );
    }
}

/// Canonical IEEE-754 polynomial `silu(g) * u` (0-ULP cross-family exact).
fn emit_silu_mul_canon_f32(out: &mut String, g_reg: &str, u_reg: &str) {
    let _ = writeln!(
        out,
        "    neg.f32 %ft0, {g_reg};\n\
         \x20   max.f32 %ft0, %ft0, 0fC2AE0000;\n\
         \x20   min.f32 %ft0, %ft0, 0f42AE0000;\n\
         \x20   mul.rn.f32 %ft0, %ft0, 0f3FB8AA3B;\n\
         \x20   cvt.rni.s32.f32 %r_ki, %ft0;\n\
         \x20   cvt.rn.f32.s32 %ft1, %r_ki;\n\
         \x20   sub.rn.f32 %ft2, %ft0, %ft1;\n\
         \x20   fma.rn.f32 %ft3, %ft2, 0f3AAF9324, 0f3C1E722A;\n\
         \x20   fma.rn.f32 %ft3, %ft2, %ft3, 0f3D63578A;\n\
         \x20   fma.rn.f32 %ft3, %ft2, %ft3, 0f3E75FCC9;\n\
         \x20   fma.rn.f32 %ft3, %ft2, %ft3, 0f3F317218;\n\
         \x20   fma.rn.f32 %ft3, %ft2, %ft3, 0f3F800000;\n\
         \x20   add.s32 %r_ki, %r_ki, 127;\n\
         \x20   shl.b32 %r_ki, %r_ki, 23;\n\
         \x20   mov.b32 %ft1, %r_ki;\n\
         \x20   mul.rn.f32 %ft1, %ft3, %ft1;\n\
         \x20   add.rn.f32 %ft1, %ft1, 0f3F800000;\n\
         \x20   div.rn.f32 %ft1, 0f3F800000, %ft1;\n\
         \x20   mul.rn.f32 {g_reg}, {g_reg}, %ft1;\n\
         \x20   mul.rn.f32 {g_reg}, {g_reg}, {u_reg};"
    );
}

fn build_raw_ptx() -> String {
    let mut out = String::with_capacity(140_000);

    // ========================================================================
    // 1a. sm120_nvfp4_w4a32_gemv_m1_f32
    //     Grid: (ceil(N/16), 1, 1), Block: (128, 1, 1), SMEM: 0 B.
    //     Requires K % 512 == 0, N % 4 == 0 (tail safe via predicate).
    //     4 warps * 4 rows/warp = 16 rows/CTA. X loaded once per 4 rows.
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_w4a32_gemv_m1_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w,\n\
             .param .u64 p_s,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_out,\n\
             .param .u64 p_accum_scale,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .reg .pred %p<6>, %pv<4>, %p_l0, %p_acc;\n\
             .reg .b16  %hsa, %hs<2>;\n\
             .reg .b32  %wf<4>;\n\
             .reg .u32  %r<20>, %rw<8>, %rsc<4>, %rw_hi, %rt<3>;\n\
             .reg .u64  %rd<18>, %rd_w<4>, %rd_s<4>;\n\
             .reg .f32  %fa<4>, %dt<4>, %w<8>, %fx<8>, %fs<4>, %fsc2, %ft0;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w];\n\
             ld.param.u64 %rd2, [p_s];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 4; shl.b32 %r4, %r1, 2; add.u32 %r3, %r3, %r4; // n0\n\
             setp.ge.u32 %p0, %r3, %r11; @%p0 bra L_M1D_EXIT;\n\
             setp.eq.u32 %p_l0, %r2, 0;\n\
             setp.ne.u64 %p_acc, %rd4, 0;\n\
             shr.u32 %r6, %r12, 1; cvt.u64.u32 %rd5, %r6; // W row stride = K/2\n\
             shr.u32 %r7, %r12, 4; cvt.u64.u32 %rd6, %r7; // S row stride = K/16\n\
             mul.wide.u32 %rd_w0, %r3, %r6; shl.b32 %r8, %r2, 3; cvt.u64.u32 %rd7, %r8;\n\
             add.u64 %rd_w0, %rd_w0, %rd7; add.u64 %rd_w0, %rd1, %rd_w0;\n\
             mul.wide.u32 %rd_s0, %r3, %r7; cvt.u64.u32 %rd8, %r2;\n\
             add.u64 %rd_s0, %rd_s0, %rd8; add.u64 %rd_s0, %rd2, %rd_s0;\n\
             setp.lt.u32 %pv0, %r3, %r11;\n",
    );
    for i in 1..4usize {
        let prev = i - 1;
        let _ = writeln!(
            out,
            "    add.u32 %r9, %r3, {i}; setp.lt.u32 %pv{i}, %r9, %r11;\n\
             \x20   add.u64 %rd_w{i}, %rd_w{prev}, %rd5; add.u64 %rd_s{i}, %rd_s{prev}, %rd6;"
        );
    }
    out.push_str(
        "    shl.b32 %r8, %r2, 6; cvt.u64.u32 %rd9, %r8; add.u64 %rd9, %rd0, %rd9; // X + lane*64\n\
             shr.u32 %r9, %r12, 9; // n_iter = K / 512\n\
             mov.u32 %r13, 0;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             @!%pv3 bra L_M1D_TAIL_LOOP;\n\
         L_M1D_FAST_LOOP:\n\
             setp.ge.u32 %p0, %r13, %r9; @%p0 bra L_M1D_RED;\n",
    );
    // Unpredicated fast path when all 4 rows are in-bounds (100% of N % 16 == 0 shapes)
    for i in 0..4usize {
        let lo = i * 2;
        let hi = lo + 1;
        let _ = writeln!(
            out,
            "    ld.global.nc.v2.u32 {{%rw{lo}, %rw{hi}}}, [%rd_w{i}];\n\
             \x20   ld.global.nc.u8 %rsc{i}, [%rd_s{i}];"
        );
    }
    out.push_str(
        "    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9 +  0];\n\
             ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd9 + 16];\n",
    );
    for i in 0..4usize {
        emit_unpack_e2m1x8_f32(&mut out, &format!("%rw{}", i * 2));
        emit_dot8_from_regs(&mut out, &format!("%dt{i}"), true);
    }
    out.push_str(
        "    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9 + 32];\n\
             ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd9 + 48];\n",
    );
    for i in 0..4usize {
        emit_unpack_e2m1x8_f32(&mut out, &format!("%rw{}", i * 2 + 1));
        emit_dot8_from_regs(&mut out, &format!("%dt{i}"), false);
        emit_e4m3_u8_to_f32(&mut out, &format!("%rsc{i}"), &format!("%fs{i}"));
        let _ = writeln!(out, "    fma.rn.f32 %fa{i}, %dt{i}, %fs{i}, %fa{i};");
    }
    for i in 0..4usize {
        let _ = writeln!(out, "    add.u64 %rd_w{i}, %rd_w{i}, 256; add.u64 %rd_s{i}, %rd_s{i}, 32;");
    }
    out.push_str(
        "    add.u64 %rd9, %rd9, 2048;\n\
             add.u32 %r13, %r13, 1;\n\
             bra L_M1D_FAST_LOOP;\n\
         L_M1D_TAIL_LOOP:\n\
             setp.ge.u32 %p0, %r13, %r9; @%p0 bra L_M1D_RED;\n",
    );
    // Predicated tail path when n0 + 3 >= N
    for i in 0..4usize {
        let lo = i * 2;
        let hi = lo + 1;
        let _ = writeln!(
            out,
            "    mov.u32 %rw{lo}, 0; mov.u32 %rw{hi}, 0; mov.u32 %rsc{i}, 0;\n\
             \x20   @%pv{i} ld.global.nc.v2.u32 {{%rw{lo}, %rw{hi}}}, [%rd_w{i}];\n\
             \x20   @%pv{i} ld.global.nc.u8 %rsc{i}, [%rd_s{i}];"
        );
    }
    out.push_str(
        "    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9 +  0];\n\
             ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd9 + 16];\n",
    );
    for i in 0..4usize {
        emit_unpack_e2m1x8_f32(&mut out, &format!("%rw{}", i * 2));
        emit_dot8_from_regs(&mut out, &format!("%dt{i}"), true);
    }
    out.push_str(
        "    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9 + 32];\n\
             ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd9 + 48];\n",
    );
    for i in 0..4usize {
        emit_unpack_e2m1x8_f32(&mut out, &format!("%rw{}", i * 2 + 1));
        emit_dot8_from_regs(&mut out, &format!("%dt{i}"), false);
        emit_e4m3_u8_to_f32(&mut out, &format!("%rsc{i}"), &format!("%fs{i}"));
        let _ = writeln!(out, "    fma.rn.f32 %fa{i}, %dt{i}, %fs{i}, %fa{i};");
    }
    for i in 0..4usize {
        let _ = writeln!(out, "    add.u64 %rd_w{i}, %rd_w{i}, 256; add.u64 %rd_s{i}, %rd_s{i}, 32;");
    }
    out.push_str(
        "    add.u64 %rd9, %rd9, 2048;\n\
             add.u32 %r13, %r13, 1;\n\
             bra L_M1D_TAIL_LOOP;\n\
         L_M1D_RED:\n",
    );
    for i in 0..4usize {
        emit_warp_reduce_f32(&mut out, &format!("%fa{i}"));
    }
    out.push_str(
        "    @!%p_l0 bra L_M1D_EXIT;\n\
             mov.f32 %fx0, 1.0;\n\
             @%p_acc ld.global.nc.f32 %fx0, [%rd4];\n",
    );
    for i in 0..4usize {
        let _ = writeln!(
            out,
            "    @!%pv{i} bra L_M1D_S{i};\n\
             \x20   mul.rn.f32 %fa{i}, %fa{i}, %fsc2;\n\
             \x20   add.u32 %r14, %r3, {i}; cvt.u64.u32 %rd10, %r14; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd3, %rd10;\n\
             \x20   @!%p_acc bra L_M1D_ST{i};\n\
             \x20   ld.global.f32 %fx1, [%rd10]; fma.rn.f32 %fa{i}, %fa{i}, %fx0, %fx1;\n\
             L_M1D_ST{i}:\n\
             \x20   st.global.f32 [%rd10], %fa{i};\n\
             L_M1D_S{i}:"
        );
    }
    out.push_str("L_M1D_EXIT:\n    ret;\n}\n\n");

    // ========================================================================
    // 1b. sm120_nvfp4_w4a32_gemv_bm8_f32
    //     Grid: (ceil(N/16), ceil(M/8), 1), Block: (256, 1, 1), SMEM: 16384 B.
    //     Requires K % 512 == 0. 8 warps * 2 rows/warp = 16 rows/CTA.
    //     0-ULP bit-identical to `sm120_nvfp4_w4a32_gemv_m1_f32`.
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_w4a32_gemv_bm8_f32(\n\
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
             .shared .align 16 .b8 s_x[16384];\n\
             .reg .pred %p<6>, %pv0, %pv1, %p_l0, %p_acc;\n\
             .reg .b16  %hsa, %hs<2>;\n\
             .reg .b32  %wf<4>;\n\
             .reg .u32  %r<20>, %r_tid_row, %r_mt, %r_sm_st, %r_sm_ld, %rw<4>, %rsc<2>, %rw_hi, %rt<3>;\n\
             .reg .u64  %rd<16>, %rd_x_load, %rd_x_stride, %rd_w0, %rd_w1, %rd_s0, %rd_s1;\n\
             .reg .f32  %fa0_<8>, %fa1_<8>, %dt<8>, %w<8>, %fx<4>, %fs0, %fs1, %fsc2, %ft0;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w];\n\
             ld.param.u64 %rd2, [p_s];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             mov.u32 %r4, %ctaid.y; shl.b32 %r4, %r4, 3; // m0\n\
             setp.ge.u32 %p0, %r4, %r10; @%p0 bra L_B8D_EXIT;\n\
             sub.u32 %r_mt, %r10, %r4; min.u32 %r_mt, %r_mt, 8;\n\
             mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 4; shl.b32 %r5, %r1, 1; add.u32 %r3, %r3, %r5; // n0\n\
             setp.lt.u32 %pv0, %r3, %r11;\n\
             add.u32 %r5, %r3, 1; setp.lt.u32 %pv1, %r5, %r11;\n\
             setp.eq.u32 %p_l0, %r2, 0;\n\
             setp.ne.u64 %p_acc, %rd4, 0;\n\
             // Cooperative X->SMEM load indices\n\
             shr.u32 %r_tid_row, %r0, 7;\n\
             and.b32 %r6, %r0, 127; // sub_f4 = 0..127\n\
             shl.b32 %r7, %r6, 4; cvt.u64.u32 %rd5, %r7;\n\
             mul.wide.u32 %rd_x_load, %r4, %r12; shl.b64 %rd_x_load, %rd_x_load, 2;\n\
             add.u64 %rd_x_load, %rd_x_load, %rd5; add.u64 %rd_x_load, %rd0, %rd_x_load;\n\
             shl.b32 %r7, %r12, 2; cvt.u64.u32 %rd_x_stride, %r7;\n\
             mov.u32 %r7, s_x;\n\
             and.b32 %r8, %r6, 3; shl.b32 %r8, %r8, 9;\n\
             shr.u32 %r9, %r6, 2; shl.b32 %r9, %r9, 4; or.b32 %r8, %r8, %r9;\n\
             add.u32 %r_sm_st, %r7, %r8;\n\
             shl.b32 %r8, %r2, 4; add.u32 %r_sm_ld, %r7, %r8;\n\
             // Weight & scale ptrs for rows r0, r1\n\
             shr.u32 %r6, %r12, 1; cvt.u64.u32 %rd5, %r6;\n\
             shr.u32 %r7, %r12, 4; cvt.u64.u32 %rd6, %r7;\n\
             mul.wide.u32 %rd_w0, %r3, %r6; shl.b32 %r8, %r2, 3; cvt.u64.u32 %rd7, %r8;\n\
             add.u64 %rd_w0, %rd_w0, %rd7; add.u64 %rd_w0, %rd1, %rd_w0;\n\
             add.u64 %rd_w1, %rd_w0, %rd5;\n\
             mul.wide.u32 %rd_s0, %r3, %r7; cvt.u64.u32 %rd8, %r2;\n\
             add.u64 %rd_s0, %rd_s0, %rd8; add.u64 %rd_s0, %rd2, %rd_s0;\n\
             add.u64 %rd_s1, %rd_s0, %rd6;\n\
             shr.u32 %r9, %r12, 9; mov.u32 %r13, 0;\n",
    );
    for mi in 0..8usize {
        let _ = writeln!(out, "    mov.f32 %fa0_{mi}, 0.0; mov.f32 %fa1_{mi}, 0.0;");
    }
    out.push_str(
        "L_B8D_LOOP:\n\
             setp.ge.u32 %p0, %r13, %r9; @%p0 bra L_B8D_RED;\n",
    );
    emit_coop_load_x_to_smem_256(&mut out, "L_B8D_LD");
    out.push_str(
        "    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rsc0, 0;\n\
             mov.u32 %rw2, 0; mov.u32 %rw3, 0; mov.u32 %rsc1, 0;\n\
             @%pv0 ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd_w0];\n\
             @%pv0 ld.global.nc.u8 %rsc0, [%rd_s0];\n\
             @%pv1 ld.global.nc.v2.u32 {%rw2, %rw3}, [%rd_w1];\n\
             @%pv1 ld.global.nc.u8 %rsc1, [%rd_s1];\n",
    );
    for (row_idx, wlo, whi, rsc, fsc, fa_pfx) in [
        (0usize, "%rw0", "%rw1", "%rsc0", "%fs0", "%fa0_"),
        (1usize, "%rw2", "%rw3", "%rsc1", "%fs1", "%fa1_"),
    ] {
        let _ = writeln!(out, "    @!%pv{row_idx} bra L_B8D_R{row_idx}_DONE;");
        emit_e4m3_u8_to_f32(&mut out, rsc, fsc);
        emit_unpack_e2m1x8_f32(&mut out, wlo);
        for mi in 0..8usize {
            if mi > 0 {
                let _ = writeln!(out, "    setp.lt.u32 %p1, {mi}, %r_mt; @!%p1 bra L_B8D_R{row_idx}_HI;");
            }
            emit_dot8_from_smem(&mut out, "%r_sm_ld", mi, 0, &format!("%dt{mi}"), true);
        }
        let _ = writeln!(out, "L_B8D_R{row_idx}_HI:");
        emit_unpack_e2m1x8_f32(&mut out, whi);
        for mi in 0..8usize {
            if mi > 0 {
                let _ = writeln!(out, "    setp.lt.u32 %p1, {mi}, %r_mt; @!%p1 bra L_B8D_R{row_idx}_DONE;");
            }
            emit_dot8_from_smem(&mut out, "%r_sm_ld", mi, 1024, &format!("%dt{mi}"), false);
            let _ = writeln!(out, "    fma.rn.f32 {fa_pfx}{mi}, %dt{mi}, {fsc}, {fa_pfx}{mi};");
        }
        let _ = writeln!(out, "L_B8D_R{row_idx}_DONE:");
    }
    out.push_str(
        "    bar.sync 0;\n\
             add.u64 %rd_x_load, %rd_x_load, 2048;\n\
             add.u64 %rd_w0, %rd_w0, 256; add.u64 %rd_s0, %rd_s0, 32;\n\
             add.u64 %rd_w1, %rd_w1, 256; add.u64 %rd_s1, %rd_s1, 32;\n\
             add.u32 %r13, %r13, 1;\n\
             bra L_B8D_LOOP;\n\
         L_B8D_RED:\n",
    );
    for (row_idx, fa_pfx) in [(0usize, "%fa0_"), (1usize, "%fa1_")] {
        let _ = writeln!(out, "    @!%pv{row_idx} bra L_B8D_END_R{row_idx};");
        for mi in 0..8usize {
            if mi > 0 {
                let _ = writeln!(out, "    setp.lt.u32 %p1, {mi}, %r_mt; @!%p1 bra L_B8D_END_R{row_idx};");
            }
            emit_warp_reduce_f32(&mut out, &format!("{fa_pfx}{mi}"));
            let _ = writeln!(
                out,
                "    @!%p_l0 bra L_B8D_N{row_idx}_{mi};\n\
                 \x20   mul.rn.f32 {fa_pfx}{mi}, {fa_pfx}{mi}, %fsc2;\n\
                 \x20   add.u32 %r14, %r4, {mi}; add.u32 %r15, %r3, {row_idx};\n\
                 \x20   mul.wide.u32 %rd9, %r14, %r11; cvt.u64.u32 %rd10, %r15; add.u64 %rd9, %rd9, %rd10;\n\
                 \x20   shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd3, %rd9;\n\
                 \x20   @!%p_acc bra L_B8D_ST{row_idx}_{mi};\n\
                 \x20   cvt.u64.u32 %rd10, %r14; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd4, %rd10;\n\
                 \x20   ld.global.nc.f32 %fx0, [%rd10]; ld.global.f32 %fx1, [%rd9];\n\
                 \x20   fma.rn.f32 {fa_pfx}{mi}, {fa_pfx}{mi}, %fx0, %fx1;\n\
                 L_B8D_ST{row_idx}_{mi}:\n\
                 \x20   st.global.f32 [%rd9], {fa_pfx}{mi};\n\
                 L_B8D_N{row_idx}_{mi}:"
            );
        }
        let _ = writeln!(out, "L_B8D_END_R{row_idx}:");
    }
    out.push_str("L_B8D_EXIT:\n    ret;\n}\n\n");

    // ========================================================================
    // 2a. sm120_nvfp4_w4a32_swiglu_m1_f32
    //     Grid: (ceil(I/8), 1, 1), Block: (128, 1, 1), SMEM: 0 B.
    //     Requires K % 512 == 0. 4 warps * 2 rows/warp = 8 rows/CTA (4 matrices/warp).
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_w4a32_swiglu_m1_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wg,\n\
             .param .u64 p_sg,\n\
             .param .f32 p_s2g,\n\
             .param .u64 p_wu,\n\
             .param .u64 p_su,\n\
             .param .f32 p_s2u,\n\
             .param .u64 p_out,\n\
             .param .u32 p_I,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .reg .pred %p<4>, %pv0, %pv1, %p_l0;\n\
             .reg .b16  %hsa, %hs<2>;\n\
             .reg .b32  %wf<4>;\n\
             .reg .s32  %r_ki;\n\
             .reg .u32  %r<18>, %rwg<4>, %rwu<4>, %rsg<2>, %rsu<2>, %rw_hi, %rt<3>;\n\
             .reg .u64  %rd<16>, %rd_wg<2>, %rd_sg<2>, %rd_wu<2>, %rd_su<2>;\n\
             .reg .f32  %fg<2>, %fu<2>, %dtg<2>, %dtu<2>, %w<8>, %fx<8>, %fsg<2>, %fsu<2>, %fs2g, %fs2u, %ft<4>;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_wg]; ld.param.u64 %rd2, [p_sg]; ld.param.f32 %fs2g, [p_s2g];\n\
             ld.param.u64 %rd3, [p_wu]; ld.param.u64 %rd4, [p_su]; ld.param.f32 %fs2u, [p_s2u];\n\
             ld.param.u64 %rd5, [p_out];\n\
             ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 3; shl.b32 %r4, %r1, 1; add.u32 %r3, %r3, %r4; // n0\n\
             setp.ge.u32 %p0, %r3, %r11; @%p0 bra L_M1S_EXIT;\n\
             setp.lt.u32 %pv0, %r3, %r11;\n\
             add.u32 %r4, %r3, 1; setp.lt.u32 %pv1, %r4, %r11;\n\
             setp.eq.u32 %p_l0, %r2, 0;\n\
             shr.u32 %r6, %r12, 1; cvt.u64.u32 %rd6, %r6;\n\
             shr.u32 %r7, %r12, 4; cvt.u64.u32 %rd7, %r7;\n\
             mul.wide.u32 %rd8, %r3, %r6; shl.b32 %r8, %r2, 3; cvt.u64.u32 %rd9, %r8; add.u64 %rd8, %rd8, %rd9;\n\
             add.u64 %rd_wg0, %rd1, %rd8; add.u64 %rd_wg1, %rd_wg0, %rd6;\n\
             add.u64 %rd_wu0, %rd3, %rd8; add.u64 %rd_wu1, %rd_wu0, %rd6;\n\
             mul.wide.u32 %rd8, %r3, %r7; cvt.u64.u32 %rd9, %r2; add.u64 %rd8, %rd8, %rd9;\n\
             add.u64 %rd_sg0, %rd2, %rd8; add.u64 %rd_sg1, %rd_sg0, %rd7;\n\
             add.u64 %rd_su0, %rd4, %rd8; add.u64 %rd_su1, %rd_su0, %rd7;\n\
             shl.b32 %r8, %r2, 6; cvt.u64.u32 %rd10, %r8; add.u64 %rd10, %rd0, %rd10;\n\
             shr.u32 %r9, %r12, 9; mov.u32 %r13, 0;\n\
             mov.f32 %fg0, 0.0; mov.f32 %fu0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fu1, 0.0;\n\
         L_M1S_LOOP:\n\
             setp.ge.u32 %p0, %r13, %r9; @%p0 bra L_M1S_RED;\n",
    );
    for i in 0..2usize {
        let lo = i * 2;
        let hi = lo + 1;
        let _ = writeln!(
            out,
            "    mov.u32 %rwg{lo}, 0; mov.u32 %rwg{hi}, 0; mov.u32 %rsg{i}, 0;\n\
             \x20   mov.u32 %rwu{lo}, 0; mov.u32 %rwu{hi}, 0; mov.u32 %rsu{i}, 0;\n\
             \x20   @%pv{i} ld.global.nc.v2.u32 {{%rwg{lo}, %rwg{hi}}}, [%rd_wg{i}];\n\
             \x20   @%pv{i} ld.global.nc.u8 %rsg{i}, [%rd_sg{i}];\n\
             \x20   @%pv{i} ld.global.nc.v2.u32 {{%rwu{lo}, %rwu{hi}}}, [%rd_wu{i}];\n\
             \x20   @%pv{i} ld.global.nc.u8 %rsu{i}, [%rd_su{i}];"
        );
    }
    out.push_str(
        "    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd10 +  0];\n\
             ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd10 + 16];\n",
    );
    for i in 0..2usize {
        emit_unpack_e2m1x8_f32(&mut out, &format!("%rwg{}", i * 2));
        emit_dot8_from_regs(&mut out, &format!("%dtg{i}"), true);
        emit_unpack_e2m1x8_f32(&mut out, &format!("%rwu{}", i * 2));
        emit_dot8_from_regs(&mut out, &format!("%dtu{i}"), true);
    }
    out.push_str(
        "    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd10 + 32];\n\
             ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd10 + 48];\n",
    );
    for i in 0..2usize {
        emit_unpack_e2m1x8_f32(&mut out, &format!("%rwg{}", i * 2 + 1));
        emit_dot8_from_regs(&mut out, &format!("%dtg{i}"), false);
        emit_e4m3_u8_to_f32(&mut out, &format!("%rsg{i}"), &format!("%fsg{i}"));
        let _ = writeln!(out, "    fma.rn.f32 %fg{i}, %dtg{i}, %fsg{i}, %fg{i};");
        emit_unpack_e2m1x8_f32(&mut out, &format!("%rwu{}", i * 2 + 1));
        emit_dot8_from_regs(&mut out, &format!("%dtu{i}"), false);
        emit_e4m3_u8_to_f32(&mut out, &format!("%rsu{i}"), &format!("%fsu{i}"));
        let _ = writeln!(out, "    fma.rn.f32 %fu{i}, %dtu{i}, %fsu{i}, %fu{i};");
    }
    for i in 0..2usize {
        let _ = writeln!(
            out,
            "    add.u64 %rd_wg{i}, %rd_wg{i}, 256; add.u64 %rd_sg{i}, %rd_sg{i}, 32;\n\
             \x20   add.u64 %rd_wu{i}, %rd_wu{i}, 256; add.u64 %rd_su{i}, %rd_su{i}, 32;"
        );
    }
    out.push_str(
        "    add.u64 %rd10, %rd10, 2048; add.u32 %r13, %r13, 1; bra L_M1S_LOOP;\n\
         L_M1S_RED:\n",
    );
    for i in 0..2usize {
        emit_warp_reduce_f32(&mut out, &format!("%fg{i}"));
        emit_warp_reduce_f32(&mut out, &format!("%fu{i}"));
    }
    out.push_str("    @!%p_l0 bra L_M1S_EXIT;\n");
    for i in 0..2usize {
        let _ = writeln!(
            out,
            "    @!%pv{i} bra L_M1S_N{i};\n\
             \x20   mul.rn.f32 %fg{i}, %fg{i}, %fs2g; mul.rn.f32 %fu{i}, %fu{i}, %fs2u;"
        );
        emit_silu_mul_canon_f32(&mut out, &format!("%fg{i}"), &format!("%fu{i}"));
        let _ = writeln!(
            out,
            "    add.u32 %r14, %r3, {i}; cvt.u64.u32 %rd11, %r14; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd5, %rd11;\n\
             \x20   st.global.f32 [%rd11], %fg{i};\n\
             L_M1S_N{i}:"
        );
    }
    out.push_str("L_M1S_EXIT:\n    ret;\n}\n\n");

    // ========================================================================
    // 2b. sm120_nvfp4_w4a32_swiglu_bm8_f32
    //     Grid: (ceil(I/8), ceil(M/8), 1), Block: (256, 1, 1), SMEM: 16384 B.
    //     Requires K % 512 == 0. 8 warps * 1 row/warp (2 matrices/warp) = 8 rows/CTA.
    //     0-ULP bit-identical to `sm120_nvfp4_w4a32_swiglu_m1_f32`.
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_w4a32_swiglu_bm8_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wg,\n\
             .param .u64 p_sg,\n\
             .param .f32 p_s2g,\n\
             .param .u64 p_wu,\n\
             .param .u64 p_su,\n\
             .param .f32 p_s2u,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_I,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[16384];\n\
             .reg .pred %p<6>, %pv0, %p_l0;\n\
             .reg .b16  %hsa, %hs<2>;\n\
             .reg .b32  %wf<4>;\n\
             .reg .s32  %r_ki;\n\
             .reg .u32  %r<20>, %r_tid_row, %r_mt, %r_sm_st, %r_sm_ld, %rw<4>, %rsc<2>, %rw_hi, %rt<3>;\n\
             .reg .u64  %rd<16>, %rd_x_load, %rd_x_stride, %rd_wg, %rd_sg, %rd_wu, %rd_su;\n\
             .reg .f32  %fg<8>, %fu<8>, %dt<8>, %w<8>, %fx<4>, %fsg, %fsu, %fs2g, %fs2u, %ft<4>;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_wg]; ld.param.u64 %rd2, [p_sg]; ld.param.f32 %fs2g, [p_s2g];\n\
             ld.param.u64 %rd3, [p_wu]; ld.param.u64 %rd4, [p_su]; ld.param.f32 %fs2u, [p_s2u];\n\
             ld.param.u64 %rd5, [p_out];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             mov.u32 %r4, %ctaid.y; shl.b32 %r4, %r4, 3;\n\
             setp.ge.u32 %p0, %r4, %r10; @%p0 bra L_B8S_EXIT;\n\
             sub.u32 %r_mt, %r10, %r4; min.u32 %r_mt, %r_mt, 8;\n\
             mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 3; add.u32 %r3, %r3, %r1; // out row n\n\
             setp.lt.u32 %pv0, %r3, %r11;\n\
             setp.eq.u32 %p_l0, %r2, 0;\n\
             shr.u32 %r_tid_row, %r0, 7;\n\
             and.b32 %r6, %r0, 127;\n\
             shl.b32 %r7, %r6, 4; cvt.u64.u32 %rd6, %r7;\n\
             mul.wide.u32 %rd_x_load, %r4, %r12; shl.b64 %rd_x_load, %rd_x_load, 2;\n\
             add.u64 %rd_x_load, %rd_x_load, %rd6; add.u64 %rd_x_load, %rd0, %rd_x_load;\n\
             shl.b32 %r7, %r12, 2; cvt.u64.u32 %rd_x_stride, %r7;\n\
             mov.u32 %r7, s_x;\n\
             and.b32 %r8, %r6, 3; shl.b32 %r8, %r8, 9;\n\
             shr.u32 %r9, %r6, 2; shl.b32 %r9, %r9, 4; or.b32 %r8, %r8, %r9;\n\
             add.u32 %r_sm_st, %r7, %r8;\n\
             shl.b32 %r8, %r2, 4; add.u32 %r_sm_ld, %r7, %r8;\n\
             shr.u32 %r6, %r12, 1; mul.wide.u32 %rd6, %r3, %r6;\n\
             shl.b32 %r8, %r2, 3; cvt.u64.u32 %rd7, %r8; add.u64 %rd6, %rd6, %rd7;\n\
             add.u64 %rd_wg, %rd1, %rd6; add.u64 %rd_wu, %rd3, %rd6;\n\
             shr.u32 %r7, %r12, 4; mul.wide.u32 %rd6, %r3, %r7;\n\
             cvt.u64.u32 %rd7, %r2; add.u64 %rd6, %rd6, %rd7;\n\
             add.u64 %rd_sg, %rd2, %rd6; add.u64 %rd_su, %rd4, %rd6;\n\
             shr.u32 %r9, %r12, 9; mov.u32 %r13, 0;\n",
    );
    for mi in 0..8usize {
        let _ = writeln!(out, "    mov.f32 %fg{mi}, 0.0; mov.f32 %fu{mi}, 0.0;");
    }
    out.push_str(
        "L_B8S_LOOP:\n\
             setp.ge.u32 %p0, %r13, %r9; @%p0 bra L_B8S_RED;\n",
    );
    emit_coop_load_x_to_smem_256(&mut out, "L_B8S_LD");
    out.push_str(
        "    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rsc0, 0;\n\
             mov.u32 %rw2, 0; mov.u32 %rw3, 0; mov.u32 %rsc1, 0;\n\
             @%pv0 ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd_wg];\n\
             @%pv0 ld.global.nc.u8 %rsc0, [%rd_sg];\n\
             @%pv0 ld.global.nc.v2.u32 {%rw2, %rw3}, [%rd_wu];\n\
             @%pv0 ld.global.nc.u8 %rsc1, [%rd_su];\n\
             @!%pv0 bra L_B8S_SKIP;\n",
    );
    for (tag, wlo, whi, rsc, fsc, acc_pfx) in [
        ("G", "%rw0", "%rw1", "%rsc0", "%fsg", "%fg"),
        ("U", "%rw2", "%rw3", "%rsc1", "%fsu", "%fu"),
    ] {
        emit_e4m3_u8_to_f32(&mut out, rsc, fsc);
        emit_unpack_e2m1x8_f32(&mut out, wlo);
        for mi in 0..8usize {
            if mi > 0 {
                let _ = writeln!(out, "    setp.lt.u32 %p1, {mi}, %r_mt; @!%p1 bra L_B8S_{tag}_HI;");
            }
            emit_dot8_from_smem(&mut out, "%r_sm_ld", mi, 0, &format!("%dt{mi}"), true);
        }
        let _ = writeln!(out, "L_B8S_{tag}_HI:");
        emit_unpack_e2m1x8_f32(&mut out, whi);
        for mi in 0..8usize {
            if mi > 0 {
                let _ = writeln!(out, "    setp.lt.u32 %p1, {mi}, %r_mt; @!%p1 bra L_B8S_{tag}_DONE;");
            }
            emit_dot8_from_smem(&mut out, "%r_sm_ld", mi, 1024, &format!("%dt{mi}"), false);
            let _ = writeln!(out, "    fma.rn.f32 {acc_pfx}{mi}, %dt{mi}, {fsc}, {acc_pfx}{mi};");
        }
        let _ = writeln!(out, "L_B8S_{tag}_DONE:");
    }
    out.push_str(
        "L_B8S_SKIP:\n\
             bar.sync 0;\n\
             add.u64 %rd_x_load, %rd_x_load, 2048;\n\
             add.u64 %rd_wg, %rd_wg, 256; add.u64 %rd_sg, %rd_sg, 32;\n\
             add.u64 %rd_wu, %rd_wu, 256; add.u64 %rd_su, %rd_su, 32;\n\
             add.u32 %r13, %r13, 1;\n\
             bra L_B8S_LOOP;\n\
         L_B8S_RED:\n\
             @!%pv0 bra L_B8S_EXIT;\n",
    );
    for mi in 0..8usize {
        if mi > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {mi}, %r_mt; @!%p1 bra L_B8S_EXIT;");
        }
        emit_warp_reduce_f32(&mut out, &format!("%fg{mi}"));
        emit_warp_reduce_f32(&mut out, &format!("%fu{mi}"));
        let _ = writeln!(
            out,
            "    @!%p_l0 bra L_B8S_N{mi};\n\
             \x20   mul.rn.f32 %fg{mi}, %fg{mi}, %fs2g; mul.rn.f32 %fu{mi}, %fu{mi}, %fs2u;"
        );
        emit_silu_mul_canon_f32(&mut out, &format!("%fg{mi}"), &format!("%fu{mi}"));
        let _ = writeln!(
            out,
            "    add.u32 %r14, %r4, {mi};\n\
             \x20   mul.wide.u32 %rd9, %r14, %r11; cvt.u64.u32 %rd10, %r3; add.u64 %rd9, %rd9, %rd10;\n\
             \x20   shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd5, %rd9;\n\
             \x20   st.global.f32 [%rd9], %fg{mi};\n\
             L_B8S_N{mi}:"
        );
    }
    out.push_str("L_B8S_EXIT:\n    ret;\n}\n\n");

    // ========================================================================
    // 3a. sm120_nvfp4_w4a32_multi3_m1_f32
    //     Grid: ((n0+n1+n2)/16, 1, 1), Block: (128, 1, 1), SMEM: 0 B.
    //     Requires n0, n1, n2 % 16 == 0, K % 512 == 0.
    //     0-ULP bit-identical to separate `sm120_nvfp4_w4a32_gemv_m1_f32` calls.
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_w4a32_multi3_m1_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w0, .param .u64 p_s0, .param .f32 p_sc0, .param .u64 p_o0, .param .u32 p_n0,\n\
             .param .u64 p_w1, .param .u64 p_s1, .param .f32 p_sc1, .param .u64 p_o1, .param .u32 p_n1,\n\
             .param .u64 p_w2, .param .u64 p_s2, .param .f32 p_sc2, .param .u64 p_o2, .param .u32 p_n2,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .reg .pred %p<6>, %p_l0;\n\
             .reg .b16  %hsa, %hs<2>;\n\
             .reg .b32  %wf<4>;\n\
             .reg .u32  %r<20>, %rw<8>, %rsc<4>, %rw_hi, %rt<3>;\n\
             .reg .u64  %rd<16>, %rd_w<4>, %rd_s<4>;\n\
             .reg .f32  %fa<4>, %dt<4>, %w<8>, %fx<8>, %fs<4>, %fsc2, %ft0;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r14, [p_n0]; ld.param.u32 %r15, [p_n1]; ld.param.u32 %r16, [p_n2];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 4; shl.b32 %r4, %r1, 2; add.u32 %r3, %r3, %r4;\n\
             setp.lt.u32 %p1, %r3, %r14; @%p1 bra L_M1M3_0;\n\
             sub.u32 %r3, %r3, %r14;\n\
             setp.lt.u32 %p1, %r3, %r15; @%p1 bra L_M1M3_1;\n\
             sub.u32 %r3, %r3, %r15;\n\
             setp.lt.u32 %p1, %r3, %r16; @!%p1 bra L_M1M3_EXIT;\n\
             ld.param.u64 %rd1, [p_w2]; ld.param.u64 %rd2, [p_s2]; ld.param.f32 %fsc2, [p_sc2]; ld.param.u64 %rd3, [p_o2];\n\
             bra L_M1M3_GO;\n\
         L_M1M3_0:\n\
             ld.param.u64 %rd1, [p_w0]; ld.param.u64 %rd2, [p_s0]; ld.param.f32 %fsc2, [p_sc0]; ld.param.u64 %rd3, [p_o0];\n\
             bra L_M1M3_GO;\n\
         L_M1M3_1:\n\
             ld.param.u64 %rd1, [p_w1]; ld.param.u64 %rd2, [p_s1]; ld.param.f32 %fsc2, [p_sc1]; ld.param.u64 %rd3, [p_o1];\n\
         L_M1M3_GO:\n\
             setp.eq.u32 %p_l0, %r2, 0;\n\
             shr.u32 %r6, %r12, 1; cvt.u64.u32 %rd5, %r6;\n\
             shr.u32 %r7, %r12, 4; cvt.u64.u32 %rd6, %r7;\n\
             mul.wide.u32 %rd_w0, %r3, %r6; shl.b32 %r8, %r2, 3; cvt.u64.u32 %rd7, %r8;\n\
             add.u64 %rd_w0, %rd_w0, %rd7; add.u64 %rd_w0, %rd1, %rd_w0;\n\
             mul.wide.u32 %rd_s0, %r3, %r7; cvt.u64.u32 %rd8, %r2;\n\
             add.u64 %rd_s0, %rd_s0, %rd8; add.u64 %rd_s0, %rd2, %rd_s0;\n\
             add.u64 %rd_w1, %rd_w0, %rd5; add.u64 %rd_s1, %rd_s0, %rd6;\n\
             add.u64 %rd_w2, %rd_w1, %rd5; add.u64 %rd_s2, %rd_s1, %rd6;\n\
             add.u64 %rd_w3, %rd_w2, %rd5; add.u64 %rd_s3, %rd_s2, %rd6;\n\
             shl.b32 %r8, %r2, 6; cvt.u64.u32 %rd9, %r8; add.u64 %rd9, %rd0, %rd9;\n\
             shr.u32 %r9, %r12, 9; mov.u32 %r13, 0;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
         L_M1M3_LOOP:\n\
             setp.ge.u32 %p0, %r13, %r9; @%p0 bra L_M1M3_RED;\n",
    );
    for i in 0..4usize {
        let lo = i * 2;
        let hi = lo + 1;
        let _ = writeln!(
            out,
            "    ld.global.nc.v2.u32 {{%rw{lo}, %rw{hi}}}, [%rd_w{i}];\n\
             \x20   ld.global.nc.u8 %rsc{i}, [%rd_s{i}];"
        );
    }
    out.push_str(
        "    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9 +  0];\n\
             ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd9 + 16];\n",
    );
    for i in 0..4usize {
        emit_unpack_e2m1x8_f32(&mut out, &format!("%rw{}", i * 2));
        emit_dot8_from_regs(&mut out, &format!("%dt{i}"), true);
    }
    out.push_str(
        "    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9 + 32];\n\
             ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd9 + 48];\n",
    );
    for i in 0..4usize {
        emit_unpack_e2m1x8_f32(&mut out, &format!("%rw{}", i * 2 + 1));
        emit_dot8_from_regs(&mut out, &format!("%dt{i}"), false);
        emit_e4m3_u8_to_f32(&mut out, &format!("%rsc{i}"), &format!("%fs{i}"));
        let _ = writeln!(out, "    fma.rn.f32 %fa{i}, %dt{i}, %fs{i}, %fa{i};");
    }
    for i in 0..4usize {
        let _ = writeln!(out, "    add.u64 %rd_w{i}, %rd_w{i}, 256; add.u64 %rd_s{i}, %rd_s{i}, 32;");
    }
    out.push_str(
        "    add.u64 %rd9, %rd9, 2048; add.u32 %r13, %r13, 1; bra L_M1M3_LOOP;\n\
         L_M1M3_RED:\n",
    );
    for i in 0..4usize {
        emit_warp_reduce_f32(&mut out, &format!("%fa{i}"));
    }
    out.push_str("    @!%p_l0 bra L_M1M3_EXIT;\n");
    for i in 0..4usize {
        let _ = writeln!(
            out,
            "    mul.rn.f32 %fa{i}, %fa{i}, %fsc2;\n\
             \x20   add.u32 %r17, %r3, {i}; cvt.u64.u32 %rd10, %r17; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd3, %rd10;\n\
             \x20   st.global.f32 [%rd10], %fa{i};"
        );
    }
    out.push_str("L_M1M3_EXIT:\n    ret;\n}\n\n");

    // ========================================================================
    // 3b. sm120_nvfp4_w4a32_multi3_bm8_f32
    //     Grid: ((n0+n1+n2)/16, ceil(M/8), 1), Block: (256, 1, 1), SMEM: 16384 B.
    //     Requires n0, n1, n2 % 16 == 0, K % 512 == 0.
    //     0-ULP bit-identical to separate `sm120_nvfp4_w4a32_gemv_{m1,bm8}_f32` calls.
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_w4a32_multi3_bm8_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w0, .param .u64 p_s0, .param .f32 p_sc0, .param .u64 p_o0, .param .u32 p_n0,\n\
             .param .u64 p_w1, .param .u64 p_s1, .param .f32 p_sc1, .param .u64 p_o1, .param .u32 p_n1,\n\
             .param .u64 p_w2, .param .u64 p_s2, .param .f32 p_sc2, .param .u64 p_o2, .param .u32 p_n2,\n\
             .param .u32 p_M,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[16384];\n\
             .reg .pred %p<6>, %p_l0;\n\
             .reg .b16  %hsa, %hs<2>;\n\
             .reg .b32  %wf<4>;\n\
             .reg .u32  %r<22>, %r_tid_row, %r_mt, %r_sm_st, %r_sm_ld, %rw<4>, %rsc<2>, %rw_hi, %rt<3>;\n\
             .reg .u64  %rd<16>, %rd_x_load, %rd_x_stride, %rd_w0, %rd_w1, %rd_s0, %rd_s1;\n\
             .reg .f32  %fa0_<8>, %fa1_<8>, %dt<8>, %w<8>, %fx<4>, %fs0, %fs1, %fsc2, %ft0;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r16, [p_n0]; ld.param.u32 %r17, [p_n1]; ld.param.u32 %r18, [p_n2];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             mov.u32 %r4, %ctaid.y; shl.b32 %r4, %r4, 3;\n\
             setp.ge.u32 %p0, %r4, %r10; @%p0 bra L_B8M3_EXIT;\n\
             sub.u32 %r_mt, %r10, %r4; min.u32 %r_mt, %r_mt, 8;\n\
             mov.u32 %r19, %ctaid.x; shl.b32 %r19, %r19, 4; // CTA base row (multiple of 16)\n\
             setp.lt.u32 %p1, %r19, %r16; @%p1 bra L_B8M3_0;\n\
             sub.u32 %r19, %r19, %r16;\n\
             setp.lt.u32 %p1, %r19, %r17; @%p1 bra L_B8M3_1;\n\
             sub.u32 %r19, %r19, %r17;\n\
             setp.lt.u32 %p1, %r19, %r18; @!%p1 bra L_B8M3_EXIT;\n\
             ld.param.u64 %rd1, [p_w2]; ld.param.u64 %rd2, [p_s2]; ld.param.f32 %fsc2, [p_sc2]; ld.param.u64 %rd3, [p_o2]; mov.u32 %r11, %r18;\n\
             bra L_B8M3_GO;\n\
         L_B8M3_0:\n\
             ld.param.u64 %rd1, [p_w0]; ld.param.u64 %rd2, [p_s0]; ld.param.f32 %fsc2, [p_sc0]; ld.param.u64 %rd3, [p_o0]; mov.u32 %r11, %r16;\n\
             bra L_B8M3_GO;\n\
         L_B8M3_1:\n\
             ld.param.u64 %rd1, [p_w1]; ld.param.u64 %rd2, [p_s1]; ld.param.f32 %fsc2, [p_sc1]; ld.param.u64 %rd3, [p_o1]; mov.u32 %r11, %r17;\n\
         L_B8M3_GO:\n\
             shl.b32 %r5, %r1, 1; add.u32 %r3, %r19, %r5; // warp row n0\n\
             setp.eq.u32 %p_l0, %r2, 0;\n\
             shr.u32 %r_tid_row, %r0, 7;\n\
             and.b32 %r6, %r0, 127;\n\
             shl.b32 %r7, %r6, 4; cvt.u64.u32 %rd5, %r7;\n\
             mul.wide.u32 %rd_x_load, %r4, %r12; shl.b64 %rd_x_load, %rd_x_load, 2;\n\
             add.u64 %rd_x_load, %rd_x_load, %rd5; add.u64 %rd_x_load, %rd0, %rd_x_load;\n\
             shl.b32 %r7, %r12, 2; cvt.u64.u32 %rd_x_stride, %r7;\n\
             mov.u32 %r7, s_x;\n\
             and.b32 %r8, %r6, 3; shl.b32 %r8, %r8, 9;\n\
             shr.u32 %r9, %r6, 2; shl.b32 %r9, %r9, 4; or.b32 %r8, %r8, %r9;\n\
             add.u32 %r_sm_st, %r7, %r8;\n\
             shl.b32 %r8, %r2, 4; add.u32 %r_sm_ld, %r7, %r8;\n\
             shr.u32 %r6, %r12, 1; cvt.u64.u32 %rd5, %r6;\n\
             shr.u32 %r7, %r12, 4; cvt.u64.u32 %rd6, %r7;\n\
             mul.wide.u32 %rd_w0, %r3, %r6; shl.b32 %r8, %r2, 3; cvt.u64.u32 %rd7, %r8;\n\
             add.u64 %rd_w0, %rd_w0, %rd7; add.u64 %rd_w0, %rd1, %rd_w0;\n\
             add.u64 %rd_w1, %rd_w0, %rd5;\n\
             mul.wide.u32 %rd_s0, %r3, %r7; cvt.u64.u32 %rd8, %r2;\n\
             add.u64 %rd_s0, %rd_s0, %rd8; add.u64 %rd_s0, %rd2, %rd_s0;\n\
             add.u64 %rd_s1, %rd_s0, %rd6;\n\
             shr.u32 %r9, %r12, 9; mov.u32 %r13, 0;\n",
    );
    for mi in 0..8usize {
        let _ = writeln!(out, "    mov.f32 %fa0_{mi}, 0.0; mov.f32 %fa1_{mi}, 0.0;");
    }
    out.push_str(
        "L_B8M3_LOOP:\n\
             setp.ge.u32 %p0, %r13, %r9; @%p0 bra L_B8M3_RED;\n",
    );
    emit_coop_load_x_to_smem_256(&mut out, "L_B8M3_LD");
    out.push_str(
        "    ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd_w0];\n\
             ld.global.nc.u8 %rsc0, [%rd_s0];\n\
             ld.global.nc.v2.u32 {%rw2, %rw3}, [%rd_w1];\n\
             ld.global.nc.u8 %rsc1, [%rd_s1];\n",
    );
    for (row_idx, wlo, whi, rsc, fsc, fa_pfx) in [
        (0usize, "%rw0", "%rw1", "%rsc0", "%fs0", "%fa0_"),
        (1usize, "%rw2", "%rw3", "%rsc1", "%fs1", "%fa1_"),
    ] {
        emit_e4m3_u8_to_f32(&mut out, rsc, fsc);
        emit_unpack_e2m1x8_f32(&mut out, wlo);
        for mi in 0..8usize {
            if mi > 0 {
                let _ = writeln!(out, "    setp.lt.u32 %p1, {mi}, %r_mt; @!%p1 bra L_B8M3_R{row_idx}_HI;");
            }
            emit_dot8_from_smem(&mut out, "%r_sm_ld", mi, 0, &format!("%dt{mi}"), true);
        }
        let _ = writeln!(out, "L_B8M3_R{row_idx}_HI:");
        emit_unpack_e2m1x8_f32(&mut out, whi);
        for mi in 0..8usize {
            if mi > 0 {
                let _ = writeln!(out, "    setp.lt.u32 %p1, {mi}, %r_mt; @!%p1 bra L_B8M3_R{row_idx}_DONE;");
            }
            emit_dot8_from_smem(&mut out, "%r_sm_ld", mi, 1024, &format!("%dt{mi}"), false);
            let _ = writeln!(out, "    fma.rn.f32 {fa_pfx}{mi}, %dt{mi}, {fsc}, {fa_pfx}{mi};");
        }
        let _ = writeln!(out, "L_B8M3_R{row_idx}_DONE:");
    }
    out.push_str(
        "    bar.sync 0;\n\
             add.u64 %rd_x_load, %rd_x_load, 2048;\n\
             add.u64 %rd_w0, %rd_w0, 256; add.u64 %rd_s0, %rd_s0, 32;\n\
             add.u64 %rd_w1, %rd_w1, 256; add.u64 %rd_s1, %rd_s1, 32;\n\
             add.u32 %r13, %r13, 1;\n\
             bra L_B8M3_LOOP;\n\
         L_B8M3_RED:\n",
    );
    for (row_idx, fa_pfx) in [(0usize, "%fa0_"), (1usize, "%fa1_")] {
        for mi in 0..8usize {
            if mi > 0 {
                let _ = writeln!(out, "    setp.lt.u32 %p1, {mi}, %r_mt; @!%p1 bra L_B8M3_END_R{row_idx};");
            }
            emit_warp_reduce_f32(&mut out, &format!("{fa_pfx}{mi}"));
            let _ = writeln!(
                out,
                "    @!%p_l0 bra L_B8M3_N{row_idx}_{mi};\n\
                 \x20   mul.rn.f32 {fa_pfx}{mi}, {fa_pfx}{mi}, %fsc2;\n\
                 \x20   add.u32 %r14, %r4, {mi}; add.u32 %r15, %r3, {row_idx};\n\
                 \x20   mul.wide.u32 %rd9, %r14, %r11; cvt.u64.u32 %rd10, %r15; add.u64 %rd9, %rd9, %rd10;\n\
                 \x20   shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd3, %rd9;\n\
                 \x20   st.global.f32 [%rd9], {fa_pfx}{mi};\n\
                 L_B8M3_N{row_idx}_{mi}:"
            );
        }
        let _ = writeln!(out, "L_B8M3_END_R{row_idx}:");
    }
    out.push_str("L_B8M3_EXIT:\n    ret;\n}\n\n");

    out
}

// ============================================================================
// Part 3 — 0-ULP Single-X-Read Fused BF16 GDN a/b Pair Prefill (sm_80+)
//   `sm120_bf16_hmma_bm16_bn16_sk4_pair_f32` (BM=8 all-N single-X-read, up to 6 BN=16 tiles = 96 cols)
//   Grid: (ceil(M/8), 1, 1), Block: (128, 1, 1), SMEM: 9216 B static.
//   Loads X[8, 64] ONCE into BF16x2 registers (%xb0..7) and reuses across ALL
//   (na + nb)/16 <= 6 tiles (e.g., 48+48=96 on Qwen3.8 -> 6x fewer X DRAM reads!),
//   while keeping exact 4-warp split-K (w0+w1)+(w2+w3) order -> 0-ULP == bm64_bn16_sk4!
// ============================================================================
fn build_part3_bf16_ab_pair_bm16_ptx() -> String {
    let mut out = String::with_capacity(20_000);
    out.push_str(
        "// ============================================================================\n\
         // Part 3: sm120_bf16_hmma_bm16_bn16_sk4_pair_f32 (Single-X-Read BM=8 all-N, 0-ULP == bm64)\n\
         // ============================================================================\n\
         .visible .entry sm120_bf16_hmma_bm16_bn16_sk4_pair_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wa,\n\
             .param .u64 p_oa,\n\
             .param .u32 p_na,\n\
             .param .u64 p_wb,\n\
             .param .u64 p_ob,\n\
             .param .u32 p_nb,\n\
             .param .u32 p_M,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_buf[12288];\n\
             .reg .pred %p<12>, %pr0;\n\
             .reg .b32  %ma<4>, %xb<8>;\n\
             .reg .u32  %r<36>, %r_swl, %r_swr, %r_sred, %rw<16>;\n\
             .reg .u64  %rd<16>, %rd_w<6>, %rd_x;\n\
             .reg .f32  %fa<24>, %fx<8>;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_wa];\n\
             ld.param.u64 %rd2, [p_oa];\n\
             ld.param.u32 %r13, [p_na];\n\
             ld.param.u64 %rd3, [p_wb];\n\
             ld.param.u64 %rd4, [p_ob];\n\
             ld.param.u32 %r14, [p_nb];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3; shl.b32 %r26, %r4, 1;\n\
             mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 3; // m0 (BM=8)\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_BP8_EXIT;\n\
             sub.u32 %r34, %r10, %r6; min.u32 %r34, %r34, 8;\n\
             setp.lt.u32 %pr0, %r3, %r34;\n\
             shr.u32 %r16, %r13, 4; // nta = na / 16\n\
             shr.u32 %r17, %r14, 4; // ntb = nb / 16\n\
             add.u32 %r18, %r16, %r17; // nt_tot <= 6\n\
             shr.u32 %r7, %r2, 1; and.b32 %r8, %r2, 1; shl.b32 %r8, %r8, 6;\n\
             // SMEM bases (4 warps * 2304 B = 9216 B)\n\
             mov.u32 %r27, s_buf;\n\
             mul.lo.u32 %r19, %r1, 2304;\n\
             mul.lo.u32 %r20, %r7, 144; add.u32 %r20, %r19, %r20; add.u32 %r20, %r20, %r8; add.u32 %r_swl, %r27, %r20;\n\
             mul.lo.u32 %r21, %r3, 144; add.u32 %r21, %r19, %r21; shl.b32 %r22, %r4, 2; add.u32 %r21, %r21, %r22; add.u32 %r_swr, %r27, %r21;\n\
             // X F32 base for lane (g=%r3, t=%r4)\n\
             sub.u32 %r20, %r34, 1; min.u32 %r20, %r3, %r20; add.u32 %r20, %r6, %r20;\n\
             shl.b32 %r21, %r4, 3;\n\
             mul.wide.u32 %rd_x, %r20, %r12; shl.b64 %rd_x, %rd_x, 2;\n\
             cvt.u64.u32 %rd9, %r21; add.u64 %rd_x, %rd_x, %rd9; add.u64 %rd_x, %rd0, %rd_x;\n\
             // Precompute W base ptrs for up to 6 BN=16 tiles\n",
    );
    for t in 0..6usize {
        let _ = writeln!(
            out,
            "    mov.u64 %rd_w{t}, 0;\n\
             \x20   setp.ge.u32 %p1, {t}, %r18; @%p1 bra L_BP8_W{t}_DN;\n\
             \x20   setp.lt.u32 %p2, {t}, %r16; @%p2 bra L_BP8_W{t}_A;\n\
             \x20   sub.u32 %r22, {t}, %r16; shl.b32 %r22, %r22, 4; add.u32 %r22, %r22, %r7;\n\
             \x20   mul.wide.u32 %rd_w{t}, %r22, %r12; shl.b64 %rd_w{t}, %rd_w{t}, 1;\n\
             \x20   cvt.u64.u32 %rd9, %r8; add.u64 %rd_w{t}, %rd_w{t}, %rd9; add.u64 %rd_w{t}, %rd3, %rd_w{t};\n\
             \x20   bra L_BP8_W{t}_DN;\n\
             L_BP8_W{t}_A:\n\
             \x20   mov.u32 %r22, {}; add.u32 %r22, %r22, %r7;\n\
             \x20   mul.wide.u32 %rd_w{t}, %r22, %r12; shl.b64 %rd_w{t}, %rd_w{t}, 1;\n\
             \x20   cvt.u64.u32 %rd9, %r8; add.u64 %rd_w{t}, %rd_w{t}, %rd9; add.u64 %rd_w{t}, %rd1, %rd_w{t};\n\
             L_BP8_W{t}_DN:",
            t * 16
        );
    }
    for i in 0..24 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str(
        "    shr.u32 %r15, %r12, 6; mov.u32 %r25, %r1;\n\
         L_BP8_KB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_BP8_RED;\n\
             // 1. Load X[0..7, kb*64 .. kb*64+63] ONCE into %xb0..%xb7 (BF16x2)\n\
             shl.b32 %r28, %r25, 8; cvt.u64.u32 %rd10, %r28; add.u64 %rd10, %rd_x, %rd10;\n",
    );
    for sub in 0..4usize {
        let off0 = sub * 64;
        let off1 = off0 + 32;
        let b0 = sub * 2;
        let b1 = b0 + 1;
        let _ = writeln!(
            out,
            "    mov.f32 %fx0, 0.0; mov.f32 %fx1, 0.0; mov.f32 %fx2, 0.0; mov.f32 %fx3, 0.0;\n\
             \x20   @%pr0 ld.global.nc.v2.f32 {{%fx0, %fx1}}, [%rd10 + {off0}];\n\
             \x20   @%pr0 ld.global.nc.v2.f32 {{%fx2, %fx3}}, [%rd10 + {off1}];\n\
             \x20   cvt.rn.bf16x2.f32 %xb{b0}, %fx1, %fx0; cvt.rn.bf16x2.f32 %xb{b1}, %fx3, %fx2;"
        );
    }
    out.push_str("    shl.b32 %r28, %r25, 7; cvt.u64.u32 %rd11, %r28;\n");
    for t in 0..6usize {
        let c = t * 4;
        let _ = writeln!(
            out,
            "    setp.ge.u32 %p2, {t}, %r18; @%p2 bra L_BP8_NEXT_KB;\n\
             \x20   add.u64 %rd12, %rd_w{t}, %rd11;\n\
             \x20   ld.global.nc.v4.u32 {{%rw0,  %rw1,  %rw2,  %rw3}},  [%rd12 +  0];\n\
             \x20   ld.global.nc.v4.u32 {{%rw4,  %rw5,  %rw6,  %rw7}},  [%rd12 + 16];\n\
             \x20   ld.global.nc.v4.u32 {{%rw8,  %rw9,  %rw10, %rw11}}, [%rd12 + 32];\n\
             \x20   ld.global.nc.v4.u32 {{%rw12, %rw13, %rw14, %rw15}}, [%rd12 + 48];\n\
             \x20   bar.warp.sync 0xffffffff;\n\
             \x20   st.shared.v4.u32 [%r_swl +  0], {{%rw0,  %rw1,  %rw2,  %rw3}};\n\
             \x20   st.shared.v4.u32 [%r_swl + 16], {{%rw4,  %rw5,  %rw6,  %rw7}};\n\
             \x20   st.shared.v4.u32 [%r_swl + 32], {{%rw8,  %rw9,  %rw10, %rw11}};\n\
             \x20   st.shared.v4.u32 [%r_swl + 48], {{%rw12, %rw13, %rw14, %rw15}};\n\
             \x20   bar.warp.sync 0xffffffff;"
        );
        for sub in 0..4usize {
            let s0 = sub * 32;
            let s1 = s0 + 1152;
            let s2 = s0 + 16;
            let s3 = s0 + 1168;
            let b0 = sub * 2;
            let b1 = b0 + 1;
            let _ = writeln!(
                out,
                "    ld.shared.b32 %ma0, [%r_swr + {s0}]; ld.shared.b32 %ma1, [%r_swr + {s1}];\n\
                 \x20   ld.shared.b32 %ma2, [%r_swr + {s2}]; ld.shared.b32 %ma3, [%r_swr + {s3}];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa{c0}, %fa{c1}, %fa{c2}, %fa{c3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{b0}, %xb{b1}}}, {{%fa{c0}, %fa{c1}, %fa{c2}, %fa{c3}}};",
                c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
            );
        }
    }
    out.push_str(
        "L_BP8_NEXT_KB:\n\
             add.u32 %r25, %r25, 4;\n\
             bra L_BP8_KB;\n\
         L_BP8_RED:\n\
             bar.sync 0;\n\
             shl.b32 %r28, %r1, 9; shl.b32 %r29, %r2, 4; add.u32 %r28, %r28, %r29; add.u32 %r_sred, %r27, %r28;\n",
    );
    for t in 0..6usize {
        let c = t * 4;
        let off = t * 2048;
        let _ = writeln!(
            out,
            "    setp.lt.u32 %p2, {t}, %r18;\n\
             \x20   @%p2 st.shared.v4.f32 [%r_sred + {off}], {{%fa{c0}, %fa{c1}, %fa{c2}, %fa{c3}}};",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
             setp.ne.u32 %p1, %r1, 0; @%p1 bra L_BP8_EXIT;\n\
             add.u32 %r29, %r6, %r26;\n\
             setp.lt.u32 %p5, %r29, %r10;\n\
             add.u32 %r30, %r29, 1; setp.lt.u32 %p6, %r30, %r10;\n",
    );
    for t in 0..6usize {
        let c = t * 4;
        let off = t * 2048;
        let _ = writeln!(
            out,
            "    setp.ge.u32 %p2, {t}, %r18; @%p2 bra L_BP8_EXIT;\n\
             \x20   add.u32 %r31, %r_sred, {off};\n\
             \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%r31 +  512];\n\
             \x20   add.rn.f32 %fa{c0}, %fa{c0}, %fx0; add.rn.f32 %fa{c1}, %fa{c1}, %fx1;\n\
             \x20   add.rn.f32 %fa{c2}, %fa{c2}, %fx2; add.rn.f32 %fa{c3}, %fa{c3}, %fx3;\n\
             \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%r31 + 1024];\n\
             \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%r31 + 1536];\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;\n\
             \x20   add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
             \x20   add.rn.f32 %fa{c0}, %fa{c0}, %fx0; add.rn.f32 %fa{c1}, %fa{c1}, %fx1;\n\
             \x20   add.rn.f32 %fa{c2}, %fa{c2}, %fx2; add.rn.f32 %fa{c3}, %fa{c3}, %fx3;\n\
             \x20   setp.lt.u32 %p3, {t}, %r16; @%p3 bra L_BP8_ST{t}_A;\n\
             \x20   sub.u32 %r32, {t}, %r16; shl.b32 %r32, %r32, 4; add.u32 %r32, %r32, %r3;\n\
             \x20   mov.u64 %rd13, %rd4; mov.u32 %r33, %r14; bra L_BP8_ST{t}_GO;\n\
             L_BP8_ST{t}_A:\n\
             \x20   mov.u32 %r32, {}; add.u32 %r32, %r32, %r3;\n\
             \x20   mov.u64 %rd13, %rd2; mov.u32 %r33, %r13;\n\
             L_BP8_ST{t}_GO:\n\
             \x20   @!%p5 bra L_BP8_ST{t}_R1;\n\
             \x20   mul.wide.u32 %rd14, %r29, %r33; cvt.u64.u32 %rd15, %r32; add.u64 %rd14, %rd14, %rd15;\n\
             \x20   shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd13, %rd14;\n\
             \x20   st.global.f32 [%rd14 +  0], %fa{c0}; st.global.f32 [%rd14 + 32], %fa{c2};\n\
             L_BP8_ST{t}_R1:\n\
             \x20   @!%p6 bra L_BP8_ST{t}_DN;\n\
             \x20   mul.wide.u32 %rd14, %r30, %r33; cvt.u64.u32 %rd15, %r32; add.u64 %rd14, %rd14, %rd15;\n\
             \x20   shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd13, %rd14;\n\
             \x20   st.global.f32 [%rd14 +  0], %fa{c1}; st.global.f32 [%rd14 + 32], %fa{c3};\n\
             L_BP8_ST{t}_DN:",
            t * 16,
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str("L_BP8_EXIT:\n    ret;\n}\n\n");
    out
}

// ============================================================================
// Part 2 — 0-ULP Low-Reg (u32 SMEM, <=112 regs, 2 CTAs/SM) Blackwell MXF4 Prefill
//   1. `sm120_mxf4_prefill_128x128_k128_2s_u32_f32`  (0-ULP == fast6 128x128_k128_2s_swz)
//   2. `sm120_mxf4_swiglu_gu_64x128_k128_2s_u32_f32` (0-ULP == fast6 64x128_k128_2s_swz)
// Eliminates the 158-reg spill (SwiGLU) and 132-reg 1-CTA/SM cliff (Dense) measured
// in Controller Note 4 RTX 5090 `nsys` profiles.
// ============================================================================
fn emit_mxf4_u32_dense_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r33, {kb_reg}, 6; cvt.u64.u32 %rd12, %r33;\n\
         \x20   shl.b32 %r34, {kb_reg}, 3; cvt.u64.u32 %rd13, %r34;\n\
         \x20   shl.b32 %r35, {stg_reg}, 13;\n\
         \x20   add.u64 %rd14, %rd6, %rd12;  add.u32 %r36, %r_sw_st, %r35;\n\
         \x20   cp.async.cg.shared.global [%r36 +    0], [%rd14], 16, %r_szw0;\n\
         \x20   add.u64 %rd14, %rd10, %rd12;\n\
         \x20   cp.async.cg.shared.global [%r36 + 4096], [%rd14], 16, %r_szw1;\n\
         \x20   add.u64 %rd14, %rd7, %rd12;  add.u32 %r36, %r_sx_st, %r35;\n\
         \x20   cp.async.cg.shared.global [%r36 +    0], [%rd14], 16, %r_szx0;\n\
         \x20   add.u64 %rd14, %rd11, %rd12;\n\
         \x20   cp.async.cg.shared.global [%r36 + 4096], [%rd14], 16, %r_szx1;\n\
         \x20   shl.b32 %r35, {stg_reg}, 10;\n\
         \x20   add.u64 %rd14, %rd8, %rd13;  add.u32 %r36, %r_sws_st, %r35;\n\
         \x20   @%p_tws cp.async.ca.shared.global [%r36], [%rd14], 8, %r_szws;\n\
         \x20   add.u64 %rd14, %rd9, %rd13;  add.u32 %r36, %r_sxs_st, %r35;\n\
         \x20   @%p_tws cp.async.ca.shared.global [%r36], [%rd14], 8, %r_szxs;\n\
         \x20   cp.async.commit_group;"
    );
}

fn emit_mxf4_u32_sw_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r33, {kb_reg}, 6; cvt.u64.u32 %rd14, %r33;\n\
         \x20   shl.b32 %r34, {kb_reg}, 3; cvt.u64.u32 %rd15, %r34;\n\
         \x20   shl.b32 %r35, {stg_reg}, 13;\n\
         \x20   add.u64 %rd16, %rd7, %rd14;  add.u32 %r36, %r_sx_st, %r35;\n\
         \x20   cp.async.cg.shared.global [%r36 +    0], [%rd16], 16, %r_szx0;\n\
         \x20   add.u64 %rd16, %rd13, %rd14;\n\
         \x20   cp.async.cg.shared.global [%r36 + 4096], [%rd16], 16, %r_szx1;\n\
         \x20   shl.b32 %r35, {stg_reg}, 12;\n\
         \x20   add.u64 %rd16, %rd8, %rd14;  add.u32 %r36, %r_swg_st, %r35;\n\
         \x20   cp.async.cg.shared.global [%r36], [%rd16], 16, %r_szw;\n\
         \x20   add.u64 %rd16, %rd9, %rd14;  add.u32 %r36, %r_swu_st, %r35;\n\
         \x20   cp.async.cg.shared.global [%r36], [%rd16], 16, %r_szw;\n\
         \x20   shl.b32 %r35, {stg_reg}, 10;\n\
         \x20   add.u64 %rd16, %rd10, %rd15; add.u32 %r36, %r_sxs_st, %r35;\n\
         \x20   @%p_txs cp.async.ca.shared.global [%r36], [%rd16], 8, %r_szxs;\n\
         \x20   shl.b32 %r35, {stg_reg}, 9;\n\
         \x20   add.u64 %rd16, %rd11, %rd15; add.u32 %r36, %r_swgs_st, %r35;\n\
         \x20   @%p_tws cp.async.ca.shared.global [%r36], [%rd16], 8, %r_szws;\n\
         \x20   add.u64 %rd16, %rd12, %rd15; add.u32 %r36, %r_swus_st, %r35;\n\
         \x20   @%p_tws cp.async.ca.shared.global [%r36], [%rd16], 8, %r_szws;\n\
         \x20   cp.async.commit_group;"
    );
}

fn build_part2_sm120_mxf4_u32_ptx() -> String {
    let mut out = String::with_capacity(40_000);
    // 2a. sm120_mxf4_prefill_128x128_k128_2s_u32_f32
    out.push_str(
        "// ============================================================================\n\
         // Part 2a: sm120_mxf4_prefill_128x128_k128_2s_u32_f32 (0-ULP == fast6 swz, <=112 regs)\n\
         // ============================================================================\n\
         .visible .entry sm120_mxf4_prefill_128x128_k128_2s_u32_f32(\n\
             .param .u64 p_xb, .param .u64 p_xs,\n\
             .param .u64 p_w,  .param .u64 p_ws, .param .f32 p_scale2,\n\
             .param .u64 p_out, .param .u64 p_accum_scale,\n\
             .param .u32 p_M, .param .u32 p_N, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_w[16384];\n\
             .shared .align 16 .b8  s_x[16384];\n\
             .shared .align 16 .u32 s_ws[512];\n\
             .shared .align 16 .u32 s_xs[512];\n\
             .reg .pred %p<10>, %p_acc, %p_t0, %p_tws;\n\
             .reg .b32  %a<8>, %b<2>, %sfa<2>, %sfb;\n\
             .reg .u32  %r<44>, %r_szw0, %r_szw1, %r_szx0, %r_szx1, %r_szws, %r_szxs;\n\
             .reg .u32  %r_sw_st, %r_sx_st, %r_sws_st, %r_sxs_st, %r_sw_rd, %r_sx_rd, %r_sws_rd, %r_sxs_rd;\n\
             .reg .u32  %r_sw<4>, %r_a0, %r_a1, %r_b0, %r_b1, %r_sw_cur, %r_sx_cur, %r_sws_cur, %r_sxs_cur;\n\
             .reg .u64  %rd<16>;\n\
             .reg .f32  %c<64>, %fsc2, %fa_sc, %f_old;\n\
             ld.param.u64 %rd0, [p_xb]; ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd2, [p_w];  ld.param.u64 %rd3, [p_ws]; ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd4, [p_out]; ld.param.u64 %rd5, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_t0, %r4, 0; setp.ne.u64 %p_acc, %rd5, 0;\n\
             mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 7;\n\
             mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 7;\n\
             shr.u32 %r7, %r1, 1; shl.b32 %r7, %r7, 5;\n\
             and.b32 %r8, %r1, 1; shl.b32 %r8, %r8, 6;\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r14, %r12, 4; shr.u32 %r15, %r12, 7;\n\
             sub.u32 %r37, %r11, 1; sub.u32 %r38, %r10, 1;\n\
             shr.u32 %r16, %r0, 2; and.b32 %r17, %r0, 3; shl.b32 %r39, %r17, 4;\n\
             cvt.u64.u32 %rd15, %r39;\n\
             add.u32 %r18, %r5, %r16; setp.lt.u32 %p0, %r18, %r11; selp.u32 %r_szw0, 16, 0, %p0; min.u32 %r18, %r18, %r37;\n\
             mul.wide.u32 %rd6, %r18, %r13; add.u64 %rd6, %rd6, %rd15; add.u64 %rd6, %rd2, %rd6;\n\
             add.u32 %r18, %r5, %r16; add.u32 %r18, %r18, 64; setp.lt.u32 %p0, %r18, %r11; selp.u32 %r_szw1, 16, 0, %p0; min.u32 %r18, %r18, %r37;\n\
             mul.wide.u32 %rd10, %r18, %r13; add.u64 %rd10, %rd10, %rd15; add.u64 %rd10, %rd2, %rd10;\n\
             add.u32 %r19, %r6, %r16; setp.lt.u32 %p0, %r19, %r10; selp.u32 %r_szx0, 16, 0, %p0; min.u32 %r19, %r19, %r38;\n\
             mul.wide.u32 %rd7, %r19, %r13; add.u64 %rd7, %rd7, %rd15; add.u64 %rd7, %rd0, %rd7;\n\
             add.u32 %r19, %r6, %r16; add.u32 %r19, %r19, 64; setp.lt.u32 %p0, %r19, %r10; selp.u32 %r_szx1, 16, 0, %p0; min.u32 %r19, %r19, %r38;\n\
             mul.wide.u32 %rd11, %r19, %r13; add.u64 %rd11, %rd11, %rd15; add.u64 %rd11, %rd0, %rd11;\n\
             setp.lt.u32 %p_tws, %r0, 128;\n\
             add.u32 %r20, %r5, %r0; setp.lt.u32 %p0, %r20, %r11; selp.u32 %r_szws, 8, 0, %p0; min.u32 %r20, %r20, %r37;\n\
             mul.wide.u32 %rd8, %r20, %r14; add.u64 %rd8, %rd3, %rd8;\n\
             add.u32 %r21, %r6, %r0; setp.lt.u32 %p0, %r21, %r10; selp.u32 %r_szxs, 8, 0, %p0; min.u32 %r21, %r21, %r38;\n\
             mul.wide.u32 %rd9, %r21, %r14; add.u64 %rd9, %rd1, %rd9;\n\
             shr.u32 %r39, %r16, 1; and.b32 %r39, %r39, 3; xor.b32 %r39, %r17, %r39;\n\
             shl.b32 %r22, %r16, 6; shl.b32 %r39, %r39, 4; add.u32 %r22, %r22, %r39;\n\
             mov.u32 %r23, s_w;  add.u32 %r_sw_st, %r23, %r22;\n\
             mov.u32 %r24, s_x;  add.u32 %r_sx_st, %r24, %r22;\n\
             shl.b32 %r25, %r0, 3;\n\
             mov.u32 %r26, s_ws; add.u32 %r_sws_st, %r26, %r25;\n\
             mov.u32 %r27, s_xs; add.u32 %r_sxs_st, %r27, %r25;\n\
             shr.u32 %r28, %r3, 1; and.b32 %r28, %r28, 3; shl.b32 %r29, %r4, 2;\n\
             xor.b32 %r_sw0, %r28, 0; shl.b32 %r_sw0, %r_sw0, 4; add.u32 %r_sw0, %r_sw0, %r29;\n\
             xor.b32 %r_sw1, %r28, 1; shl.b32 %r_sw1, %r_sw1, 4; add.u32 %r_sw1, %r_sw1, %r29;\n\
             xor.b32 %r_sw2, %r28, 2; shl.b32 %r_sw2, %r_sw2, 4; add.u32 %r_sw2, %r_sw2, %r29;\n\
             xor.b32 %r_sw3, %r28, 3; shl.b32 %r_sw3, %r_sw3, 4; add.u32 %r_sw3, %r_sw3, %r29;\n\
             add.u32 %r28, %r8, %r3; shl.b32 %r29, %r28, 6; add.u32 %r_sx_rd, %r24, %r29;\n\
             shl.b32 %r29, %r28, 3; add.u32 %r_sxs_rd, %r27, %r29;\n\
             add.u32 %r28, %r7, %r3; shl.b32 %r29, %r28, 6; add.u32 %r_sw_rd, %r23, %r29;\n\
             add.u32 %r30, %r28, 8; selp.u32 %r31, %r28, %r30, %p_t0; shl.b32 %r31, %r31, 3; add.u32 %r_sws_rd, %r26, %r31;\n",
    );
    for i in 0..64 {
        let _ = writeln!(out, "    mov.f32 %c{i}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p0, %r15, 0; @%p0 bra L_MPU32_EPI;\n\
         \x20   mov.u32 %r32, 0; mov.u32 %r40, 0;\n",
    );
    emit_mxf4_u32_dense_cp_async(&mut out, "%r32", "%r40");
    out.push_str(
        "    setp.le.u32 %p0, %r15, 1; @%p0 bra L_MPU32_LOOP;\n\
         \x20   mov.u32 %r41, 1; mov.u32 %r42, 1;\n",
    );
    emit_mxf4_u32_dense_cp_async(&mut out, "%r41", "%r42");
    out.push_str(
        "L_MPU32_LOOP:\n\
         \x20   setp.ge.u32 %p0, %r32, %r15; @%p0 bra L_MPU32_EPI;\n\
         \x20   add.u32 %r41, %r32, 1; setp.lt.u32 %p0, %r41, %r15;\n\
         \x20   @%p0 cp.async.wait_group 1; @!%p0 cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   and.b32 %r40, %r32, 1;\n\
         \x20   shl.b32 %r35, %r40, 13; add.u32 %r_sx_cur, %r_sx_rd, %r35; add.u32 %r_sw_cur, %r_sw_rd, %r35;\n\
         \x20   shl.b32 %r35, %r40, 10; add.u32 %r_sxs_cur, %r_sxs_rd, %r35; add.u32 %r_sws_cur, %r_sws_rd, %r35;\n",
    );
    for ksub in 0..2usize {
        let (s0, s1) = if ksub == 0 { ("%r_sw0", "%r_sw1") } else { ("%r_sw2", "%r_sw3") };
        let kb_s = ksub * 4;
        let _ = writeln!(
            out,
            "    add.u32 %r_a0, %r_sw_cur, {s0}; add.u32 %r_a1, %r_sw_cur, {s1};\n\
             \x20   add.u32 %r_b0, %r_sx_cur, {s0}; add.u32 %r_b1, %r_sx_cur, {s1};\n\
             \x20   ld.shared.b32 %a0, [%r_a0 +    0]; ld.shared.b32 %a2, [%r_a1 +    0];\n\
             \x20   ld.shared.b32 %a1, [%r_a0 +  512]; ld.shared.b32 %a3, [%r_a1 +  512];\n\
             \x20   ld.shared.b32 %sfa0, [%r_sws_cur + {kb_s}];\n\
             \x20   ld.shared.b32 %a4, [%r_a0 + 1024]; ld.shared.b32 %a6, [%r_a1 + 1024];\n\
             \x20   ld.shared.b32 %a5, [%r_a0 + 1536]; ld.shared.b32 %a7, [%r_a1 + 1536];\n\
             \x20   ld.shared.b32 %sfa1, [%r_sws_cur + {}];",
            128 + kb_s
        );
        for bm in 0..8usize {
            let off_b = bm * 512;
            let off_s = bm * 64 + kb_s;
            let c0 = bm * 4;
            let c1 = (8 + bm) * 4;
            let _ = writeln!(
                out,
                "    ld.shared.b32 %b0, [%r_b0 + {off_b}]; ld.shared.b32 %b1, [%r_b1 + {off_b}];\n\
                 \x20   ld.shared.b32 %sfb, [%r_sxs_cur + {off_s}];\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{}, %c{}, %c{}, %c{}}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%c{}, %c{}, %c{}, %c{}}}, %sfa0, {{0, 0}}, %sfb, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{}, %c{}, %c{}, %c{}}}, {{%a4, %a5, %a6, %a7}}, {{%b0, %b1}}, {{%c{}, %c{}, %c{}, %c{}}}, %sfa1, {{0, 0}}, %sfb, {{0, 0}};",
                c0, c0 + 1, c0 + 2, c0 + 3, c0, c0 + 1, c0 + 2, c0 + 3,
                c1, c1 + 1, c1 + 2, c1 + 3, c1, c1 + 1, c1 + 2, c1 + 3
            );
        }
    }
    out.push_str(
        "    add.u32 %r41, %r32, 2;\n\
         \x20   setp.ge.u32 %p0, %r41, %r15; @%p0 bra L_MPU32_NEXT;\n\
         \x20   bar.sync 0;\n",
    );
    emit_mxf4_u32_dense_cp_async(&mut out, "%r41", "%r40");
    out.push_str(
        "L_MPU32_NEXT:\n\
         \x20   add.u32 %r32, %r32, 1; bra L_MPU32_LOOP;\n\
         L_MPU32_EPI:\n",
    );
    for an in 0..2usize {
        let n_off = an * 16;
        let _ = writeln!(
            out,
            "    add.u32 %r28, %r5, %r7; add.u32 %r28, %r28, %r3; add.u32 %r28, %r28, {n_off};\n\
             \x20   add.u32 %r29, %r28, 8; setp.lt.u32 %p4, %r28, %r11; setp.lt.u32 %p5, %r29, %r11;"
        );
        for bm in 0..8usize {
            let c = (an * 8 + bm) * 4;
            let m_off = bm * 8;
            let lbl = format!("MPU32E_{an}_{bm}");
            let _ = writeln!(
                out,
                "    mul.rn.f32 %c{c0}, %c{c0}, %fsc2; mul.rn.f32 %c{c1}, %c{c1}, %fsc2;\n\
                 \x20   mul.rn.f32 %c{c2}, %c{c2}, %fsc2; mul.rn.f32 %c{c3}, %c{c3}, %fsc2;\n\
                 \x20   shl.b32 %r30, %r4, 1; add.u32 %r30, %r30, %r6; add.u32 %r30, %r30, %r8; add.u32 %r30, %r30, {m_off};\n\
                 \x20   setp.lt.u32 %p6, %r30, %r10; @!%p6 bra L_{lbl}_R1;\n\
                 \x20   mul.wide.u32 %rd12, %r30, %r11; cvt.u64.u32 %rd13, %r28; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd4, %rd12;\n\
                 \x20   @!%p_acc bra L_{lbl}_S0;\n\
                 \x20   cvt.u64.u32 %rd14, %r30; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd5, %rd14; ld.global.nc.f32 %fa_sc, [%rd14];\n\
                 \x20   @%p4 ld.global.f32 %f_old, [%rd12 +  0]; @%p4 fma.rn.f32 %c{c0}, %c{c0}, %fa_sc, %f_old;\n\
                 \x20   @%p5 ld.global.f32 %f_old, [%rd12 + 32]; @%p5 fma.rn.f32 %c{c2}, %c{c2}, %fa_sc, %f_old;\n\
                 L_{lbl}_S0:\n\
                 \x20   @%p4 st.global.f32 [%rd12 +  0], %c{c0}; @%p5 st.global.f32 [%rd12 + 32], %c{c2};\n\
                 L_{lbl}_R1:\n\
                 \x20   add.u32 %r30, %r30, 1; setp.lt.u32 %p7, %r30, %r10; @!%p7 bra L_{lbl}_DN;\n\
                 \x20   mul.wide.u32 %rd12, %r30, %r11; cvt.u64.u32 %rd13, %r28; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd4, %rd12;\n\
                 \x20   @!%p_acc bra L_{lbl}_S1;\n\
                 \x20   cvt.u64.u32 %rd14, %r30; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd5, %rd14; ld.global.nc.f32 %fa_sc, [%rd14];\n\
                 \x20   @%p4 ld.global.f32 %f_old, [%rd12 +  0]; @%p4 fma.rn.f32 %c{c1}, %c{c1}, %fa_sc, %f_old;\n\
                 \x20   @%p5 ld.global.f32 %f_old, [%rd12 + 32]; @%p5 fma.rn.f32 %c{c3}, %c{c3}, %fa_sc, %f_old;\n\
                 L_{lbl}_S1:\n\
                 \x20   @%p4 st.global.f32 [%rd12 +  0], %c{c1}; @%p5 st.global.f32 [%rd12 + 32], %c{c3};\n\
                 L_{lbl}_DN:",
                c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
            );
        }
    }
    out.push_str("    ret;\n}\n\n");

    // 2b. sm120_mxf4_swiglu_gu_64x128_k128_2s_u32_f32 (0-ULP == fast6 swz, drops 158 -> <=116 regs!)
    out.push_str(
        "// ============================================================================\n\
         // Part 2b: sm120_mxf4_swiglu_gu_64x128_k128_2s_u32_f32 (0-ULP == fast6 swz, <=116 regs)\n\
         // ============================================================================\n\
         .visible .entry sm120_mxf4_swiglu_gu_64x128_k128_2s_u32_f32(\n\
             .param .u64 p_xb, .param .u64 p_xs,\n\
             .param .u64 p_wg, .param .u64 p_wgs, .param .f32 p_s2g,\n\
             .param .u64 p_wu, .param .u64 p_wus, .param .f32 p_s2u,\n\
             .param .u64 p_out, .param .u32 p_M, .param .u32 p_I, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_x[16384];\n\
             .shared .align 16 .b8  s_wg[8192];\n\
             .shared .align 16 .b8  s_wu[8192];\n\
             .shared .align 16 .u32 s_xs[512];\n\
             .shared .align 16 .u32 s_wgs[256];\n\
             .shared .align 16 .u32 s_wus[256];\n\
             .reg .pred %p<10>, %p_t0, %p_txs, %p_tws;\n\
             .reg .b32  %a<8>, %b<2>, %sfa<2>, %sfb;\n\
             .reg .u32  %r<44>, %r_szw, %r_szx0, %r_szx1, %r_szws, %r_szxs;\n\
             .reg .u32  %r_swg_st, %r_swu_st, %r_sx_st, %r_sxs_st, %r_swgs_st, %r_swus_st;\n\
             .reg .u32  %r_swg_rd, %r_swu_rd, %r_sx_rd, %r_sxs_rd, %r_swgs_rd, %r_swus_rd;\n\
             .reg .u32  %r_sw<4>, %r_a0, %r_a1, %r_b0, %r_b1, %r_cur_x, %r_cur_xs, %r_cur_wg, %r_cur_wu, %r_cur_wgs, %r_cur_wus;\n\
             .reg .u64  %rd<18>;\n\
             .reg .f32  %cg<32>, %cu<32>, %fs2g, %fs2u, %ft;\n\
             ld.param.u64 %rd0, [p_xb]; ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd2, [p_wg]; ld.param.u64 %rd3, [p_wgs]; ld.param.f32 %fs2g, [p_s2g];\n\
             ld.param.u64 %rd4, [p_wu]; ld.param.u64 %rd5, [p_wus]; ld.param.f32 %fs2u, [p_s2u];\n\
             ld.param.u64 %rd6, [p_out];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_t0, %r4, 0;\n\
             mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 6;\n\
             mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 7;\n\
             shr.u32 %r7, %r1, 1; shl.b32 %r7, %r7, 4;\n\
             and.b32 %r8, %r1, 1; shl.b32 %r8, %r8, 6;\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r14, %r12, 4; shr.u32 %r15, %r12, 7;\n\
             sub.u32 %r37, %r11, 1; sub.u32 %r38, %r10, 1;\n\
             setp.lt.u32 %p_txs, %r0, 128; setp.lt.u32 %p_tws, %r0, 64;\n\
             shr.u32 %r16, %r0, 2; and.b32 %r17, %r0, 3; shl.b32 %r39, %r17, 4;\n\
             cvt.u64.u32 %rd17, %r39;\n\
             add.u32 %r19, %r6, %r16; setp.lt.u32 %p0, %r19, %r10; selp.u32 %r_szx0, 16, 0, %p0; min.u32 %r19, %r19, %r38;\n\
             mul.wide.u32 %rd7, %r19, %r13; add.u64 %rd7, %rd7, %rd17; add.u64 %rd7, %rd0, %rd7;\n\
             add.u32 %r19, %r6, %r16; add.u32 %r19, %r19, 64; setp.lt.u32 %p0, %r19, %r10; selp.u32 %r_szx1, 16, 0, %p0; min.u32 %r19, %r19, %r38;\n\
             mul.wide.u32 %rd13, %r19, %r13; add.u64 %rd13, %rd13, %rd17; add.u64 %rd13, %rd0, %rd13;\n\
             add.u32 %r18, %r5, %r16; setp.lt.u32 %p0, %r18, %r11; selp.u32 %r_szw, 16, 0, %p0; min.u32 %r18, %r18, %r37;\n\
             mul.wide.u32 %rd16, %r18, %r13; add.u64 %rd16, %rd16, %rd17;\n\
             add.u64 %rd8, %rd2, %rd16; add.u64 %rd9, %rd4, %rd16;\n\
             add.u32 %r21, %r6, %r0; setp.lt.u32 %p0, %r21, %r10; selp.u32 %r_szxs, 8, 0, %p0; min.u32 %r21, %r21, %r38;\n\
             mul.wide.u32 %rd10, %r21, %r14; add.u64 %rd10, %rd1, %rd10;\n\
             add.u32 %r20, %r5, %r0; setp.lt.u32 %p0, %r20, %r11; selp.u32 %r_szws, 8, 0, %p0; min.u32 %r20, %r20, %r37;\n\
             mul.wide.u32 %rd16, %r20, %r14;\n\
             add.u64 %rd11, %rd3, %rd16; add.u64 %rd12, %rd5, %rd16;\n\
             shr.u32 %r39, %r16, 1; and.b32 %r39, %r39, 3; xor.b32 %r39, %r17, %r39;\n\
             shl.b32 %r22, %r16, 6; shl.b32 %r39, %r39, 4; add.u32 %r22, %r22, %r39;\n\
             mov.u32 %r23, s_wg; add.u32 %r_swg_st, %r23, %r22;\n\
             mov.u32 %r24, s_wu; add.u32 %r_swu_st, %r24, %r22;\n\
             mov.u32 %r25, s_x;  add.u32 %r_sx_st,  %r25, %r22;\n\
             shl.b32 %r26, %r0, 3;\n\
             mov.u32 %r27, s_xs;  add.u32 %r_sxs_st,  %r27, %r26;\n\
             mov.u32 %r28, s_wgs; add.u32 %r_swgs_st, %r28, %r26;\n\
             mov.u32 %r29, s_wus; add.u32 %r_swus_st, %r29, %r26;\n\
             shr.u32 %r30, %r3, 1; and.b32 %r30, %r30, 3; shl.b32 %r31, %r4, 2;\n\
             xor.b32 %r_sw0, %r30, 0; shl.b32 %r_sw0, %r_sw0, 4; add.u32 %r_sw0, %r_sw0, %r31;\n\
             xor.b32 %r_sw1, %r30, 1; shl.b32 %r_sw1, %r_sw1, 4; add.u32 %r_sw1, %r_sw1, %r31;\n\
             xor.b32 %r_sw2, %r30, 2; shl.b32 %r_sw2, %r_sw2, 4; add.u32 %r_sw2, %r_sw2, %r31;\n\
             xor.b32 %r_sw3, %r30, 3; shl.b32 %r_sw3, %r_sw3, 4; add.u32 %r_sw3, %r_sw3, %r31;\n\
             add.u32 %r30, %r8, %r3; shl.b32 %r31, %r30, 6; add.u32 %r_sx_rd, %r25, %r31;\n\
             shl.b32 %r31, %r30, 3; add.u32 %r_sxs_rd, %r27, %r31;\n\
             add.u32 %r30, %r7, %r3; shl.b32 %r31, %r30, 6; add.u32 %r_swg_rd, %r23, %r31; add.u32 %r_swu_rd, %r24, %r31;\n\
             add.u32 %r26, %r30, 8; selp.u32 %r31, %r30, %r26, %p_t0; shl.b32 %r31, %r31, 3;\n\
             add.u32 %r_swgs_rd, %r28, %r31; add.u32 %r_swus_rd, %r29, %r31;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %cg{i}, 0.0; mov.f32 %cu{i}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p0, %r15, 0; @%p0 bra L_MSWU32_EPI;\n\
         \x20   mov.u32 %r32, 0; mov.u32 %r40, 0;\n",
    );
    emit_mxf4_u32_sw_cp_async(&mut out, "%r32", "%r40");
    out.push_str(
        "    setp.le.u32 %p0, %r15, 1; @%p0 bra L_MSWU32_LOOP;\n\
         \x20   mov.u32 %r41, 1; mov.u32 %r42, 1;\n",
    );
    emit_mxf4_u32_sw_cp_async(&mut out, "%r41", "%r42");
    out.push_str(
        "L_MSWU32_LOOP:\n\
         \x20   setp.ge.u32 %p0, %r32, %r15; @%p0 bra L_MSWU32_EPI;\n\
         \x20   add.u32 %r41, %r32, 1; setp.lt.u32 %p0, %r41, %r15;\n\
         \x20   @%p0 cp.async.wait_group 1; @!%p0 cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   and.b32 %r40, %r32, 1;\n\
         \x20   shl.b32 %r35, %r40, 13; add.u32 %r_cur_x,   %r_sx_rd,   %r35;\n\
         \x20   shl.b32 %r35, %r40, 10; add.u32 %r_cur_xs,  %r_sxs_rd,  %r35;\n\
         \x20   shl.b32 %r35, %r40, 12; add.u32 %r_cur_wg,  %r_swg_rd,  %r35; add.u32 %r_cur_wu,  %r_swu_rd,  %r35;\n\
         \x20   shl.b32 %r35, %r40,  9; add.u32 %r_cur_wgs, %r_swgs_rd, %r35; add.u32 %r_cur_wus, %r_swus_rd, %r35;\n",
    );
    for ksub in 0..2usize {
        let (s0, s1) = if ksub == 0 { ("%r_sw0", "%r_sw1") } else { ("%r_sw2", "%r_sw3") };
        let kb_s = ksub * 4;
        let _ = writeln!(
            out,
            "    add.u32 %r_a0, %r_cur_wg, {s0}; add.u32 %r_a1, %r_cur_wg, {s1};\n\
             \x20   ld.shared.b32 %a0, [%r_a0 +   0]; ld.shared.b32 %a2, [%r_a1 +   0];\n\
             \x20   ld.shared.b32 %a1, [%r_a0 + 512]; ld.shared.b32 %a3, [%r_a1 + 512];\n\
             \x20   ld.shared.b32 %sfa0, [%r_cur_wgs + {kb_s}];\n\
             \x20   add.u32 %r_a0, %r_cur_wu, {s0}; add.u32 %r_a1, %r_cur_wu, {s1};\n\
             \x20   ld.shared.b32 %a4, [%r_a0 +   0]; ld.shared.b32 %a6, [%r_a1 +   0];\n\
             \x20   ld.shared.b32 %a5, [%r_a0 + 512]; ld.shared.b32 %a7, [%r_a1 + 512];\n\
             \x20   ld.shared.b32 %sfa1, [%r_cur_wus + {kb_s}];\n\
             \x20   add.u32 %r_b0, %r_cur_x, {s0}; add.u32 %r_b1, %r_cur_x, {s1};"
        );
        for bm in 0..8usize {
            let off_b = bm * 512;
            let off_s = bm * 64 + kb_s;
            let c = bm * 4;
            let _ = writeln!(
                out,
                "    ld.shared.b32 %b0, [%r_b0 + {off_b}]; ld.shared.b32 %b1, [%r_b1 + {off_b}];\n\
                 \x20   ld.shared.b32 %sfb, [%r_cur_xs + {off_s}];\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%cg{}, %cg{}, %cg{}, %cg{}}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%cg{}, %cg{}, %cg{}, %cg{}}}, %sfa0, {{0, 0}}, %sfb, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%cu{}, %cu{}, %cu{}, %cu{}}}, {{%a4, %a5, %a6, %a7}}, {{%b0, %b1}}, {{%cu{}, %cu{}, %cu{}, %cu{}}}, %sfa1, {{0, 0}}, %sfb, {{0, 0}};",
                c, c + 1, c + 2, c + 3, c, c + 1, c + 2, c + 3,
                c, c + 1, c + 2, c + 3, c, c + 1, c + 2, c + 3
            );
        }
    }
    out.push_str(
        "    add.u32 %r41, %r32, 2;\n\
         \x20   setp.ge.u32 %p0, %r41, %r15; @%p0 bra L_MSWU32_NEXT;\n\
         \x20   bar.sync 0;\n",
    );
    emit_mxf4_u32_sw_cp_async(&mut out, "%r41", "%r40");
    out.push_str(
        "L_MSWU32_NEXT:\n\
         \x20   add.u32 %r32, %r32, 1; bra L_MSWU32_LOOP;\n\
         L_MSWU32_EPI:\n\
         \x20   add.u32 %r28, %r5, %r7; add.u32 %r28, %r28, %r3;\n\
         \x20   add.u32 %r29, %r28, 8; setp.lt.u32 %p4, %r28, %r11; setp.lt.u32 %p5, %r29, %r11;\n",
    );
    for bm in 0..8usize {
        let c = bm * 4;
        let m_off = bm * 8;
        for k in 0..4usize {
            let ci = c + k;
            let _ = writeln!(
                out,
                "    mul.rn.f32 %cg{ci}, %cg{ci}, %fs2g; mul.rn.f32 %cu{ci}, %cu{ci}, %fs2u;\n\
                 \x20   mul.rn.f32 %ft, %cg{ci}, 0fBFB8AA3B; ex2.approx.f32 %ft, %ft; add.rn.f32 %ft, %ft, 1.0; rcp.rn.f32 %ft, %ft;\n\
                 \x20   mul.rn.f32 %cg{ci}, %cg{ci}, %ft; mul.rn.f32 %cg{ci}, %cg{ci}, %cu{ci};"
            );
        }
        let _ = writeln!(
            out,
            "    shl.b32 %r30, %r4, 1; add.u32 %r30, %r30, %r6; add.u32 %r30, %r30, %r8; add.u32 %r30, %r30, {m_off};\n\
             \x20   setp.lt.u32 %p6, %r30, %r10; @!%p6 bra L_MSWU32_R1_{bm};\n\
             \x20   mul.wide.u32 %rd14, %r30, %r11; cvt.u64.u32 %rd15, %r28; add.u64 %rd14, %rd14, %rd15;\n\
             \x20   shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd6, %rd14;\n\
             \x20   @%p4 st.global.f32 [%rd14 +  0], %cg{c0}; @%p5 st.global.f32 [%rd14 + 32], %cg{c2};\n\
             L_MSWU32_R1_{bm}:\n\
             \x20   add.u32 %r30, %r30, 1; setp.lt.u32 %p7, %r30, %r10; @!%p7 bra L_MSWU32_DN_{bm};\n\
             \x20   mul.wide.u32 %rd14, %r30, %r11; cvt.u64.u32 %rd15, %r28; add.u64 %rd14, %rd14, %rd15;\n\
             \x20   shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd6, %rd14;\n\
             \x20   @%p4 st.global.f32 [%rd14 +  0], %cg{c1}; @%p5 st.global.f32 [%rd14 + 32], %cg{c3};\n\
             L_MSWU32_DN_{bm}:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str("    ret;\n}\n\n");
    out
}

// ============================================================================
// Part 4 — Native sm_89+ (Ada 660 TFLOPS / Blackwell 838 TFLOPS) W4A8 FP8-TC Prefill
//   4a. `sm89_f32_to_fp8_g64_vec`                      - vectorized v4.f32 per-64 F32 -> FP8-E4M3 + F32 scale
//   4b. `sm89_nvfp4_fp8tc_prefill_128m128n_k64_2s_f32` - 2-stage cp.async fused K=64 2-MMA + L2 CTA swizzle
//   4c. `sm89_nvfp4_fp8tc_moe_gu_bn64_k64_2s_tiled_f32`   - dual-mode slab/ptrtbl W4A8 FP8-TC MoE Gate+Up+SwiGLU
//   4d. `sm89_nvfp4_fp8tc_moe_down_bn128_k64_2s_tiled_f32`- dual-mode slab/ptrtbl W4A8 FP8-TC MoE Down
// Uses 64x scale-ratio headroom (6.0 * 64.0 = 384.0 <= 448.0) across each K=64 block (4 NVFP4 groups).
// ============================================================================
fn emit_e2m1x4_to_e4m3x4(out: &mut String, w16_reg: &str, qh_reg: &str, dst_b32: &str) {
    let _ = writeln!(
        out,
        "    // @SM120_E2M1X4_F16X2 {w16_reg} %hw0 %hw1\n\
         \x20   mul.rn.f16x2 %hw0, %hw0, {qh_reg};\n\
         \x20   mul.rn.f16x2 %hw1, %hw1, {qh_reg};\n\
         \x20   cvt.rn.satfinite.e4m3x2.f16x2 %he0, %hw0;\n\
         \x20   cvt.rn.satfinite.e4m3x2.f16x2 %he1, %hw1;\n\
         \x20   mov.b32 {dst_b32}, {{%he0, %he1}};"
    );
}

fn emit_unpack_4scales_k64(out: &mut String, cur_s: &str, s_boff: usize, fs_out: &str) {
    let _ = writeln!(
        out,
        "    ld.shared.b32 %sc0, [{cur_s} + {s_boff}];\n\
         \x20   mov.b32 {{%he0, %he1}}, %sc0;\n\
         \x20   cvt.rn.f16x2.e4m3x2 %hw0, %he0;\n\
         \x20   cvt.rn.f16x2.e4m3x2 %hw1, %he1;\n\
         \x20   mov.b32 {{%he0, %he1}}, %hw0; cvt.f32.f16 %fs0, %he0; cvt.f32.f16 %fs1, %he1;\n\
         \x20   mov.b32 {{%he0, %he1}}, %hw1; cvt.f32.f16 %fs2, %he0; cvt.f32.f16 %fs3, %he1;\n\
         \x20   abs.f32 %fx0, %fs0; abs.f32 %fx1, %fs1; max.f32 %fmx, %fx0, %fx1;\n\
         \x20   abs.f32 %fx0, %fs2; abs.f32 %fx1, %fs3; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   max.f32 %fmx, %fmx, %fx0;\n\
         \x20   setp.gt.f32 %p13, %fmx, 0.0; mov.f32 %finv, 0.0;\n\
         \x20   @%p13 div.rn.f32 %finv, 0f42800000, %fmx;\n\
         \x20   mul.rn.f32 {fs_out}, %fmx, 0f3C800000;\n\
         \x20   mul.rn.f32 %fq0, %fs0, %finv; cvt.rn.f16.f32 %hq0, %fq0; mov.b32 %q0, {{%hq0, %hq0}};\n\
         \x20   mul.rn.f32 %fq0, %fs1, %finv; cvt.rn.f16.f32 %hq0, %fq0; mov.b32 %q1, {{%hq0, %hq0}};\n\
         \x20   mul.rn.f32 %fq0, %fs2, %finv; cvt.rn.f16.f32 %hq0, %fq0; mov.b32 %q2, {{%hq0, %hq0}};\n\
         \x20   mul.rn.f32 %fq0, %fs3, %finv; cvt.rn.f16.f32 %hq0, %fq0; mov.b32 %q3, {{%hq0, %hq0}};"
    );
}

fn emit_unpack_w_row_k64(
    out: &mut String,
    cur_w: &str,
    w_boff: usize,
    ma0: &str,
    ma2: &str,
    ma4: &str,
    ma6: &str,
) {
    let w_boff16 = w_boff + 16;
    let _ = writeln!(
        out,
        "    ld.shared.v4.u32 {{%u0, %u1, %u2, %u3}}, [{cur_w} + {w_boff}];\n\
         \x20   prmt.b32 %r38, %u0, %u1, %r45;"
    );
    emit_e2m1x4_to_e4m3x4(out, "%r38", "%q0", ma0);
    let _ = writeln!(out, "    prmt.b32 %r38, %u2, %u3, %r45;");
    emit_e2m1x4_to_e4m3x4(out, "%r38", "%q1", ma2);
    let _ = writeln!(
        out,
        "    ld.shared.v4.u32 {{%u0, %u1, %u2, %u3}}, [{cur_w} + {w_boff16}];\n\
         \x20   prmt.b32 %r38, %u0, %u1, %r45;"
    );
    emit_e2m1x4_to_e4m3x4(out, "%r38", "%q2", ma4);
    let _ = writeln!(out, "    prmt.b32 %r38, %u2, %u3, %r45;");
    emit_e2m1x4_to_e4m3x4(out, "%r38", "%q3", ma6);
}

fn emit_fp8pf_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str, tag: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r40, {kb_reg}, 6; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 13;\n\
         \x20   add.u64 %rd13, %rd6, %rd12; add.u32 %r42, %r_sx_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42 +    0], [%rd13], 16, %r_szx0;\n\
         \x20   add.u64 %rd13, %rd13, %rd_x64;\n\
         \x20   cp.async.cg.shared.global [%r42 + 4096], [%rd13], 16, %r_szx1;\n\
         \x20   shl.b32 %r40, {kb_reg}, 5; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 12;\n\
         \x20   add.u64 %rd13, %rd7, %rd12; add.u32 %r42, %r_sw_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
         \x20   @!%p11 bra L_F8PF_CP_{tag};\n\
         \x20   shl.b32 %r40, {kb_reg}, 2; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 9;\n\
         \x20   add.u64 %rd13, %rd8, %rd12; add.u32 %r42, %r_ss_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szs;\n\
         \x20   add.u64 %rd13, %rd9, %rd12; add.u32 %r42, %r_sxs_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szxs;\n\
         L_F8PF_CP_{tag}:\n\
         \x20   cp.async.commit_group;"
    );
}

fn emit_fp8sw_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str, tag: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r40, {kb_reg}, 6; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 13;\n\
         \x20   add.u64 %rd13, %rd6, %rd12; add.u32 %r42, %r_sx_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42 +    0], [%rd13], 16, %r_szx0;\n\
         \x20   add.u64 %rd13, %rd13, %rd_x64;\n\
         \x20   cp.async.cg.shared.global [%r42 + 4096], [%rd13], 16, %r_szx1;\n\
         \x20   @!%p11 bra L_F8SW_CP_{tag};\n\
         \x20   shl.b32 %r40, {kb_reg}, 5; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 11;\n\
         \x20   add.u64 %rd13, %rd7, %rd12; add.u32 %r42, %r_swg_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
         \x20   add.u64 %rd13, %rd8, %rd12; add.u32 %r42, %r_swu_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
         \x20   shl.b32 %r40, {kb_reg}, 2; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 9;\n\
         \x20   add.u64 %rd13, %rd9, %rd12; add.u32 %r42, %r_sxs_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szxs;\n\
         \x20   @!%p10 bra L_F8SW_CP_{tag};\n\
         \x20   shl.b32 %r41, {stg_reg}, 8;\n\
         \x20   add.u64 %rd13, %rd10, %rd12; add.u32 %r42, %r_swgs_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szws;\n\
         \x20   add.u64 %rd13, %rd11, %rd12; add.u32 %r42, %r_swus_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szws;\n\
         L_F8SW_CP_{tag}:\n\
         \x20   cp.async.commit_group;"
    );
}

fn emit_fp8moe_gu_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str, tag: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r40, {kb_reg}, 6; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 12;\n\
         \x20   add.u64 %rd13, %rd6, %rd12; add.u32 %r42, %r_sx_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szx;\n\
         \x20   @!%p10 bra L_F8MGU_CPW_{tag};\n\
         \x20   shl.b32 %r40, {kb_reg}, 5; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 11;\n\
         \x20   add.u64 %rd13, %rd7, %rd12; add.u32 %r42, %r_swg_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
         \x20   add.u64 %rd13, %rd8, %rd12; add.u32 %r42, %r_swu_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
         L_F8MGU_CPW_{tag}:\n\
         \x20   @!%p11 bra L_F8MGU_CPS_{tag};\n\
         \x20   shl.b32 %r40, {kb_reg}, 2; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 8;\n\
         \x20   add.u64 %rd13, %rd9,  %rd12; add.u32 %r42, %r_sxs_st,  %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szxs;\n\
         \x20   add.u64 %rd13, %rd10, %rd12; add.u32 %r42, %r_swgs_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szws;\n\
         \x20   add.u64 %rd13, %rd11, %rd12; add.u32 %r42, %r_swus_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szws;\n\
         L_F8MGU_CPS_{tag}:\n\
         \x20   cp.async.commit_group;"
    );
}

fn emit_fp8moe_dn_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str, tag: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r40, {kb_reg}, 6; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 12;\n\
         \x20   add.u64 %rd13, %rd6, %rd12; add.u32 %r42, %r_sx_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szx;\n\
         \x20   shl.b32 %r40, {kb_reg}, 5; cvt.u64.u32 %rd12, %r40;\n\
         \x20   add.u64 %rd13, %rd7, %rd12; add.u32 %r42, %r_sw_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
         \x20   @!%p10 bra L_F8MDN_CPS_{tag};\n\
         \x20   shl.b32 %r40, {kb_reg}, 2; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 9;\n\
         \x20   add.u64 %rd13, %rd8, %rd12; add.u32 %r42, %r_ss_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szws;\n\
         \x20   @!%p11 bra L_F8MDN_CPS_{tag};\n\
         \x20   shl.b32 %r41, {stg_reg}, 8;\n\
         \x20   add.u64 %rd13, %rd9, %rd12; add.u32 %r42, %r_sxs_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szxs;\n\
         L_F8MDN_CPS_{tag}:\n\
         \x20   cp.async.commit_group;"
    );
}

fn build_part4_sm89_fp8tc_ptx() -> String {
    let mut out = String::with_capacity(64_000);
    // 4a. sm89_f32_to_fp8_g64_vec (vectorized v4.f32 per-64 F32 -> FP8-E4M3 + F32 scale)
    // Grid: (ceil(n_g64 / 8), 1, 1), Block: (128, 1, 1) (8 half-warps = 8 groups of 64/CTA).
    out.push_str(
        "// ============================================================================\n\
         // Part 4a: sm89_f32_to_fp8_g64_vec (vectorized v4.f32 per-64 F32 -> FP8-E4M3 + F32 scale)\n\
         // ============================================================================\n\
         .visible .entry sm89_f32_to_fp8_g64_vec(\n\
             .param .u64 p_in,\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u32 p_n_g64\n\
         )\n\
         {\n\
             .reg .pred %p<4>;\n\
             .reg .b16 %he0, %he1;\n\
             .reg .u32 %r<10>, %ru0;\n\
             .reg .u64 %rd<8>;\n\
             .reg .f32 %f<10>;\n\
             ld.param.u64 %rd0, [p_in];\n\
             ld.param.u64 %rd1, [p_xq];\n\
             ld.param.u64 %rd2, [p_xs];\n\
             ld.param.u32 %r0, [p_n_g64];\n\
             mov.u32 %r1, %tid.x; shr.u32 %r2, %r1, 4; and.b32 %r3, %r1, 15;\n\
             mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 3; add.u32 %r4, %r4, %r2;\n\
             setp.lt.u32 %p0, %r4, %r0;\n\
             shl.b32 %r5, %r4, 6; shl.b32 %r6, %r3, 2; add.u32 %r5, %r5, %r6;\n\
             cvt.u64.u32 %rd3, %r5;\n\
             shl.b64 %rd4, %rd3, 2; add.u64 %rd4, %rd0, %rd4;\n\
             mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;\n\
             @%p0 ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];\n\
             abs.f32 %f4, %f0; abs.f32 %f5, %f1; max.f32 %f4, %f4, %f5;\n\
             abs.f32 %f6, %f2; abs.f32 %f7, %f3; max.f32 %f6, %f6, %f7;\n\
             max.f32 %f4, %f4, %f6;\n\
             shfl.sync.bfly.b32 %f5, %f4, 8, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4, 4, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4, 2, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4, 1, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             setp.gt.f32 %p1, %f4, 0.0;\n\
             mov.f32 %f8, 0.0; mov.f32 %f9, 0.0;\n\
             @%p1 div.rn.f32 %f8, %f4, 0f43E00000; // amax / 448.0\n\
             @%p1 div.rn.f32 %f9, 0f43E00000, %f4; // 448.0 / amax\n\
             mul.rn.f32 %f0, %f0, %f9; mul.rn.f32 %f1, %f1, %f9;\n\
             mul.rn.f32 %f2, %f2, %f9; mul.rn.f32 %f3, %f3, %f9;\n\
             cvt.rn.satfinite.e4m3x2.f32 %he0, %f1, %f0;\n\
             cvt.rn.satfinite.e4m3x2.f32 %he1, %f3, %f2;\n\
             mov.b32 %ru0, {%he0, %he1};\n\
             add.u64 %rd5, %rd1, %rd3;\n\
             @%p0 st.global.u32 [%rd5], %ru0;\n\
             setp.eq.u32 %p2, %r3, 0; and.pred %p2, %p2, %p0;\n\
             @!%p2 bra L_F2F8_EXIT;\n\
             cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n\
             st.global.f32 [%rd6], %f8;\n\
         L_F2F8_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    // 4b. sm89_nvfp4_fp8tc_prefill_128m128n_k64_2s_f32 (per-64 fused 2-MMA + L2 CTA swizzle!)
    // Grid: (ceil(M/128), ceil(N/128), 1), Block: (256, 1, 1), SMEM: 26,624 B, K % 64 == 0.
    out.push_str(
        "// ============================================================================\n\
         // Part 4b: sm89_nvfp4_fp8tc_prefill_128m128n_k64_2s_f32 (W4A8 FP8-TC, K=64 2-MMA + L2 swz)\n\
         // ============================================================================\n\
         .visible .entry sm89_nvfp4_fp8tc_prefill_128m128n_k64_2s_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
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
             .shared .align 16 .b8 s_x[16384];\n\
             .shared .align 16 .b8 s_xs[1024];\n\
             .shared .align 16 .b8 s_w[8192];\n\
             .shared .align 16 .b8 s_s[1024];\n\
             .reg .pred %p<16>;\n\
             .reg .u32 %r<48>, %rt<3>, %r_szx<2>, %r_szw, %r_szs, %r_szxs, %r_xo<4>;\n\
             .reg .u32 %r_sx_st, %r_sw_st, %r_ss_st, %r_sxs_st, %r_sx_rd, %r_sw_rd, %r_ss_rd, %r_sxs_rd;\n\
             .reg .u32 %r_cur_x, %r_cur_xs, %r_cur_w, %r_cur_s, %r_xb<4>;\n\
             .reg .u64 %rd<16>, %rd_x64;\n\
             .reg .f32 %fa<64>, %fd<4>, %fx<6>, %fsc2, %fs_g, %fs_h, %fs<4>, %fmx, %finv, %fq0, %fsx0, %fsx1;\n\
             .reg .b16 %he0, %he1, %hq0;\n\
             .reg .b32 %ma<8>, %mb<2>, %sc0, %hw<2>, %q<4>, %u<4>;\n\
             ld.param.u64 %rd0, [p_xq];\n\
             ld.param.u64 %rd5, [p_xs];\n\
             ld.param.u64 %rd1, [p_w];\n\
             ld.param.u64 %rd2, [p_s];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             and.b32 %r34, %r1, 3; shr.u32 %r35, %r1, 2;\n\
             shl.b32 %r45, %r4, 1; mul.lo.u32 %r45, %r45, 0x0011; add.u32 %r45, %r45, 0x0010;\n\
             mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 7;\n\
             mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 7;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_F8PF_EXIT;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_F8PF_EXIT;\n\
             shr.u32 %r14, %r0, 2; and.b32 %r15, %r0, 3;\n\
             shl.b32 %r17, %r12, 6; cvt.u64.u32 %rd_x64, %r17;\n\
             add.u32 %r18, %r6, %r14; mul.wide.u32 %rd6, %r18, %r12;\n\
             shl.b32 %r19, %r15, 4; cvt.u64.u32 %rd10, %r19; add.u64 %rd6, %rd6, %rd10; add.u64 %rd6, %rd0, %rd6;\n\
             and.b32 %r20, %r14, 3; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 6; add.u32 %r20, %r20, %r21;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx0, 16, 0, %p1;\n\
             add.u32 %r18, %r18, 64; setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx1, 16, 0, %p1;\n\
             shr.u32 %r22, %r0, 1; and.b32 %r23, %r0, 1;\n\
             add.u32 %r24, %r5, %r22; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szw, 16, 0, %p2;\n\
             shr.u32 %r13, %r12, 1; mul.wide.u32 %rd7, %r24, %r13;\n\
             shl.b32 %r19, %r23, 4; cvt.u64.u32 %rd10, %r19; add.u64 %rd7, %rd7, %rd10; add.u64 %rd7, %rd1, %rd7;\n\
             shl.b32 %r20, %r22, 5; add.u32 %r20, %r20, %r19;\n\
             mov.u32 %r22, s_w; add.u32 %r_sw_st, %r22, %r20;\n\
             setp.lt.u32 %p11, %r0, 128;\n\
             add.u32 %r24, %r5, %r0; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szs, 4, 0, %p2;\n\
             shr.u32 %r25, %r12, 4; mul.wide.u32 %rd8, %r24, %r25; add.u64 %rd8, %rd2, %rd8;\n\
             shl.b32 %r20, %r0, 2; mov.u32 %r22, s_s; add.u32 %r_ss_st, %r22, %r20;\n\
             add.u32 %r24, %r6, %r0; setp.lt.u32 %p2, %r24, %r10; selp.u32 %r_szxs, 4, 0, %p2;\n\
             shr.u32 %r25, %r12, 6; mul.wide.u32 %rd9, %r24, %r25; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd5, %rd9;\n\
             shl.b32 %r20, %r0, 2; mov.u32 %r22, s_xs; add.u32 %r_sxs_st, %r22, %r20;\n\
             and.b32 %r26, %r3, 3; shl.b32 %r27, %r4, 2;\n",
    );
    for c in 0..4usize {
        let _ = writeln!(
            out,
            "    xor.b32 %r_xo{c}, %r26, {c}; shl.b32 %r_xo{c}, %r_xo{c}, 4; add.u32 %r_xo{c}, %r_xo{c}, %r27;"
        );
    }
    out.push_str(
        "    shl.b32 %r26, %r35, 6; add.u32 %r26, %r26, %r3; shl.b32 %r26, %r26, 6;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_rd, %r22, %r26;\n\
             shl.b32 %r26, %r35, 6; shl.b32 %r27, %r4, 1; add.u32 %r26, %r26, %r27; shl.b32 %r26, %r26, 2;\n\
             mov.u32 %r22, s_xs; add.u32 %r_sxs_rd, %r22, %r26;\n\
             shl.b32 %r27, %r34, 5; add.u32 %r27, %r27, %r3;\n\
             shl.b32 %r28, %r27, 5; mov.u32 %r22, s_w; add.u32 %r_sw_rd, %r22, %r28;\n\
             shl.b32 %r28, %r27, 2; mov.u32 %r22, s_s; add.u32 %r_ss_rd, %r22, %r28;\n",
    );
    for i in 0..64 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str("    shr.u32 %r29, %r12, 6; mov.u32 %r30, 0; mov.u32 %r31, 0;\n");
    emit_fp8pf_cp_async(&mut out, "%r30", "%r31", "PRO");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_F8PF_KL:\n\
             add.u32 %r32, %r30, 1; setp.lt.u32 %p12, %r32, %r29; and.b32 %r33, %r32, 1;\n\
             @!%p12 bra L_F8PF_COMP;\n",
    );
    emit_fp8pf_cp_async(&mut out, "%r32", "%r33", "LP");
    out.push_str(
        "L_F8PF_COMP:\n\
             and.b32 %r36, %r30, 1;\n\
             shl.b32 %r37, %r36, 13; add.u32 %r_cur_x,  %r_sx_rd,  %r37;\n\
             shl.b32 %r37, %r36,  9; add.u32 %r_cur_xs, %r_sxs_rd, %r37;\n\
             shl.b32 %r37, %r36, 12; add.u32 %r_cur_w,  %r_sw_rd,  %r37;\n\
             shl.b32 %r37, %r36,  9; add.u32 %r_cur_s,  %r_ss_rd,  %r37;\n\
             add.u32 %r_xb0, %r_cur_x, %r_xo0; add.u32 %r_xb1, %r_cur_x, %r_xo1;\n\
             add.u32 %r_xb2, %r_cur_x, %r_xo2; add.u32 %r_xb3, %r_cur_x, %r_xo3;\n",
    );
    // 2 bn (16N each) x 8 bm (8M each) x 2 back-to-back FP8 MMAs -> ONE FP32 scaling FMA per K=64!
    for bn in 0..2usize {
        let w_boff_g = bn * 16 * 32;
        let w_boff_h = w_boff_g + 8 * 32;
        let s_boff_g = bn * 16 * 4;
        let s_boff_h = s_boff_g + 8 * 4;
        emit_unpack_4scales_k64(&mut out, "%r_cur_s", s_boff_g, "%fs_g");
        emit_unpack_w_row_k64(&mut out, "%r_cur_w", w_boff_g, "%ma0", "%ma2", "%ma4", "%ma6");
        emit_unpack_4scales_k64(&mut out, "%r_cur_s", s_boff_h, "%fs_h");
        emit_unpack_w_row_k64(&mut out, "%r_cur_w", w_boff_h, "%ma1", "%ma3", "%ma5", "%ma7");

        for bm in 0..8usize {
            let x_boff = bm * 512;
            let xs_boff = bm * 32;
            let a = (bn * 8 + bm) * 4;
            let _ = writeln!(
                out,
                "    ld.shared.b32 %mb0, [%r_xb0 + {x_boff}]; ld.shared.b32 %mb1, [%r_xb1 + {x_boff}];\n\
                 \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%fd0, %fd1, %fd2, %fd3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{0f00000000, 0f00000000, 0f00000000, 0f00000000}};\n\
                 \x20   ld.shared.b32 %mb0, [%r_xb2 + {x_boff}]; ld.shared.b32 %mb1, [%r_xb3 + {x_boff}];\n\
                 \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%fd0, %fd1, %fd2, %fd3}}, {{%ma4, %ma5, %ma6, %ma7}}, {{%mb0, %mb1}}, {{%fd0, %fd1, %fd2, %fd3}};\n\
                 \x20   ld.shared.v2.f32 {{%fsx0, %fsx1}}, [%r_cur_xs + {xs_boff}];\n\
                 \x20   mul.rn.f32 %fx4, %fs_g, %fsx0; fma.rn.f32 %fa{}, %fd0, %fx4, %fa{};\n\
                 \x20   mul.rn.f32 %fx5, %fs_g, %fsx1; fma.rn.f32 %fa{}, %fd1, %fx5, %fa{};\n\
                 \x20   mul.rn.f32 %fx4, %fs_h, %fsx0; fma.rn.f32 %fa{}, %fd2, %fx4, %fa{};\n\
                 \x20   mul.rn.f32 %fx5, %fs_h, %fsx1; fma.rn.f32 %fa{}, %fd3, %fx5, %fa{};",
                a, a, a + 1, a + 1, a + 2, a + 2, a + 3, a + 3
            );
        }
    }
    out.push_str(
        "    @!%p12 bra L_F8PF_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             bra L_F8PF_KL;\n\
         L_F8PF_EPI:\n\
             setp.ne.u64 %p5, %rd4, 0;\n\
             shl.b32 %r36, %r35, 6; add.u32 %r36, %r6, %r36;\n\
             shl.b32 %r37, %r34, 5; add.u32 %r37, %r5, %r37; add.u32 %r37, %r37, %r3;\n",
    );
    for bn in 0..2usize {
        let n_add = bn * 16;
        let _ = writeln!(
            out,
            "    add.u32 %r38, %r37, {n_add}; add.u32 %r39, %r38, 8;\n\
             \x20   setp.lt.u32 %p6, %r38, %r11; setp.lt.u32 %p7, %r39, %r11;"
        );
        for bm in 0..8usize {
            let a = (bn * 8 + bm) * 4;
            let (f0, f1, f2, f3) = (format!("%fa{a}"), format!("%fa{}", a + 1), format!("%fa{}", a + 2), format!("%fa{}", a + 3));
            let m_add = bm * 8;
            let _ = writeln!(
                out,
                "    mul.rn.f32 {f0}, {f0}, %fsc2; mul.rn.f32 {f1}, {f1}, %fsc2;\n\
                 \x20   mul.rn.f32 {f2}, {f2}, %fsc2; mul.rn.f32 {f3}, {f3}, %fsc2;\n\
                 \x20   shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_add};\n\
                 \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_F8PF_W_{bn}_{bm}_DN;\n\
                 \x20   mul.wide.u32 %rd12, %r40, %r11; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
                 \x20   @!%p5 bra L_F8PF_S0_{bn}_{bm};\n\
                 \x20   cvt.u64.u32 %rd14, %r40; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd4, %rd14; ld.global.nc.f32 %fx0, [%rd14];\n\
                 \x20   @%p6 ld.global.f32 %fx1, [%rd12 +  0]; @%p6 fma.rn.f32 {f0}, {f0}, %fx0, %fx1;\n\
                 \x20   @%p7 ld.global.f32 %fx2, [%rd12 + 32]; @%p7 fma.rn.f32 {f2}, {f2}, %fx0, %fx2;\n\
                 L_F8PF_S0_{bn}_{bm}:\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], {f0};\n\
                 \x20   @%p7 st.global.f32 [%rd12 + 32], {f2};\n\
                 \x20   add.u32 %r40, %r40, 1;\n\
                 \x20   setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_F8PF_W_{bn}_{bm}_DN;\n\
                 \x20   mul.wide.u32 %rd12, %r40, %r11; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
                 \x20   @!%p5 bra L_F8PF_S1_{bn}_{bm};\n\
                 \x20   cvt.u64.u32 %rd14, %r40; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd4, %rd14; ld.global.nc.f32 %fx0, [%rd14];\n\
                 \x20   @%p6 ld.global.f32 %fx1, [%rd12 +  0]; @%p6 fma.rn.f32 {f1}, {f1}, %fx0, %fx1;\n\
                 \x20   @%p7 ld.global.f32 %fx2, [%rd12 + 32]; @%p7 fma.rn.f32 {f3}, {f3}, %fx0, %fx2;\n\
                 L_F8PF_S1_{bn}_{bm}:\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], {f1};\n\
                 \x20   @%p7 st.global.f32 [%rd12 + 32], {f3};\n\
                 L_F8PF_W_{bn}_{bm}_DN:"
            );
        }
    }
    out.push_str("L_F8PF_EXIT:\n    ret;\n}\n\n");

    // ========================================================================
    // 4c. sm89_nvfp4_fp8tc_moe_gu_bn64_k64_2s_tiled_f32
    //     Dual-mode (slab / ptrtbl) W4A8 FP8-TC MoE Gate+Up+SwiGLU prefill.
    //     Grid: (ceil(I/64), total_tiles_cap, 1), Block: (256, 1, 1), SMEM: 18,432 B.
    //     H % 64 == 0, 0-ULP invariant across slab vs ptrtbl placement!
    // ========================================================================
    out.push_str(
        "// ============================================================================\n\
         // Part 4c: sm89_nvfp4_fp8tc_moe_gu_bn64_k64_2s_tiled_f32 (W4A8 FP8-TC MoE GU+SwiGLU)\n\
         // ============================================================================\n\
         .visible .entry sm89_nvfp4_fp8tc_moe_gu_bn64_k64_2s_tiled_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_ptrs,\n\
             .param .u64 p_scale2,\n\
             .param .u64 p_pairs,\n\
             .param .u64 p_cnt,\n\
             .param .u64 p_act,\n\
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
             .shared .align 16 .b8  s_x[8192];\n\
             .shared .align 16 .b8  s_xs[512];\n\
             .shared .align 16 .b8  s_wg[4096];\n\
             .shared .align 16 .b8  s_wu[4096];\n\
             .shared .align 16 .b8  s_wgs[512];\n\
             .shared .align 16 .b8  s_wus[512];\n\
             .shared .align 16 .u32 s_m[64];\n\
             .shared .align 16 .u32 s_orow[64];\n\
             .reg .pred %p<16>, %p_bm<4>;\n\
             .reg .u32 %r<48>, %rt<3>, %r_szx, %r_szw, %r_szxs, %r_szws, %r_xo<4>;\n\
             .reg .u32 %r_sx_st, %r_swg_st, %r_swu_st, %r_sxs_st, %r_swgs_st, %r_swus_st;\n\
             .reg .u32 %r_sx_rd, %r_swg_rd, %r_swu_rd, %r_sxs_rd, %r_swgs_rd, %r_swus_rd;\n\
             .reg .u32 %r_cur_x, %r_cur_xs, %r_cur_wg, %r_cur_wu, %r_cur_wgs, %r_cur_wus, %r_xb<4>;\n\
             .reg .u64 %rd<16>, %rdt<4>;\n\
             .reg .f32 %cg<16>, %cu<16>, %fd<4>, %fx<6>, %fs2g, %fs2u, %fs_g, %fs_h, %fs<4>, %fmx, %finv, %fq0, %fsx0, %fsx1, %ft;\n\
             .reg .b16 %he0, %he1, %hq0;\n\
             .reg .b32 %ma<8>, %mb<2>, %sc0, %hw<2>, %q<4>, %u<4>;\n\
             ld.param.u64 %rd0, [p_cnt];\n\
             mov.u32 %r14, %ctaid.y;\n\
             ld.global.nc.u32 %r15, [%rd0 + 3072];\n\
             setp.ge.u32 %p0, %r14, %r15; @%p0 bra L_F8MGU_EXIT;\n\
             add.u32 %r15, %r14, 1024; cvt.u64.u32 %rdt0, %r15; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r15, [%rdt0];\n\
             shr.u32 %r16, %r15, 16; // expert e\n\
             and.b32 %r17, %r15, 65535; shl.b32 %r17, %r17, 6; // m_off\n\
             cvt.u64.u32 %rdt0, %r16; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r18, [%rdt0]; // total expert count\n\
             setp.ge.u32 %p0, %r17, %r18; @%p0 bra L_F8MGU_EXIT;\n\
             sub.u32 %r10, %r18, %r17; min.u32 %r10, %r10, 64; // m_cnt\n\
             mov.u32 %r0, %tid.x;\n\
             ld.param.u64 %rd1, [p_pairs]; ld.param.u32 %r19, [p_max_m];\n\
             mul.wide.u32 %rdt0, %r16, %r19; shl.b64 %rdt0, %rdt0, 2; add.u64 %rd1, %rd1, %rdt0;\n\
             setp.lt.u32 %p0, %r0, %r10; @!%p0 bra L_F8MGU_MSYNC;\n\
             add.u32 %r20, %r17, %r0; cvt.u64.u32 %rdt0, %r20; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd1, %rdt0;\n\
             ld.global.nc.u32 %r21, [%rdt0];\n\
             shr.u32 %r22, %r21, 3;\n\
             shl.b32 %r23, %r0, 2;\n\
             mov.u32 %r24, s_m;    add.u32 %r24, %r24, %r23; st.shared.u32 [%r24], %r22;\n\
             mov.u32 %r24, s_orow; add.u32 %r24, %r24, %r23; st.shared.u32 [%r24], %r21;\n\
         L_F8MGU_MSYNC:\n\
             bar.sync 0;\n\
             // Expert weight base pointer (slab or ptrtbl)\n\
             ld.param.u64 %rd2, [p_slab]; ld.param.u64 %rd3, [p_ptrs]; ld.param.u64 %rd4, [p_stride];\n\
             setp.ne.u64 %p0, %rd3, 0; @%p0 bra L_F8MGU_PTRS;\n\
             cvt.u64.u32 %rdt0, %r16; mul.lo.u64 %rdt0, %rdt0, %rd4; add.u64 %rd2, %rd2, %rdt0;\n\
             bra L_F8MGU_BOK;\n\
         L_F8MGU_PTRS:\n\
             cvt.u64.u32 %rdt0, %r16; shl.b64 %rdt0, %rdt0, 3; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.u64 %rd2, [%rdt0];\n\
         L_F8MGU_BOK:\n\
             ld.param.u64 %rd3, [p_scale2];\n\
             mul.lo.u32 %r20, %r16, 3; cvt.u64.u32 %rdt0, %r20; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.f32 %fs2g, [%rdt0 + 0]; ld.global.nc.f32 %fs2u, [%rdt0 + 4];\n\
             ld.param.u32 %r12, [p_H]; ld.param.u32 %r11, [p_I];\n\
             mov.u32 %r1, %r0; shr.u32 %r1, %r1, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             and.b32 %r34, %r1, 3; shr.u32 %r35, %r1, 2; // wn=0..3 (16N each), wm=0..1 (32M each)\n\
             shl.b32 %r45, %r4, 1; mul.lo.u32 %r45, %r45, 0x0011; add.u32 %r45, %r45, 0x0010;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6; // n0 (BN=64)\n\
             shl.b32 %r26, %r35, 5;\n\
             add.u32 %r27, %r26,  0; setp.lt.u32 %p_bm0, %r27, %r10;\n\
             add.u32 %r27, %r26,  8; setp.lt.u32 %p_bm1, %r27, %r10;\n\
             add.u32 %r27, %r26, 16; setp.lt.u32 %p_bm2, %r27, %r10;\n\
             add.u32 %r27, %r26, 24; setp.lt.u32 %p_bm3, %r27, %r10;\n\
             // Cooperative cp.async setup: X (all 256 thr -> 64x64 B)\n\
             shr.u32 %r14, %r0, 2; and.b32 %r15, %r0, 3;\n\
             setp.lt.u32 %p1, %r14, %r10; selp.u32 %r_szx, 16, 0, %p1;\n\
             mov.u32 %r18, 0;\n\
             mov.u32 %r24, s_m; shl.b32 %r23, %r14, 2; add.u32 %r24, %r24, %r23;\n\
             @%p1 ld.shared.u32 %r18, [%r24];\n\
             ld.param.u64 %rd0, [p_xq];\n\
             mul.wide.u32 %rd6, %r18, %r12; shl.b32 %r19, %r15, 4; cvt.u64.u32 %rdt0, %r19; add.u64 %rd6, %rd6, %rdt0; add.u64 %rd6, %rd0, %rd6;\n\
             and.b32 %r20, %r14, 3; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 6; add.u32 %r20, %r20, %r21; mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             // Wg, Wu (thr < 128 -> 64x32 B each)\n\
             setp.lt.u32 %p10, %r0, 128;\n\
             shr.u32 %r22, %r0, 1; and.b32 %r23, %r0, 1;\n\
             add.u32 %r24, %r5, %r22; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szw, 16, 0, %p2;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r13, %r12, 1; mul.wide.u32 %rdt0, %r24, %r13; shl.b32 %r19, %r23, 4; cvt.u64.u32 %rdt1, %r19; add.u64 %rdt0, %rdt0, %rdt1;\n\
             ld.param.u32 %r20, [p_off_gw]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd7, %rd2, %rdt2; add.u64 %rd7, %rd7, %rdt0;\n\
             ld.param.u32 %r20, [p_off_uw]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd8, %rd2, %rdt2; add.u64 %rd8, %rd8, %rdt0;\n\
             shl.b32 %r20, %r22, 5; add.u32 %r20, %r20, %r19;\n\
             mov.u32 %r22, s_wg; add.u32 %r_swg_st, %r22, %r20;\n\
             mov.u32 %r22, s_wu; add.u32 %r_swu_st, %r22, %r20;\n\
             // Scales xs, wgs, wus (thr < 64 -> 64x4 B each)\n\
             setp.lt.u32 %p11, %r0, 64;\n\
             setp.lt.u32 %p2, %r0, %r10; selp.u32 %r_szxs, 4, 0, %p2;\n\
             mov.u32 %r18, 0;\n\
             mov.u32 %r24, s_m; shl.b32 %r23, %r0, 2; add.u32 %r24, %r24, %r23;\n\
             @%p2 ld.shared.u32 %r18, [%r24];\n\
             ld.param.u64 %rd5, [p_xs];\n\
             shr.u32 %r25, %r12, 6; mul.wide.u32 %rd9, %r18, %r25; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd5, %rd9;\n\
             add.u32 %r24, %r5, %r0; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szws, 4, 0, %p2;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r25, %r12, 4; mul.wide.u32 %rdt0, %r24, %r25;\n\
             ld.param.u32 %r20, [p_off_gs]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd10, %rd2, %rdt2; add.u64 %rd10, %rd10, %rdt0;\n\
             ld.param.u32 %r20, [p_off_us]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd11, %rd2, %rdt2; add.u64 %rd11, %rd11, %rdt0;\n\
             shl.b32 %r20, %r0, 2;\n\
             mov.u32 %r22, s_xs;  add.u32 %r_sxs_st,  %r22, %r20;\n\
             mov.u32 %r22, s_wgs; add.u32 %r_swgs_st, %r22, %r20;\n\
             mov.u32 %r22, s_wus; add.u32 %r_swus_st, %r22, %r20;\n\
             // Warp read bases\n\
             and.b32 %r26, %r3, 3; shl.b32 %r27, %r4, 2;\n",
    );
    for c in 0..4usize {
        let _ = writeln!(
            out,
            "    xor.b32 %r_xo{c}, %r26, {c}; shl.b32 %r_xo{c}, %r_xo{c}, 4; add.u32 %r_xo{c}, %r_xo{c}, %r27;"
        );
    }
    out.push_str(
        "    shl.b32 %r26, %r35, 5; add.u32 %r27, %r26, %r3; shl.b32 %r27, %r27, 6;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_rd, %r22, %r27;\n\
             shl.b32 %r27, %r4, 1; add.u32 %r27, %r26, %r27; shl.b32 %r27, %r27, 2;\n\
             mov.u32 %r22, s_xs; add.u32 %r_sxs_rd, %r22, %r27;\n\
             shl.b32 %r27, %r34, 4; add.u32 %r27, %r27, %r3;\n\
             shl.b32 %r28, %r27, 5;\n\
             mov.u32 %r22, s_wg; add.u32 %r_swg_rd, %r22, %r28;\n\
             mov.u32 %r22, s_wu; add.u32 %r_swu_rd, %r22, %r28;\n\
             shl.b32 %r28, %r27, 2;\n\
             mov.u32 %r22, s_wgs; add.u32 %r_swgs_rd, %r22, %r28;\n\
             mov.u32 %r22, s_wus; add.u32 %r_swus_rd, %r22, %r28;\n",
    );
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %cg{i}, 0.0; mov.f32 %cu{i}, 0.0;");
    }
    out.push_str("    shr.u32 %r29, %r12, 6; mov.u32 %r30, 0; mov.u32 %r31, 0;\n");
    emit_fp8moe_gu_cp_async(&mut out, "%r30", "%r31", "PRO");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_F8MGU_KL:\n\
             add.u32 %r32, %r30, 1; setp.lt.u32 %p12, %r32, %r29; and.b32 %r33, %r32, 1;\n\
             @!%p12 bra L_F8MGU_COMP;\n",
    );
    emit_fp8moe_gu_cp_async(&mut out, "%r32", "%r33", "LP");
    out.push_str(
        "L_F8MGU_COMP:\n\
             @!%p_bm0 bra L_F8MGU_ADV;\n\
             and.b32 %r36, %r30, 1;\n\
             shl.b32 %r37, %r36, 12; add.u32 %r_cur_x,   %r_sx_rd,   %r37;\n\
             shl.b32 %r37, %r36,  8; add.u32 %r_cur_xs,  %r_sxs_rd,  %r37;\n\
             shl.b32 %r37, %r36, 11; add.u32 %r_cur_wg,  %r_swg_rd,  %r37;\n\
             add.u32 %r_cur_wu,  %r_swu_rd,  %r37;\n\
             shl.b32 %r37, %r36,  8; add.u32 %r_cur_wgs, %r_swgs_rd, %r37;\n\
             add.u32 %r_cur_wus, %r_swus_rd, %r37;\n\
             add.u32 %r_xb0, %r_cur_x, %r_xo0; add.u32 %r_xb1, %r_cur_x, %r_xo1;\n\
             add.u32 %r_xb2, %r_cur_x, %r_xo2; add.u32 %r_xb3, %r_cur_x, %r_xo3;\n",
    );
    // Gate K=64
    emit_unpack_4scales_k64(&mut out, "%r_cur_wgs", 0, "%fs_g");
    emit_unpack_w_row_k64(&mut out, "%r_cur_wg", 0, "%ma0", "%ma2", "%ma4", "%ma6");
    emit_unpack_4scales_k64(&mut out, "%r_cur_wgs", 8 * 4, "%fs_h");
    emit_unpack_w_row_k64(&mut out, "%r_cur_wg", 8 * 32, "%ma1", "%ma3", "%ma5", "%ma7");
    for bm in 0..4usize {
        let x_boff = bm * 512;
        let xs_boff = bm * 32;
        let a = bm * 4;
        if bm > 0 {
            let _ = writeln!(out, "    @!%p_bm{bm} bra L_F8MGU_UP;");
        }
        let _ = writeln!(
            out,
            "    ld.shared.b32 %mb0, [%r_xb0 + {x_boff}]; ld.shared.b32 %mb1, [%r_xb1 + {x_boff}];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%fd0, %fd1, %fd2, %fd3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{0f00000000, 0f00000000, 0f00000000, 0f00000000}};\n\
             \x20   ld.shared.b32 %mb0, [%r_xb2 + {x_boff}]; ld.shared.b32 %mb1, [%r_xb3 + {x_boff}];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%fd0, %fd1, %fd2, %fd3}}, {{%ma4, %ma5, %ma6, %ma7}}, {{%mb0, %mb1}}, {{%fd0, %fd1, %fd2, %fd3}};\n\
             \x20   ld.shared.v2.f32 {{%fsx0, %fsx1}}, [%r_cur_xs + {xs_boff}];\n\
             \x20   mul.rn.f32 %fx4, %fs_g, %fsx0; fma.rn.f32 %cg{}, %fd0, %fx4, %cg{};\n\
             \x20   mul.rn.f32 %fx5, %fs_g, %fsx1; fma.rn.f32 %cg{}, %fd1, %fx5, %cg{};\n\
             \x20   mul.rn.f32 %fx4, %fs_h, %fsx0; fma.rn.f32 %cg{}, %fd2, %fx4, %cg{};\n\
             \x20   mul.rn.f32 %fx5, %fs_h, %fsx1; fma.rn.f32 %cg{}, %fd3, %fx5, %cg{};",
            a, a, a + 1, a + 1, a + 2, a + 2, a + 3, a + 3
        );
    }
    out.push_str("L_F8MGU_UP:\n");
    // Up K=64
    emit_unpack_4scales_k64(&mut out, "%r_cur_wus", 0, "%fs_g");
    emit_unpack_w_row_k64(&mut out, "%r_cur_wu", 0, "%ma0", "%ma2", "%ma4", "%ma6");
    emit_unpack_4scales_k64(&mut out, "%r_cur_wus", 8 * 4, "%fs_h");
    emit_unpack_w_row_k64(&mut out, "%r_cur_wu", 8 * 32, "%ma1", "%ma3", "%ma5", "%ma7");
    for bm in 0..4usize {
        let x_boff = bm * 512;
        let xs_boff = bm * 32;
        let a = bm * 4;
        if bm > 0 {
            let _ = writeln!(out, "    @!%p_bm{bm} bra L_F8MGU_ADV;");
        }
        let _ = writeln!(
            out,
            "    ld.shared.b32 %mb0, [%r_xb0 + {x_boff}]; ld.shared.b32 %mb1, [%r_xb1 + {x_boff}];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%fd0, %fd1, %fd2, %fd3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{0f00000000, 0f00000000, 0f00000000, 0f00000000}};\n\
             \x20   ld.shared.b32 %mb0, [%r_xb2 + {x_boff}]; ld.shared.b32 %mb1, [%r_xb3 + {x_boff}];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%fd0, %fd1, %fd2, %fd3}}, {{%ma4, %ma5, %ma6, %ma7}}, {{%mb0, %mb1}}, {{%fd0, %fd1, %fd2, %fd3}};\n\
             \x20   ld.shared.v2.f32 {{%fsx0, %fsx1}}, [%r_cur_xs + {xs_boff}];\n\
             \x20   mul.rn.f32 %fx4, %fs_g, %fsx0; fma.rn.f32 %cu{}, %fd0, %fx4, %cu{};\n\
             \x20   mul.rn.f32 %fx5, %fs_g, %fsx1; fma.rn.f32 %cu{}, %fd1, %fx5, %cu{};\n\
             \x20   mul.rn.f32 %fx4, %fs_h, %fsx0; fma.rn.f32 %cu{}, %fd2, %fx4, %cu{};\n\
             \x20   mul.rn.f32 %fx5, %fs_h, %fsx1; fma.rn.f32 %cu{}, %fd3, %fx5, %cu{};",
            a, a, a + 1, a + 1, a + 2, a + 2, a + 3, a + 3
        );
    }
    out.push_str(
        "L_F8MGU_ADV:\n\
             @!%p12 bra L_F8MGU_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             bra L_F8MGU_KL;\n\
         L_F8MGU_EPI:\n\
             @!%p_bm0 bra L_F8MGU_EXIT;\n\
             ld.param.u64 %rd14, [p_act];\n\
             shl.b32 %r37, %r34, 4; add.u32 %r37, %r5, %r37; add.u32 %r37, %r37, %r3;\n\
             add.u32 %r39, %r37, 8; setp.lt.u32 %p6, %r37, %r11; setp.lt.u32 %p7, %r39, %r11;\n\
             shl.b32 %r36, %r35, 5;\n",
    );
    for bm in 0..4usize {
        let c = bm * 4;
        let m_off = bm * 8;
        if bm > 0 {
            let _ = writeln!(out, "    @!%p_bm{bm} bra L_F8MGU_EXIT;");
        }
        for k in 0..4usize {
            let i = c + k;
            let _ = writeln!(
                out,
                "    mul.rn.f32 %cg{i}, %cg{i}, %fs2g; mul.rn.f32 %cu{i}, %cu{i}, %fs2u;\n\
                 \x20   mul.rn.f32 %ft, %cg{i}, 0fBFB8AA3B; ex2.approx.f32 %ft, %ft; add.rn.f32 %ft, %ft, 1.0; rcp.rn.f32 %ft, %ft;\n\
                 \x20   mul.rn.f32 %cg{i}, %cg{i}, %ft; mul.rn.f32 %cg{i}, %cg{i}, %cu{i};"
            );
        }
        let _ = writeln!(
            out,
            "    shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off};\n\
             \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_F8MGU_E{bm}_R1;\n\
             \x20   mov.u32 %r41, s_orow; shl.b32 %r42, %r40, 2; add.u32 %r41, %r41, %r42; ld.shared.u32 %rt0, [%r41];\n\
             \x20   mul.wide.u32 %rd12, %rt0, %r11; cvt.u64.u32 %rd13, %r37; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
             \x20   @%p6 st.global.f32 [%rd12 +  0], %cg{c0}; @%p7 st.global.f32 [%rd12 + 32], %cg{c2};\n\
             L_F8MGU_E{bm}_R1:\n\
             \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_F8MGU_E{bm}_DN;\n\
             \x20   mov.u32 %r41, s_orow; shl.b32 %r42, %r40, 2; add.u32 %r41, %r41, %r42; ld.shared.u32 %rt0, [%r41];\n\
             \x20   mul.wide.u32 %rd12, %rt0, %r11; cvt.u64.u32 %rd13, %r37; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
             \x20   @%p6 st.global.f32 [%rd12 +  0], %cg{c1}; @%p7 st.global.f32 [%rd12 + 32], %cg{c3};\n\
             L_F8MGU_E{bm}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str("L_F8MGU_EXIT:\n    ret;\n}\n\n");

    // ========================================================================
    // 4d. sm89_nvfp4_fp8tc_moe_down_bn128_k64_2s_tiled_f32
    //     Dual-mode (slab / ptrtbl) W4A8 FP8-TC MoE Down prefill.
    //     Grid: (ceil(H/128), total_tiles_cap, 1), Block: (256, 1, 1), SMEM: 18,432 B.
    //     I % 64 == 0, 0-ULP invariant across slab vs ptrtbl placement!
    // ========================================================================
    out.push_str(
        "// ============================================================================\n\
         // Part 4d: sm89_nvfp4_fp8tc_moe_down_bn128_k64_2s_tiled_f32 (W4A8 FP8-TC MoE Down)\n\
         // ============================================================================\n\
         .visible .entry sm89_nvfp4_fp8tc_moe_down_bn128_k64_2s_tiled_f32(\n\
             .param .u64 p_aq,\n\
             .param .u64 p_as,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_ptrs,\n\
             .param .u64 p_scale2,\n\
             .param .u64 p_pairs,\n\
             .param .u64 p_wts,\n\
             .param .u64 p_cnt,\n\
             .param .u64 p_tmp,\n\
             .param .u64 p_stride,\n\
             .param .u32 p_off_dw,\n\
             .param .u32 p_off_ds,\n\
             .param .u32 p_H,\n\
             .param .u32 p_I,\n\
             .param .u32 p_max_m\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_x[8192];\n\
             .shared .align 16 .b8  s_xs[512];\n\
             .shared .align 16 .b8  s_w[8192];\n\
             .shared .align 16 .b8  s_s[1024];\n\
             .shared .align 16 .u32 s_orow[64];\n\
             .shared .align 16 .f32 s_wt[64];\n\
             .reg .pred %p<16>, %p_bm<4>;\n\
             .reg .u32 %r<48>, %rt<3>, %r_szx, %r_szw, %r_szxs, %r_szws, %r_xo<4>;\n\
             .reg .u32 %r_sx_st, %r_sw_st, %r_ss_st, %r_sxs_st, %r_sx_rd, %r_sw_rd, %r_ss_rd, %r_sxs_rd;\n\
             .reg .u32 %r_cur_x, %r_cur_xs, %r_cur_w, %r_cur_s, %r_xb<4>;\n\
             .reg .u64 %rd<16>, %rdt<4>;\n\
             .reg .f32 %fa<32>, %fd<4>, %fx<6>, %fsc2, %fwt, %fs_g, %fs_h, %fs<4>, %fmx, %finv, %fq0, %fsx0, %fsx1;\n\
             .reg .b16 %he0, %he1, %hq0;\n\
             .reg .b32 %ma<8>, %mb<2>, %sc0, %hw<2>, %q<4>, %u<4>;\n\
             ld.param.u64 %rd0, [p_cnt];\n\
             mov.u32 %r14, %ctaid.y;\n\
             ld.global.nc.u32 %r15, [%rd0 + 3072];\n\
             setp.ge.u32 %p0, %r14, %r15; @%p0 bra L_F8MDN_EXIT;\n\
             add.u32 %r15, %r14, 1024; cvt.u64.u32 %rdt0, %r15; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r15, [%rdt0];\n\
             shr.u32 %r16, %r15, 16; // expert e\n\
             and.b32 %r17, %r15, 65535; shl.b32 %r17, %r17, 6; // m_off\n\
             cvt.u64.u32 %rdt0, %r16; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r18, [%rdt0];\n\
             setp.ge.u32 %p0, %r17, %r18; @%p0 bra L_F8MDN_EXIT;\n\
             sub.u32 %r10, %r18, %r17; min.u32 %r10, %r10, 64;\n\
             mov.u32 %r0, %tid.x;\n\
             ld.param.u64 %rd1, [p_pairs]; ld.param.u64 %rd5, [p_wts]; ld.param.u32 %r19, [p_max_m];\n\
             mul.wide.u32 %rdt0, %r16, %r19; shl.b64 %rdt0, %rdt0, 2;\n\
             add.u64 %rd1, %rd1, %rdt0; add.u64 %rd5, %rd5, %rdt0;\n\
             setp.lt.u32 %p0, %r0, %r10; @!%p0 bra L_F8MDN_MSYNC;\n\
             add.u32 %r20, %r17, %r0; cvt.u64.u32 %rdt0, %r20; shl.b64 %rdt0, %rdt0, 2;\n\
             add.u64 %rdt1, %rd1, %rdt0; ld.global.nc.u32 %r21, [%rdt1];\n\
             add.u64 %rdt1, %rd5, %rdt0; ld.global.nc.f32 %fwt, [%rdt1];\n\
             shl.b32 %r23, %r0, 2;\n\
             mov.u32 %r24, s_orow; add.u32 %r24, %r24, %r23; st.shared.u32 [%r24], %r21;\n\
             mov.u32 %r24, s_wt;   add.u32 %r24, %r24, %r23; st.shared.f32 [%r24], %fwt;\n\
         L_F8MDN_MSYNC:\n\
             bar.sync 0;\n\
             ld.param.u64 %rd2, [p_slab]; ld.param.u64 %rd3, [p_ptrs]; ld.param.u64 %rd4, [p_stride];\n\
             setp.ne.u64 %p0, %rd3, 0; @%p0 bra L_F8MDN_PTRS;\n\
             cvt.u64.u32 %rdt0, %r16; mul.lo.u64 %rdt0, %rdt0, %rd4; add.u64 %rd2, %rd2, %rdt0;\n\
             bra L_F8MDN_BOK;\n\
         L_F8MDN_PTRS:\n\
             cvt.u64.u32 %rdt0, %r16; shl.b64 %rdt0, %rdt0, 3; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.u64 %rd2, [%rdt0];\n\
         L_F8MDN_BOK:\n\
             ld.param.u64 %rd3, [p_scale2];\n\
             mul.lo.u32 %r20, %r16, 3; cvt.u64.u32 %rdt0, %r20; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.f32 %fsc2, [%rdt0 + 8];\n\
             ld.param.u32 %r11, [p_H]; ld.param.u32 %r12, [p_I];\n\
             mov.u32 %r1, %r0; shr.u32 %r1, %r1, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             and.b32 %r34, %r1, 3; shr.u32 %r35, %r1, 2; // wn=0..3 (32N each), wm=0..1 (32M each)\n\
             shl.b32 %r45, %r4, 1; mul.lo.u32 %r45, %r45, 0x0011; add.u32 %r45, %r45, 0x0010;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 7; // n0 (BN=128)\n\
             shl.b32 %r26, %r35, 5;\n\
             add.u32 %r27, %r26,  0; setp.lt.u32 %p_bm0, %r27, %r10;\n\
             add.u32 %r27, %r26,  8; setp.lt.u32 %p_bm1, %r27, %r10;\n\
             add.u32 %r27, %r26, 16; setp.lt.u32 %p_bm2, %r27, %r10;\n\
             add.u32 %r27, %r26, 24; setp.lt.u32 %p_bm3, %r27, %r10;\n\
             // X (p_aq) load setup: 64 rows x 64 B\n\
             shr.u32 %r14, %r0, 2; and.b32 %r15, %r0, 3;\n\
             setp.lt.u32 %p1, %r14, %r10; selp.u32 %r_szx, 16, 0, %p1;\n\
             mov.u32 %r18, 0;\n\
             mov.u32 %r24, s_orow; shl.b32 %r23, %r14, 2; add.u32 %r24, %r24, %r23;\n\
             @%p1 ld.shared.u32 %r18, [%r24];\n\
             ld.param.u64 %rd0, [p_aq];\n\
             mul.wide.u32 %rd6, %r18, %r12; shl.b32 %r19, %r15, 4; cvt.u64.u32 %rdt0, %r19; add.u64 %rd6, %rd6, %rdt0; add.u64 %rd6, %rd0, %rd6;\n\
             and.b32 %r20, %r14, 3; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 6; add.u32 %r20, %r20, %r21; mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             // W (all 256 thr -> 128x32 B)\n\
             shr.u32 %r22, %r0, 1; and.b32 %r23, %r0, 1;\n\
             add.u32 %r24, %r5, %r22; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szw, 16, 0, %p2;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r13, %r12, 1; mul.wide.u32 %rdt0, %r24, %r13; shl.b32 %r19, %r23, 4; cvt.u64.u32 %rdt1, %r19; add.u64 %rdt0, %rdt0, %rdt1;\n\
             ld.param.u32 %r20, [p_off_dw]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd7, %rd2, %rdt2; add.u64 %rd7, %rd7, %rdt0;\n\
             shl.b32 %r20, %r22, 5; add.u32 %r20, %r20, %r19; mov.u32 %r22, s_w; add.u32 %r_sw_st, %r22, %r20;\n\
             // Scales s (thr < 128) and xs (thr < 64)\n\
             setp.lt.u32 %p10, %r0, 128; setp.lt.u32 %p11, %r0, 64;\n\
             add.u32 %r24, %r5, %r0; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szws, 4, 0, %p2;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r25, %r12, 4; mul.wide.u32 %rdt0, %r24, %r25;\n\
             ld.param.u32 %r20, [p_off_ds]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd8, %rd2, %rdt2; add.u64 %rd8, %rd8, %rdt0;\n\
             shl.b32 %r20, %r0, 2; mov.u32 %r22, s_s; add.u32 %r_ss_st, %r22, %r20;\n\
             setp.lt.u32 %p2, %r0, %r10; selp.u32 %r_szxs, 4, 0, %p2;\n\
             mov.u32 %r18, 0;\n\
             mov.u32 %r24, s_orow; shl.b32 %r23, %r0, 2; add.u32 %r24, %r24, %r23;\n\
             @%p2 ld.shared.u32 %r18, [%r24];\n\
             ld.param.u64 %rd5, [p_as];\n\
             shr.u32 %r25, %r12, 6; mul.wide.u32 %rd9, %r18, %r25; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd5, %rd9;\n\
             shl.b32 %r20, %r0, 2; mov.u32 %r22, s_xs; add.u32 %r_sxs_st, %r22, %r20;\n\
             // Warp read bases\n\
             and.b32 %r26, %r3, 3; shl.b32 %r27, %r4, 2;\n",
    );
    for c in 0..4usize {
        let _ = writeln!(
            out,
            "    xor.b32 %r_xo{c}, %r26, {c}; shl.b32 %r_xo{c}, %r_xo{c}, 4; add.u32 %r_xo{c}, %r_xo{c}, %r27;"
        );
    }
    out.push_str(
        "    shl.b32 %r26, %r35, 5; add.u32 %r27, %r26, %r3; shl.b32 %r27, %r27, 6;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_rd, %r22, %r27;\n\
             shl.b32 %r27, %r4, 1; add.u32 %r27, %r26, %r27; shl.b32 %r27, %r27, 2;\n\
             mov.u32 %r22, s_xs; add.u32 %r_sxs_rd, %r22, %r27;\n\
             shl.b32 %r27, %r34, 5; add.u32 %r27, %r27, %r3;\n\
             shl.b32 %r28, %r27, 5; mov.u32 %r22, s_w; add.u32 %r_sw_rd, %r22, %r28;\n\
             shl.b32 %r28, %r27, 2; mov.u32 %r22, s_s; add.u32 %r_ss_rd, %r22, %r28;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str("    shr.u32 %r29, %r12, 6; mov.u32 %r30, 0; mov.u32 %r31, 0;\n");
    emit_fp8moe_dn_cp_async(&mut out, "%r30", "%r31", "PRO");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_F8MDN_KL:\n\
             add.u32 %r32, %r30, 1; setp.lt.u32 %p12, %r32, %r29; and.b32 %r33, %r32, 1;\n\
             @!%p12 bra L_F8MDN_COMP;\n",
    );
    emit_fp8moe_dn_cp_async(&mut out, "%r32", "%r33", "LP");
    out.push_str(
        "L_F8MDN_COMP:\n\
             @!%p_bm0 bra L_F8MDN_ADV;\n\
             and.b32 %r36, %r30, 1;\n\
             shl.b32 %r37, %r36, 12; add.u32 %r_cur_x,  %r_sx_rd,  %r37;\n\
             shl.b32 %r37, %r36,  8; add.u32 %r_cur_xs, %r_sxs_rd, %r37;\n\
             shl.b32 %r37, %r36, 12; add.u32 %r_cur_w,  %r_sw_rd,  %r37;\n\
             shl.b32 %r37, %r36,  9; add.u32 %r_cur_s,  %r_ss_rd,  %r37;\n\
             add.u32 %r_xb0, %r_cur_x, %r_xo0; add.u32 %r_xb1, %r_cur_x, %r_xo1;\n\
             add.u32 %r_xb2, %r_cur_x, %r_xo2; add.u32 %r_xb3, %r_cur_x, %r_xo3;\n",
    );
    for bn in 0..2usize {
        let w_boff_g = bn * 16 * 32;
        let w_boff_h = w_boff_g + 8 * 32;
        let s_boff_g = bn * 16 * 4;
        let s_boff_h = s_boff_g + 8 * 4;
        emit_unpack_4scales_k64(&mut out, "%r_cur_s", s_boff_g, "%fs_g");
        emit_unpack_w_row_k64(&mut out, "%r_cur_w", w_boff_g, "%ma0", "%ma2", "%ma4", "%ma6");
        emit_unpack_4scales_k64(&mut out, "%r_cur_s", s_boff_h, "%fs_h");
        emit_unpack_w_row_k64(&mut out, "%r_cur_w", w_boff_h, "%ma1", "%ma3", "%ma5", "%ma7");
        for bm in 0..4usize {
            let x_boff = bm * 512;
            let xs_boff = bm * 32;
            let a = (bn * 4 + bm) * 4;
            if bm > 0 {
                let _ = writeln!(out, "    @!%p_bm{bm} bra L_F8MDN_BN{bn}_DN;");
            }
            let _ = writeln!(
                out,
                "    ld.shared.b32 %mb0, [%r_xb0 + {x_boff}]; ld.shared.b32 %mb1, [%r_xb1 + {x_boff}];\n\
                 \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%fd0, %fd1, %fd2, %fd3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{0f00000000, 0f00000000, 0f00000000, 0f00000000}};\n\
                 \x20   ld.shared.b32 %mb0, [%r_xb2 + {x_boff}]; ld.shared.b32 %mb1, [%r_xb3 + {x_boff}];\n\
                 \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%fd0, %fd1, %fd2, %fd3}}, {{%ma4, %ma5, %ma6, %ma7}}, {{%mb0, %mb1}}, {{%fd0, %fd1, %fd2, %fd3}};\n\
                 \x20   ld.shared.v2.f32 {{%fsx0, %fsx1}}, [%r_cur_xs + {xs_boff}];\n\
                 \x20   mul.rn.f32 %fx4, %fs_g, %fsx0; fma.rn.f32 %fa{}, %fd0, %fx4, %fa{};\n\
                 \x20   mul.rn.f32 %fx5, %fs_g, %fsx1; fma.rn.f32 %fa{}, %fd1, %fx5, %fa{};\n\
                 \x20   mul.rn.f32 %fx4, %fs_h, %fsx0; fma.rn.f32 %fa{}, %fd2, %fx4, %fa{};\n\
                 \x20   mul.rn.f32 %fx5, %fs_h, %fsx1; fma.rn.f32 %fa{}, %fd3, %fx5, %fa{};",
                a, a, a + 1, a + 1, a + 2, a + 2, a + 3, a + 3
            );
        }
        let _ = writeln!(out, "L_F8MDN_BN{bn}_DN:");
    }
    out.push_str(
        "L_F8MDN_ADV:\n\
             @!%p12 bra L_F8MDN_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             bra L_F8MDN_KL;\n\
         L_F8MDN_EPI:\n\
             @!%p_bm0 bra L_F8MDN_EXIT;\n\
             ld.param.u64 %rd14, [p_tmp];\n\
             shl.b32 %r36, %r35, 5;\n\
             shl.b32 %r37, %r34, 5; add.u32 %r37, %r5, %r37; add.u32 %r37, %r37, %r3;\n",
    );
    for bn in 0..2usize {
        let n_add = bn * 16;
        let _ = writeln!(
            out,
            "    add.u32 %r38, %r37, {n_add}; add.u32 %r39, %r38, 8;\n\
             \x20   setp.lt.u32 %p6, %r38, %r11; setp.lt.u32 %p7, %r39, %r11;"
        );
        for bm in 0..4usize {
            let a = (bn * 4 + bm) * 4;
            let m_off = bm * 8;
            if bm > 0 {
                let _ = writeln!(out, "    @!%p_bm{bm} bra L_F8MDN_END_{bn};");
            }
            let _ = writeln!(
                out,
                "    shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off};\n\
                 \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_F8MDN_E{bn}_{bm}_R1;\n\
                 \x20   shl.b32 %r42, %r40, 2;\n\
                 \x20   mov.u32 %r41, s_orow; add.u32 %r41, %r41, %r42; ld.shared.u32 %rt0, [%r41];\n\
                 \x20   mov.u32 %r41, s_wt;   add.u32 %r41, %r41, %r42; ld.shared.f32 %fwt, [%r41];\n\
                 \x20   mul.rn.f32 %fwt, %fwt, %fsc2;\n\
                 \x20   mul.rn.f32 %fa{a0}, %fa{a0}, %fwt; mul.rn.f32 %fa{a2}, %fa{a2}, %fwt;\n\
                 \x20   mul.wide.u32 %rd12, %rt0, %r11; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fa{a0}; @%p7 st.global.f32 [%rd12 + 32], %fa{a2};\n\
                 L_F8MDN_E{bn}_{bm}_R1:\n\
                 \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_F8MDN_E{bn}_{bm}_DN;\n\
                 \x20   shl.b32 %r42, %r40, 2;\n\
                 \x20   mov.u32 %r41, s_orow; add.u32 %r41, %r41, %r42; ld.shared.u32 %rt0, [%r41];\n\
                 \x20   mov.u32 %r41, s_wt;   add.u32 %r41, %r41, %r42; ld.shared.f32 %fwt, [%r41];\n\
                 \x20   mul.rn.f32 %fwt, %fwt, %fsc2;\n\
                 \x20   mul.rn.f32 %fa{a1}, %fa{a1}, %fwt; mul.rn.f32 %fa{a3}, %fa{a3}, %fwt;\n\
                 \x20   mul.wide.u32 %rd12, %rt0, %r11; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fa{a1}; @%p7 st.global.f32 [%rd12 + 32], %fa{a3};\n\
                 L_F8MDN_E{bn}_{bm}_DN:",
                a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3
            );
        }
        let _ = writeln!(out, "L_F8MDN_END_{bn}:");
    }
    out.push_str("L_F8MDN_EXIT:\n    ret;\n}\n\n");

    // ========================================================================
    // 4e. sm89_nvfp4_fp8tc_swiglu_gu_64x128_k64_2s_f32
    //     Native Ada (sm_89) W4A8 FP8-TC fused SwiGLU (Gate + Up + SiLU * Up) prefill!
    //     Grid: (ceil(M/128), ceil(I/64), 1) [L2 CTA swizzle], Block: (256, 1, 1), SMEM: 26,624 B.
    //     K % 64 == 0, 0-ULP row-invariant across M!
    // ========================================================================
    out.push_str(
        "// ============================================================================\n\
         // Part 4e: sm89_nvfp4_fp8tc_swiglu_gu_64x128_k64_2s_f32 (W4A8 FP8-TC SwiGLU, L2 swz)\n\
         // ============================================================================\n\
         .visible .entry sm89_nvfp4_fp8tc_swiglu_gu_64x128_k64_2s_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_wg, .param .u64 p_wgs, .param .f32 p_s2g,\n\
             .param .u64 p_wu, .param .u64 p_wus, .param .f32 p_s2u,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M, .param .u32 p_I, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[16384];\n\
             .shared .align 16 .b8 s_xs[1024];\n\
             .shared .align 16 .b8 s_wg[4096];\n\
             .shared .align 16 .b8 s_wu[4096];\n\
             .shared .align 16 .b8 s_wgs[512];\n\
             .shared .align 16 .b8 s_wus[512];\n\
             .reg .pred %p<16>;\n\
             .reg .u32 %r<48>, %rt<3>, %r_szx<2>, %r_szw, %r_szxs, %r_szws, %r_xo<4>;\n\
             .reg .u32 %r_sx_st, %r_swg_st, %r_swu_st, %r_sxs_st, %r_swgs_st, %r_swus_st;\n\
             .reg .u32 %r_sx_rd, %r_swg_rd, %r_swu_rd, %r_sxs_rd, %r_swgs_rd, %r_swus_rd;\n\
             .reg .u32 %r_cur_x, %r_cur_xs, %r_cur_wg, %r_cur_wu, %r_cur_wgs, %r_cur_wus, %r_xb<4>;\n\
             .reg .u64 %rd<16>, %rd_x64;\n\
             .reg .f32 %cg<32>, %cu<32>, %fd<4>, %fx<6>, %fs2g, %fs2u, %fs_g, %fs_h, %fs<4>, %fmx, %finv, %fq0, %fsx0, %fsx1, %ft;\n\
             .reg .b16 %he0, %he1, %hq0;\n\
             .reg .b32 %ma<8>, %mb<2>, %sc0, %hw<2>, %q<4>, %u<4>;\n\
             ld.param.u64 %rd0, [p_xq]; ld.param.u64 %rd5, [p_xs];\n\
             ld.param.u64 %rd1, [p_wg]; ld.param.u64 %rd2, [p_wgs]; ld.param.f32 %fs2g, [p_s2g];\n\
             ld.param.u64 %rd3, [p_wu]; ld.param.u64 %rd4, [p_wus]; ld.param.f32 %fs2u, [p_s2u];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             and.b32 %r34, %r1, 3; shr.u32 %r35, %r1, 2;\n\
             shl.b32 %r45, %r4, 1; mul.lo.u32 %r45, %r45, 0x0011; add.u32 %r45, %r45, 0x0010;\n\
             mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 6; // i0 (BI=64)\n\
             mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 7; // m0 (BM=128)\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_F8SW_EXIT;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_F8SW_EXIT;\n\
             // X load (256 thr -> 128x64 B)\n\
             shr.u32 %r14, %r0, 2; and.b32 %r15, %r0, 3;\n\
             shl.b32 %r17, %r12, 6; cvt.u64.u32 %rd_x64, %r17;\n\
             add.u32 %r18, %r6, %r14; mul.wide.u32 %rd6, %r18, %r12;\n\
             shl.b32 %r19, %r15, 4; cvt.u64.u32 %rd14, %r19; add.u64 %rd6, %rd6, %rd14; add.u64 %rd6, %rd0, %rd6;\n\
             and.b32 %r20, %r14, 3; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 6; add.u32 %r20, %r20, %r21; mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx0, 16, 0, %p1;\n\
             add.u32 %r18, %r18, 64; setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx1, 16, 0, %p1;\n\
             // Wg, Wu (thr < 128 -> 64x32 B each) + xs (thr < 128 -> 128x4 B)\n\
             setp.lt.u32 %p11, %r0, 128; setp.lt.u32 %p10, %r0, 64;\n\
             shr.u32 %r22, %r0, 1; and.b32 %r23, %r0, 1;\n\
             add.u32 %r24, %r5, %r22; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szw, 16, 0, %p2;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r13, %r12, 1; mul.wide.u32 %rd14, %r24, %r13; shl.b32 %r19, %r23, 4; cvt.u64.u32 %rd15, %r19; add.u64 %rd14, %rd14, %rd15;\n\
             add.u64 %rd7, %rd1, %rd14; add.u64 %rd8, %rd3, %rd14;\n\
             shl.b32 %r20, %r22, 5; add.u32 %r20, %r20, %r19;\n\
             mov.u32 %r22, s_wg; add.u32 %r_swg_st, %r22, %r20;\n\
             mov.u32 %r22, s_wu; add.u32 %r_swu_st, %r22, %r20;\n\
             add.u32 %r24, %r6, %r0; setp.lt.u32 %p2, %r24, %r10; selp.u32 %r_szxs, 4, 0, %p2;\n\
             shr.u32 %r25, %r12, 6; mul.wide.u32 %rd9, %r24, %r25; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd5, %rd9;\n\
             shl.b32 %r20, %r0, 2; mov.u32 %r22, s_xs; add.u32 %r_sxs_st, %r22, %r20;\n\
             // wgs, wus (thr < 64 -> 64x4 B each)\n\
             add.u32 %r24, %r5, %r0; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szws, 4, 0, %p2;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r25, %r12, 4; mul.wide.u32 %rd14, %r24, %r25;\n\
             add.u64 %rd10, %rd2, %rd14; add.u64 %rd11, %rd4, %rd14;\n\
             mov.u32 %r22, s_wgs; add.u32 %r_swgs_st, %r22, %r20;\n\
             mov.u32 %r22, s_wus; add.u32 %r_swus_st, %r22, %r20;\n\
             // Warp read bases\n\
             and.b32 %r26, %r3, 3; shl.b32 %r27, %r4, 2;\n",
    );
    for c in 0..4usize {
        let _ = writeln!(
            out,
            "    xor.b32 %r_xo{c}, %r26, {c}; shl.b32 %r_xo{c}, %r_xo{c}, 4; add.u32 %r_xo{c}, %r_xo{c}, %r27;"
        );
    }
    out.push_str(
        "    shl.b32 %r26, %r35, 6; add.u32 %r26, %r26, %r3; shl.b32 %r26, %r26, 6;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_rd, %r22, %r26;\n\
             shl.b32 %r26, %r35, 6; shl.b32 %r27, %r4, 1; add.u32 %r26, %r26, %r27; shl.b32 %r26, %r26, 2;\n\
             mov.u32 %r22, s_xs; add.u32 %r_sxs_rd, %r22, %r26;\n\
             shl.b32 %r27, %r34, 4; add.u32 %r27, %r27, %r3;\n\
             shl.b32 %r28, %r27, 5;\n\
             mov.u32 %r22, s_wg; add.u32 %r_swg_rd, %r22, %r28;\n\
             mov.u32 %r22, s_wu; add.u32 %r_swu_rd, %r22, %r28;\n\
             shl.b32 %r28, %r27, 2;\n\
             mov.u32 %r22, s_wgs; add.u32 %r_swgs_rd, %r22, %r28;\n\
             mov.u32 %r22, s_wus; add.u32 %r_swus_rd, %r22, %r28;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %cg{i}, 0.0; mov.f32 %cu{i}, 0.0;");
    }
    out.push_str("    shr.u32 %r29, %r12, 6; mov.u32 %r30, 0; mov.u32 %r31, 0;\n");
    emit_fp8sw_cp_async(&mut out, "%r30", "%r31", "PRO");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_F8SW_KL:\n\
             add.u32 %r32, %r30, 1; setp.lt.u32 %p12, %r32, %r29; and.b32 %r33, %r32, 1;\n\
             @!%p12 bra L_F8SW_COMP;\n",
    );
    emit_fp8sw_cp_async(&mut out, "%r32", "%r33", "LP");
    out.push_str(
        "L_F8SW_COMP:\n\
             and.b32 %r36, %r30, 1;\n\
             shl.b32 %r37, %r36, 13; add.u32 %r_cur_x,   %r_sx_rd,   %r37;\n\
             shl.b32 %r37, %r36,  9; add.u32 %r_cur_xs,  %r_sxs_rd,  %r37;\n\
             shl.b32 %r37, %r36, 11; add.u32 %r_cur_wg,  %r_swg_rd,  %r37;\n\
             add.u32 %r_cur_wu,  %r_swu_rd,  %r37;\n\
             shl.b32 %r37, %r36,  8; add.u32 %r_cur_wgs, %r_swgs_rd, %r37;\n\
             add.u32 %r_cur_wus, %r_swus_rd, %r37;\n\
             add.u32 %r_xb0, %r_cur_x, %r_xo0; add.u32 %r_xb1, %r_cur_x, %r_xo1;\n\
             add.u32 %r_xb2, %r_cur_x, %r_xo2; add.u32 %r_xb3, %r_cur_x, %r_xo3;\n",
    );
    // Gate K=64 across 8 bm (64 M-rows)
    emit_unpack_4scales_k64(&mut out, "%r_cur_wgs", 0, "%fs_g");
    emit_unpack_w_row_k64(&mut out, "%r_cur_wg", 0, "%ma0", "%ma2", "%ma4", "%ma6");
    emit_unpack_4scales_k64(&mut out, "%r_cur_wgs", 8 * 4, "%fs_h");
    emit_unpack_w_row_k64(&mut out, "%r_cur_wg", 8 * 32, "%ma1", "%ma3", "%ma5", "%ma7");
    for bm in 0..8usize {
        let x_boff = bm * 512;
        let xs_boff = bm * 32;
        let a = bm * 4;
        let _ = writeln!(
            out,
            "    ld.shared.b32 %mb0, [%r_xb0 + {x_boff}]; ld.shared.b32 %mb1, [%r_xb1 + {x_boff}];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%fd0, %fd1, %fd2, %fd3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{0f00000000, 0f00000000, 0f00000000, 0f00000000}};\n\
             \x20   ld.shared.b32 %mb0, [%r_xb2 + {x_boff}]; ld.shared.b32 %mb1, [%r_xb3 + {x_boff}];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%fd0, %fd1, %fd2, %fd3}}, {{%ma4, %ma5, %ma6, %ma7}}, {{%mb0, %mb1}}, {{%fd0, %fd1, %fd2, %fd3}};\n\
             \x20   ld.shared.v2.f32 {{%fsx0, %fsx1}}, [%r_cur_xs + {xs_boff}];\n\
             \x20   mul.rn.f32 %fx4, %fs_g, %fsx0; fma.rn.f32 %cg{}, %fd0, %fx4, %cg{};\n\
             \x20   mul.rn.f32 %fx5, %fs_g, %fsx1; fma.rn.f32 %cg{}, %fd1, %fx5, %cg{};\n\
             \x20   mul.rn.f32 %fx4, %fs_h, %fsx0; fma.rn.f32 %cg{}, %fd2, %fx4, %cg{};\n\
             \x20   mul.rn.f32 %fx5, %fs_h, %fsx1; fma.rn.f32 %cg{}, %fd3, %fx5, %cg{};",
            a, a, a + 1, a + 1, a + 2, a + 2, a + 3, a + 3
        );
    }
    // Up K=64 across 8 bm (64 M-rows)
    emit_unpack_4scales_k64(&mut out, "%r_cur_wus", 0, "%fs_g");
    emit_unpack_w_row_k64(&mut out, "%r_cur_wu", 0, "%ma0", "%ma2", "%ma4", "%ma6");
    emit_unpack_4scales_k64(&mut out, "%r_cur_wus", 8 * 4, "%fs_h");
    emit_unpack_w_row_k64(&mut out, "%r_cur_wu", 8 * 32, "%ma1", "%ma3", "%ma5", "%ma7");
    for bm in 0..8usize {
        let x_boff = bm * 512;
        let xs_boff = bm * 32;
        let a = bm * 4;
        let _ = writeln!(
            out,
            "    ld.shared.b32 %mb0, [%r_xb0 + {x_boff}]; ld.shared.b32 %mb1, [%r_xb1 + {x_boff}];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%fd0, %fd1, %fd2, %fd3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{0f00000000, 0f00000000, 0f00000000, 0f00000000}};\n\
             \x20   ld.shared.b32 %mb0, [%r_xb2 + {x_boff}]; ld.shared.b32 %mb1, [%r_xb3 + {x_boff}];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%fd0, %fd1, %fd2, %fd3}}, {{%ma4, %ma5, %ma6, %ma7}}, {{%mb0, %mb1}}, {{%fd0, %fd1, %fd2, %fd3}};\n\
             \x20   ld.shared.v2.f32 {{%fsx0, %fsx1}}, [%r_cur_xs + {xs_boff}];\n\
             \x20   mul.rn.f32 %fx4, %fs_g, %fsx0; fma.rn.f32 %cu{}, %fd0, %fx4, %cu{};\n\
             \x20   mul.rn.f32 %fx5, %fs_g, %fsx1; fma.rn.f32 %cu{}, %fd1, %fx5, %cu{};\n\
             \x20   mul.rn.f32 %fx4, %fs_h, %fsx0; fma.rn.f32 %cu{}, %fd2, %fx4, %cu{};\n\
             \x20   mul.rn.f32 %fx5, %fs_h, %fsx1; fma.rn.f32 %cu{}, %fd3, %fx5, %cu{};",
            a, a, a + 1, a + 1, a + 2, a + 2, a + 3, a + 3
        );
    }
    out.push_str(
        "    @!%p12 bra L_F8SW_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             bra L_F8SW_KL;\n\
         L_F8SW_EPI:\n\
             ld.param.u64 %rd14, [p_out];\n\
             shl.b32 %r36, %r35, 6; add.u32 %r36, %r6, %r36;\n\
             shl.b32 %r37, %r34, 4; add.u32 %r37, %r5, %r37; add.u32 %r37, %r37, %r3;\n\
             add.u32 %r39, %r37, 8; setp.lt.u32 %p6, %r37, %r11; setp.lt.u32 %p7, %r39, %r11;\n",
    );
    for bm in 0..8usize {
        let c = bm * 4;
        let m_off = bm * 8;
        for k in 0..4usize {
            let i = c + k;
            let _ = writeln!(
                out,
                "    mul.rn.f32 %cg{i}, %cg{i}, %fs2g; mul.rn.f32 %cu{i}, %cu{i}, %fs2u;\n\
                 \x20   mul.rn.f32 %ft, %cg{i}, 0fBFB8AA3B; ex2.approx.f32 %ft, %ft; add.rn.f32 %ft, %ft, 1.0; rcp.rn.f32 %ft, %ft;\n\
                 \x20   mul.rn.f32 %cg{i}, %cg{i}, %ft; mul.rn.f32 %cg{i}, %cg{i}, %cu{i};"
            );
        }
        let _ = writeln!(
            out,
            "    shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off};\n\
             \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_F8SW_W_{bm}_DN;\n\
             \x20   mul.wide.u32 %rd12, %r40, %r11; cvt.u64.u32 %rd13, %r37; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
             \x20   @%p6 st.global.f32 [%rd12 +  0], %cg{c0}; @%p7 st.global.f32 [%rd12 + 32], %cg{c2};\n\
             \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_F8SW_W_{bm}_DN;\n\
             \x20   mul.wide.u32 %rd12, %r40, %r11; cvt.u64.u32 %rd13, %r37; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
             \x20   @%p6 st.global.f32 [%rd12 +  0], %cg{c1}; @%p7 st.global.f32 [%rd12 + 32], %cg{c3};\n\
             L_F8SW_W_{bm}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str("L_F8SW_EXIT:\n    ret;\n}\n\n");
    out
}

// ============================================================================
// Part 5 — 0-ULP Coalesced 2-Stage cp.async `zstc` Decode Suite (SM80/86/89/120/121)
//   5a. `sm120_nvfp4_zstc_dec_bm8_bn8_sk4_coal_f32`    - 256B-coalesced W + 32B-coalesced S (0-ULP == fast15)
//   5b. `sm120_nvfp4_zstc_dec_bm8_bn16_sk4_coal_f32`   - BN=16 coalesced W + S for large N (0-ULP == fast15)
//   5c. `sm120_nvfp4_zstc_swiglu_bm8_bn8_sk4_coal_f32` - Fused Gate+Up+SwiGLU coalesced W + S (0-ULP == fast15)
//   5d. `sm120_nvfp4_zstc_multi3_bm8_bn16_sk4_coal_f32`- Fused 2/3-mat BN=16 coalesced W + S (0-ULP == fast15)
// Eliminates the 4x DRAM scale sector amplification (8 B / 32 B sector) and L1 pollution of X
// while preserving the exact `m16n8k16` MMA and `sk4` tree-reduction order across M=1..64.
// ============================================================================
fn emit_zstc_coal_bn8_substeps_w(out: &mut String, acc: &str, w_base: usize, sca0: &str, sca1: &str) {
    for sub in 0..8usize {
        let w_idx = w_base + (sub >> 1);
        let is_hi = (sub & 1) != 0;
        let wa = format!("%rw{w_idx}");
        let sca = if sub < 4 { sca0 } else { sca1 };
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
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc};"
            );
        }
    }
}

fn emit_zstc_coal_bn8_substeps_xb(out: &mut String, acc: &str, w_base: usize, sca0: &str, sca1: &str) {
    for sub in 0..8usize {
        let w_idx = w_base + (sub >> 1);
        let is_hi = (sub & 1) != 0;
        let wa = format!("%rw{w_idx}");
        let sca = if sub < 4 { sca0 } else { sca1 };
        let xb0 = sub * 2;
        let xb1 = xb0 + 1;
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{xb0}, %xb{xb1}}}, {acc};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{xb0}, %xb{xb1}}}, {acc};"
            );
        }
    }
}

fn emit_zstc_coal_bn16_substeps_w(out: &mut String, acc: &str, wa_base: usize, wb_base: usize) {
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
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc};"
            );
        }
    }
}

fn emit_zstc_coal_preload_xb16(out: &mut String, lbl_done: &str) {
    out.push_str(
        "    mov.b32 %xb0,  0; mov.b32 %xb1,  0; mov.b32 %xb2,  0; mov.b32 %xb3,  0;\n\
         \x20   mov.b32 %xb4,  0; mov.b32 %xb5,  0; mov.b32 %xb6,  0; mov.b32 %xb7,  0;\n\
         \x20   mov.b32 %xb8,  0; mov.b32 %xb9,  0; mov.b32 %xb10, 0; mov.b32 %xb11, 0;\n\
         \x20   mov.b32 %xb12, 0; mov.b32 %xb13, 0; mov.b32 %xb14, 0; mov.b32 %xb15, 0;\n",
    );
    let _ = writeln!(out, "    @!%pr0 bra {lbl_done};");
    for sub in 0..8usize {
        let off = sub * 16;
        let b0 = sub * 2;
        let b1 = b0 + 1;
        let _ = writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {off}];\n\
             \x20   cvt.rn.f16x2.f32 %xb{b0}, %fx1, %fx0; cvt.rn.f16x2.f32 %xb{b1}, %fx3, %fx2;"
        );
    }
    let _ = writeln!(out, "{lbl_done}:");
}

fn emit_zstc_coal_sk4_reduce_v2(out: &mut String, ptr: &str, d0: &str, d1: &str) {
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

fn emit_zstc_coal_sk4_reduce_v4(out: &mut String, ptr: &str, d0: &str, d1: &str, d2: &str, d3: &str) {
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

fn build_part5_zstc_coal_ptx() -> String {
    let mut out = String::with_capacity(48_000);

    // 5a. sm120_nvfp4_zstc_dec_bm8_bn8_sk4_coal_f32 (K % 512 == 0, SMEM 4,608 B)
    out.push_str(
        "// ============================================================================\n\
         // Part 5a: sm120_nvfp4_zstc_dec_bm8_bn8_sk4_coal_f32 (0-ULP == fast15, 256B W + 32B S)\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_zstc_dec_bm8_bn8_sk4_coal_f32(\n\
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
             .shared .align 16 .b8 s_w[4096];\n\
             .shared .align 16 .b8 s_s[512];\n\
             .reg .pred %p<14>, %pr0, %p_ls, %p_nx;\n\
             .reg .b16  %hsa;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1;\n\
             .reg .u32  %r<48>, %rw<4>, %rt<3>, %r_szw, %r_szs, %r_sw_st, %r_ss_st, %r_sw_rd, %r_ss_rd;\n\
             .reg .u64  %rd<26>;\n\
             .reg .f32  %fa<4>, %fx<4>, %fsc2;\n\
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
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_DC17_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             add.u32 %r7, %r5, %r3;\n\
             setp.lt.u32 %p9, %r7, %r11;\n\
             sub.u32 %r37, %r11, 1;\n\
             // Cooperative cp.async setup: 128 thr -> 8 rows x 256 B W (XOR-swizzled)\n\
             shr.u32 %r14, %r0, 4; and.b32 %r15, %r0, 15;\n\
             add.u32 %r16, %r5, %r14; setp.lt.u32 %p1, %r16, %r11; selp.u32 %r_szw, 16, 0, %p1;\n\
             min.u32 %r16, %r16, %r37;\n\
             shr.u32 %r13, %r12, 1; mul.wide.u32 %rd5, %r16, %r13;\n\
             shl.b32 %r17, %r15, 4; cvt.u64.u32 %rd8, %r17; add.u64 %rd5, %rd5, %rd8; add.u64 %rd5, %rd1, %rd5;\n\
             xor.b32 %r17, %r15, %r14; shl.b32 %r17, %r17, 4; shl.b32 %r18, %r14, 8; add.u32 %r17, %r17, %r18;\n\
             mov.u32 %r18, s_w; add.u32 %r_sw_st, %r18, %r17;\n\
             // Cooperative cp.async setup: thr < 64 -> 8 rows x 32 B S\n\
             setp.lt.u32 %p_ls, %r0, 64;\n\
             shr.u32 %r14, %r0, 3; and.b32 %r15, %r0, 7;\n\
             add.u32 %r16, %r5, %r14; setp.lt.u32 %p1, %r16, %r11; selp.u32 %r_szs, 4, 0, %p1;\n\
             min.u32 %r16, %r16, %r37;\n\
             shr.u32 %r13, %r12, 4; mul.wide.u32 %rd6, %r16, %r13;\n\
             shl.b32 %r17, %r15, 2; cvt.u64.u32 %rd8, %r17; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             shl.b32 %r18, %r14, 5; add.u32 %r17, %r17, %r18; mov.u32 %r18, s_s; add.u32 %r_ss_st, %r18, %r17;\n\
             // Warp SMEM read bases: row=%r3, logical col16=(%r1<<2)|%r4, swizzled col16^%r3\n\
             shl.b32 %r17, %r1, 2; or.b32 %r17, %r17, %r4; xor.b32 %r17, %r17, %r3;\n\
             shl.b32 %r17, %r17, 4; shl.b32 %r18, %r3, 8; add.u32 %r17, %r17, %r18;\n\
             mov.u32 %r18, s_w; add.u32 %r_sw_rd, %r18, %r17;\n\
             shl.b32 %r17, %r3, 5; shl.b32 %r18, %r1, 3; add.u32 %r17, %r17, %r18;\n\
             shl.b32 %r18, %r4, 1; add.u32 %r17, %r17, %r18; mov.u32 %r18, s_s; add.u32 %r_ss_rd, %r18, %r17;\n\
             // X address for this lane\n\
             setp.lt.u32 %pr0, %r3, %r24;\n\
             add.u32 %r18, %r6, %r3;\n\
             mul.wide.u32 %rd7, %r18, %r12; shl.b32 %r19, %r4, 5; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             shr.u32 %r15, %r12, 9;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.u32 %r25, 0;\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_DC17_RED;\n\
             // Prologue: stage 0\n\
             cp.async.cg.shared.global [%r_sw_st], [%rd5], 16, %r_szw;\n\
             @%p_ls cp.async.ca.shared.global [%r_ss_st], [%rd6], 4, %r_szs;\n\
             cp.async.commit_group;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_DC17_KL:\n\
             add.u32 %r30, %r25, 1; setp.lt.u32 %p_nx, %r30, %r15;\n\
             @!%p_nx bra L_DC17_COMP;\n\
             and.b32 %r31, %r30, 1;\n\
             shl.b32 %r32, %r30, 8; cvt.u64.u32 %rd20, %r32; add.u64 %rd20, %rd5, %rd20;\n\
             shl.b32 %r33, %r31, 11; add.u32 %r33, %r_sw_st, %r33;\n\
             cp.async.cg.shared.global [%r33], [%rd20], 16, %r_szw;\n\
             @!%p_ls bra L_DC17_CMT;\n\
             shl.b32 %r32, %r30, 5; cvt.u64.u32 %rd20, %r32; add.u64 %rd20, %rd6, %rd20;\n\
             shl.b32 %r33, %r31, 8; add.u32 %r33, %r_ss_st, %r33;\n\
             cp.async.ca.shared.global [%r33], [%rd20], 4, %r_szs;\n\
         L_DC17_CMT:\n\
             cp.async.commit_group;\n\
         L_DC17_COMP:\n\
             and.b32 %r34, %r25, 1;\n\
             shl.b32 %r35, %r34, 11; add.u32 %r35, %r_sw_rd, %r35;\n\
             ld.shared.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%r35];\n\
             shl.b32 %r35, %r34, 8; add.u32 %r35, %r_ss_rd, %r35;\n\
             ld.shared.b16 %hsa, [%r35];\n\
             shl.b32 %r35, %r25, 2; or.b32 %r35, %r35, %r1;\n\
             cvt.u64.u32 %rd24, %r35; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_zstc_coal_bn8_substeps_w(&mut out, "{%fa0, %fa1, %fa2, %fa3}", 0, "%sca0", "%sca1");
    out.push_str(
        "    @!%p_nx bra L_DC17_RED;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r25, %r30;\n\
             bra L_DC17_KL;\n\
         L_DC17_RED:\n\
             bar.sync 0;\n\
             mov.u32 %r26, s_w;\n\
             shl.b32 %r27, %r1, 8; shl.b32 %r28, %r2, 3; add.u32 %r27, %r27, %r28; add.u32 %r27, %r26, %r27;\n\
             st.shared.v2.f32 [%r27], {%fa0, %fa1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_DC17_EXIT;\n\
             add.u32 %r27, %r26, %r28;\n",
    );
    emit_zstc_coal_sk4_reduce_v2(&mut out, "%r27", "%fa0", "%fa1");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             setp.ne.u64 %p5, %rd4, 0;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_DC17_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @!%p5 bra L_DC17_S0;\n\
             cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];\n\
             @%p9 ld.global.f32 %fx1, [%rd11]; @%p9 fma.rn.f32 %fa0, %fa0, %fx0, %fx1;\n\
         L_DC17_S0:\n\
             @%p9 st.global.f32 [%rd11], %fa0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_DC17_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @!%p5 bra L_DC17_S1;\n\
             cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];\n\
             @%p9 ld.global.f32 %fx1, [%rd11]; @%p9 fma.rn.f32 %fa1, %fa1, %fx0, %fx1;\n\
         L_DC17_S1:\n\
             @%p9 st.global.f32 [%rd11], %fa1;\n\
         L_DC17_EXIT:\n\
             ret;\n}\n\n",
    );

    // 5b. sm120_nvfp4_zstc_dec_bm8_bn16_sk4_coal_f32 (K % 512 == 0, SMEM 9,216 B)
    out.push_str(
        "// ============================================================================\n\
         // Part 5b: sm120_nvfp4_zstc_dec_bm8_bn16_sk4_coal_f32 (0-ULP == fast15, BN=16)\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_zstc_dec_bm8_bn16_sk4_coal_f32(\n\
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
             .shared .align 16 .b8 s_w[8192];\n\
             .shared .align 16 .b8 s_s[1024];\n\
             .reg .pred %p<14>, %pr0, %p_nx;\n\
             .reg .b16  %hsa0, %hsb0;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<48>, %rw<8>, %rt<3>, %r_szw0, %r_szw1, %r_szs, %r_sw_st, %r_ss_st, %r_sw_rd, %r_ss_rd;\n\
             .reg .u64  %rd<28>;\n\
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
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_D16C_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             sub.u32 %r37, %r11, 1;\n\
             // Cooperative W: 128 thr x 2 rows (row 0..7 and 8..15), 256 B/row\n\
             shr.u32 %r14, %r0, 4; and.b32 %r15, %r0, 15;\n\
             shr.u32 %r13, %r12, 1; shl.b32 %r17, %r15, 4; cvt.u64.u32 %rd8, %r17;\n\
             add.u32 %r16, %r5, %r14; setp.lt.u32 %p1, %r16, %r11; selp.u32 %r_szw0, 16, 0, %p1;\n\
             min.u32 %r16, %r16, %r37; mul.wide.u32 %rd5, %r16, %r13; add.u64 %rd5, %rd5, %rd8; add.u64 %rd5, %rd1, %rd5;\n\
             add.u32 %r16, %r5, %r14; add.u32 %r16, %r16, 8; setp.lt.u32 %p1, %r16, %r11; selp.u32 %r_szw1, 16, 0, %p1;\n\
             min.u32 %r16, %r16, %r37; mul.wide.u32 %rd17, %r16, %r13; add.u64 %rd17, %rd17, %rd8; add.u64 %rd17, %rd1, %rd17;\n\
             xor.b32 %r17, %r15, %r14; shl.b32 %r17, %r17, 4; shl.b32 %r18, %r14, 8; add.u32 %r17, %r17, %r18;\n\
             mov.u32 %r18, s_w; add.u32 %r_sw_st, %r18, %r17;\n\
             // Cooperative S: all 128 thr -> 16 rows x 32 B\n\
             shr.u32 %r14, %r0, 3; and.b32 %r15, %r0, 7;\n\
             add.u32 %r16, %r5, %r14; setp.lt.u32 %p1, %r16, %r11; selp.u32 %r_szs, 4, 0, %p1;\n\
             min.u32 %r16, %r16, %r37;\n\
             shr.u32 %r13, %r12, 4; mul.wide.u32 %rd6, %r16, %r13;\n\
             shl.b32 %r17, %r15, 2; cvt.u64.u32 %rd8, %r17; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             shl.b32 %r18, %r14, 5; add.u32 %r17, %r17, %r18; mov.u32 %r18, s_s; add.u32 %r_ss_st, %r18, %r17;\n\
             // SMEM read bases (row g at +0, row g+8 at +2048 W / +256 S)\n\
             shl.b32 %r17, %r1, 2; or.b32 %r17, %r17, %r4; xor.b32 %r17, %r17, %r3;\n\
             shl.b32 %r17, %r17, 4; shl.b32 %r18, %r3, 8; add.u32 %r17, %r17, %r18;\n\
             mov.u32 %r18, s_w; add.u32 %r_sw_rd, %r18, %r17;\n\
             shl.b32 %r17, %r3, 5; shl.b32 %r18, %r1, 3; add.u32 %r17, %r17, %r18;\n\
             shl.b32 %r18, %r4, 1; add.u32 %r17, %r17, %r18; mov.u32 %r18, s_s; add.u32 %r_ss_rd, %r18, %r17;\n\
             // X address\n\
             setp.lt.u32 %pr0, %r3, %r24;\n\
             add.u32 %r18, %r6, %r3;\n\
             mul.wide.u32 %rd7, %r18, %r12; shl.b32 %r19, %r4, 5; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             shr.u32 %r15, %r12, 9;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.u32 %r25, 0;\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_D16C_RED;\n\
             cp.async.cg.shared.global [%r_sw_st +    0], [%rd5],  16, %r_szw0;\n\
             cp.async.cg.shared.global [%r_sw_st + 2048], [%rd17], 16, %r_szw1;\n\
             cp.async.ca.shared.global [%r_ss_st], [%rd6], 4, %r_szs;\n\
             cp.async.commit_group;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_D16C_KL:\n\
             add.u32 %r30, %r25, 1; setp.lt.u32 %p_nx, %r30, %r15;\n\
             @!%p_nx bra L_D16C_COMP;\n\
             and.b32 %r31, %r30, 1;\n\
             shl.b32 %r32, %r30, 8; cvt.u64.u32 %rd20, %r32;\n\
             shl.b32 %r33, %r31, 12; add.u32 %r33, %r_sw_st, %r33;\n\
             add.u64 %rd21, %rd5,  %rd20; cp.async.cg.shared.global [%r33 +    0], [%rd21], 16, %r_szw0;\n\
             add.u64 %rd21, %rd17, %rd20; cp.async.cg.shared.global [%r33 + 2048], [%rd21], 16, %r_szw1;\n\
             shl.b32 %r32, %r30, 5; cvt.u64.u32 %rd20, %r32; add.u64 %rd20, %rd6, %rd20;\n\
             shl.b32 %r33, %r31, 9; add.u32 %r33, %r_ss_st, %r33;\n\
             cp.async.ca.shared.global [%r33], [%rd20], 4, %r_szs;\n\
             cp.async.commit_group;\n\
         L_D16C_COMP:\n\
             and.b32 %r34, %r25, 1;\n\
             shl.b32 %r35, %r34, 12; add.u32 %r35, %r_sw_rd, %r35;\n\
             ld.shared.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%r35 +    0];\n\
             ld.shared.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%r35 + 2048];\n\
             shl.b32 %r35, %r34, 9; add.u32 %r35, %r_ss_rd, %r35;\n\
             ld.shared.b16 %hsa0, [%r35 +   0];\n\
             ld.shared.b16 %hsb0, [%r35 + 256];\n\
             shl.b32 %r35, %r25, 2; or.b32 %r35, %r35, %r1;\n\
             cvt.u64.u32 %rd24, %r35; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             // @E4M3X2_F16X2 %hsa0 %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             // @E4M3X2_F16X2 %hsb0 %scb\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_zstc_coal_bn16_substeps_w(&mut out, "{%fa0, %fa1, %fa2, %fa3}", 0, 4);
    out.push_str(
        "    @!%p_nx bra L_D16C_RED;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r25, %r30;\n\
             bra L_D16C_KL;\n\
         L_D16C_RED:\n\
             bar.sync 0;\n\
             mov.u32 %r26, s_w;\n\
             shl.b32 %r27, %r1, 9; shl.b32 %r28, %r2, 4; add.u32 %r27, %r27, %r28; add.u32 %r27, %r26, %r27;\n\
             st.shared.v4.f32 [%r27], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_D16C_EXIT;\n\
             add.u32 %r27, %r26, %r28;\n",
    );
    emit_zstc_coal_sk4_reduce_v4(&mut out, "%r27", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             setp.ne.u64 %p5, %rd4, 0;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_D16C_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @!%p5 bra L_D16C_S0;\n\
             cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];\n\
             @%p9  ld.global.f32 %fx1, [%rd11 +  0]; @%p9  fma.rn.f32 %fa0, %fa0, %fx0, %fx1;\n\
             @%p10 ld.global.f32 %fx2, [%rd11 + 32]; @%p10 fma.rn.f32 %fa2, %fa2, %fx0, %fx2;\n\
         L_D16C_S0:\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_D16C_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @!%p5 bra L_D16C_S1;\n\
             cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];\n\
             @%p9  ld.global.f32 %fx1, [%rd11 +  0]; @%p9  fma.rn.f32 %fa1, %fa1, %fx0, %fx1;\n\
             @%p10 ld.global.f32 %fx2, [%rd11 + 32]; @%p10 fma.rn.f32 %fa3, %fa3, %fx0, %fx2;\n\
         L_D16C_S1:\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa3;\n\
         L_D16C_EXIT:\n\
             ret;\n}\n\n",
    );

    // 5c. sm120_nvfp4_zstc_swiglu_bm8_bn8_sk4_coal_f32 (K % 512 == 0, p_wsc == 0, SMEM 9,216 B)
    out.push_str(
        "// ============================================================================\n\
         // Part 5c: sm120_nvfp4_zstc_swiglu_bm8_bn8_sk4_coal_f32 (0-ULP == fast15, 256B W + 32B S)\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_zstc_swiglu_bm8_bn8_sk4_coal_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wg, .param .u64 p_sg, .param .f32 p_s2g,\n\
             .param .u64 p_wu, .param .u64 p_su, .param .f32 p_s2u,\n\
             .param .u64 p_out,\n\
             .param .u64 p_wsc,\n\
             .param .u64 p_outsc,\n\
             .param .u32 p_M,\n\
             .param .u32 p_I,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_wg[4096];\n\
             .shared .align 16 .b8 s_wu[4096];\n\
             .shared .align 16 .b8 s_sg[512];\n\
             .shared .align 16 .b8 s_su[512];\n\
             .reg .pred %p<14>, %pr0, %p_ls, %p_nx;\n\
             .reg .b16  %hsg, %hsu;\n\
             .reg .b32  %ma<4>, %xb<16>, %sca, %sca0, %sca1;\n\
             .reg .u32  %r<48>, %rw<8>, %rt<3>, %r_szw, %r_szs, %r_swg_st, %r_swu_st, %r_ssg_st, %r_ssu_st, %r_swg_rd, %r_swu_rd, %r_ssg_rd, %r_ssu_rd;\n\
             .reg .u64  %rd<28>;\n\
             .reg .f32  %fg<4>, %fu<4>, %fx<4>, %ft<2>, %fsg, %fsu;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_SWC_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_SWC_EXIT;\n\
             ld.param.u64 %rd1,  [p_wg]; ld.param.u64 %rd2,  [p_sg]; ld.param.f32 %fsg, [p_s2g];\n\
             ld.param.u64 %rd21, [p_wu]; ld.param.u64 %rd22, [p_su]; ld.param.f32 %fsu, [p_s2u];\n\
             ld.param.u64 %rd3,  [p_out];\n\
             add.u32 %r7, %r5, %r3; setp.lt.u32 %p9, %r7, %r11;\n\
             sub.u32 %r37, %r11, 1;\n\
             // Cooperative Wg & Wu: 128 thr -> 8 rows x 256 B (XOR-swizzled)\n\
             shr.u32 %r14, %r0, 4; and.b32 %r15, %r0, 15;\n\
             add.u32 %r16, %r5, %r14; setp.lt.u32 %p1, %r16, %r11; selp.u32 %r_szw, 16, 0, %p1;\n\
             min.u32 %r16, %r16, %r37;\n\
             shr.u32 %r13, %r12, 1; mul.wide.u32 %rd14, %r16, %r13;\n\
             shl.b32 %r17, %r15, 4; cvt.u64.u32 %rd8, %r17; add.u64 %rd14, %rd14, %rd8;\n\
             add.u64 %rd5,  %rd1,  %rd14; add.u64 %rd25, %rd21, %rd14;\n\
             xor.b32 %r17, %r15, %r14; shl.b32 %r17, %r17, 4; shl.b32 %r18, %r14, 8; add.u32 %r17, %r17, %r18;\n\
             mov.u32 %r18, s_wg; add.u32 %r_swg_st, %r18, %r17;\n\
             mov.u32 %r18, s_wu; add.u32 %r_swu_st, %r18, %r17;\n\
             // Cooperative Sg & Su: thr < 64 -> 8 rows x 32 B\n\
             setp.lt.u32 %p_ls, %r0, 64;\n\
             shr.u32 %r14, %r0, 3; and.b32 %r15, %r0, 7;\n\
             add.u32 %r16, %r5, %r14; setp.lt.u32 %p1, %r16, %r11; selp.u32 %r_szs, 4, 0, %p1;\n\
             min.u32 %r16, %r16, %r37;\n\
             shr.u32 %r13, %r12, 4; mul.wide.u32 %rd15, %r16, %r13;\n\
             shl.b32 %r17, %r15, 2; cvt.u64.u32 %rd8, %r17; add.u64 %rd15, %rd15, %rd8;\n\
             add.u64 %rd6,  %rd2,  %rd15; add.u64 %rd26, %rd22, %rd15;\n\
             shl.b32 %r18, %r14, 5; add.u32 %r17, %r17, %r18;\n\
             mov.u32 %r18, s_sg; add.u32 %r_ssg_st, %r18, %r17;\n\
             mov.u32 %r18, s_su; add.u32 %r_ssu_st, %r18, %r17;\n\
             // SMEM read bases\n\
             shl.b32 %r17, %r1, 2; or.b32 %r17, %r17, %r4; xor.b32 %r17, %r17, %r3;\n\
             shl.b32 %r17, %r17, 4; shl.b32 %r18, %r3, 8; add.u32 %r17, %r17, %r18;\n\
             mov.u32 %r18, s_wg; add.u32 %r_swg_rd, %r18, %r17;\n\
             mov.u32 %r18, s_wu; add.u32 %r_swu_rd, %r18, %r17;\n\
             shl.b32 %r17, %r3, 5; shl.b32 %r18, %r1, 3; add.u32 %r17, %r17, %r18;\n\
             shl.b32 %r18, %r4, 1; add.u32 %r17, %r17, %r18;\n\
             mov.u32 %r18, s_sg; add.u32 %r_ssg_rd, %r18, %r17;\n\
             mov.u32 %r18, s_su; add.u32 %r_ssu_rd, %r18, %r17;\n\
             // X address\n\
             setp.lt.u32 %pr0, %r3, %r24;\n\
             add.u32 %r18, %r6, %r3;\n\
             mul.wide.u32 %rd7, %r18, %r12; shl.b32 %r19, %r4, 5; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             shr.u32 %r15, %r12, 9;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
             mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;\n\
             mov.u32 %r25, 0;\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_SWC_RED;\n\
             cp.async.cg.shared.global [%r_swg_st], [%rd5],  16, %r_szw;\n\
             cp.async.cg.shared.global [%r_swu_st], [%rd25], 16, %r_szw;\n\
             @%p_ls cp.async.ca.shared.global [%r_ssg_st], [%rd6],  4, %r_szs;\n\
             @%p_ls cp.async.ca.shared.global [%r_ssu_st], [%rd26], 4, %r_szs;\n\
             cp.async.commit_group;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_SWC_KL:\n\
             add.u32 %r30, %r25, 1; setp.lt.u32 %p_nx, %r30, %r15;\n\
             @!%p_nx bra L_SWC_COMP;\n\
             and.b32 %r31, %r30, 1;\n\
             shl.b32 %r32, %r30, 8; cvt.u64.u32 %rd20, %r32;\n\
             shl.b32 %r33, %r31, 11;\n\
             add.u32 %r38, %r_swg_st, %r33; add.u64 %rd19, %rd5,  %rd20; cp.async.cg.shared.global [%r38], [%rd19], 16, %r_szw;\n\
             add.u32 %r38, %r_swu_st, %r33; add.u64 %rd19, %rd25, %rd20; cp.async.cg.shared.global [%r38], [%rd19], 16, %r_szw;\n\
             @!%p_ls bra L_SWC_CMT;\n\
             shl.b32 %r32, %r30, 5; cvt.u64.u32 %rd20, %r32;\n\
             shl.b32 %r33, %r31, 8;\n\
             add.u32 %r38, %r_ssg_st, %r33; add.u64 %rd19, %rd6,  %rd20; cp.async.ca.shared.global [%r38], [%rd19], 4, %r_szs;\n\
             add.u32 %r38, %r_ssu_st, %r33; add.u64 %rd19, %rd26, %rd20; cp.async.ca.shared.global [%r38], [%rd19], 4, %r_szs;\n\
         L_SWC_CMT:\n\
             cp.async.commit_group;\n\
         L_SWC_COMP:\n\
             and.b32 %r34, %r25, 1;\n\
             shl.b32 %r35, %r25, 2; or.b32 %r35, %r35, %r1;\n\
             cvt.u64.u32 %rd24, %r35; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n",
    );
    emit_zstc_coal_preload_xb16(&mut out, "L_SWC_XOK");
    out.push_str(
        "    shl.b32 %r35, %r34, 11; add.u32 %r38, %r_swg_rd, %r35;\n\
             ld.shared.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%r38];\n\
             shl.b32 %r39, %r34, 8; add.u32 %r38, %r_ssg_rd, %r39;\n\
             ld.shared.b16 %hsg, [%r38];\n\
             // @E4M3X2_F16X2 %hsg %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_zstc_coal_bn8_substeps_xb(&mut out, "{%fg0, %fg1, %fg2, %fg3}", 0, "%sca0", "%sca1");
    out.push_str(
        "    add.u32 %r38, %r_swu_rd, %r35;\n\
             ld.shared.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%r38];\n\
             add.u32 %r38, %r_ssu_rd, %r39;\n\
             ld.shared.b16 %hsu, [%r38];\n\
             // @E4M3X2_F16X2 %hsu %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_zstc_coal_bn8_substeps_xb(&mut out, "{%fu0, %fu1, %fu2, %fu3}", 4, "%sca0", "%sca1");
    out.push_str(
        "    @!%p_nx bra L_SWC_RED;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r25, %r30;\n\
             bra L_SWC_KL;\n\
         L_SWC_RED:\n\
             bar.sync 0;\n\
             mov.u32 %r26, s_wg;\n\
             shl.b32 %r27, %r1, 8; shl.b32 %r28, %r2, 3; add.u32 %r27, %r27, %r28; add.u32 %r27, %r26, %r27;\n\
             st.shared.v2.f32 [%r27 +    0], {%fg0, %fg1};\n\
             st.shared.v2.f32 [%r27 + 1024], {%fu0, %fu1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_SWC_EXIT;\n\
             add.u32 %r27, %r26, %r28;\n",
    );
    emit_zstc_coal_sk4_reduce_v2(&mut out, "%r27", "%fg0", "%fg1");
    out.push_str(
        "    mul.rn.f32 %fg0, %fg0, %fsg; mul.rn.f32 %fg1, %fg1, %fsg;\n\
             add.u32 %r27, %r27, 1024;\n",
    );
    emit_zstc_coal_sk4_reduce_v2(&mut out, "%r27", "%fu0", "%fu1");
    out.push_str(
        "    mul.rn.f32 %fu0, %fu0, %fsu; mul.rn.f32 %fu1, %fu1, %fsu;\n\
             mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;\n\
             mul.rn.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fg1, %fg1, %ft1; mul.rn.f32 %fg1, %fg1, %fu1;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_SWC_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fg0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_SWC_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fg1;\n\
         L_SWC_EXIT:\n\
             ret;\n}\n\n",
    );

    // 5d. sm120_nvfp4_zstc_multi3_bm8_bn16_sk4_coal_f32 (K % 512 == 0, SMEM 9,216 B)
    out.push_str(
        "// ============================================================================\n\
         // Part 5d: sm120_nvfp4_zstc_multi3_bm8_bn16_sk4_coal_f32 (0-ULP == fast15)\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_zstc_multi3_bm8_bn16_sk4_coal_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w0, .param .u64 p_s0, .param .f32 p_s20, .param .u64 p_o0, .param .u32 p_n0, .param .u32 p_nb0,\n\
             .param .u64 p_w1, .param .u64 p_s1, .param .f32 p_s21, .param .u64 p_o1, .param .u32 p_n1, .param .u32 p_nb1,\n\
             .param .u64 p_w2, .param .u64 p_s2, .param .f32 p_s22, .param .u64 p_o2, .param .u32 p_n2,\n\
             .param .u32 p_M,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_w[8192];\n\
             .shared .align 16 .b8 s_s[1024];\n\
             .reg .pred %p<14>, %pr0, %p_nx;\n\
             .reg .b16  %hsa0, %hsb0;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<48>, %rw<8>, %rt<3>, %r_szw0, %r_szw1, %r_szs, %r_sw_st, %r_ss_st, %r_sw_rd, %r_ss_rd;\n\
             .reg .u64  %rd<28>;\n\
             .reg .f32  %fa<4>, %fx<8>, %fsc2;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r38, [p_nb0]; ld.param.u32 %r39, [p_nb1];\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_M3C_EXIT;\n\
             mov.u32 %r40, %ctaid.x; add.u32 %r41, %r38, %r39;\n\
             setp.lt.u32 %p11, %r40, %r38; @%p11 bra L_M3C_S0;\n\
             setp.lt.u32 %p12, %r40, %r41; @%p12 bra L_M3C_S1;\n\
             ld.param.u64 %rd1, [p_w2]; ld.param.u64 %rd2, [p_s2]; ld.param.f32 %fsc2, [p_s22]; ld.param.u64 %rd3, [p_o2]; ld.param.u32 %r11, [p_n2];\n\
             sub.u32 %r5, %r40, %r41; shl.b32 %r5, %r5, 4; bra L_M3C_GO;\n\
         L_M3C_S0:\n\
             ld.param.u64 %rd1, [p_w0]; ld.param.u64 %rd2, [p_s0]; ld.param.f32 %fsc2, [p_s20]; ld.param.u64 %rd3, [p_o0]; ld.param.u32 %r11, [p_n0];\n\
             shl.b32 %r5, %r40, 4; bra L_M3C_GO;\n\
         L_M3C_S1:\n\
             ld.param.u64 %rd1, [p_w1]; ld.param.u64 %rd2, [p_s1]; ld.param.f32 %fsc2, [p_s21]; ld.param.u64 %rd3, [p_o1]; ld.param.u32 %r11, [p_n1];\n\
             sub.u32 %r5, %r40, %r38; shl.b32 %r5, %r5, 4;\n\
         L_M3C_GO:\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             sub.u32 %r37, %r11, 1;\n\
             shr.u32 %r14, %r0, 4; and.b32 %r15, %r0, 15;\n\
             shr.u32 %r13, %r12, 1; shl.b32 %r17, %r15, 4; cvt.u64.u32 %rd8, %r17;\n\
             add.u32 %r16, %r5, %r14; setp.lt.u32 %p1, %r16, %r11; selp.u32 %r_szw0, 16, 0, %p1;\n\
             min.u32 %r16, %r16, %r37; mul.wide.u32 %rd5, %r16, %r13; add.u64 %rd5, %rd5, %rd8; add.u64 %rd5, %rd1, %rd5;\n\
             add.u32 %r16, %r5, %r14; add.u32 %r16, %r16, 8; setp.lt.u32 %p1, %r16, %r11; selp.u32 %r_szw1, 16, 0, %p1;\n\
             min.u32 %r16, %r16, %r37; mul.wide.u32 %rd17, %r16, %r13; add.u64 %rd17, %rd17, %rd8; add.u64 %rd17, %rd1, %rd17;\n\
             xor.b32 %r17, %r15, %r14; shl.b32 %r17, %r17, 4; shl.b32 %r18, %r14, 8; add.u32 %r17, %r17, %r18;\n\
             mov.u32 %r18, s_w; add.u32 %r_sw_st, %r18, %r17;\n\
             shr.u32 %r14, %r0, 3; and.b32 %r15, %r0, 7;\n\
             add.u32 %r16, %r5, %r14; setp.lt.u32 %p1, %r16, %r11; selp.u32 %r_szs, 4, 0, %p1;\n\
             min.u32 %r16, %r16, %r37;\n\
             shr.u32 %r13, %r12, 4; mul.wide.u32 %rd6, %r16, %r13;\n\
             shl.b32 %r17, %r15, 2; cvt.u64.u32 %rd8, %r17; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             shl.b32 %r18, %r14, 5; add.u32 %r17, %r17, %r18; mov.u32 %r18, s_s; add.u32 %r_ss_st, %r18, %r17;\n\
             shl.b32 %r17, %r1, 2; or.b32 %r17, %r17, %r4; xor.b32 %r17, %r17, %r3;\n\
             shl.b32 %r17, %r17, 4; shl.b32 %r18, %r3, 8; add.u32 %r17, %r17, %r18;\n\
             mov.u32 %r18, s_w; add.u32 %r_sw_rd, %r18, %r17;\n\
             shl.b32 %r17, %r3, 5; shl.b32 %r18, %r1, 3; add.u32 %r17, %r17, %r18;\n\
             shl.b32 %r18, %r4, 1; add.u32 %r17, %r17, %r18; mov.u32 %r18, s_s; add.u32 %r_ss_rd, %r18, %r17;\n\
             setp.lt.u32 %pr0, %r3, %r24;\n\
             add.u32 %r18, %r6, %r3;\n\
             mul.wide.u32 %rd7, %r18, %r12; shl.b32 %r19, %r4, 5; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             shr.u32 %r15, %r12, 9;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.u32 %r25, 0;\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_M3C_RED;\n\
             cp.async.cg.shared.global [%r_sw_st +    0], [%rd5],  16, %r_szw0;\n\
             cp.async.cg.shared.global [%r_sw_st + 2048], [%rd17], 16, %r_szw1;\n\
             cp.async.ca.shared.global [%r_ss_st], [%rd6], 4, %r_szs;\n\
             cp.async.commit_group;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_M3C_KL:\n\
             add.u32 %r30, %r25, 1; setp.lt.u32 %p_nx, %r30, %r15;\n\
             @!%p_nx bra L_M3C_COMP;\n\
             and.b32 %r31, %r30, 1;\n\
             shl.b32 %r32, %r30, 8; cvt.u64.u32 %rd20, %r32;\n\
             shl.b32 %r33, %r31, 12; add.u32 %r33, %r_sw_st, %r33;\n\
             add.u64 %rd21, %rd5,  %rd20; cp.async.cg.shared.global [%r33 +    0], [%rd21], 16, %r_szw0;\n\
             add.u64 %rd21, %rd17, %rd20; cp.async.cg.shared.global [%r33 + 2048], [%rd21], 16, %r_szw1;\n\
             shl.b32 %r32, %r30, 5; cvt.u64.u32 %rd20, %r32; add.u64 %rd20, %rd6, %rd20;\n\
             shl.b32 %r33, %r31, 9; add.u32 %r33, %r_ss_st, %r33;\n\
             cp.async.ca.shared.global [%r33], [%rd20], 4, %r_szs;\n\
             cp.async.commit_group;\n\
         L_M3C_COMP:\n\
             and.b32 %r34, %r25, 1;\n\
             shl.b32 %r35, %r34, 12; add.u32 %r35, %r_sw_rd, %r35;\n\
             ld.shared.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%r35 +    0];\n\
             ld.shared.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%r35 + 2048];\n\
             shl.b32 %r35, %r34, 9; add.u32 %r35, %r_ss_rd, %r35;\n\
             ld.shared.b16 %hsa0, [%r35 +   0];\n\
             ld.shared.b16 %hsb0, [%r35 + 256];\n\
             shl.b32 %r35, %r25, 2; or.b32 %r35, %r35, %r1;\n\
             cvt.u64.u32 %rd24, %r35; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             // @E4M3X2_F16X2 %hsa0 %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             // @E4M3X2_F16X2 %hsb0 %scb\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_zstc_coal_bn16_substeps_w(&mut out, "{%fa0, %fa1, %fa2, %fa3}", 0, 4);
    out.push_str(
        "    @!%p_nx bra L_M3C_RED;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r25, %r30;\n\
             bra L_M3C_KL;\n\
         L_M3C_RED:\n\
             bar.sync 0;\n\
             mov.u32 %r26, s_w;\n\
             shl.b32 %r27, %r1, 9; shl.b32 %r28, %r2, 4; add.u32 %r27, %r27, %r28; add.u32 %r27, %r26, %r27;\n\
             st.shared.v4.f32 [%r27], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_M3C_EXIT;\n\
             add.u32 %r27, %r26, %r28;\n",
    );
    emit_zstc_coal_sk4_reduce_v4(&mut out, "%r27", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_M3C_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_M3C_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa3;\n\
         L_M3C_EXIT:\n\
             ret;\n}\n\n",
    );
    out
}

// ============================================================================
// Part 6 — Native Ampere `sm_86` (284 TOPS) INT8-TC Prefill Suite (SM80/86/89/120)
//   6a. `sm86_f32_to_s8_g32_vec`                      - vectorized per-32 F32 -> S8 + F32 scale
//   6b. `sm86_nvfp4_s8tc_prefill_128m128n_k64_2s_f32` - 2-stage cp.async K=64 (2x m16n8k32.s32.s8.s8.s32)
//   6c. `sm86_nvfp4_s8tc_swiglu_gu_64x128_k64_2s_f32` - fused Gate+Up+SwiGLU INT8-TC prefill
//   6d. `sm86_nvfp4_s8tc_moe_gu_bn64_k64_2s_tiled_f32`  - dual-mode slab/ptrtbl INT8-TC MoE GU+SwiGLU
//   6e. `sm86_nvfp4_s8tc_moe_down_bn128_k64_2s_tiled_f32`- dual-mode slab/ptrtbl INT8-TC MoE Down
// Uses exact SWAR `prmt.b32` E2M1x2 -> S8 (max |12*10|=120 <= 127, zero F16 intermediate) to unlock
// 284 TOPS INT8 Tensor Core throughput on RTX 3090 / RTX 3060 (4x Ampere's 71 TFLOPS FP16-F32).
// ============================================================================
fn emit_e2m1x4_to_s8x4_swar(
    out: &mut String,
    w16_reg: &str,
    q_reg: &str,
    qnz_reg: &str,
    qsgn_reg: &str,
    dst_b32: &str,
) {
    let _ = writeln!(
        out,
        "    xor.b32 %r_ei, {w16_reg}, {qsgn_reg};\n\
         \x20   and.b32 %r_em, %r_ei, 0x7777;\n\
         \x20   prmt.b32 %r_em, %rc_m0, %rc_m1, %r_em;\n\
         \x20   mul.lo.u32 %r_ep, %r_em, {q_reg};\n\
         \x20   prmt.b32 %r_es, %rc_s0, %rc_s1, %r_ei;\n\
         \x20   and.b32 %r_es, %r_es, {qnz_reg};\n\
         \x20   mul.lo.u32 %r_ek, %r_es, 255;\n\
         \x20   xor.b32 %r_ep, %r_ep, %r_ek;\n\
         \x20   add.u32 %r_ep, %r_ep, %r_es;\n\
         \x20   mov.b32 {dst_b32}, %r_ep;"
    );
}

fn emit_unpack_4scales_k64_s8(
    out: &mut String,
    cur_s: &str,
    s_boff: usize,
    fs_lo_out: &str,
    fs_hi_out: &str,
) {
    let _ = writeln!(
        out,
        "    ld.shared.b32 %sc0, [{cur_s} + {s_boff}];\n\
         \x20   mov.b32 {{%he0, %he1}}, %sc0;\n\
         \x20   // @E4M3X2_F16X2 %he0 %hw0\n\
         \x20   // @E4M3X2_F16X2 %he1 %hw1\n\
         \x20   mov.b32 {{%he0, %he1}}, %hw0; cvt.f32.f16 %fs0, %he0; cvt.f32.f16 %fs1, %he1;\n\
         \x20   mov.b32 {{%he0, %he1}}, %hw1; cvt.f32.f16 %fs2, %he0; cvt.f32.f16 %fs3, %he1;\n\
         \x20   abs.f32 %fx0, %fs0; abs.f32 %fx1, %fs1; max.f32 %fmx, %fx0, %fx1;\n\
         \x20   setp.gt.f32 %p13, %fmx, 0.0; mov.f32 %finv, 0.0;\n\
         \x20   @%p13 div.rn.f32 %finv, 0f41200000, %fmx;\n\
         \x20   mul.rn.f32 {fs_lo_out}, %fmx, 0f3D4CCCCD;\n\
         \x20   mul.rn.f32 %fq0, %fx0, %finv; cvt.rni.u32.f32 %q0, %fq0; setp.ne.u32 %p13, %q0, 0; selp.u32 %qn0, 0x01010101, 0, %p13;\n\
         \x20   setp.lt.f32 %p13, %fs0, 0.0; selp.u32 %qs0, 0x8888, 0, %p13;\n\
         \x20   mul.rn.f32 %fq0, %fx1, %finv; cvt.rni.u32.f32 %q1, %fq0; setp.ne.u32 %p13, %q1, 0; selp.u32 %qn1, 0x01010101, 0, %p13;\n\
         \x20   setp.lt.f32 %p13, %fs1, 0.0; selp.u32 %qs1, 0x8888, 0, %p13;\n\
         \x20   abs.f32 %fx0, %fs2; abs.f32 %fx1, %fs3; max.f32 %fmx, %fx0, %fx1;\n\
         \x20   setp.gt.f32 %p13, %fmx, 0.0; mov.f32 %finv, 0.0;\n\
         \x20   @%p13 div.rn.f32 %finv, 0f41200000, %fmx;\n\
         \x20   mul.rn.f32 {fs_hi_out}, %fmx, 0f3D4CCCCD;\n\
         \x20   mul.rn.f32 %fq0, %fx0, %finv; cvt.rni.u32.f32 %q2, %fq0; setp.ne.u32 %p13, %q2, 0; selp.u32 %qn2, 0x01010101, 0, %p13;\n\
         \x20   setp.lt.f32 %p13, %fs2, 0.0; selp.u32 %qs2, 0x8888, 0, %p13;\n\
         \x20   mul.rn.f32 %fq0, %fx1, %finv; cvt.rni.u32.f32 %q3, %fq0; setp.ne.u32 %p13, %q3, 0; selp.u32 %qn3, 0x01010101, 0, %p13;\n\
         \x20   setp.lt.f32 %p13, %fs3, 0.0; selp.u32 %qs3, 0x8888, 0, %p13;"
    );
}

fn emit_unpack_w_row_k64_s8(
    out: &mut String,
    cur_w: &str,
    w_boff: usize,
    ma0: &str,
    ma2: &str,
    ma4: &str,
    ma6: &str,
) {
    let w_boff16 = w_boff + 16;
    let _ = writeln!(
        out,
        "    ld.shared.v4.u32 {{%u0, %u1, %u2, %u3}}, [{cur_w} + {w_boff}];\n\
         \x20   prmt.b32 %r38, %u0, %u1, %r45;"
    );
    emit_e2m1x4_to_s8x4_swar(out, "%r38", "%q0", "%qn0", "%qs0", ma0);
    let _ = writeln!(out, "    prmt.b32 %r38, %u2, %u3, %r45;");
    emit_e2m1x4_to_s8x4_swar(out, "%r38", "%q1", "%qn1", "%qs1", ma2);
    let _ = writeln!(
        out,
        "    ld.shared.v4.u32 {{%u0, %u1, %u2, %u3}}, [{cur_w} + {w_boff16}];\n\
         \x20   prmt.b32 %r38, %u0, %u1, %r45;"
    );
    emit_e2m1x4_to_s8x4_swar(out, "%r38", "%q2", "%qn2", "%qs2", ma4);
    let _ = writeln!(out, "    prmt.b32 %r38, %u2, %u3, %r45;");
    emit_e2m1x4_to_s8x4_swar(out, "%r38", "%q3", "%qn3", "%qs3", ma6);
}

fn emit_s8pf_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str, tag: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r40, {kb_reg}, 6; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 13;\n\
         \x20   add.u64 %rd13, %rd6, %rd12; add.u32 %r42, %r_sx_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42 +    0], [%rd13], 16, %r_szx0;\n\
         \x20   add.u64 %rd13, %rd13, %rd_x64;\n\
         \x20   cp.async.cg.shared.global [%r42 + 4096], [%rd13], 16, %r_szx1;\n\
         \x20   shl.b32 %r40, {kb_reg}, 5; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 12;\n\
         \x20   add.u64 %rd13, %rd7, %rd12; add.u32 %r42, %r_sw_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
         \x20   @!%p11 bra L_S8PF_CP_{tag};\n\
         \x20   shl.b32 %r40, {kb_reg}, 2; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 9;\n\
         \x20   add.u64 %rd13, %rd8, %rd12; add.u32 %r42, %r_ss_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szs;\n\
         \x20   shl.b32 %r40, {kb_reg}, 3; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 10;\n\
         \x20   add.u64 %rd13, %rd9, %rd12; add.u32 %r42, %r_sxs_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 8, %r_szxs;\n\
         L_S8PF_CP_{tag}:\n\
         \x20   cp.async.commit_group;"
    );
}

fn emit_s8sw_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str, tag: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r40, {kb_reg}, 6; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 13;\n\
         \x20   add.u64 %rd13, %rd6, %rd12; add.u32 %r42, %r_sx_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42 +    0], [%rd13], 16, %r_szx0;\n\
         \x20   add.u64 %rd13, %rd13, %rd_x64;\n\
         \x20   cp.async.cg.shared.global [%r42 + 4096], [%rd13], 16, %r_szx1;\n\
         \x20   @!%p11 bra L_S8SW_CP_{tag};\n\
         \x20   shl.b32 %r40, {kb_reg}, 5; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 11;\n\
         \x20   add.u64 %rd13, %rd7, %rd12; add.u32 %r42, %r_swg_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
         \x20   add.u64 %rd13, %rd8, %rd12; add.u32 %r42, %r_swu_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
         \x20   shl.b32 %r40, {kb_reg}, 3; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 10;\n\
         \x20   add.u64 %rd13, %rd9, %rd12; add.u32 %r42, %r_sxs_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 8, %r_szxs;\n\
         \x20   @!%p10 bra L_S8SW_CP_{tag};\n\
         \x20   shl.b32 %r40, {kb_reg}, 2; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 8;\n\
         \x20   add.u64 %rd13, %rd10, %rd12; add.u32 %r42, %r_swgs_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szws;\n\
         \x20   add.u64 %rd13, %rd11, %rd12; add.u32 %r42, %r_swus_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szws;\n\
         L_S8SW_CP_{tag}:\n\
         \x20   cp.async.commit_group;"
    );
}

fn emit_s8moe_gu_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str, tag: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r40, {kb_reg}, 6; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 12;\n\
         \x20   add.u64 %rd13, %rd6, %rd12; add.u32 %r42, %r_sx_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szx;\n\
         \x20   @!%p10 bra L_S8MGU_CPW_{tag};\n\
         \x20   shl.b32 %r40, {kb_reg}, 5; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 11;\n\
         \x20   add.u64 %rd13, %rd7, %rd12; add.u32 %r42, %r_swg_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
         \x20   add.u64 %rd13, %rd8, %rd12; add.u32 %r42, %r_swu_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
         L_S8MGU_CPW_{tag}:\n\
         \x20   @!%p11 bra L_S8MGU_CPS_{tag};\n\
         \x20   shl.b32 %r40, {kb_reg}, 3; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 9;\n\
         \x20   add.u64 %rd13, %rd9, %rd12; add.u32 %r42, %r_sxs_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 8, %r_szxs;\n\
         \x20   shl.b32 %r40, {kb_reg}, 2; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 8;\n\
         \x20   add.u64 %rd13, %rd10, %rd12; add.u32 %r42, %r_swgs_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szws;\n\
         \x20   add.u64 %rd13, %rd11, %rd12; add.u32 %r42, %r_swus_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szws;\n\
         L_S8MGU_CPS_{tag}:\n\
         \x20   cp.async.commit_group;"
    );
}

fn emit_s8moe_dn_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str, tag: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r40, {kb_reg}, 6; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 12;\n\
         \x20   add.u64 %rd13, %rd6, %rd12; add.u32 %r42, %r_sx_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szx;\n\
         \x20   shl.b32 %r40, {kb_reg}, 5; cvt.u64.u32 %rd12, %r40;\n\
         \x20   add.u64 %rd13, %rd7, %rd12; add.u32 %r42, %r_sw_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
         \x20   @!%p10 bra L_S8MDN_CPS_{tag};\n\
         \x20   shl.b32 %r40, {kb_reg}, 2; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 9;\n\
         \x20   add.u64 %rd13, %rd8, %rd12; add.u32 %r42, %r_ss_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szws;\n\
         \x20   @!%p11 bra L_S8MDN_CPS_{tag};\n\
         \x20   shl.b32 %r40, {kb_reg}, 3; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 9;\n\
         \x20   add.u64 %rd13, %rd9, %rd12; add.u32 %r42, %r_sxs_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 8, %r_szxs;\n\
         L_S8MDN_CPS_{tag}:\n\
         \x20   cp.async.commit_group;"
    );
}

fn emit_s8_k64_mma_accum(
    out: &mut String,
    acc_prefix: &str,
    a: usize,
    x_boff: usize,
    xs_boff: usize,
) {
    let a0 = a;
    let a1 = a + 1;
    let a2 = a + 2;
    let a3 = a + 3;
    let _ = writeln!(
        out,
        "    ld.shared.v4.f32 {{%fsx0, %fsx2, %fsx1, %fsx3}}, [%r_cur_xs + {xs_boff}];\n\
         \x20   ld.shared.b32 %mb0, [%r_xb0 + {x_boff}]; ld.shared.b32 %mb1, [%r_xb1 + {x_boff}];\n\
         \x20   mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%id0, %id1, %id2, %id3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%iz, %iz, %iz, %iz}};\n\
         \x20   cvt.rn.f32.s32 %fd0, %id0; cvt.rn.f32.s32 %fd1, %id1; cvt.rn.f32.s32 %fd2, %id2; cvt.rn.f32.s32 %fd3, %id3;\n\
         \x20   mul.rn.f32 %fx4, %fs_g0, %fsx0; fma.rn.f32 {acc_prefix}{a0}, %fd0, %fx4, {acc_prefix}{a0};\n\
         \x20   mul.rn.f32 %fx5, %fs_g0, %fsx1; fma.rn.f32 {acc_prefix}{a1}, %fd1, %fx5, {acc_prefix}{a1};\n\
         \x20   mul.rn.f32 %fx4, %fs_h0, %fsx0; fma.rn.f32 {acc_prefix}{a2}, %fd2, %fx4, {acc_prefix}{a2};\n\
         \x20   mul.rn.f32 %fx5, %fs_h0, %fsx1; fma.rn.f32 {acc_prefix}{a3}, %fd3, %fx5, {acc_prefix}{a3};\n\
         \x20   ld.shared.b32 %mb0, [%r_xb2 + {x_boff}]; ld.shared.b32 %mb1, [%r_xb3 + {x_boff}];\n\
         \x20   mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%id0, %id1, %id2, %id3}}, {{%ma4, %ma5, %ma6, %ma7}}, {{%mb0, %mb1}}, {{%iz, %iz, %iz, %iz}};\n\
         \x20   cvt.rn.f32.s32 %fd0, %id0; cvt.rn.f32.s32 %fd1, %id1; cvt.rn.f32.s32 %fd2, %id2; cvt.rn.f32.s32 %fd3, %id3;\n\
         \x20   mul.rn.f32 %fx4, %fs_g1, %fsx2; fma.rn.f32 {acc_prefix}{a0}, %fd0, %fx4, {acc_prefix}{a0};\n\
         \x20   mul.rn.f32 %fx5, %fs_g1, %fsx3; fma.rn.f32 {acc_prefix}{a1}, %fd1, %fx5, {acc_prefix}{a1};\n\
         \x20   mul.rn.f32 %fx4, %fs_h1, %fsx2; fma.rn.f32 {acc_prefix}{a2}, %fd2, %fx4, {acc_prefix}{a2};\n\
         \x20   mul.rn.f32 %fx5, %fs_h1, %fsx3; fma.rn.f32 {acc_prefix}{a3}, %fd3, %fx5, {acc_prefix}{a3};"
    );
}

fn build_part6_sm86_s8tc_ptx() -> String {
    let mut out = String::with_capacity(64_000);

    // 6a. sm86_f32_to_s8_g32_vec (vectorized v4.f32 per-32 F32 -> S8 + F32 scale)
    // Grid: (ceil(n_g32 / 16), 1, 1), Block: (128, 1, 1) (16 quarter-warps = 16 groups of 32/CTA).
    out.push_str(
        "// ============================================================================\n\
         // Part 6a: sm86_f32_to_s8_g32_vec (vectorized v4.f32 per-32 F32 -> S8 + F32 scale)\n\
         // ============================================================================\n\
         .visible .entry sm86_f32_to_s8_g32_vec(\n\
             .param .u64 p_in,\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u32 p_n_g32\n\
         )\n\
         {\n\
             .reg .pred %p<4>;\n\
             .reg .u32 %r<12>, %ru0;\n\
             .reg .s32 %i<4>;\n\
             .reg .u64 %rd<8>;\n\
             .reg .f32 %f<10>;\n\
             ld.param.u64 %rd0, [p_in];\n\
             ld.param.u64 %rd1, [p_xq];\n\
             ld.param.u64 %rd2, [p_xs];\n\
             ld.param.u32 %r0, [p_n_g32];\n\
             mov.u32 %r1, %tid.x; shr.u32 %r2, %r1, 3; and.b32 %r3, %r1, 7;\n\
             mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 4; add.u32 %r4, %r4, %r2;\n\
             setp.lt.u32 %p0, %r4, %r0;\n\
             shl.b32 %r5, %r4, 5; shl.b32 %r6, %r3, 2; add.u32 %r5, %r5, %r6;\n\
             cvt.u64.u32 %rd3, %r5;\n\
             shl.b64 %rd4, %rd3, 2; add.u64 %rd4, %rd0, %rd4;\n\
             mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;\n\
             @%p0 ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];\n\
             abs.f32 %f4, %f0; abs.f32 %f5, %f1; max.f32 %f4, %f4, %f5;\n\
             abs.f32 %f6, %f2; abs.f32 %f7, %f3; max.f32 %f6, %f6, %f7;\n\
             max.f32 %f4, %f4, %f6;\n\
             shfl.sync.bfly.b32 %f5, %f4, 4, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4, 2, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4, 1, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             setp.gt.f32 %p1, %f4, 0.0;\n\
             mov.f32 %f8, 0.0; mov.f32 %f9, 0.0;\n\
             @%p1 div.rn.f32 %f8, %f4, 0f42FE0000; // amax / 127.0\n\
             @%p1 div.rn.f32 %f9, 0f42FE0000, %f4; // 127.0 / amax\n\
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
             @%p0 st.global.u32 [%rd5], %ru0;\n\
             setp.eq.u32 %p2, %r3, 0; and.pred %p2, %p2, %p0;\n\
             @!%p2 bra L_F2S8_EXIT;\n\
             cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n\
             st.global.f32 [%rd6], %f8;\n\
         L_F2S8_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    // 6b. sm86_nvfp4_s8tc_prefill_128m128n_k64_2s_f32 (284 TOPS Ampere INT8-TC dense prefill)
    // Grid: (ceil(M/128), ceil(N/128), 1), Block: (256, 1, 1), SMEM: 27,648 B, K % 64 == 0.
    out.push_str(
        "// ============================================================================\n\
         // Part 6b: sm86_nvfp4_s8tc_prefill_128m128n_k64_2s_f32 (W4A8 INT8-TC, K=64)\n\
         // ============================================================================\n\
         .visible .entry sm86_nvfp4_s8tc_prefill_128m128n_k64_2s_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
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
             .shared .align 16 .b8 s_x[16384];\n\
             .shared .align 16 .b8 s_xs[2048];\n\
             .shared .align 16 .b8 s_w[8192];\n\
             .shared .align 16 .b8 s_s[1024];\n\
             .reg .pred %p<16>;\n\
             .reg .u32 %r<48>, %r_szx<2>, %r_szw, %r_szs, %r_szxs, %r_xo<4>;\n\
             .reg .u32 %r_sx_st, %r_sw_st, %r_ss_st, %r_sxs_st, %r_sx_rd, %r_sw_rd, %r_ss_rd, %r_sxs_rd;\n\
             .reg .u32 %r_cur_x, %r_cur_xs, %r_cur_w, %r_cur_s, %r_xb<4>;\n\
             .reg .u32 %q<4>, %qn<4>, %qs<4>, %r_ei, %r_em, %r_ep, %r_es, %r_ek, %rc_m0, %rc_m1, %rc_s0, %rc_s1;\n\
             .reg .s32 %id<4>, %iz;\n\
             .reg .u64 %rd<16>, %rd_x64;\n\
             .reg .f32 %fa<64>, %fd<4>, %fx<6>, %fsc2, %fs_g0, %fs_g1, %fs_h0, %fs_h1, %fs<4>, %fmx, %finv, %fq0, %fsx<4>;\n\
             .reg .b16 %he0, %he1;\n\
             .reg .b32 %ma<8>, %mb<2>, %sc0, %hw<2>, %u<4>;\n\
             mov.u32 %rc_m0, 0x03020100; mov.u32 %rc_m1, 0x0C080604;\n\
             mov.u32 %rc_s0, 0x80808000; mov.u32 %rc_s1, 0x80808080;\n\
             mov.s32 %iz, 0;\n\
             ld.param.u64 %rd0, [p_xq];\n\
             ld.param.u64 %rd5, [p_xs];\n\
             ld.param.u64 %rd1, [p_w];\n\
             ld.param.u64 %rd2, [p_s];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             and.b32 %r34, %r1, 3; shr.u32 %r35, %r1, 2;\n\
             shl.b32 %r45, %r4, 1; mul.lo.u32 %r45, %r45, 0x0011; add.u32 %r45, %r45, 0x0010;\n\
             mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 7;\n\
             mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 7;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_S8PF_EXIT;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_S8PF_EXIT;\n\
             shr.u32 %r14, %r0, 2; and.b32 %r15, %r0, 3;\n\
             shl.b32 %r17, %r12, 6; cvt.u64.u32 %rd_x64, %r17;\n\
             add.u32 %r18, %r6, %r14; mul.wide.u32 %rd6, %r18, %r12;\n\
             shl.b32 %r19, %r15, 4; cvt.u64.u32 %rd10, %r19; add.u64 %rd6, %rd6, %rd10; add.u64 %rd6, %rd0, %rd6;\n\
             and.b32 %r20, %r14, 3; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 6; add.u32 %r20, %r20, %r21;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx0, 16, 0, %p1;\n\
             add.u32 %r18, %r18, 64; setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx1, 16, 0, %p1;\n\
             shr.u32 %r22, %r0, 1; and.b32 %r23, %r0, 1;\n\
             add.u32 %r24, %r5, %r22; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szw, 16, 0, %p2;\n\
             shr.u32 %r13, %r12, 1; mul.wide.u32 %rd7, %r24, %r13;\n\
             shl.b32 %r19, %r23, 4; cvt.u64.u32 %rd10, %r19; add.u64 %rd7, %rd7, %rd10; add.u64 %rd7, %rd1, %rd7;\n\
             shl.b32 %r20, %r22, 5; add.u32 %r20, %r20, %r19;\n\
             mov.u32 %r22, s_w; add.u32 %r_sw_st, %r22, %r20;\n\
             setp.lt.u32 %p11, %r0, 128;\n\
             add.u32 %r24, %r5, %r0; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szs, 4, 0, %p2;\n\
             shr.u32 %r25, %r12, 4; mul.wide.u32 %rd8, %r24, %r25; add.u64 %rd8, %rd2, %rd8;\n\
             shl.b32 %r20, %r0, 2; mov.u32 %r22, s_s; add.u32 %r_ss_st, %r22, %r20;\n\
             add.u32 %r24, %r6, %r0; setp.lt.u32 %p2, %r24, %r10; selp.u32 %r_szxs, 8, 0, %p2;\n\
             shr.u32 %r25, %r12, 5; mul.wide.u32 %rd9, %r24, %r25; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd5, %rd9;\n\
             shl.b32 %r20, %r0, 3; mov.u32 %r22, s_xs; add.u32 %r_sxs_st, %r22, %r20;\n\
             and.b32 %r26, %r3, 3; shl.b32 %r27, %r4, 2;\n",
    );
    for c in 0..4usize {
        let _ = writeln!(
            out,
            "    xor.b32 %r_xo{c}, %r26, {c}; shl.b32 %r_xo{c}, %r_xo{c}, 4; add.u32 %r_xo{c}, %r_xo{c}, %r27;"
        );
    }
    out.push_str(
        "    shl.b32 %r26, %r35, 6; add.u32 %r26, %r26, %r3; shl.b32 %r26, %r26, 6;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_rd, %r22, %r26;\n\
             shl.b32 %r26, %r35, 6; shl.b32 %r27, %r4, 1; add.u32 %r26, %r26, %r27; shl.b32 %r26, %r26, 3;\n\
             mov.u32 %r22, s_xs; add.u32 %r_sxs_rd, %r22, %r26;\n\
             shl.b32 %r27, %r34, 5; add.u32 %r27, %r27, %r3;\n\
             shl.b32 %r28, %r27, 5; mov.u32 %r22, s_w; add.u32 %r_sw_rd, %r22, %r28;\n\
             shl.b32 %r28, %r27, 2; mov.u32 %r22, s_s; add.u32 %r_ss_rd, %r22, %r28;\n",
    );
    for i in 0..64 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str("    shr.u32 %r29, %r12, 6; mov.u32 %r30, 0; mov.u32 %r31, 0;\n");
    emit_s8pf_cp_async(&mut out, "%r30", "%r31", "PRO");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_S8PF_KL:\n\
             add.u32 %r32, %r30, 1; setp.lt.u32 %p12, %r32, %r29; and.b32 %r33, %r32, 1;\n\
             @!%p12 bra L_S8PF_COMP;\n",
    );
    emit_s8pf_cp_async(&mut out, "%r32", "%r33", "LP");
    out.push_str(
        "L_S8PF_COMP:\n\
             and.b32 %r36, %r30, 1;\n\
             shl.b32 %r37, %r36, 13; add.u32 %r_cur_x,  %r_sx_rd,  %r37;\n\
             shl.b32 %r37, %r36, 10; add.u32 %r_cur_xs, %r_sxs_rd, %r37;\n\
             shl.b32 %r37, %r36, 12; add.u32 %r_cur_w,  %r_sw_rd,  %r37;\n\
             shl.b32 %r37, %r36,  9; add.u32 %r_cur_s,  %r_ss_rd,  %r37;\n\
             add.u32 %r_xb0, %r_cur_x, %r_xo0; add.u32 %r_xb1, %r_cur_x, %r_xo1;\n\
             add.u32 %r_xb2, %r_cur_x, %r_xo2; add.u32 %r_xb3, %r_cur_x, %r_xo3;\n",
    );
    for bn in 0..2usize {
        let w_boff_g = bn * 16 * 32;
        let w_boff_h = w_boff_g + 8 * 32;
        let s_boff_g = bn * 16 * 4;
        let s_boff_h = s_boff_g + 8 * 4;
        emit_unpack_4scales_k64_s8(&mut out, "%r_cur_s", s_boff_g, "%fs_g0", "%fs_g1");
        emit_unpack_w_row_k64_s8(&mut out, "%r_cur_w", w_boff_g, "%ma0", "%ma2", "%ma4", "%ma6");
        emit_unpack_4scales_k64_s8(&mut out, "%r_cur_s", s_boff_h, "%fs_h0", "%fs_h1");
        emit_unpack_w_row_k64_s8(&mut out, "%r_cur_w", w_boff_h, "%ma1", "%ma3", "%ma5", "%ma7");
        for bm in 0..8usize {
            let x_boff = bm * 512;
            let xs_boff = bm * 64;
            let a = (bn * 8 + bm) * 4;
            emit_s8_k64_mma_accum(&mut out, "%fa", a, x_boff, xs_boff);
        }
    }
    out.push_str(
        "    @!%p12 bra L_S8PF_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             bra L_S8PF_KL;\n\
         L_S8PF_EPI:\n\
             setp.ne.u64 %p5, %rd4, 0;\n\
             shl.b32 %r36, %r35, 6; add.u32 %r36, %r6, %r36;\n\
             shl.b32 %r37, %r34, 5; add.u32 %r37, %r5, %r37; add.u32 %r37, %r37, %r3;\n",
    );
    for bn in 0..2usize {
        let n_off = bn * 16;
        let _ = writeln!(
            out,
            "    add.u32 %r38, %r37, {n_off}; add.u32 %r39, %r38, 8;\n\
             \x20   setp.lt.u32 %p6, %r38, %r11; setp.lt.u32 %p7, %r39, %r11;"
        );
        for bm in 0..8usize {
            let m_off = bm * 8;
            let a = (bn * 8 + bm) * 4;
            let _ = writeln!(
                out,
                "    mul.rn.f32 %fa{a0}, %fa{a0}, %fsc2; mul.rn.f32 %fa{a1}, %fa{a1}, %fsc2;\n\
                 \x20   mul.rn.f32 %fa{a2}, %fa{a2}, %fsc2; mul.rn.f32 %fa{a3}, %fa{a3}, %fsc2;\n\
                 \x20   shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off};\n\
                 \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_S8PF_W_{bn}_{bm}_DN;\n\
                 \x20   mul.wide.u32 %rd12, %r40, %r11; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
                 \x20   @!%p5 bra L_S8PF_S0_{bn}_{bm};\n\
                 \x20   cvt.u64.u32 %rd14, %r40; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd4, %rd14; ld.global.nc.f32 %fx0, [%rd14];\n\
                 \x20   @%p6 ld.global.f32 %fx1, [%rd12 +  0]; @%p6 fma.rn.f32 %fa{a0}, %fa{a0}, %fx0, %fx1;\n\
                 \x20   @%p7 ld.global.f32 %fx2, [%rd12 + 32]; @%p7 fma.rn.f32 %fa{a2}, %fa{a2}, %fx0, %fx2;\n\
                 L_S8PF_S0_{bn}_{bm}:\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fa{a0}; @%p7 st.global.f32 [%rd12 + 32], %fa{a2};\n\
                 \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_S8PF_W_{bn}_{bm}_DN;\n\
                 \x20   mul.wide.u32 %rd12, %r40, %r11; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
                 \x20   @!%p5 bra L_S8PF_S1_{bn}_{bm};\n\
                 \x20   cvt.u64.u32 %rd14, %r40; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd4, %rd14; ld.global.nc.f32 %fx0, [%rd14];\n\
                 \x20   @%p6 ld.global.f32 %fx1, [%rd12 +  0]; @%p6 fma.rn.f32 %fa{a1}, %fa{a1}, %fx0, %fx1;\n\
                 \x20   @%p7 ld.global.f32 %fx2, [%rd12 + 32]; @%p7 fma.rn.f32 %fa{a3}, %fa{a3}, %fx0, %fx2;\n\
                 L_S8PF_S1_{bn}_{bm}:\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fa{a1}; @%p7 st.global.f32 [%rd12 + 32], %fa{a3};\n\
                 L_S8PF_W_{bn}_{bm}_DN:",
                a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3
            );
        }
    }
    out.push_str("L_S8PF_EXIT:\n    ret;\n}\n\n");

    // 6c. sm86_nvfp4_s8tc_swiglu_gu_64x128_k64_2s_f32 (fused Gate+Up+SwiGLU INT8-TC prefill)
    // Grid: (ceil(M/128), ceil(I/64), 1), Block: (256, 1, 1), SMEM: 27,648 B, K % 64 == 0.
    out.push_str(
        "// ============================================================================\n\
         // Part 6c: sm86_nvfp4_s8tc_swiglu_gu_64x128_k64_2s_f32 (Fused SwiGLU INT8-TC)\n\
         // ============================================================================\n\
         .visible .entry sm86_nvfp4_s8tc_swiglu_gu_64x128_k64_2s_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_wg, .param .u64 p_sg, .param .f32 p_s2g,\n\
             .param .u64 p_wu, .param .u64 p_su, .param .f32 p_s2u,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_I,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[16384];\n\
             .shared .align 16 .b8 s_xs[2048];\n\
             .shared .align 16 .b8 s_wg[4096];\n\
             .shared .align 16 .b8 s_wu[4096];\n\
             .shared .align 16 .b8 s_wgs[512];\n\
             .shared .align 16 .b8 s_wus[512];\n\
             .reg .pred %p<16>;\n\
             .reg .u32 %r<48>, %r_szx<2>, %r_szw, %r_szxs, %r_szws, %r_xo<4>;\n\
             .reg .u32 %r_sx_st, %r_swg_st, %r_swu_st, %r_sxs_st, %r_swgs_st, %r_swus_st;\n\
             .reg .u32 %r_sx_rd, %r_swg_rd, %r_swu_rd, %r_sxs_rd, %r_swgs_rd, %r_swus_rd;\n\
             .reg .u32 %r_cur_x, %r_cur_xs, %r_cur_wg, %r_cur_wu, %r_cur_wgs, %r_cur_wus, %r_xb<4>;\n\
             .reg .u32 %q<4>, %qn<4>, %qs<4>, %r_ei, %r_em, %r_ep, %r_es, %r_ek, %rc_m0, %rc_m1, %rc_s0, %rc_s1;\n\
             .reg .s32 %id<4>, %iz;\n\
             .reg .u64 %rd<16>, %rd_x64;\n\
             .reg .f32 %cg<32>, %cu<32>, %fd<4>, %fx<6>, %fs2g, %fs2u, %fs_g0, %fs_g1, %fs_h0, %fs_h1, %fs<4>, %fmx, %finv, %fq0, %fsx<4>, %ft;\n\
             .reg .b16 %he0, %he1;\n\
             .reg .b32 %ma<8>, %mb<2>, %sc0, %hw<2>, %u<4>;\n\
             mov.u32 %rc_m0, 0x03020100; mov.u32 %rc_m1, 0x0C080604;\n\
             mov.u32 %rc_s0, 0x80808000; mov.u32 %rc_s1, 0x80808080;\n\
             mov.s32 %iz, 0;\n\
             ld.param.u64 %rd0, [p_xq]; ld.param.u64 %rd5, [p_xs];\n\
             ld.param.u64 %rd1, [p_wg]; ld.param.u64 %rd2, [p_sg]; ld.param.f32 %fs2g, [p_s2g];\n\
             ld.param.u64 %rd3, [p_wu]; ld.param.u64 %rd4, [p_su]; ld.param.f32 %fs2u, [p_s2u];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             and.b32 %r34, %r1, 3; shr.u32 %r35, %r1, 2;\n\
             shl.b32 %r45, %r4, 1; mul.lo.u32 %r45, %r45, 0x0011; add.u32 %r45, %r45, 0x0010;\n\
             mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 6;\n\
             mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 7;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_S8SW_EXIT;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_S8SW_EXIT;\n\
             shr.u32 %r14, %r0, 2; and.b32 %r15, %r0, 3;\n\
             shl.b32 %r17, %r12, 6; cvt.u64.u32 %rd_x64, %r17;\n\
             add.u32 %r18, %r6, %r14; mul.wide.u32 %rd6, %r18, %r12;\n\
             shl.b32 %r19, %r15, 4; cvt.u64.u32 %rd12, %r19; add.u64 %rd6, %rd6, %rd12; add.u64 %rd6, %rd0, %rd6;\n\
             and.b32 %r20, %r14, 3; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 6; add.u32 %r20, %r20, %r21;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx0, 16, 0, %p1;\n\
             add.u32 %r18, %r18, 64; setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx1, 16, 0, %p1;\n\
             setp.lt.u32 %p11, %r0, 128;\n\
             shr.u32 %r22, %r0, 1; and.b32 %r23, %r0, 1;\n\
             add.u32 %r24, %r5, %r22; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szw, 16, 0, %p2;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r13, %r12, 1; mul.wide.u32 %rd12, %r24, %r13; shl.b32 %r19, %r23, 4; cvt.u64.u32 %rd13, %r19; add.u64 %rd12, %rd12, %rd13;\n\
             add.u64 %rd7, %rd1, %rd12; add.u64 %rd8, %rd3, %rd12;\n\
             shl.b32 %r20, %r22, 5; add.u32 %r20, %r20, %r19;\n\
             mov.u32 %r22, s_wg; add.u32 %r_swg_st, %r22, %r20;\n\
             mov.u32 %r22, s_wu; add.u32 %r_swu_st, %r22, %r20;\n\
             add.u32 %r24, %r6, %r0; setp.lt.u32 %p2, %r24, %r10; selp.u32 %r_szxs, 8, 0, %p2;\n\
             shr.u32 %r25, %r12, 5; mul.wide.u32 %rd9, %r24, %r25; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd5, %rd9;\n\
             shl.b32 %r20, %r0, 3; mov.u32 %r22, s_xs; add.u32 %r_sxs_st, %r22, %r20;\n\
             setp.lt.u32 %p10, %r0, 64;\n\
             add.u32 %r24, %r5, %r0; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szws, 4, 0, %p2;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r25, %r12, 4; mul.wide.u32 %rd12, %r24, %r25;\n\
             add.u64 %rd10, %rd2, %rd12; add.u64 %rd11, %rd4, %rd12;\n\
             shl.b32 %r20, %r0, 2;\n\
             mov.u32 %r22, s_wgs; add.u32 %r_swgs_st, %r22, %r20;\n\
             mov.u32 %r22, s_wus; add.u32 %r_swus_st, %r22, %r20;\n\
             and.b32 %r26, %r3, 3; shl.b32 %r27, %r4, 2;\n",
    );
    for c in 0..4usize {
        let _ = writeln!(
            out,
            "    xor.b32 %r_xo{c}, %r26, {c}; shl.b32 %r_xo{c}, %r_xo{c}, 4; add.u32 %r_xo{c}, %r_xo{c}, %r27;"
        );
    }
    out.push_str(
        "    shl.b32 %r26, %r35, 6; add.u32 %r26, %r26, %r3; shl.b32 %r26, %r26, 6;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_rd, %r22, %r26;\n\
             shl.b32 %r26, %r35, 6; shl.b32 %r27, %r4, 1; add.u32 %r26, %r26, %r27; shl.b32 %r26, %r26, 3;\n\
             mov.u32 %r22, s_xs; add.u32 %r_sxs_rd, %r22, %r26;\n\
             shl.b32 %r27, %r34, 4; add.u32 %r27, %r27, %r3;\n\
             shl.b32 %r28, %r27, 5;\n\
             mov.u32 %r22, s_wg; add.u32 %r_swg_rd, %r22, %r28;\n\
             mov.u32 %r22, s_wu; add.u32 %r_swu_rd, %r22, %r28;\n\
             shl.b32 %r28, %r27, 2;\n\
             mov.u32 %r22, s_wgs; add.u32 %r_swgs_rd, %r22, %r28;\n\
             mov.u32 %r22, s_wus; add.u32 %r_swus_rd, %r22, %r28;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %cg{i}, 0.0; mov.f32 %cu{i}, 0.0;");
    }
    out.push_str("    shr.u32 %r29, %r12, 6; mov.u32 %r30, 0; mov.u32 %r31, 0;\n");
    emit_s8sw_cp_async(&mut out, "%r30", "%r31", "PRO");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_S8SW_KL:\n\
             add.u32 %r32, %r30, 1; setp.lt.u32 %p12, %r32, %r29; and.b32 %r33, %r32, 1;\n\
             @!%p12 bra L_S8SW_COMP;\n",
    );
    emit_s8sw_cp_async(&mut out, "%r32", "%r33", "LP");
    out.push_str(
        "L_S8SW_COMP:\n\
             and.b32 %r36, %r30, 1;\n\
             shl.b32 %r37, %r36, 13; add.u32 %r_cur_x,   %r_sx_rd,   %r37;\n\
             shl.b32 %r37, %r36, 10; add.u32 %r_cur_xs,  %r_sxs_rd,  %r37;\n\
             shl.b32 %r37, %r36, 11; add.u32 %r_cur_wg,  %r_swg_rd,  %r37;\n\
             shl.b32 %r37, %r36, 11; add.u32 %r_cur_wu,  %r_swu_rd,  %r37;\n\
             shl.b32 %r37, %r36,  8; add.u32 %r_cur_wgs, %r_swgs_rd, %r37;\n\
             shl.b32 %r37, %r36,  8; add.u32 %r_cur_wus, %r_swus_rd, %r37;\n\
             add.u32 %r_xb0, %r_cur_x, %r_xo0; add.u32 %r_xb1, %r_cur_x, %r_xo1;\n\
             add.u32 %r_xb2, %r_cur_x, %r_xo2; add.u32 %r_xb3, %r_cur_x, %r_xo3;\n",
    );
    // Gate
    emit_unpack_4scales_k64_s8(&mut out, "%r_cur_wgs", 0, "%fs_g0", "%fs_g1");
    emit_unpack_w_row_k64_s8(&mut out, "%r_cur_wg", 0, "%ma0", "%ma2", "%ma4", "%ma6");
    emit_unpack_4scales_k64_s8(&mut out, "%r_cur_wgs", 32, "%fs_h0", "%fs_h1");
    emit_unpack_w_row_k64_s8(&mut out, "%r_cur_wg", 256, "%ma1", "%ma3", "%ma5", "%ma7");
    for bm in 0..8usize {
        emit_s8_k64_mma_accum(&mut out, "%cg", bm * 4, bm * 512, bm * 64);
    }
    // Up
    emit_unpack_4scales_k64_s8(&mut out, "%r_cur_wus", 0, "%fs_g0", "%fs_g1");
    emit_unpack_w_row_k64_s8(&mut out, "%r_cur_wu", 0, "%ma0", "%ma2", "%ma4", "%ma6");
    emit_unpack_4scales_k64_s8(&mut out, "%r_cur_wus", 32, "%fs_h0", "%fs_h1");
    emit_unpack_w_row_k64_s8(&mut out, "%r_cur_wu", 256, "%ma1", "%ma3", "%ma5", "%ma7");
    for bm in 0..8usize {
        emit_s8_k64_mma_accum(&mut out, "%cu", bm * 4, bm * 512, bm * 64);
    }
    out.push_str(
        "    @!%p12 bra L_S8SW_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             bra L_S8SW_KL;\n\
         L_S8SW_EPI:\n\
             ld.param.u64 %rd14, [p_out];\n\
             shl.b32 %r36, %r35, 6; add.u32 %r36, %r6, %r36;\n\
             shl.b32 %r37, %r34, 4; add.u32 %r37, %r5, %r37; add.u32 %r37, %r37, %r3;\n\
             add.u32 %r39, %r37, 8; setp.lt.u32 %p6, %r37, %r11; setp.lt.u32 %p7, %r39, %r11;\n",
    );
    for bm in 0..8usize {
        let c = bm * 4;
        let m_off = bm * 8;
        for k in 0..4usize {
            let i = c + k;
            let _ = writeln!(
                out,
                "    mul.rn.f32 %cg{i}, %cg{i}, %fs2g; mul.rn.f32 %cu{i}, %cu{i}, %fs2u;\n\
                 \x20   mul.rn.f32 %ft, %cg{i}, 0fBFB8AA3B; ex2.approx.f32 %ft, %ft; add.rn.f32 %ft, %ft, 1.0; rcp.rn.f32 %ft, %ft;\n\
                 \x20   mul.rn.f32 %cg{i}, %cg{i}, %ft; mul.rn.f32 %cg{i}, %cg{i}, %cu{i};"
            );
        }
        let _ = writeln!(
            out,
            "    shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off};\n\
             \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_S8SW_W_{bm}_DN;\n\
             \x20   mul.wide.u32 %rd12, %r40, %r11; cvt.u64.u32 %rd13, %r37; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
             \x20   @%p6 st.global.f32 [%rd12 +  0], %cg{c0}; @%p7 st.global.f32 [%rd12 + 32], %cg{c2};\n\
             \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_S8SW_W_{bm}_DN;\n\
             \x20   mul.wide.u32 %rd12, %r40, %r11; cvt.u64.u32 %rd13, %r37; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
             \x20   @%p6 st.global.f32 [%rd12 +  0], %cg{c1}; @%p7 st.global.f32 [%rd12 + 32], %cg{c3};\n\
             L_S8SW_W_{bm}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str("L_S8SW_EXIT:\n    ret;\n}\n\n");

    // 6d. sm86_nvfp4_s8tc_moe_gu_bn64_k64_2s_tiled_f32 (dual-mode slab/ptrtbl INT8-TC MoE GU+SwiGLU)
    // Grid: (ceil(I/64), max_tiles, 1), Block: (256, 1, 1), SMEM: 19,968 B.
    out.push_str(
        "// ============================================================================\n\
         // Part 6d: sm86_nvfp4_s8tc_moe_gu_bn64_k64_2s_tiled_f32 (INT8-TC MoE GU+SwiGLU)\n\
         // ============================================================================\n\
         .visible .entry sm86_nvfp4_s8tc_moe_gu_bn64_k64_2s_tiled_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_ptrs,\n\
             .param .u64 p_scale2,\n\
             .param .u64 p_pairs,\n\
             .param .u64 p_cnt,\n\
             .param .u64 p_act,\n\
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
             .shared .align 16 .b8 s_x[8192];\n\
             .shared .align 16 .b8 s_xs[1024];\n\
             .shared .align 16 .b8 s_wg[4096];\n\
             .shared .align 16 .b8 s_wu[4096];\n\
             .shared .align 16 .b8 s_wgs[512];\n\
             .shared .align 16 .b8 s_wus[512];\n\
             .shared .align 16 .u32 s_m[64];\n\
             .shared .align 16 .u32 s_orow[64];\n\
             .reg .pred %p<16>, %p_bm<4>;\n\
             .reg .u32 %r<48>, %r_szx, %r_szw, %r_szxs, %r_szws, %r_xo<4>;\n\
             .reg .u32 %r_sx_st, %r_swg_st, %r_swu_st, %r_sxs_st, %r_swgs_st, %r_swus_st;\n\
             .reg .u32 %r_sx_rd, %r_swg_rd, %r_swu_rd, %r_sxs_rd, %r_swgs_rd, %r_swus_rd;\n\
             .reg .u32 %r_cur_x, %r_cur_xs, %r_cur_wg, %r_cur_wu, %r_cur_wgs, %r_cur_wus, %r_xb<4>;\n\
             .reg .u32 %q<4>, %qn<4>, %qs<4>, %r_ei, %r_em, %r_ep, %r_es, %r_ek, %rc_m0, %rc_m1, %rc_s0, %rc_s1;\n\
             .reg .s32 %id<4>, %iz;\n\
             .reg .u64 %rd<16>, %rdt<4>;\n\
             .reg .f32 %cg<16>, %cu<16>, %fd<4>, %fx<6>, %fs2g, %fs2u, %fs_g0, %fs_g1, %fs_h0, %fs_h1, %fs<4>, %fmx, %finv, %fq0, %fsx<4>, %ft;\n\
             .reg .b16 %he0, %he1;\n\
             .reg .b32 %ma<8>, %mb<2>, %sc0, %hw<2>, %u<4>;\n\
             mov.u32 %rc_m0, 0x03020100; mov.u32 %rc_m1, 0x0C080604;\n\
             mov.u32 %rc_s0, 0x80808000; mov.u32 %rc_s1, 0x80808080;\n\
             mov.s32 %iz, 0;\n\
             ld.param.u64 %rd0, [p_cnt];\n\
             mov.u32 %r14, %ctaid.y;\n\
             ld.global.nc.u32 %r15, [%rd0 + 3072];\n\
             setp.ge.u32 %p0, %r14, %r15; @%p0 bra L_S8MGU_EXIT;\n\
             add.u32 %r15, %r14, 1024; cvt.u64.u32 %rdt0, %r15; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r15, [%rdt0];\n\
             shr.u32 %r16, %r15, 16; and.b32 %r17, %r15, 65535; shl.b32 %r17, %r17, 6;\n\
             cvt.u64.u32 %rdt0, %r16; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r18, [%rdt0];\n\
             setp.ge.u32 %p0, %r17, %r18; @%p0 bra L_S8MGU_EXIT;\n\
             sub.u32 %r10, %r18, %r17; min.u32 %r10, %r10, 64;\n\
             mov.u32 %r0, %tid.x;\n\
             ld.param.u64 %rd1, [p_pairs]; ld.param.u32 %r19, [p_max_m];\n\
             mul.wide.u32 %rdt0, %r16, %r19; shl.b64 %rdt0, %rdt0, 2; add.u64 %rd1, %rd1, %rdt0;\n\
             setp.lt.u32 %p0, %r0, %r10; @!%p0 bra L_S8MGU_MSYNC;\n\
             add.u32 %r20, %r17, %r0; cvt.u64.u32 %rdt0, %r20; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd1, %rdt0;\n\
             ld.global.nc.u32 %r21, [%rdt0];\n\
             shr.u32 %r22, %r21, 3;\n\
             shl.b32 %r23, %r0, 2;\n\
             mov.u32 %r24, s_m;    add.u32 %r24, %r24, %r23; st.shared.u32 [%r24], %r22;\n\
             mov.u32 %r24, s_orow; add.u32 %r24, %r24, %r23; st.shared.u32 [%r24], %r21;\n\
         L_S8MGU_MSYNC:\n\
             bar.sync 0;\n\
             ld.param.u64 %rd2, [p_slab]; ld.param.u64 %rd3, [p_ptrs]; ld.param.u64 %rd4, [p_stride];\n\
             setp.ne.u64 %p0, %rd3, 0; @%p0 bra L_S8MGU_PTRS;\n\
             cvt.u64.u32 %rdt0, %r16; mul.lo.u64 %rdt0, %rdt0, %rd4; add.u64 %rd2, %rd2, %rdt0;\n\
             bra L_S8MGU_BOK;\n\
         L_S8MGU_PTRS:\n\
             cvt.u64.u32 %rdt0, %r16; shl.b64 %rdt0, %rdt0, 3; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.u64 %rd2, [%rdt0];\n\
         L_S8MGU_BOK:\n\
             ld.param.u64 %rd3, [p_scale2];\n\
             mul.lo.u32 %r20, %r16, 3; cvt.u64.u32 %rdt0, %r20; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.f32 %fs2g, [%rdt0 + 0]; ld.global.nc.f32 %fs2u, [%rdt0 + 4];\n\
             ld.param.u32 %r12, [p_H]; ld.param.u32 %r11, [p_I];\n\
             mov.u32 %r1, %r0; shr.u32 %r1, %r1, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             and.b32 %r34, %r1, 3; shr.u32 %r35, %r1, 2;\n\
             shl.b32 %r45, %r4, 1; mul.lo.u32 %r45, %r45, 0x0011; add.u32 %r45, %r45, 0x0010;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;\n\
             shl.b32 %r26, %r35, 5;\n\
             add.u32 %r27, %r26,  0; setp.lt.u32 %p_bm0, %r27, %r10;\n\
             add.u32 %r27, %r26,  8; setp.lt.u32 %p_bm1, %r27, %r10;\n\
             add.u32 %r27, %r26, 16; setp.lt.u32 %p_bm2, %r27, %r10;\n\
             add.u32 %r27, %r26, 24; setp.lt.u32 %p_bm3, %r27, %r10;\n\
             shr.u32 %r14, %r0, 2; and.b32 %r15, %r0, 3;\n\
             setp.lt.u32 %p1, %r14, %r10; selp.u32 %r_szx, 16, 0, %p1;\n\
             mov.u32 %r18, 0;\n\
             mov.u32 %r24, s_m; shl.b32 %r23, %r14, 2; add.u32 %r24, %r24, %r23;\n\
             @%p1 ld.shared.u32 %r18, [%r24];\n\
             ld.param.u64 %rd0, [p_xq];\n\
             mul.wide.u32 %rd6, %r18, %r12; shl.b32 %r19, %r15, 4; cvt.u64.u32 %rdt0, %r19; add.u64 %rd6, %rd6, %rdt0; add.u64 %rd6, %rd0, %rd6;\n\
             and.b32 %r20, %r14, 3; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 6; add.u32 %r20, %r20, %r21; mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             setp.lt.u32 %p10, %r0, 128;\n\
             shr.u32 %r22, %r0, 1; and.b32 %r23, %r0, 1;\n\
             add.u32 %r24, %r5, %r22; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szw, 16, 0, %p2;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r13, %r12, 1; mul.wide.u32 %rdt0, %r24, %r13; shl.b32 %r19, %r23, 4; cvt.u64.u32 %rdt1, %r19; add.u64 %rdt0, %rdt0, %rdt1;\n\
             ld.param.u32 %r20, [p_off_gw]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd7, %rd2, %rdt2; add.u64 %rd7, %rd7, %rdt0;\n\
             ld.param.u32 %r20, [p_off_uw]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd8, %rd2, %rdt2; add.u64 %rd8, %rd8, %rdt0;\n\
             shl.b32 %r20, %r22, 5; add.u32 %r20, %r20, %r19;\n\
             mov.u32 %r22, s_wg; add.u32 %r_swg_st, %r22, %r20;\n\
             mov.u32 %r22, s_wu; add.u32 %r_swu_st, %r22, %r20;\n\
             setp.lt.u32 %p11, %r0, 64;\n\
             setp.lt.u32 %p2, %r0, %r10; selp.u32 %r_szxs, 8, 0, %p2;\n\
             mov.u32 %r18, 0;\n\
             mov.u32 %r24, s_m; shl.b32 %r23, %r0, 2; add.u32 %r24, %r24, %r23;\n\
             @%p2 ld.shared.u32 %r18, [%r24];\n\
             ld.param.u64 %rd5, [p_xs];\n\
             shr.u32 %r25, %r12, 5; mul.wide.u32 %rd9, %r18, %r25; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd5, %rd9;\n\
             shl.b32 %r20, %r0, 3; mov.u32 %r22, s_xs; add.u32 %r_sxs_st, %r22, %r20;\n\
             add.u32 %r24, %r5, %r0; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szws, 4, 0, %p2;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r25, %r12, 4; mul.wide.u32 %rdt0, %r24, %r25;\n\
             ld.param.u32 %r20, [p_off_gs]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd10, %rd2, %rdt2; add.u64 %rd10, %rd10, %rdt0;\n\
             ld.param.u32 %r20, [p_off_us]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd11, %rd2, %rdt2; add.u64 %rd11, %rd11, %rdt0;\n\
             shl.b32 %r20, %r0, 2;\n\
             mov.u32 %r22, s_wgs; add.u32 %r_swgs_st, %r22, %r20;\n\
             mov.u32 %r22, s_wus; add.u32 %r_swus_st, %r22, %r20;\n\
             and.b32 %r26, %r3, 3; shl.b32 %r27, %r4, 2;\n",
    );
    for c in 0..4usize {
        let _ = writeln!(
            out,
            "    xor.b32 %r_xo{c}, %r26, {c}; shl.b32 %r_xo{c}, %r_xo{c}, 4; add.u32 %r_xo{c}, %r_xo{c}, %r27;"
        );
    }
    out.push_str(
        "    shl.b32 %r26, %r35, 5; add.u32 %r26, %r26, %r3; shl.b32 %r26, %r26, 6;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_rd, %r22, %r26;\n\
             shl.b32 %r26, %r35, 5; shl.b32 %r27, %r4, 1; add.u32 %r26, %r26, %r27; shl.b32 %r26, %r26, 3;\n\
             mov.u32 %r22, s_xs; add.u32 %r_sxs_rd, %r22, %r26;\n\
             shl.b32 %r27, %r34, 4; add.u32 %r27, %r27, %r3;\n\
             shl.b32 %r28, %r27, 5;\n\
             mov.u32 %r22, s_wg; add.u32 %r_swg_rd, %r22, %r28;\n\
             mov.u32 %r22, s_wu; add.u32 %r_swu_rd, %r22, %r28;\n\
             shl.b32 %r28, %r27, 2;\n\
             mov.u32 %r22, s_wgs; add.u32 %r_swgs_rd, %r22, %r28;\n\
             mov.u32 %r22, s_wus; add.u32 %r_swus_rd, %r22, %r28;\n",
    );
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %cg{i}, 0.0; mov.f32 %cu{i}, 0.0;");
    }
    out.push_str("    shr.u32 %r29, %r12, 6; mov.u32 %r30, 0; mov.u32 %r31, 0;\n");
    emit_s8moe_gu_cp_async(&mut out, "%r30", "%r31", "PRO");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_S8MGU_KL:\n\
             add.u32 %r32, %r30, 1; setp.lt.u32 %p12, %r32, %r29; and.b32 %r33, %r32, 1;\n\
             @!%p12 bra L_S8MGU_COMP;\n",
    );
    emit_s8moe_gu_cp_async(&mut out, "%r32", "%r33", "LP");
    out.push_str(
        "L_S8MGU_COMP:\n\
             and.b32 %r36, %r30, 1;\n\
             shl.b32 %r37, %r36, 12; add.u32 %r_cur_x,   %r_sx_rd,   %r37;\n\
             shl.b32 %r37, %r36,  9; add.u32 %r_cur_xs,  %r_sxs_rd,  %r37;\n\
             shl.b32 %r37, %r36, 11; add.u32 %r_cur_wg,  %r_swg_rd,  %r37;\n\
             shl.b32 %r37, %r36, 11; add.u32 %r_cur_wu,  %r_swu_rd,  %r37;\n\
             shl.b32 %r37, %r36,  8; add.u32 %r_cur_wgs, %r_swgs_rd, %r37;\n\
             shl.b32 %r37, %r36,  8; add.u32 %r_cur_wus, %r_swus_rd, %r37;\n\
             add.u32 %r_xb0, %r_cur_x, %r_xo0; add.u32 %r_xb1, %r_cur_x, %r_xo1;\n\
             add.u32 %r_xb2, %r_cur_x, %r_xo2; add.u32 %r_xb3, %r_cur_x, %r_xo3;\n",
    );
    emit_unpack_4scales_k64_s8(&mut out, "%r_cur_wgs", 0, "%fs_g0", "%fs_g1");
    emit_unpack_w_row_k64_s8(&mut out, "%r_cur_wg", 0, "%ma0", "%ma2", "%ma4", "%ma6");
    emit_unpack_4scales_k64_s8(&mut out, "%r_cur_wgs", 32, "%fs_h0", "%fs_h1");
    emit_unpack_w_row_k64_s8(&mut out, "%r_cur_wg", 256, "%ma1", "%ma3", "%ma5", "%ma7");
    for bm in 0..4usize {
        let _ = writeln!(out, "    @!%p_bm{bm} bra L_S8MGU_GSK_{bm};");
        emit_s8_k64_mma_accum(&mut out, "%cg", bm * 4, bm * 512, bm * 64);
        let _ = writeln!(out, "L_S8MGU_GSK_{bm}:");
    }
    emit_unpack_4scales_k64_s8(&mut out, "%r_cur_wus", 0, "%fs_g0", "%fs_g1");
    emit_unpack_w_row_k64_s8(&mut out, "%r_cur_wu", 0, "%ma0", "%ma2", "%ma4", "%ma6");
    emit_unpack_4scales_k64_s8(&mut out, "%r_cur_wus", 32, "%fs_h0", "%fs_h1");
    emit_unpack_w_row_k64_s8(&mut out, "%r_cur_wu", 256, "%ma1", "%ma3", "%ma5", "%ma7");
    for bm in 0..4usize {
        let _ = writeln!(out, "    @!%p_bm{bm} bra L_S8MGU_USK_{bm};");
        emit_s8_k64_mma_accum(&mut out, "%cu", bm * 4, bm * 512, bm * 64);
        let _ = writeln!(out, "L_S8MGU_USK_{bm}:");
    }
    out.push_str(
        "    @!%p12 bra L_S8MGU_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             bra L_S8MGU_KL;\n\
         L_S8MGU_EPI:\n\
             ld.param.u64 %rd14, [p_act];\n\
             shl.b32 %r36, %r35, 5;\n\
             shl.b32 %r37, %r34, 4; add.u32 %r37, %r5, %r37; add.u32 %r37, %r37, %r3;\n\
             add.u32 %r39, %r37, 8; setp.lt.u32 %p6, %r37, %r11; setp.lt.u32 %p7, %r39, %r11;\n",
    );
    for bm in 0..4usize {
        let c = bm * 4;
        let m_off = bm * 8;
        for k in 0..4usize {
            let i = c + k;
            let _ = writeln!(
                out,
                "    mul.rn.f32 %cg{i}, %cg{i}, %fs2g; mul.rn.f32 %cu{i}, %cu{i}, %fs2u;\n\
                 \x20   mul.rn.f32 %ft, %cg{i}, 0fBFB8AA3B; ex2.approx.f32 %ft, %ft; add.rn.f32 %ft, %ft, 1.0; rcp.rn.f32 %ft, %ft;\n\
                 \x20   mul.rn.f32 %cg{i}, %cg{i}, %ft; mul.rn.f32 %cg{i}, %cg{i}, %cu{i};"
            );
        }
        let _ = writeln!(
            out,
            "    shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off};\n\
             \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_S8MGU_W_{bm}_DN;\n\
             \x20   shl.b32 %r41, %r40, 2; mov.u32 %r42, s_orow; add.u32 %r42, %r42, %r41; ld.shared.u32 %r43, [%r42];\n\
             \x20   mul.wide.u32 %rd12, %r43, %r11; cvt.u64.u32 %rd13, %r37; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
             \x20   @%p6 st.global.f32 [%rd12 +  0], %cg{c0}; @%p7 st.global.f32 [%rd12 + 32], %cg{c2};\n\
             \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_S8MGU_W_{bm}_DN;\n\
             \x20   shl.b32 %r41, %r40, 2; mov.u32 %r42, s_orow; add.u32 %r42, %r42, %r41; ld.shared.u32 %r43, [%r42];\n\
             \x20   mul.wide.u32 %rd12, %r43, %r11; cvt.u64.u32 %rd13, %r37; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
             \x20   @%p6 st.global.f32 [%rd12 +  0], %cg{c1}; @%p7 st.global.f32 [%rd12 + 32], %cg{c3};\n\
             L_S8MGU_W_{bm}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str("L_S8MGU_EXIT:\n    ret;\n}\n\n");

    // 6e. sm86_nvfp4_s8tc_moe_down_bn128_k64_2s_tiled_f32 (dual-mode slab/ptrtbl INT8-TC MoE Down)
    // Grid: (ceil(H/128), max_tiles, 1), Block: (256, 1, 1), SMEM: 18,944 B.
    out.push_str(
        "// ============================================================================\n\
         // Part 6e: sm86_nvfp4_s8tc_moe_down_bn128_k64_2s_tiled_f32 (INT8-TC MoE Down)\n\
         // ============================================================================\n\
         .visible .entry sm86_nvfp4_s8tc_moe_down_bn128_k64_2s_tiled_f32(\n\
             .param .u64 p_aq,\n\
             .param .u64 p_as,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_ptrs,\n\
             .param .u64 p_scale2,\n\
             .param .u64 p_pairs,\n\
             .param .u64 p_wts,\n\
             .param .u64 p_cnt,\n\
             .param .u64 p_tmp,\n\
             .param .u64 p_stride,\n\
             .param .u32 p_off_dw,\n\
             .param .u32 p_off_ds,\n\
             .param .u32 p_H,\n\
             .param .u32 p_I,\n\
             .param .u32 p_max_m\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .shared .align 16 .b8 s_xs[1024];\n\
             .shared .align 16 .b8 s_w[8192];\n\
             .shared .align 16 .b8 s_s[1024];\n\
             .shared .align 16 .u32 s_orow[64];\n\
             .shared .align 16 .f32 s_rw[64];\n\
             .reg .pred %p<16>, %p_bm<4>;\n\
             .reg .u32 %r<48>, %r_szx, %r_szw, %r_szxs, %r_szws, %r_xo<4>;\n\
             .reg .u32 %r_sx_st, %r_sw_st, %r_ss_st, %r_sxs_st, %r_sx_rd, %r_sw_rd, %r_ss_rd, %r_sxs_rd;\n\
             .reg .u32 %r_cur_x, %r_cur_xs, %r_cur_w, %r_cur_s, %r_xb<4>;\n\
             .reg .u32 %q<4>, %qn<4>, %qs<4>, %r_ei, %r_em, %r_ep, %r_es, %r_ek, %rc_m0, %rc_m1, %rc_s0, %rc_s1;\n\
             .reg .s32 %id<4>, %iz;\n\
             .reg .u64 %rd<16>, %rdt<4>;\n\
             .reg .f32 %fa<32>, %fd<4>, %fx<6>, %fsc2, %fs_g0, %fs_g1, %fs_h0, %fs_h1, %fs<4>, %fmx, %finv, %fq0, %fsx<4>, %frw;\n\
             .reg .b16 %he0, %he1;\n\
             .reg .b32 %ma<8>, %mb<2>, %sc0, %hw<2>, %u<4>;\n\
             mov.u32 %rc_m0, 0x03020100; mov.u32 %rc_m1, 0x0C080604;\n\
             mov.u32 %rc_s0, 0x80808000; mov.u32 %rc_s1, 0x80808080;\n\
             mov.s32 %iz, 0;\n\
             ld.param.u64 %rd0, [p_cnt];\n\
             mov.u32 %r14, %ctaid.y;\n\
             ld.global.nc.u32 %r15, [%rd0 + 3072];\n\
             setp.ge.u32 %p0, %r14, %r15; @%p0 bra L_S8MDN_EXIT;\n\
             add.u32 %r15, %r14, 1024; cvt.u64.u32 %rdt0, %r15; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r15, [%rdt0];\n\
             shr.u32 %r16, %r15, 16; and.b32 %r17, %r15, 65535; shl.b32 %r17, %r17, 6;\n\
             cvt.u64.u32 %rdt0, %r16; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r18, [%rdt0];\n\
             setp.ge.u32 %p0, %r17, %r18; @%p0 bra L_S8MDN_EXIT;\n\
             sub.u32 %r10, %r18, %r17; min.u32 %r10, %r10, 64;\n\
             mov.u32 %r0, %tid.x;\n\
             ld.param.u64 %rd1, [p_pairs]; ld.param.u64 %rd5, [p_wts]; ld.param.u32 %r19, [p_max_m];\n\
             mul.wide.u32 %rdt0, %r16, %r19; shl.b64 %rdt0, %rdt0, 2;\n\
             add.u64 %rd1, %rd1, %rdt0; add.u64 %rd5, %rd5, %rdt0;\n\
             setp.lt.u32 %p0, %r0, %r10; @!%p0 bra L_S8MDN_MSYNC;\n\
             add.u32 %r20, %r17, %r0; cvt.u64.u32 %rdt0, %r20; shl.b64 %rdt0, %rdt0, 2;\n\
             add.u64 %rdt1, %rd1, %rdt0; ld.global.nc.u32 %r21, [%rdt1];\n\
             add.u64 %rdt1, %rd5, %rdt0; ld.global.nc.f32 %frw, [%rdt1];\n\
             shl.b32 %r23, %r0, 2;\n\
             mov.u32 %r24, s_orow; add.u32 %r24, %r24, %r23; st.shared.u32 [%r24], %r21;\n\
             mov.u32 %r24, s_rw; add.u32 %r24, %r24, %r23; st.shared.f32 [%r24], %frw;\n\
         L_S8MDN_MSYNC:\n\
             bar.sync 0;\n\
             ld.param.u64 %rd2, [p_slab]; ld.param.u64 %rd3, [p_ptrs]; ld.param.u64 %rd4, [p_stride];\n\
             setp.ne.u64 %p0, %rd3, 0; @%p0 bra L_S8MDN_PTRS;\n\
             cvt.u64.u32 %rdt0, %r16; mul.lo.u64 %rdt0, %rdt0, %rd4; add.u64 %rd2, %rd2, %rdt0;\n\
             bra L_S8MDN_BOK;\n\
         L_S8MDN_PTRS:\n\
             cvt.u64.u32 %rdt0, %r16; shl.b64 %rdt0, %rdt0, 3; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.u64 %rd2, [%rdt0];\n\
         L_S8MDN_BOK:\n\
             ld.param.u64 %rd3, [p_scale2];\n\
             mul.lo.u32 %r20, %r16, 3; add.u32 %r20, %r20, 2; cvt.u64.u32 %rdt0, %r20; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.f32 %fsc2, [%rdt0];\n\
             ld.param.u32 %r11, [p_H]; ld.param.u32 %r12, [p_I];\n\
             mov.u32 %r1, %r0; shr.u32 %r1, %r1, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             and.b32 %r34, %r1, 3; shr.u32 %r35, %r1, 2;\n\
             shl.b32 %r45, %r4, 1; mul.lo.u32 %r45, %r45, 0x0011; add.u32 %r45, %r45, 0x0010;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 7;\n\
             shl.b32 %r26, %r35, 5;\n\
             add.u32 %r27, %r26,  0; setp.lt.u32 %p_bm0, %r27, %r10;\n\
             add.u32 %r27, %r26,  8; setp.lt.u32 %p_bm1, %r27, %r10;\n\
             add.u32 %r27, %r26, 16; setp.lt.u32 %p_bm2, %r27, %r10;\n\
             add.u32 %r27, %r26, 24; setp.lt.u32 %p_bm3, %r27, %r10;\n\
             shr.u32 %r14, %r0, 2; and.b32 %r15, %r0, 3;\n\
             setp.lt.u32 %p1, %r14, %r10; selp.u32 %r_szx, 16, 0, %p1;\n\
             mov.u32 %r18, 0;\n\
             mov.u32 %r24, s_orow; shl.b32 %r23, %r14, 2; add.u32 %r24, %r24, %r23;\n\
             @%p1 ld.shared.u32 %r18, [%r24];\n\
             ld.param.u64 %rd0, [p_aq];\n\
             mul.wide.u32 %rd6, %r18, %r12; shl.b32 %r19, %r15, 4; cvt.u64.u32 %rdt0, %r19; add.u64 %rd6, %rd6, %rdt0; add.u64 %rd6, %rd0, %rd6;\n\
             and.b32 %r20, %r14, 3; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 6; add.u32 %r20, %r20, %r21; mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             shr.u32 %r22, %r0, 1; and.b32 %r23, %r0, 1;\n\
             add.u32 %r24, %r5, %r22; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szw, 16, 0, %p2;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r13, %r12, 1; mul.wide.u32 %rdt0, %r24, %r13; shl.b32 %r19, %r23, 4; cvt.u64.u32 %rdt1, %r19; add.u64 %rdt0, %rdt0, %rdt1;\n\
             ld.param.u32 %r20, [p_off_dw]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd7, %rd2, %rdt2; add.u64 %rd7, %rd7, %rdt0;\n\
             shl.b32 %r20, %r22, 5; add.u32 %r20, %r20, %r19; mov.u32 %r22, s_w; add.u32 %r_sw_st, %r22, %r20;\n\
             setp.lt.u32 %p10, %r0, 128; setp.lt.u32 %p11, %r0, 64;\n\
             add.u32 %r24, %r5, %r0; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szws, 4, 0, %p2;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r25, %r12, 4; mul.wide.u32 %rdt0, %r24, %r25;\n\
             ld.param.u32 %r20, [p_off_ds]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd8, %rd2, %rdt2; add.u64 %rd8, %rd8, %rdt0;\n\
             shl.b32 %r20, %r0, 2; mov.u32 %r22, s_s; add.u32 %r_ss_st, %r22, %r20;\n\
             setp.lt.u32 %p2, %r0, %r10; selp.u32 %r_szxs, 8, 0, %p2;\n\
             mov.u32 %r18, 0;\n\
             mov.u32 %r24, s_orow; shl.b32 %r23, %r0, 2; add.u32 %r24, %r24, %r23;\n\
             @%p2 ld.shared.u32 %r18, [%r24];\n\
             ld.param.u64 %rd5, [p_as];\n\
             shr.u32 %r25, %r12, 5; mul.wide.u32 %rd9, %r18, %r25; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd5, %rd9;\n\
             shl.b32 %r20, %r0, 3; mov.u32 %r22, s_xs; add.u32 %r_sxs_st, %r22, %r20;\n\
             and.b32 %r26, %r3, 3; shl.b32 %r27, %r4, 2;\n",
    );
    for c in 0..4usize {
        let _ = writeln!(
            out,
            "    xor.b32 %r_xo{c}, %r26, {c}; shl.b32 %r_xo{c}, %r_xo{c}, 4; add.u32 %r_xo{c}, %r_xo{c}, %r27;"
        );
    }
    out.push_str(
        "    shl.b32 %r26, %r35, 5; add.u32 %r26, %r26, %r3; shl.b32 %r26, %r26, 6;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_rd, %r22, %r26;\n\
             shl.b32 %r26, %r35, 5; shl.b32 %r27, %r4, 1; add.u32 %r26, %r26, %r27; shl.b32 %r26, %r26, 3;\n\
             mov.u32 %r22, s_xs; add.u32 %r_sxs_rd, %r22, %r26;\n\
             shl.b32 %r27, %r34, 5; add.u32 %r27, %r27, %r3;\n\
             shl.b32 %r28, %r27, 5; mov.u32 %r22, s_w; add.u32 %r_sw_rd, %r22, %r28;\n\
             shl.b32 %r28, %r27, 2; mov.u32 %r22, s_s; add.u32 %r_ss_rd, %r22, %r28;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str("    shr.u32 %r29, %r12, 6; mov.u32 %r30, 0; mov.u32 %r31, 0;\n");
    emit_s8moe_dn_cp_async(&mut out, "%r30", "%r31", "PRO");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_S8MDN_KL:\n\
             add.u32 %r32, %r30, 1; setp.lt.u32 %p12, %r32, %r29; and.b32 %r33, %r32, 1;\n\
             @!%p12 bra L_S8MDN_COMP;\n",
    );
    emit_s8moe_dn_cp_async(&mut out, "%r32", "%r33", "LP");
    out.push_str(
        "L_S8MDN_COMP:\n\
             and.b32 %r36, %r30, 1;\n\
             shl.b32 %r37, %r36, 12; add.u32 %r_cur_x,  %r_sx_rd,  %r37;\n\
             shl.b32 %r37, %r36,  9; add.u32 %r_cur_xs, %r_sxs_rd, %r37;\n\
             shl.b32 %r37, %r36, 12; add.u32 %r_cur_w,  %r_sw_rd,  %r37;\n\
             shl.b32 %r37, %r36,  9; add.u32 %r_cur_s,  %r_ss_rd,  %r37;\n\
             add.u32 %r_xb0, %r_cur_x, %r_xo0; add.u32 %r_xb1, %r_cur_x, %r_xo1;\n\
             add.u32 %r_xb2, %r_cur_x, %r_xo2; add.u32 %r_xb3, %r_cur_x, %r_xo3;\n",
    );
    for bn in 0..2usize {
        let w_boff_g = bn * 16 * 32;
        let w_boff_h = w_boff_g + 8 * 32;
        let s_boff_g = bn * 16 * 4;
        let s_boff_h = s_boff_g + 8 * 4;
        emit_unpack_4scales_k64_s8(&mut out, "%r_cur_s", s_boff_g, "%fs_g0", "%fs_g1");
        emit_unpack_w_row_k64_s8(&mut out, "%r_cur_w", w_boff_g, "%ma0", "%ma2", "%ma4", "%ma6");
        emit_unpack_4scales_k64_s8(&mut out, "%r_cur_s", s_boff_h, "%fs_h0", "%fs_h1");
        emit_unpack_w_row_k64_s8(&mut out, "%r_cur_w", w_boff_h, "%ma1", "%ma3", "%ma5", "%ma7");
        for bm in 0..4usize {
            let _ = writeln!(out, "    @!%p_bm{bm} bra L_S8MDN_SK_{bn}_{bm};");
            emit_s8_k64_mma_accum(&mut out, "%fa", (bn * 4 + bm) * 4, bm * 512, bm * 64);
            let _ = writeln!(out, "L_S8MDN_SK_{bn}_{bm}:");
        }
    }
    out.push_str(
        "    @!%p12 bra L_S8MDN_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             bra L_S8MDN_KL;\n\
         L_S8MDN_EPI:\n\
             ld.param.u64 %rd14, [p_tmp];\n\
             shl.b32 %r36, %r35, 5;\n\
             shl.b32 %r37, %r34, 5; add.u32 %r37, %r5, %r37; add.u32 %r37, %r37, %r3;\n",
    );
    for bn in 0..2usize {
        let n_off = bn * 16;
        let _ = writeln!(
            out,
            "    add.u32 %r38, %r37, {n_off}; add.u32 %r39, %r38, 8;\n\
             \x20   setp.lt.u32 %p6, %r38, %r11; setp.lt.u32 %p7, %r39, %r11;"
        );
        for bm in 0..4usize {
            let m_off = bm * 8;
            let a = (bn * 4 + bm) * 4;
            let _ = writeln!(
                out,
                "    shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off};\n\
                 \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_S8MDN_W_{bn}_{bm}_DN;\n\
                 \x20   shl.b32 %r41, %r40, 2;\n\
                 \x20   mov.u32 %r42, s_orow; add.u32 %r42, %r42, %r41; ld.shared.u32 %r43, [%r42];\n\
                 \x20   mov.u32 %r42, s_rw;   add.u32 %r42, %r42, %r41; ld.shared.f32 %frw, [%r42];\n\
                 \x20   mul.rn.f32 %fx0, %fsc2, %frw;\n\
                 \x20   mul.rn.f32 %fa{a0}, %fa{a0}, %fx0; mul.rn.f32 %fa{a2}, %fa{a2}, %fx0;\n\
                 \x20   mul.wide.u32 %rd12, %r43, %r11; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fa{a0}; @%p7 st.global.f32 [%rd12 + 32], %fa{a2};\n\
                 \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_S8MDN_W_{bn}_{bm}_DN;\n\
                 \x20   shl.b32 %r41, %r40, 2;\n\
                 \x20   mov.u32 %r42, s_orow; add.u32 %r42, %r42, %r41; ld.shared.u32 %r43, [%r42];\n\
                 \x20   mov.u32 %r42, s_rw;   add.u32 %r42, %r42, %r41; ld.shared.f32 %frw, [%r42];\n\
                 \x20   mul.rn.f32 %fx0, %fsc2, %frw;\n\
                 \x20   mul.rn.f32 %fa{a1}, %fa{a1}, %fx0; mul.rn.f32 %fa{a3}, %fa{a3}, %fx0;\n\
                 \x20   mul.wide.u32 %rd12, %r43, %r11; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fa{a1}; @%p7 st.global.f32 [%rd12 + 32], %fa{a3};\n\
                 L_S8MDN_W_{bn}_{bm}_DN:",
                a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3
            );
        }
    }
    out.push_str("L_S8MDN_EXIT:\n    ret;\n}\n\n");
    out
}

/// Build native Blackwell (`sm_120a` / `sm_121a`, PTX 8.7) PTX containing:
///   Part 1 (W4A32 decode) + Part 2 (u32 low-reg MXF4 prefill) + Part 3 (BM=16 BF16 AB-pair)
///   + Part 4 (W4A8 FP8-TC prefill) + Part 5 (0-ULP coalesced zstc decode) + Part 6 (sm86 INT8-TC prefill).
pub fn build_native_blackwell_ptx(target_arch: &str) -> String {
    let mut raw = build_raw_ptx();
    raw.push_str(&build_part3_bf16_ab_pair_bm16_ptx());
    raw.push_str(&build_part4_sm89_fp8tc_ptx());
    raw.push_str(&build_part5_zstc_coal_ptx());
    raw.push_str(&build_part6_sm86_s8tc_ptx());
    let mut out = String::with_capacity(raw.len() + 64_000);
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
    out.push_str(&build_part2_sm120_mxf4_u32_ptx());
    out
}

/// Build native Ada (`sm_89`, PTX 8.4) PTX containing:
///   Part 1 (W4A32 decode) + Part 3 (BM=16 BF16 AB-pair) + Part 4 (W4A8 FP8-TC prefill)
///   + Part 5 (0-ULP coalesced zstc decode) + Part 6 (sm86 INT8-TC prefill).
pub fn build_sm89_ada_ptx() -> String {
    let mut raw = build_raw_ptx();
    raw.push_str(&build_part3_bf16_ab_pair_bm16_ptx());
    raw.push_str(&build_part4_sm89_fp8tc_ptx());
    raw.push_str(&build_part5_zstc_coal_ptx());
    raw.push_str(&build_part6_sm86_s8tc_ptx());
    let mut pre = String::with_capacity(raw.len() + 32_768);
    pre.push_str(".version 8.4\n.target sm_89\n.address_size 64\n\n");
    for line in raw.lines() {
        let trim = line.trim();
        if let Some(rest) = trim.strip_prefix("// @E4M3X2_F16X2 ") {
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 2);
            let _ = writeln!(pre, "    cvt.rn.f16x2.e4m3x2 {}, {};", t[1], t[0]);
            continue;
        }
        if let Some(rest) = trim.strip_prefix("// @SM120_E2M1X4_F16X2 ") {
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 3);
            let _ = writeln!(pre, "    // @E2M1X4_F16X2 {} {} {} %rt0 %rt1 %rt2", t[0], t[1], t[2]);
            continue;
        }
        pre.push_str(line);
        pre.push('\n');
    }
    crate::build_sm80_safe_fp8_fp4_ptx(&pre, 8, 9)
}

/// Build portable SM80+ (`sm_80`/`sm_86`) PTX containing:
///   Part 1 (W4A32 decode) + Part 3 (BM=16 BF16 AB-pair)
///   + Part 5 (0-ULP coalesced zstc decode) + Part 6 (sm86 INT8-TC prefill).
pub fn build_portable_ptx(cc_major: u32, cc_minor: u32) -> String {
    if cc_major == 8 && cc_minor == 9 {
        return build_sm89_ada_ptx();
    }
    let mut raw = build_raw_ptx();
    raw.push_str(&build_part3_bf16_ab_pair_bm16_ptx());
    raw.push_str(&build_part5_zstc_coal_ptx());
    raw.push_str(&build_part6_sm86_s8tc_ptx());
    let mut pre = String::with_capacity(raw.len() + 16_384);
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
