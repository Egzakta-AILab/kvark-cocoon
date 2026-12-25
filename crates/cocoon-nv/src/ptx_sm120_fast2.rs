//! Blackwell V2 High-Throughput Non-Hopper Kernels (`ptx_sm120_fast2.rs`).
//!
//! Never loaded on Hopper (`use_hopper_wgmma`), leaving all frozen Hopper PTX module hashes
//! and H200 `Qwen4` numerics 0-ULP untouched.
//!
//! Portable (`sm_80`/`sm_86`/`sm_89`) + Native Blackwell (`sm_120a`/`sm_121a`) kernels:
//! 1. `sm120_nvfp4_moe_compact_bn2_gu`   - Zero-shuffle `f16x2` NVFP4 MoE Gate+Up+SwiGLU (full VRAM compact, K%256==0)
//! 2. `sm120_nvfp4_moe_tasks_bn2_gu`     - Zero-shuffle `f16x2` NVFP4 MoE Gate+Up+SwiGLU (3-tier tasks, 0-ULP == compact)
//! 3. `sm120_nvfp4_moe_compact_bn4_down` - Zero-shuffle `f16x2` NVFP4 MoE Down+Weight+Scatter (full VRAM compact, K%128==0)
//! 4. `sm120_nvfp4_moe_tasks_bn4_down`   - Zero-shuffle `f16x2` NVFP4 MoE Down+Weight+Scatter (3-tier tasks, 0-ULP == compact)
//!
//! Native Blackwell (`sm_120a`/`sm_121a`) ONLY prefill kernels (PTX 8.7 `mxf4nvf4`):
//! 5. `sm120_quant_f32_to_nvfp4_g16`     - Row-independent coalesced F32 -> NVFP4-g16 (`ue4m3` + `e2m1`) online quantizer
//! 6. `sm120_mxf4_prefill_64x64_f32`     - 64x64 native `mxf4nvf4.m16n8k64` TC prefill GEMM (4.5 KB SMEM, 8 MMAs/warp/K64)
//! 7. `sm120_mxf4_swiglu_gu_64x64_f32`   - 32Nx64M fused Gate+Up+SwiGLU native `mxf4nvf4.m16n8k64` TC prefill (4.5 KB SMEM)

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_fast2.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

/// Unpack 8 FP4 E2M1 nibbles (`%rw`) -> 4x `f16x2` (`%hf0..%hf3`) and 1 E4M3FN byte (`%rs`) -> `%fws`.
fn emit_unpack_nvfp4x8_noscale2(out: &mut String) {
    let _ = writeln!(
        out,
        "    cvt.u16.u32 %he0, %rs;\n\
         \x20   // @E4M3X2_F16X2 %he0 %hf0\n\
         \x20   mov.b32 {{%hs0, %hs1}}, %hf0;\n\
         \x20   cvt.f32.f16 %fws, %hs0;\n\
         \x20   // @SM120_E2M1X4_F16X2 %rw %hf0 %hf1\n\
         \x20   shr.u32 %rw_hi, %rw, 16;\n\
         \x20   // @SM120_E2M1X4_F16X2 %rw_hi %hf2 %hf3"
    );
}

/// Unpack 4 FP4 E2M1 nibbles (low 16 bits of `%rw`) -> 2x `f16x2` (`%hf0..%hf1`) and 1 E4M3FN byte (`%rs`) -> `%fws`.
fn emit_unpack_nvfp4x4_noscale2(out: &mut String) {
    let _ = writeln!(
        out,
        "    cvt.u16.u32 %he0, %rs;\n\
         \x20   // @E4M3X2_F16X2 %he0 %hf0\n\
         \x20   mov.b32 {{%hs0, %hs1}}, %hf0;\n\
         \x20   cvt.f32.f16 %fws, %hs0;\n\
         \x20   // @SM120_E2M1X4_F16X2 %rw %hf0 %hf1"
    );
}

/// 8-element `fma.rn.f16x2` dot product scaled by `%fws` into FP32 accumulator.
fn emit_f16x2_dot8_accum(out: &mut String, acc: &str) {
    let _ = writeln!(
        out,
        "    mul.rn.f16x2 %hp0, %hf0, %xh0;\n\
         \x20   fma.rn.f16x2 %hp0, %hf1, %xh1, %hp0;\n\
         \x20   fma.rn.f16x2 %hp0, %hf2, %xh2, %hp0;\n\
         \x20   fma.rn.f16x2 %hp0, %hf3, %xh3, %hp0;\n\
         \x20   mov.b32 {{%hs0, %hs1}}, %hp0;\n\
         \x20   cvt.f32.f16 %ft0, %hs0; cvt.f32.f16 %ft1, %hs1;\n\
         \x20   add.rn.f32 %ft0, %ft0, %ft1;\n\
         \x20   fma.rn.f32 {acc}, %ft0, %fws, {acc};"
    );
}

/// 4-element `fma.rn.f16x2` dot product scaled by `%fws` into FP32 accumulator.
fn emit_f16x2_dot4_accum(out: &mut String, acc: &str) {
    let _ = writeln!(
        out,
        "    mul.rn.f16x2 %hp0, %hf0, %xh0;\n\
         \x20   fma.rn.f16x2 %hp0, %hf1, %xh1, %hp0;\n\
         \x20   mov.b32 {{%hs0, %hs1}}, %hp0;\n\
         \x20   cvt.f32.f16 %ft0, %hs0; cvt.f32.f16 %ft1, %hs1;\n\
         \x20   add.rn.f32 %ft0, %ft0, %ft1;\n\
         \x20   fma.rn.f32 {acc}, %ft0, %fws, {acc};"
    );
}

/// Shared MoE Gate+Up+SwiGLU BN=2 SK=4 BM=8 inner loop + reduction (0-ULP identical between `compact` and `tasks`!).
/// Expects `s_xptr[0..r_lim]` populated with row start addresses, `bar.sync 0` already executed,
/// `%r13 = r_lim` (1..=8), `%r14 = H >> 8`, `%rd_lx = lane * 32`, `%rd_wg{0,1}`, `%rd_sg{0,1}`, `%rd_wu{0,1}`, `%rd_su{0,1}`,
/// `%fs2g`, `%fs2u`. Leaves reduced SwiGLU value in `%fx0` for `tid in 0..16` with `r = %r23`, `j = %r24` when branching to write.
fn emit_moe_gu_bn2_compute_and_reduce(out: &mut String, pfx: &str, skip_label: &str) {
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fg{i}, 0.0; mov.f32 %fu{i}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    setp.eq.u32 %p_m1, %r13, 1;\n\
         \x20   mov.u32 %r20, %r1;\n\
         \x20   @!%p_m1 bra L_{pfx}_KB_GEN;\n\
         \x20   mov.u64 %rd20, s_xptr;\n\
         \x20   ld.shared.u64 %rd_x0, [%rd20];\n\
         \x20   add.u64 %rd_x0, %rd_x0, %rd_lx;\n\
         L_{pfx}_KB_M1:\n\
         \x20   setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_{pfx}_RED;\n\
         \x20   shl.b32 %r21, %r20, 7; cvt.u64.u32 %rd15, %r21;\n\
         \x20   shl.b32 %r22, %r20, 4; cvt.u64.u32 %rd16, %r22;\n\
         \x20   shl.b32 %r23, %r20, 10; cvt.u64.u32 %rd17, %r23; add.u64 %rd17, %rd_x0, %rd17;\n\
         \x20   ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd17 +  0];\n\
         \x20   ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd17 + 16];\n\
         \x20   cvt.rn.f16x2.f32 %xh0, %fx1, %fx0; cvt.rn.f16x2.f32 %xh1, %fx3, %fx2;\n\
         \x20   cvt.rn.f16x2.f32 %xh2, %fx5, %fx4; cvt.rn.f16x2.f32 %xh3, %fx7, %fx6;"
    );
    for (w_pfx, s_pfx, acc_pfx) in [
        ("%rd_wg", "%rd_sg", "%fg"),
        ("%rd_wu", "%rd_su", "%fu"),
    ] {
        for j in 0..2 {
            let _ = writeln!(
                out,
                "    add.u64 %rd18, {w_pfx}{j}, %rd15; ld.global.nc.u32 %rw, [%rd18];\n\
                 \x20   add.u64 %rd19, {s_pfx}{j}, %rd16; ld.global.nc.u8  %rs, [%rd19];"
            );
            emit_unpack_nvfp4x8_noscale2(out);
            emit_f16x2_dot8_accum(out, &format!("{acc_pfx}{j}"));
        }
    }
    let _ = writeln!(
        out,
        "    add.u32 %r20, %r20, 4; bra L_{pfx}_KB_M1;\n\
         L_{pfx}_KB_GEN:\n\
         \x20   setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_{pfx}_RED;\n\
         \x20   shl.b32 %r21, %r20, 7; cvt.u64.u32 %rd15, %r21;\n\
         \x20   shl.b32 %r22, %r20, 4; cvt.u64.u32 %rd16, %r22;\n\
         \x20   shl.b32 %r23, %r20, 10; cvt.u64.u32 %rd17, %r23; add.u64 %rd17, %rd17, %rd_lx;"
    );
    for (tag, w_pfx, s_pfx, acc_pfx) in [
        ("G", "%rd_wg", "%rd_sg", "%fg"),
        ("U", "%rd_wu", "%rd_su", "%fu"),
    ] {
        for j in 0..2 {
            let _ = writeln!(
                out,
                "    add.u64 %rd18, {w_pfx}{j}, %rd15; ld.global.nc.u32 %rw, [%rd18];\n\
                 \x20   add.u64 %rd19, {s_pfx}{j}, %rd16; ld.global.nc.u8  %rs, [%rd19];"
            );
            emit_unpack_nvfp4x8_noscale2(out);
            let _ = writeln!(out, "    mov.u64 %rd20, s_xptr;");
            for r in 0..8 {
                let fa = r * 2 + j;
                let off_xp = r * 8;
                if r > 0 {
                    let _ = writeln!(
                        out,
                        "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_{pfx}_{tag}{j}_DONE;"
                    );
                }
                let _ = writeln!(
                    out,
                    "    ld.shared.u64 %rd19, [%rd20 + {off_xp}]; add.u64 %rd19, %rd19, %rd17;\n\
                     \x20   ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd19 +  0];\n\
                     \x20   ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd19 + 16];\n\
                     \x20   cvt.rn.f16x2.f32 %xh0, %fx1, %fx0; cvt.rn.f16x2.f32 %xh1, %fx3, %fx2;\n\
                     \x20   cvt.rn.f16x2.f32 %xh2, %fx5, %fx4; cvt.rn.f16x2.f32 %xh3, %fx7, %fx6;"
                );
                emit_f16x2_dot8_accum(out, &format!("{acc_pfx}{fa}"));
            }
            let _ = writeln!(out, "L_{pfx}_{tag}{j}_DONE:");
        }
    }
    let _ = writeln!(
        out,
        "    add.u32 %r20, %r20, 4; bra L_{pfx}_KB_GEN;\n\
         L_{pfx}_RED:\n\
         \x20   mov.u64 %rd20, s_red; setp.eq.u32 %p2, %r2, 0;"
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(
                out,
                "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_{pfx}_RED_SYNC;"
            );
        }
        for j in 0..2 {
            let fa = r * 2 + j;
            let bg = fa * 4;
            let bu = 64 + fa * 4;
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %ft0, %fg{fa}, 16, 0x1f, 0xffffffff; add.rn.f32 %fg{fa}, %fg{fa}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fg{fa},  8, 0x1f, 0xffffffff; add.rn.f32 %fg{fa}, %fg{fa}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fg{fa},  4, 0x1f, 0xffffffff; add.rn.f32 %fg{fa}, %fg{fa}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fg{fa},  2, 0x1f, 0xffffffff; add.rn.f32 %fg{fa}, %fg{fa}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fg{fa},  1, 0x1f, 0xffffffff; add.rn.f32 %fg{fa}, %fg{fa}, %ft0;\n\
                 \x20   add.u32 %r22, %r1, {bg}; cvt.u64.u32 %rd21, %r22; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd20, %rd21;\n\
                 \x20   @%p2 st.shared.f32 [%rd21], %fg{fa};\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fu{fa}, 16, 0x1f, 0xffffffff; add.rn.f32 %fu{fa}, %fu{fa}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fu{fa},  8, 0x1f, 0xffffffff; add.rn.f32 %fu{fa}, %fu{fa}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fu{fa},  4, 0x1f, 0xffffffff; add.rn.f32 %fu{fa}, %fu{fa}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fu{fa},  2, 0x1f, 0xffffffff; add.rn.f32 %fu{fa}, %fu{fa}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fu{fa},  1, 0x1f, 0xffffffff; add.rn.f32 %fu{fa}, %fu{fa}, %ft0;\n\
                 \x20   add.u32 %r22, %r1, {bu}; cvt.u64.u32 %rd21, %r22; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd20, %rd21;\n\
                 \x20   @%p2 st.shared.f32 [%rd21], %fu{fa};"
            );
        }
    }
    let _ = writeln!(
        out,
        "L_{pfx}_RED_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ge.u32 %p3, %r0, 16; @%p3 bra {skip_label};\n\
         \x20   shr.u32 %r23, %r0, 1; and.b32 %r24, %r0, 1;\n\
         \x20   setp.ge.u32 %p4, %r23, %r13; @%p4 bra {skip_label};\n\
         \x20   shl.b32 %r26, %r0, 4; cvt.u64.u32 %rd22, %r26; add.u64 %rd22, %rd20, %rd22;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd22 +   0];\n\
         \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd22 + 256];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;\n\
         \x20   add.rn.f32 %fx4, %fx4, %fx5; add.rn.f32 %fx6, %fx6, %fx7; add.rn.f32 %fx4, %fx4, %fx6;\n\
         \x20   mul.rn.f32 %fx0, %fx0, %fs2g;\n\
         \x20   mul.rn.f32 %fx4, %fx4, %fs2u;\n\
         \x20   mul.rn.f32 %ft0, %fx0, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft0; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1;\n\
         \x20   mul.rn.f32 %fx0, %fx0, %ft1;\n\
         \x20   mul.rn.f32 %fx0, %fx0, %fx4;"
    );
}

/// Shared MoE Down BN=4 SK=4 BM=8 inner loop + reduction (0-ULP identical between `compact` and `tasks`!).
/// Expects `s_xptr[0..r_lim]` populated, `bar.sync 0` executed, `%r13 = r_lim` (1..=8), `%r14 = I >> 7`,
/// `%rd_lx = lane * 16`, `%rd_w0..3`, `%rd_s0..3`, `%fsc2`. Leaves scaled output in `%fx0` for `tid in 0..32` (`r = %r23, j = %r24`).
fn emit_moe_down_bn4_compute_and_reduce(out: &mut String, pfx: &str, skip_label: &str) {
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    setp.eq.u32 %p_m1, %r13, 1;\n\
         \x20   mov.u32 %r20, %r1;\n\
         \x20   @!%p_m1 bra L_{pfx}_KB_GEN;\n\
         \x20   mov.u64 %rd20, s_xptr;\n\
         \x20   ld.shared.u64 %rd_x0, [%rd20];\n\
         \x20   add.u64 %rd_x0, %rd_x0, %rd_lx;\n\
         L_{pfx}_KB_M1:\n\
         \x20   setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_{pfx}_RED;\n\
         \x20   shl.b32 %r21, %r20, 6; cvt.u64.u32 %rd15, %r21;\n\
         \x20   shl.b32 %r22, %r20, 3; cvt.u64.u32 %rd16, %r22;\n\
         \x20   shl.b32 %r23, %r20, 9; cvt.u64.u32 %rd17, %r23; add.u64 %rd17, %rd_x0, %rd17;\n\
         \x20   ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd17];\n\
         \x20   cvt.rn.f16x2.f32 %xh0, %fx1, %fx0; cvt.rn.f16x2.f32 %xh1, %fx3, %fx2;"
    );
    for j in 0..4 {
        let _ = writeln!(
            out,
            "    add.u64 %rd18, %rd_w{j}, %rd15; ld.global.nc.u16 %rw16, [%rd18]; cvt.u32.u16 %rw, %rw16;\n\
             \x20   add.u64 %rd19, %rd_s{j}, %rd16; ld.global.nc.u8  %rs,   [%rd19];"
        );
        emit_unpack_nvfp4x4_noscale2(out);
        emit_f16x2_dot4_accum(out, &format!("%fa{j}"));
    }
    let _ = writeln!(
        out,
        "    add.u32 %r20, %r20, 4; bra L_{pfx}_KB_M1;\n\
         L_{pfx}_KB_GEN:\n\
         \x20   setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_{pfx}_RED;\n\
         \x20   shl.b32 %r21, %r20, 6; cvt.u64.u32 %rd15, %r21;\n\
         \x20   shl.b32 %r22, %r20, 3; cvt.u64.u32 %rd16, %r22;\n\
         \x20   shl.b32 %r23, %r20, 9; cvt.u64.u32 %rd17, %r23; add.u64 %rd17, %rd17, %rd_lx;"
    );
    for j in 0..4 {
        let _ = writeln!(
            out,
            "    add.u64 %rd18, %rd_w{j}, %rd15; ld.global.nc.u16 %rw16, [%rd18]; cvt.u32.u16 %rw, %rw16;\n\
             \x20   add.u64 %rd19, %rd_s{j}, %rd16; ld.global.nc.u8  %rs,   [%rd19];"
        );
        emit_unpack_nvfp4x4_noscale2(out);
        let _ = writeln!(out, "    mov.u64 %rd20, s_xptr;");
        for r in 0..8 {
            let fa = r * 4 + j;
            let off_xp = r * 8;
            if r > 0 {
                let _ = writeln!(
                    out,
                    "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_{pfx}_C{j}_DONE;"
                );
            }
            let _ = writeln!(
                out,
                "    ld.shared.u64 %rd19, [%rd20 + {off_xp}]; add.u64 %rd19, %rd19, %rd17;\n\
                 \x20   ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd19];\n\
                 \x20   cvt.rn.f16x2.f32 %xh0, %fx1, %fx0; cvt.rn.f16x2.f32 %xh1, %fx3, %fx2;"
            );
            emit_f16x2_dot4_accum(out, &format!("%fa{fa}"));
        }
        let _ = writeln!(out, "L_{pfx}_C{j}_DONE:");
    }
    let _ = writeln!(
        out,
        "    add.u32 %r20, %r20, 4; bra L_{pfx}_KB_GEN;\n\
         L_{pfx}_RED:\n\
         \x20   mov.u64 %rd20, s_red; setp.eq.u32 %p2, %r2, 0;"
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(
                out,
                "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_{pfx}_RED_SYNC;"
            );
        }
        for j in 0..4 {
            let fa = r * 4 + j;
            let base = fa * 4;
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %ft0, %fa{fa}, 16, 0x1f, 0xffffffff; add.rn.f32 %fa{fa}, %fa{fa}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fa{fa},  8, 0x1f, 0xffffffff; add.rn.f32 %fa{fa}, %fa{fa}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fa{fa},  4, 0x1f, 0xffffffff; add.rn.f32 %fa{fa}, %fa{fa}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fa{fa},  2, 0x1f, 0xffffffff; add.rn.f32 %fa{fa}, %fa{fa}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fa{fa},  1, 0x1f, 0xffffffff; add.rn.f32 %fa{fa}, %fa{fa}, %ft0;\n\
                 \x20   add.u32 %r22, %r1, {base}; cvt.u64.u32 %rd21, %r22; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd20, %rd21;\n\
                 \x20   @%p2 st.shared.f32 [%rd21], %fa{fa};"
            );
        }
    }
    let _ = writeln!(
        out,
        "L_{pfx}_RED_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ge.u32 %p3, %r0, 32; @%p3 bra {skip_label};\n\
         \x20   shr.u32 %r23, %r0, 2; and.b32 %r24, %r0, 3;\n\
         \x20   setp.ge.u32 %p4, %r23, %r13; @%p4 bra {skip_label};\n\
         \x20   shl.b32 %r26, %r0, 4; cvt.u64.u32 %rd22, %r26; add.u64 %rd22, %rd20, %rd22;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd22];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;\n\
         \x20   mul.rn.f32 %fx0, %fx0, %fsc2;"
    );
}

/// Build the 4 portable MoE decode kernels (raw unexpanded template).
pub fn build_raw_moe_ptx() -> String {
    let mut out = String::with_capacity(48 * 1024);
    out.push_str(
        ".version 8.0\n\
         .target sm_80\n\
         .address_size 64\n\n",
    );

    // 1. sm120_nvfp4_moe_compact_bn2_gu
    out.push_str(
        "// ============================================================================\n\
         // 1. sm120_nvfp4_moe_compact_bn2_gu (Grid: I/2, grid_y, 1; Block: 128; K%256==0)\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_moe_compact_bn2_gu(\n\
             .param .u64 p_x,\n\
             .param .u64 p_slab,\n\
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
             .shared .align 16 .u64 s_xptr[8];\n\
             .shared .align 16 .f32 s_red[128];\n\
             .reg .pred %p<8>, %p_m1;\n\
             .reg .b16  %he0, %hs<2>;\n\
             .reg .b32  %hf<4>, %xh<4>, %hp0;\n\
             .reg .u32  %r<44>, %rw, %rw_hi, %rs;\n\
             .reg .u64  %rd<32>, %rd_wg<2>, %rd_sg<2>, %rd_wu<2>, %rd_su<2>, %rd_lx, %rd_x0;\n\
             .reg .f32  %fg<16>, %fu<16>, %fx<8>, %ft0, %ft1, %fws, %fs2g, %fs2u;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_slab];\n\
             ld.param.u64 %rd2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_bucket_pairs];\n\
             ld.param.u64 %rd4, [p_bucket_cnt];\n\
             ld.param.u64 %rd5, [p_act_out];\n\
             ld.param.u64 %rd6, [p_stride];\n\
             ld.param.u32 %r27, [p_off_gw];\n\
             ld.param.u32 %r28, [p_off_gs];\n\
             ld.param.u32 %r29, [p_off_uw];\n\
             ld.param.u32 %r30, [p_off_us];\n\
             ld.param.u32 %r12, [p_H];\n\
             ld.param.u32 %r11, [p_I];\n\
             ld.param.u32 %r31, [p_max_m];\n\
             mov.u32 %r32, %ctaid.y; add.u32 %r32, %r32, 256;\n\
             cvt.u64.u32 %rd7, %r32; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;\n\
             ld.global.nc.u32 %r32, [%rd7];\n\
             setp.eq.u32 %p0, %r32, 0xffffffff; @%p0 bra L_CGU_EXIT;\n\
             cvt.u64.u32 %rd7, %r32; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;\n\
             ld.global.nc.u32 %r10, [%rd7];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_CGU_EXIT;\n\
             mul.lo.u32 %r33, %r32, 3; cvt.u64.u32 %rd7, %r33; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd2, %rd7;\n\
             ld.global.nc.f32 %fs2g, [%rd7 + 0];\n\
             ld.global.nc.f32 %fs2u, [%rd7 + 4];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 1;\n\
             shr.u32 %r14, %r12, 8; shr.u32 %r15, %r12, 1; shr.u32 %r16, %r12, 4;\n\
             shl.b32 %r17, %r2, 2; shr.u32 %r18, %r2, 1; shl.b32 %r19, %r2, 5; cvt.u64.u32 %rd_lx, %r19;\n\
             cvt.u64.u32 %rd8, %r32; mul.lo.u64 %rd8, %rd8, %rd6; add.u64 %rd8, %rd1, %rd8;\n\
             cvt.u64.u32 %rd10, %r15;\n\
             mul.wide.u32 %rd11, %r5, %r15; cvt.u64.u32 %rd12, %r17; add.u64 %rd11, %rd11, %rd12;\n\
             cvt.u64.u32 %rd13, %r27; add.u64 %rd_wg0, %rd8, %rd13; add.u64 %rd_wg0, %rd_wg0, %rd11; add.u64 %rd_wg1, %rd_wg0, %rd10;\n\
             cvt.u64.u32 %rd13, %r29; add.u64 %rd_wu0, %rd8, %rd13; add.u64 %rd_wu0, %rd_wu0, %rd11; add.u64 %rd_wu1, %rd_wu0, %rd10;\n\
             cvt.u64.u32 %rd10, %r16;\n\
             mul.wide.u32 %rd11, %r5, %r16; cvt.u64.u32 %rd12, %r18; add.u64 %rd11, %rd11, %rd12;\n\
             cvt.u64.u32 %rd13, %r28; add.u64 %rd_sg0, %rd8, %rd13; add.u64 %rd_sg0, %rd_sg0, %rd11; add.u64 %rd_sg1, %rd_sg0, %rd10;\n\
             cvt.u64.u32 %rd13, %r30; add.u64 %rd_su0, %rd8, %rd13; add.u64 %rd_su0, %rd_su0, %rd11; add.u64 %rd_su1, %rd_su0, %rd10;\n\
             mul.wide.u32 %rd26, %r32, %r31; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd3, %rd26;\n\
             mov.u32 %r6, 0;\n\
         L_CGU_T0:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_CGU_EXIT;\n\
             sub.u32 %r13, %r10, %r6; min.u32 %r13, %r13, 8;\n\
             setp.lt.u32 %p0, %r0, %r13;\n\
             @!%p0 bra L_CGU_XP_SYNC;\n\
             add.u32 %r34, %r6, %r0;\n\
             cvt.u64.u32 %rd9, %r34; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd26, %rd9;\n\
             ld.global.nc.u32 %r34, [%rd9]; shr.u32 %r34, %r34, 3;\n\
             mul.wide.u32 %rd9, %r34, %r12; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd0, %rd9;\n\
             mov.u64 %rd10, s_xptr; cvt.u64.u32 %rd11, %r0; shl.b64 %rd11, %rd11, 3; add.u64 %rd10, %rd10, %rd11;\n\
             st.shared.u64 [%rd10], %rd9;\n\
         L_CGU_XP_SYNC:\n\
             bar.sync 0;\n",
    );
    emit_moe_gu_bn2_compute_and_reduce(&mut out, "CGU", "L_CGU_NEXT_T0");
    out.push_str(
        "    add.u32 %r34, %r6, %r23;\n\
             cvt.u64.u32 %rd23, %r34; shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd26, %rd23;\n\
             ld.global.nc.u32 %r35, [%rd23];\n\
             add.u32 %r36, %r5, %r24;\n\
             mul.wide.u32 %rd23, %r35, %r11; cvt.u64.u32 %rd24, %r36; add.u64 %rd23, %rd23, %rd24;\n\
             shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd5, %rd23;\n\
             st.global.f32 [%rd23], %fx0;\n\
         L_CGU_NEXT_T0:\n\
             add.u32 %r6, %r6, 8;\n\
             setp.ge.u32 %p5, %r6, %r10; @%p5 bra L_CGU_EXIT;\n\
             bar.sync 0;\n\
             bra L_CGU_T0;\n\
         L_CGU_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    // 2. sm120_nvfp4_moe_tasks_bn2_gu
    out.push_str(
        "// ============================================================================\n\
         // 2. sm120_nvfp4_moe_tasks_bn2_gu (Grid: I/2, num_tasks, 1; Block: 128; K%256==0)\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_moe_tasks_bn2_gu(\n\
             .param .u64 p_x,\n\
             .param .u64 p_descs,\n\
             .param .u64 p_act_out,\n\
             .param .u32 p_H,\n\
             .param .u32 p_I\n\
         )\n\
         {\n\
             .shared .align 16 .u64 s_xptr[8];\n\
             .shared .align 16 .f32 s_red[128];\n\
             .reg .pred %p<8>, %p_m1;\n\
             .reg .b16  %he0, %hs<2>;\n\
             .reg .b32  %hf<4>, %xh<4>, %hp0;\n\
             .reg .u32  %r<44>, %rw, %rw_hi, %rs;\n\
             .reg .u64  %rd<32>, %rd_wg<2>, %rd_sg<2>, %rd_wu<2>, %rd_su<2>, %rd_lx, %rd_x0;\n\
             .reg .f32  %fg<16>, %fu<16>, %fx<8>, %ft0, %ft1, %fws, %fs2g, %fs2u;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_descs];\n\
             ld.param.u64 %rd5, [p_act_out];\n\
             ld.param.u32 %r12, [p_H];\n\
             ld.param.u32 %r11, [p_I];\n\
             mov.u32 %r27, %ctaid.y;\n\
             mul.wide.u32 %rd26, %r27, 144; add.u64 %rd26, %rd1, %rd26;\n\
             ld.global.nc.u32 %r13, [%rd26 + 60];\n\
             setp.eq.u32 %p0, %r13, 0; @%p0 bra L_TGU_EXIT;\n\
             ld.global.nc.u32 %r6,  [%rd26 + 64];\n\
             ld.global.nc.u64 %rd2, [%rd26 +  0];\n\
             ld.global.nc.u64 %rd3, [%rd26 +  8];\n\
             ld.global.nc.u64 %rd4, [%rd26 + 16];\n\
             ld.global.nc.u64 %rd6, [%rd26 + 24];\n\
             ld.global.nc.f32 %fs2g, [%rd26 + 48];\n\
             ld.global.nc.f32 %fs2u, [%rd26 + 52];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 1;\n\
             shr.u32 %r14, %r12, 8; shr.u32 %r15, %r12, 1; shr.u32 %r16, %r12, 4;\n\
             shl.b32 %r17, %r2, 2; shr.u32 %r18, %r2, 1; shl.b32 %r19, %r2, 5; cvt.u64.u32 %rd_lx, %r19;\n\
             cvt.u64.u32 %rd10, %r15;\n\
             mul.wide.u32 %rd11, %r5, %r15; cvt.u64.u32 %rd12, %r17; add.u64 %rd11, %rd11, %rd12;\n\
             add.u64 %rd_wg0, %rd2, %rd11; add.u64 %rd_wg1, %rd_wg0, %rd10;\n\
             add.u64 %rd_wu0, %rd4, %rd11; add.u64 %rd_wu1, %rd_wu0, %rd10;\n\
             cvt.u64.u32 %rd10, %r16;\n\
             mul.wide.u32 %rd11, %r5, %r16; cvt.u64.u32 %rd12, %r18; add.u64 %rd11, %rd11, %rd12;\n\
             add.u64 %rd_sg0, %rd3, %rd11; add.u64 %rd_sg1, %rd_sg0, %rd10;\n\
             add.u64 %rd_su0, %rd6, %rd11; add.u64 %rd_su1, %rd_su0, %rd10;\n\
             setp.lt.u32 %p0, %r0, %r13;\n\
             @!%p0 bra L_TGU_XP_SYNC;\n\
             shl.b32 %r34, %r0, 2; add.u32 %r34, %r34, 72;\n\
             cvt.u64.u32 %rd9, %r34; add.u64 %rd9, %rd26, %rd9;\n\
             ld.global.nc.u32 %r34, [%rd9];\n\
             mul.wide.u32 %rd9, %r34, %r12; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd0, %rd9;\n\
             mov.u64 %rd10, s_xptr; cvt.u64.u32 %rd11, %r0; shl.b64 %rd11, %rd11, 3; add.u64 %rd10, %rd10, %rd11;\n\
             st.shared.u64 [%rd10], %rd9;\n\
         L_TGU_XP_SYNC:\n\
             bar.sync 0;\n",
    );
    emit_moe_gu_bn2_compute_and_reduce(&mut out, "TGU", "L_TGU_EXIT");
    out.push_str(
        "    add.u32 %r35, %r6, %r23;\n\
             add.u32 %r36, %r5, %r24;\n\
             mul.wide.u32 %rd23, %r35, %r11; cvt.u64.u32 %rd24, %r36; add.u64 %rd23, %rd23, %rd24;\n\
             shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd5, %rd23;\n\
             st.global.f32 [%rd23], %fx0;\n\
         L_TGU_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    // 3. sm120_nvfp4_moe_compact_bn4_down
    out.push_str(
        "// ============================================================================\n\
         // 3. sm120_nvfp4_moe_compact_bn4_down (Grid: H/4, grid_y, 1; Block: 128; K%128==0)\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_moe_compact_bn4_down(\n\
             .param .u64 p_act_in,\n\
             .param .u64 p_slab,\n\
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
             .shared .align 16 .u64 s_xptr[8];\n\
             .shared .align 16 .f32 s_red[128];\n\
             .reg .pred %p<8>, %p_m1;\n\
             .reg .b16  %he0, %hs<2>, %rw16;\n\
             .reg .b32  %hf<2>, %xh<2>, %hp0;\n\
             .reg .u32  %r<44>, %rw, %rs;\n\
             .reg .u64  %rd<32>, %rd_w<4>, %rd_s<4>, %rd_lx, %rd_x0;\n\
             .reg .f32  %fa<32>, %fx<4>, %ft0, %ft1, %fws, %fsc2, %fw;\n\
             ld.param.u64 %rd0, [p_act_in];\n\
             ld.param.u64 %rd1, [p_slab];\n\
             ld.param.u64 %rd2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_bucket_pairs];\n\
             ld.param.u64 %rd4, [p_bucket_wts];\n\
             ld.param.u64 %rd7, [p_bucket_cnt];\n\
             ld.param.u64 %rd5, [p_tmp_out];\n\
             ld.param.u64 %rd6, [p_stride];\n\
             ld.param.u32 %r27, [p_off_dw];\n\
             ld.param.u32 %r28, [p_off_ds];\n\
             ld.param.u32 %r11, [p_H];\n\
             ld.param.u32 %r12, [p_I];\n\
             ld.param.u32 %r31, [p_max_m];\n\
             mov.u32 %r32, %ctaid.y; add.u32 %r32, %r32, 256;\n\
             cvt.u64.u32 %rd8, %r32; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd7, %rd8;\n\
             ld.global.nc.u32 %r32, [%rd8];\n\
             setp.eq.u32 %p0, %r32, 0xffffffff; @%p0 bra L_CDN_EXIT;\n\
             cvt.u64.u32 %rd8, %r32; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd7, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_CDN_EXIT;\n\
             mul.lo.u32 %r33, %r32, 3; add.u32 %r33, %r33, 2;\n\
             cvt.u64.u32 %rd8, %r33; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;\n\
             ld.global.nc.f32 %fsc2, [%rd8];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 2;\n\
             shr.u32 %r14, %r12, 7; shr.u32 %r15, %r12, 1; shr.u32 %r16, %r12, 4;\n\
             shl.b32 %r17, %r2, 1; shr.u32 %r18, %r2, 2; shl.b32 %r19, %r2, 4; cvt.u64.u32 %rd_lx, %r19;\n\
             cvt.u64.u32 %rd8, %r32; mul.lo.u64 %rd8, %rd8, %rd6; add.u64 %rd8, %rd1, %rd8;\n\
             cvt.u64.u32 %rd10, %r15;\n\
             mul.wide.u32 %rd11, %r5, %r15; cvt.u64.u32 %rd12, %r17; add.u64 %rd11, %rd11, %rd12;\n\
             cvt.u64.u32 %rd13, %r27; add.u64 %rd_w0, %rd8, %rd13; add.u64 %rd_w0, %rd_w0, %rd11;\n\
             add.u64 %rd_w1, %rd_w0, %rd10; add.u64 %rd_w2, %rd_w1, %rd10; add.u64 %rd_w3, %rd_w2, %rd10;\n\
             cvt.u64.u32 %rd10, %r16;\n\
             mul.wide.u32 %rd11, %r5, %r16; cvt.u64.u32 %rd12, %r18; add.u64 %rd11, %rd11, %rd12;\n\
             cvt.u64.u32 %rd13, %r28; add.u64 %rd_s0, %rd8, %rd13; add.u64 %rd_s0, %rd_s0, %rd11;\n\
             add.u64 %rd_s1, %rd_s0, %rd10; add.u64 %rd_s2, %rd_s1, %rd10; add.u64 %rd_s3, %rd_s2, %rd10;\n\
             mul.wide.u32 %rd14, %r32, %r31; shl.b64 %rd14, %rd14, 2;\n\
             add.u64 %rd26, %rd3, %rd14;\n\
             add.u64 %rd27, %rd4, %rd14;\n\
             mov.u32 %r6, 0;\n\
         L_CDN_T0:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_CDN_EXIT;\n\
             sub.u32 %r13, %r10, %r6; min.u32 %r13, %r13, 8;\n\
             setp.lt.u32 %p0, %r0, %r13;\n\
             @!%p0 bra L_CDN_XP_SYNC;\n\
             add.u32 %r34, %r6, %r0;\n\
             cvt.u64.u32 %rd9, %r34; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd26, %rd9;\n\
             ld.global.nc.u32 %r34, [%rd9];\n\
             mul.wide.u32 %rd9, %r34, %r12; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd0, %rd9;\n\
             mov.u64 %rd10, s_xptr; cvt.u64.u32 %rd11, %r0; shl.b64 %rd11, %rd11, 3; add.u64 %rd10, %rd10, %rd11;\n\
             st.shared.u64 [%rd10], %rd9;\n\
         L_CDN_XP_SYNC:\n\
             bar.sync 0;\n",
    );
    emit_moe_down_bn4_compute_and_reduce(&mut out, "CDN", "L_CDN_NEXT_T0");
    out.push_str(
        "    add.u32 %r34, %r6, %r23;\n\
             cvt.u64.u32 %rd23, %r34; shl.b64 %rd23, %rd23, 2;\n\
             add.u64 %rd24, %rd26, %rd23; ld.global.nc.u32 %r35, [%rd24];\n\
             add.u64 %rd24, %rd27, %rd23; ld.global.nc.f32 %fw,  [%rd24];\n\
             mul.rn.f32 %fx0, %fx0, %fw;\n\
             add.u32 %r36, %r5, %r24;\n\
             mul.wide.u32 %rd23, %r35, %r11; cvt.u64.u32 %rd24, %r36; add.u64 %rd23, %rd23, %rd24;\n\
             shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd5, %rd23;\n\
             st.global.f32 [%rd23], %fx0;\n\
         L_CDN_NEXT_T0:\n\
             add.u32 %r6, %r6, 8;\n\
             setp.ge.u32 %p5, %r6, %r10; @%p5 bra L_CDN_EXIT;\n\
             bar.sync 0;\n\
             bra L_CDN_T0;\n\
         L_CDN_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    // 4. sm120_nvfp4_moe_tasks_bn4_down
    out.push_str(
        "// ============================================================================\n\
         // 4. sm120_nvfp4_moe_tasks_bn4_down (Grid: H/4, num_tasks, 1; Block: 128; K%128==0)\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_moe_tasks_bn4_down(\n\
             .param .u64 p_act_in,\n\
             .param .u64 p_descs,\n\
             .param .u64 p_y_out,\n\
             .param .u32 p_H,\n\
             .param .u32 p_I\n\
         )\n\
         {\n\
             .shared .align 16 .u64 s_xptr[8];\n\
             .shared .align 16 .f32 s_red[128];\n\
             .reg .pred %p<8>, %p_m1;\n\
             .reg .b16  %he0, %hs<2>, %rw16;\n\
             .reg .b32  %hf<2>, %xh<2>, %hp0;\n\
             .reg .u32  %r<44>, %rw, %rs;\n\
             .reg .u64  %rd<32>, %rd_w<4>, %rd_s<4>, %rd_lx, %rd_x0;\n\
             .reg .f32  %fa<32>, %fx<4>, %ft0, %ft1, %fws, %fsc2, %fw;\n\
             ld.param.u64 %rd0, [p_act_in];\n\
             ld.param.u64 %rd1, [p_descs];\n\
             ld.param.u64 %rd5, [p_y_out];\n\
             ld.param.u32 %r11, [p_H];\n\
             ld.param.u32 %r12, [p_I];\n\
             mov.u32 %r27, %ctaid.y;\n\
             mul.wide.u32 %rd26, %r27, 144; add.u64 %rd26, %rd1, %rd26;\n\
             ld.global.nc.u32 %r13, [%rd26 + 60];\n\
             setp.eq.u32 %p0, %r13, 0; @%p0 bra L_TDN_EXIT;\n\
             ld.global.nc.u32 %r6,  [%rd26 + 64];\n\
             ld.global.nc.u32 %r29, [%rd26 + 68];\n\
             ld.global.nc.u64 %rd2, [%rd26 + 32];\n\
             ld.global.nc.u64 %rd3, [%rd26 + 40];\n\
             ld.global.nc.f32 %fsc2, [%rd26 + 56];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 2;\n\
             shr.u32 %r14, %r12, 7; shr.u32 %r15, %r12, 1; shr.u32 %r16, %r12, 4;\n\
             shl.b32 %r17, %r2, 1; shr.u32 %r18, %r2, 2; shl.b32 %r19, %r2, 4; cvt.u64.u32 %rd_lx, %r19;\n\
             cvt.u64.u32 %rd10, %r15;\n\
             mul.wide.u32 %rd11, %r5, %r15; cvt.u64.u32 %rd12, %r17; add.u64 %rd11, %rd11, %rd12;\n\
             add.u64 %rd_w0, %rd2, %rd11;\n\
             add.u64 %rd_w1, %rd_w0, %rd10; add.u64 %rd_w2, %rd_w1, %rd10; add.u64 %rd_w3, %rd_w2, %rd10;\n\
             cvt.u64.u32 %rd10, %r16;\n\
             mul.wide.u32 %rd11, %r5, %r16; cvt.u64.u32 %rd12, %r18; add.u64 %rd11, %rd11, %rd12;\n\
             add.u64 %rd_s0, %rd3, %rd11;\n\
             add.u64 %rd_s1, %rd_s0, %rd10; add.u64 %rd_s2, %rd_s1, %rd10; add.u64 %rd_s3, %rd_s2, %rd10;\n\
             setp.lt.u32 %p0, %r0, %r13;\n\
             @!%p0 bra L_TDN_XP_SYNC;\n\
             add.u32 %r34, %r6, %r0;\n\
             mul.wide.u32 %rd9, %r34, %r12; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd0, %rd9;\n\
             mov.u64 %rd10, s_xptr; cvt.u64.u32 %rd11, %r0; shl.b64 %rd11, %rd11, 3; add.u64 %rd10, %rd10, %rd11;\n\
             st.shared.u64 [%rd10], %rd9;\n\
         L_TDN_XP_SYNC:\n\
             bar.sync 0;\n",
    );
    emit_moe_down_bn4_compute_and_reduce(&mut out, "TDN", "L_TDN_EXIT");
    out.push_str(
        "    shl.b32 %r34, %r23, 2;\n\
             add.u32 %r35, %r34, 72;  cvt.u64.u32 %rd23, %r35; add.u64 %rd23, %rd26, %rd23; ld.global.nc.u32 %r36, [%rd23];\n\
             add.u32 %r35, %r34, 104; cvt.u64.u32 %rd23, %r35; add.u64 %rd23, %rd26, %rd23; ld.global.nc.f32 %fw,  [%rd23];\n\
             setp.gt.u32 %p5, %r29, 0;\n\
             @!%p5 bra L_TDN_ROW_OK;\n\
             add.u32 %r35, %r23, 136; cvt.u64.u32 %rd23, %r35; add.u64 %rd23, %rd26, %rd23; ld.global.nc.u8 %r37, [%rd23];\n\
             mul.lo.u32 %r36, %r36, %r29; add.u32 %r36, %r36, %r37;\n\
         L_TDN_ROW_OK:\n\
             mul.rn.f32 %fx0, %fx0, %fw;\n\
             add.u32 %r37, %r5, %r24;\n\
             mul.wide.u32 %rd23, %r36, %r11; cvt.u64.u32 %rd24, %r37; add.u64 %rd23, %rd23, %rd24;\n\
             shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd5, %rd23;\n\
             st.global.f32 [%rd23], %fx0;\n\
         L_TDN_EXIT:\n\
             ret;\n\
         }\n",
    );

    out
}

/// Emit branchless FP32 -> 4-bit signed E2M1 nibble quantization (`val_reg` -> `out_u32_reg`).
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

/// Build native Blackwell PTX 8.7 (`sm_120a`/`sm_121a`) prefill kernels:
/// 5. `sm120_quant_f32_to_nvfp4_g16`
/// 6. `sm120_mxf4_prefill_64x64_f32`
/// 7. `sm120_mxf4_swiglu_gu_64x64_f32`
fn build_sm120_mxf4_prefill_ptx() -> String {
    let mut out = String::with_capacity(32 * 1024);

    // 5. sm120_quant_f32_to_nvfp4_g16
    out.push_str(
        "\n// ============================================================================\n\
         // 5. sm120_quant_f32_to_nvfp4_g16 (Grid: ceil(M*(K/16)/32), 1, 1; Block: 128)\n\
         // ============================================================================\n\
         .visible .entry sm120_quant_f32_to_nvfp4_g16(\n\
             .param .u64 p_x,\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u32 p_total_groups\n\
         )\n\
         {\n\
             .reg .pred %p_ok, %p_s0, %p_nz, %pq;\n\
             .reg .b16  %he0, %hs0, %hs1, %hu_out;\n\
             .reg .b32  %hf0;\n\
             .reg .u32  %r<16>, %q<4>, %rsb;\n\
             .reg .u64  %rd<8>;\n\
             .reg .f32  %f<4>, %fmax, %ft, %fa, %fsc, %fsq, %finv, %fzero;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_xq];\n\
             ld.param.u64 %rd2, [p_xs];\n\
             ld.param.u32 %r10, [p_total_groups];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 2;\n\
             and.b32 %r2, %r0, 3;\n\
             mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 5; add.u32 %r4, %r3, %r1;\n\
             setp.lt.u32 %p_ok, %r4, %r10;\n\
             setp.eq.u32 %p_s0, %r2, 0;\n\
             mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;\n\
             shl.b32 %r5, %r4, 4; shl.b32 %r6, %r2, 2; add.u32 %r5, %r5, %r6;\n\
             cvt.u64.u32 %rd3, %r5; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd0, %rd3;\n\
             @%p_ok ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd3];\n\
             abs.f32 %fmax, %f0;\n\
             abs.f32 %ft, %f1; max.f32 %fmax, %fmax, %ft;\n\
             abs.f32 %ft, %f2; max.f32 %fmax, %fmax, %ft;\n\
             abs.f32 %ft, %f3; max.f32 %fmax, %fmax, %ft;\n\
             shfl.sync.bfly.b32 %ft, %fmax, 2, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
             shfl.sync.bfly.b32 %ft, %fmax, 1, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
             mul.rn.f32 %fsc, %fmax, 0f3E2AAAAB;\n\
             mov.f32 %fzero, 0.0;\n\
             cvt.rn.satfinite.e4m3x2.f32 %he0, %fzero, %fsc;\n\
             cvt.rn.f16x2.e4m3x2 %hf0, %he0;\n\
             mov.b32 {%hs0, %hs1}, %hf0;\n\
             cvt.f32.f16 %fsq, %hs0;\n\
             setp.gt.f32 %p_nz, %fsq, 0.0;\n\
             mov.f32 %finv, 0.0;\n\
             @%p_nz rcp.rn.f32 %finv, %fsq;\n\
             mul.rn.f32 %f0, %f0, %finv;\n\
             mul.rn.f32 %f1, %f1, %finv;\n\
             mul.rn.f32 %f2, %f2, %finv;\n\
             mul.rn.f32 %f3, %f3, %finv;\n",
    );
    emit_quant_e2m1_nibble(&mut out, "%f0", "%q0");
    emit_quant_e2m1_nibble(&mut out, "%f1", "%q1");
    emit_quant_e2m1_nibble(&mut out, "%f2", "%q2");
    emit_quant_e2m1_nibble(&mut out, "%f3", "%q3");
    out.push_str(
        "    shl.b32 %q1, %q1, 4; or.b32 %q0, %q0, %q1;\n\
             shl.b32 %q2, %q2, 8; shl.b32 %q3, %q3, 12; or.b32 %q2, %q2, %q3;\n\
             or.b32 %q0, %q0, %q2;\n\
             cvt.u16.u32 %hu_out, %q0;\n\
             @!%p_ok bra L_Q4_EXIT;\n\
             cvt.u64.u32 %rd4, %r4; add.u64 %rd5, %rd2, %rd4;\n\
             cvt.u32.u16 %r7, %he0;\n\
             @%p_s0 st.global.u8 [%rd5], %r7;\n\
             shl.b64 %rd4, %rd4, 3; shl.b32 %r8, %r2, 1; cvt.u64.u32 %rd6, %r8;\n\
             add.u64 %rd4, %rd4, %rd6; add.u64 %rd4, %rd1, %rd4;\n\
             st.global.u16 [%rd4], %hu_out;\n\
         L_Q4_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    // 6. sm120_mxf4_prefill_64x64_f32
    out.push_str(
        "// ============================================================================\n\
         // 6. sm120_mxf4_prefill_64x64_f32 (Grid: ceil(N/64), ceil(M/64), 1; Block: 128)\n\
         //    4.5 KB SMEM, 8 native mxf4nvf4.m16n8k64 MMAs per warp per K=64 step.\n\
         // ============================================================================\n\
         .visible .entry sm120_mxf4_prefill_64x64_f32(\n\
             .param .u64 p_xb,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_w,\n\
             .param .u64 p_ws,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_out,\n\
             .param .u64 p_accum_scale,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_w[2048];\n\
             .shared .align 16 .b8  s_x[2048];\n\
             .shared .align 16 .u32 s_ws[64];\n\
             .shared .align 16 .u32 s_xs[64];\n\
             .reg .pred %p<12>, %p_lw, %p_lx, %p_lws, %p_lxs, %p_t0, %p_acc;\n\
             .reg .b32  %a<4>, %b<8>, %sfa, %sfb<4>;\n\
             .reg .u32  %r<36>, %v<4>;\n\
             .reg .u64  %rd<28>;\n\
             .reg .f32  %c<32>, %fsc2, %fa_sc, %f_old;\n\
             ld.param.u64 %rd0, [p_xb];\n\
             ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd2, [p_w];\n\
             ld.param.u64 %rd3, [p_ws];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd4, [p_out];\n\
             ld.param.u64 %rd5, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_N];\n\
             ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2;\n\
             and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_t0, %r4, 0;\n\
             setp.ne.u64 %p_acc, %rd5, 0;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;\n\
             shr.u32 %r7, %r1, 1; shl.b32 %r7, %r7, 5;\n\
             and.b32 %r8, %r1, 1; shl.b32 %r8, %r8, 5;\n\
             shr.u32 %r13, %r12, 1;\n\
             shr.u32 %r14, %r12, 4;\n\
             shr.u32 %r15, %r12, 6;\n\
             // Cooperative global-to-SMEM load pointers\n\
             shr.u32 %r16, %r0, 1; and.b32 %r17, %r0, 1; shl.b32 %r17, %r17, 4;\n\
             add.u32 %r18, %r5, %r16; setp.lt.u32 %p_lw, %r18, %r11;\n\
             mul.wide.u32 %rd6, %r18, %r13; cvt.u64.u32 %rd8, %r17; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             add.u32 %r19, %r6, %r16; setp.lt.u32 %p_lx, %r19, %r10;\n\
             mul.wide.u32 %rd7, %r19, %r13; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd0, %rd7;\n\
             setp.lt.u32 %p0, %r0, 64;\n\
             add.u32 %r20, %r5, %r0; setp.lt.u32 %p1, %r20, %r11; and.pred %p_lws, %p0, %p1;\n\
             mul.wide.u32 %rd9, %r20, %r14; add.u64 %rd9, %rd3, %rd9;\n\
             add.u32 %r21, %r6, %r0; setp.lt.u32 %p2, %r21, %r10; and.pred %p_lxs, %p0, %p2;\n\
             mul.wide.u32 %rd10, %r21, %r14; add.u64 %rd10, %rd1, %rd10;\n\
             mov.u64 %rd11, s_w;  shl.b32 %r22, %r0, 4; cvt.u64.u32 %rd12, %r22; add.u64 %rd13, %rd11, %rd12;\n\
             mov.u64 %rd14, s_x;  add.u64 %rd15, %rd14, %rd12;\n\
             mov.u64 %rd16, s_ws; shl.b32 %r23, %r0, 2; cvt.u64.u32 %rd17, %r23; add.u64 %rd18, %rd16, %rd17;\n\
             mov.u64 %rd19, s_xs; add.u64 %rd20, %rd19, %rd17;\n\
             // SMEM read base offsets for this lane\n\
             add.u32 %r24, %r8, %r3; shl.b32 %r25, %r24, 5; shl.b32 %r26, %r4, 2; add.u32 %r25, %r25, %r26;\n\
             cvt.u64.u32 %rd21, %r25; add.u64 %rd21, %rd14, %rd21;\n\
             shl.b32 %r27, %r24, 2; cvt.u64.u32 %rd22, %r27; add.u64 %rd22, %rd19, %rd22;\n\
             add.u32 %r28, %r7, %r3; shl.b32 %r29, %r28, 5; add.u32 %r29, %r29, %r26;\n\
             cvt.u64.u32 %rd23, %r29; add.u64 %rd23, %rd11, %rd23;\n\
             add.u32 %r30, %r28, 8; selp.u32 %r31, %r28, %r30, %p_t0;\n\
             shl.b32 %r31, %r31, 2; cvt.u64.u32 %rd24, %r31; add.u64 %rd24, %rd16, %rd24;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %c{i}, 0.0;");
    }
    out.push_str(
        "    mov.u32 %r32, 0;\n\
         L_MP_KB:\n\
             setp.ge.u32 %p0, %r32, %r15; @%p0 bra L_MP_EPI;\n\
             shl.b32 %r33, %r32, 5; cvt.u64.u32 %rd25, %r33;\n\
             shl.b32 %r34, %r32, 2; cvt.u64.u32 %rd26, %r34;\n\
             mov.u32 %v0, 0; mov.u32 %v1, 0; mov.u32 %v2, 0; mov.u32 %v3, 0;\n\
             add.u64 %rd27, %rd6, %rd25; @%p_lw ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd27];\n\
             st.shared.v4.u32 [%rd13], {%v0, %v1, %v2, %v3};\n\
             mov.u32 %v0, 0; mov.u32 %v1, 0; mov.u32 %v2, 0; mov.u32 %v3, 0;\n\
             add.u64 %rd27, %rd7, %rd25; @%p_lx ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd27];\n\
             st.shared.v4.u32 [%rd15], {%v0, %v1, %v2, %v3};\n\
             setp.lt.u32 %p0, %r0, 64;\n\
             @!%p0 bra L_MP_SYNC;\n\
             mov.u32 %v0, 0; add.u64 %rd27, %rd9,  %rd26; @%p_lws ld.global.nc.u32 %v0, [%rd27]; st.shared.u32 [%rd18], %v0;\n\
             mov.u32 %v1, 0; add.u64 %rd27, %rd10, %rd26; @%p_lxs ld.global.nc.u32 %v1, [%rd27]; st.shared.u32 [%rd20], %v1;\n\
         L_MP_SYNC:\n\
             bar.sync 0;\n",
    );
    // Load 4 B slices (X) from SMEM once into %b0..%b7 and %sfb0..%sfb3
    for bm in 0..4usize {
        let off_b = bm * 256;
        let off_s = bm * 32;
        let b0 = bm * 2;
        let b1 = b0 + 1;
        let _ = writeln!(
            out,
            "    ld.shared.b32 %b{b0}, [%rd21 + {}]; ld.shared.b32 %b{b1}, [%rd21 + {}];\n\
             \x20   ld.shared.b32 %sfb{bm}, [%rd22 + {off_s}];",
            off_b,
            off_b + 16
        );
    }
    // 2 A slices (an=0..2) x 4 B slices (bm=0..4) = 8 mxf4nvf4 MMAs
    for an in 0..2usize {
        let off_a0 = an * 512;
        let off_a1 = off_a0 + 256;
        let off_sa = an * 64;
        let _ = writeln!(
            out,
            "    ld.shared.b32 %a0, [%rd23 + {}]; ld.shared.b32 %a2, [%rd23 + {}];\n\
             \x20   ld.shared.b32 %a1, [%rd23 + {}]; ld.shared.b32 %a3, [%rd23 + {}];\n\
             \x20   ld.shared.b32 %sfa, [%rd24 + {off_sa}];",
            off_a0,
            off_a0 + 16,
            off_a1,
            off_a1 + 16
        );
        for bm in 0..4usize {
            let c = (an * 4 + bm) * 4;
            let b0 = bm * 2;
            let b1 = b0 + 1;
            let _ = writeln!(
                out,
                "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{}, %c{}, %c{}, %c{}}}, {{%a0, %a1, %a2, %a3}}, {{%b{b0}, %b{b1}}}, {{%c{}, %c{}, %c{}, %c{}}}, %sfa, {{0, 0}}, %sfb{bm}, {{0, 0}};",
                c, c + 1, c + 2, c + 3, c, c + 1, c + 2, c + 3
            );
        }
    }
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r32, %r32, 1;\n\
             bra L_MP_KB;\n\
         L_MP_EPI:\n",
    );
    // Store all 8 (an, bm) 16x8 output tiles with optional d_accum_scale
    for an in 0..2usize {
        let n_off = an * 16;
        let _ = writeln!(
            out,
            "    add.u32 %r28, %r5, %r7; add.u32 %r28, %r28, %r3; add.u32 %r28, %r28, {n_off};\n\
             \x20   add.u32 %r29, %r28, 8;\n\
             \x20   setp.lt.u32 %p4, %r28, %r11;\n\
             \x20   setp.lt.u32 %p5, %r29, %r11;"
        );
        for bm in 0..4usize {
            let c = (an * 4 + bm) * 4;
            let m_off = bm * 8;
            let lbl = format!("MP_E_{an}_{bm}");
            let _ = writeln!(
                out,
                "    mul.rn.f32 %c{c0}, %c{c0}, %fsc2; mul.rn.f32 %c{c1}, %c{c1}, %fsc2;\n\
                 \x20   mul.rn.f32 %c{c2}, %c{c2}, %fsc2; mul.rn.f32 %c{c3}, %c{c3}, %fsc2;\n\
                 \x20   shl.b32 %r30, %r4, 1; add.u32 %r30, %r30, %r6; add.u32 %r30, %r30, %r8; add.u32 %r30, %r30, {m_off};\n\
                 \x20   setp.lt.u32 %p6, %r30, %r10;\n\
                 \x20   @!%p6 bra L_{lbl}_R1;\n\
                 \x20   mul.wide.u32 %rd25, %r30, %r11; cvt.u64.u32 %rd26, %r28; add.u64 %rd25, %rd25, %rd26;\n\
                 \x20   shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;\n\
                 \x20   @!%p_acc bra L_{lbl}_S0;\n\
                 \x20   cvt.u64.u32 %rd27, %r30; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd5, %rd27; ld.global.nc.f32 %fa_sc, [%rd27];\n\
                 \x20   @%p4 ld.global.f32 %f_old, [%rd25 +  0]; @%p4 fma.rn.f32 %c{c0}, %c{c0}, %fa_sc, %f_old;\n\
                 \x20   @%p5 ld.global.f32 %f_old, [%rd25 + 32]; @%p5 fma.rn.f32 %c{c2}, %c{c2}, %fa_sc, %f_old;\n\
                 L_{lbl}_S0:\n\
                 \x20   @%p4 st.global.f32 [%rd25 +  0], %c{c0};\n\
                 \x20   @%p5 st.global.f32 [%rd25 + 32], %c{c2};\n\
                 L_{lbl}_R1:\n\
                 \x20   add.u32 %r30, %r30, 1;\n\
                 \x20   setp.lt.u32 %p7, %r30, %r10;\n\
                 \x20   @!%p7 bra L_{lbl}_DN;\n\
                 \x20   mul.wide.u32 %rd25, %r30, %r11; cvt.u64.u32 %rd26, %r28; add.u64 %rd25, %rd25, %rd26;\n\
                 \x20   shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;\n\
                 \x20   @!%p_acc bra L_{lbl}_S1;\n\
                 \x20   cvt.u64.u32 %rd27, %r30; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd5, %rd27; ld.global.nc.f32 %fa_sc, [%rd27];\n\
                 \x20   @%p4 ld.global.f32 %f_old, [%rd25 +  0]; @%p4 fma.rn.f32 %c{c1}, %c{c1}, %fa_sc, %f_old;\n\
                 \x20   @%p5 ld.global.f32 %f_old, [%rd25 + 32]; @%p5 fma.rn.f32 %c{c3}, %c{c3}, %fa_sc, %f_old;\n\
                 L_{lbl}_S1:\n\
                 \x20   @%p4 st.global.f32 [%rd25 +  0], %c{c1};\n\
                 \x20   @%p5 st.global.f32 [%rd25 + 32], %c{c3};\n\
                 L_{lbl}_DN:",
                c0 = c,
                c1 = c + 1,
                c2 = c + 2,
                c3 = c + 3
            );
        }
    }
    out.push_str("    ret;\n}\n\n");

    // 7. sm120_mxf4_swiglu_gu_64x64_f32 (32N x 64M fused Gate+Up+SwiGLU, 4.5 KB SMEM!)
    out.push_str(
        "// ============================================================================\n\
         // 7. sm120_mxf4_swiglu_gu_64x64_f32 (Grid: ceil(I/32), ceil(M/64), 1; Block: 128)\n\
         //    4.5 KB SMEM, loads quantized X once, fuses Gate + Up + SwiGLU in registers!\n\
         // ============================================================================\n\
         .visible .entry sm120_mxf4_swiglu_gu_64x64_f32(\n\
             .param .u64 p_xb,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_wg,\n\
             .param .u64 p_wgs,\n\
             .param .f32 p_s2g,\n\
             .param .u64 p_wu,\n\
             .param .u64 p_wus,\n\
             .param .f32 p_s2u,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_I,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_x[2048];\n\
             .shared .align 16 .b8  s_wg[1024];\n\
             .shared .align 16 .b8  s_wu[1024];\n\
             .shared .align 16 .u32 s_xs[64];\n\
             .shared .align 16 .u32 s_wgs[32];\n\
             .shared .align 16 .u32 s_wus[32];\n\
             .reg .pred %p<12>, %p_lx, %p_lxs, %p_lw, %p_lws, %p_is_u, %p_t0;\n\
             .reg .b32  %a<4>, %b<8>, %sfa, %sfb<4>;\n\
             .reg .u32  %r<36>, %v<4>;\n\
             .reg .u64  %rd<30>;\n\
             .reg .f32  %cg<16>, %cu<16>, %fs2g, %fs2u, %ft;\n\
             ld.param.u64 %rd0, [p_xb];\n\
             ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd2, [p_wg];\n\
             ld.param.u64 %rd3, [p_wgs];\n\
             ld.param.f32 %fs2g, [p_s2g];\n\
             ld.param.u64 %rd4, [p_wu];\n\
             ld.param.u64 %rd5, [p_wus];\n\
             ld.param.f32 %fs2u, [p_s2u];\n\
             ld.param.u64 %rd6, [p_out];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_I];\n\
             ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2;\n\
             and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_t0, %r4, 0;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 5;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;\n\
             shr.u32 %r7, %r1, 1; shl.b32 %r7, %r7, 4;\n\
             and.b32 %r8, %r1, 1; shl.b32 %r8, %r8, 5;\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r14, %r12, 4; shr.u32 %r15, %r12, 6;\n\
             // X load (all 128 threads -> 64 rows x 2 halves)\n\
             shr.u32 %r16, %r0, 1; and.b32 %r17, %r0, 1; shl.b32 %r17, %r17, 4;\n\
             add.u32 %r19, %r6, %r16; setp.lt.u32 %p_lx, %r19, %r10;\n\
             mul.wide.u32 %rd7, %r19, %r13; cvt.u64.u32 %rd8, %r17; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd0, %rd7;\n\
             setp.lt.u32 %p0, %r0, 64;\n\
             add.u32 %r21, %r6, %r0; setp.lt.u32 %p1, %r21, %r10; and.pred %p_lxs, %p0, %p1;\n\
             mul.wide.u32 %rd9, %r21, %r14; add.u64 %rd9, %rd1, %rd9;\n\
             // WG (tid 0..63) and WU (tid 64..127) load simultaneously!\n\
             setp.ge.u32 %p_is_u, %r0, 64;\n\
             and.b32 %r20, %r0, 63;\n\
             shr.u32 %r22, %r20, 1; and.b32 %r23, %r20, 1; shl.b32 %r23, %r23, 4;\n\
             add.u32 %r18, %r5, %r22; setp.lt.u32 %p_lw, %r18, %r11;\n\
             selp.u64 %rd10, %rd4, %rd2, %p_is_u;\n\
             mul.wide.u32 %rd11, %r18, %r13; cvt.u64.u32 %rd12, %r23; add.u64 %rd11, %rd11, %rd12; add.u64 %rd10, %rd10, %rd11;\n\
             setp.lt.u32 %p2, %r20, 32;\n\
             add.u32 %r24, %r5, %r20; setp.lt.u32 %p3, %r24, %r11; and.pred %p_lws, %p2, %p3;\n\
             selp.u64 %rd11, %rd5, %rd3, %p_is_u;\n\
             mul.wide.u32 %rd12, %r24, %r14; add.u64 %rd11, %rd11, %rd12;\n\
             // SMEM store pointers\n\
             mov.u64 %rd13, s_x;  shl.b32 %r25, %r0, 4; cvt.u64.u32 %rd14, %r25; add.u64 %rd14, %rd13, %rd14;\n\
             mov.u64 %rd15, s_xs; shl.b32 %r25, %r0, 2; cvt.u64.u32 %rd16, %r25; add.u64 %rd16, %rd15, %rd16;\n\
             mov.u64 %rd17, s_wg; mov.u64 %rd18, s_wu; selp.u64 %rd19, %rd18, %rd17, %p_is_u;\n\
             shl.b32 %r25, %r20, 4; cvt.u64.u32 %rd12, %r25; add.u64 %rd19, %rd19, %rd12;\n\
             mov.u64 %rd20, s_wgs; mov.u64 %rd21, s_wus; selp.u64 %rd22, %rd21, %rd20, %p_is_u;\n\
             shl.b32 %r25, %r20, 2; cvt.u64.u32 %rd12, %r25; add.u64 %rd22, %rd22, %rd12;\n\
             // SMEM read pointers for warp MMA\n\
             add.u32 %r24, %r8, %r3; shl.b32 %r25, %r24, 5; shl.b32 %r26, %r4, 2; add.u32 %r25, %r25, %r26;\n\
             cvt.u64.u32 %rd23, %r25; add.u64 %rd23, %rd13, %rd23;\n\
             shl.b32 %r27, %r24, 2; cvt.u64.u32 %rd24, %r27; add.u64 %rd24, %rd15, %rd24;\n\
             add.u32 %r28, %r7, %r3; shl.b32 %r29, %r28, 5; add.u32 %r29, %r29, %r26;\n\
             cvt.u64.u32 %rd25, %r29; add.u64 %rd26, %rd18, %rd25; add.u64 %rd25, %rd17, %rd25;\n\
             add.u32 %r30, %r28, 8; selp.u32 %r31, %r28, %r30, %p_t0; shl.b32 %r31, %r31, 2;\n\
             cvt.u64.u32 %rd27, %r31; add.u64 %rd28, %rd21, %rd27; add.u64 %rd27, %rd20, %rd27;\n",
    );
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %cg{i}, 0.0; mov.f32 %cu{i}, 0.0;");
    }
    out.push_str(
        "    mov.u32 %r32, 0;\n\
         L_MSW_KB:\n\
             setp.ge.u32 %p0, %r32, %r15; @%p0 bra L_MSW_EPI;\n\
             shl.b32 %r33, %r32, 5; cvt.u64.u32 %rd12, %r33;\n\
             shl.b32 %r34, %r32, 2; cvt.u64.u32 %rd29, %r34;\n\
             mov.u32 %v0, 0; mov.u32 %v1, 0; mov.u32 %v2, 0; mov.u32 %v3, 0;\n\
             add.u64 %rd8, %rd7, %rd12; @%p_lx ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd8];\n\
             st.shared.v4.u32 [%rd14], {%v0, %v1, %v2, %v3};\n\
             mov.u32 %v0, 0; mov.u32 %v1, 0; mov.u32 %v2, 0; mov.u32 %v3, 0;\n\
             add.u64 %rd8, %rd10, %rd12; @%p_lw ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd8];\n\
             st.shared.v4.u32 [%rd19], {%v0, %v1, %v2, %v3};\n\
             setp.lt.u32 %p0, %r0, 64;\n\
             @!%p0 bra L_MSW_WS;\n\
             mov.u32 %v0, 0; add.u64 %rd8, %rd9, %rd29; @%p_lxs ld.global.nc.u32 %v0, [%rd8]; st.shared.u32 [%rd16], %v0;\n\
         L_MSW_WS:\n\
             setp.lt.u32 %p1, %r20, 32;\n\
             @!%p1 bra L_MSW_SYNC;\n\
             mov.u32 %v1, 0; add.u64 %rd8, %rd11, %rd29; @%p_lws ld.global.nc.u32 %v1, [%rd8]; st.shared.u32 [%rd22], %v1;\n\
         L_MSW_SYNC:\n\
             bar.sync 0;\n",
    );
    // Load 4 B slices (X) ONCE
    for bm in 0..4usize {
        let off_b = bm * 256;
        let off_s = bm * 32;
        let b0 = bm * 2;
        let b1 = b0 + 1;
        let _ = writeln!(
            out,
            "    ld.shared.b32 %b{b0}, [%rd23 + {}]; ld.shared.b32 %b{b1}, [%rd23 + {}];\n\
             \x20   ld.shared.b32 %sfb{bm}, [%rd24 + {off_s}];",
            off_b,
            off_b + 16
        );
    }
    // Gate MMAs
    out.push_str(
        "    ld.shared.b32 %a0, [%rd25 +   0]; ld.shared.b32 %a2, [%rd25 +  16];\n\
             ld.shared.b32 %a1, [%rd25 + 256]; ld.shared.b32 %a3, [%rd25 + 272];\n\
             ld.shared.b32 %sfa, [%rd27];\n",
    );
    for bm in 0..4usize {
        let c = bm * 4;
        let b0 = bm * 2;
        let b1 = b0 + 1;
        let _ = writeln!(
            out,
            "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cg{}, %cg{}, %cg{}, %cg{}}}, {{%a0, %a1, %a2, %a3}}, {{%b{b0}, %b{b1}}}, {{%cg{}, %cg{}, %cg{}, %cg{}}}, %sfa, {{0, 0}}, %sfb{bm}, {{0, 0}};",
            c, c + 1, c + 2, c + 3, c, c + 1, c + 2, c + 3
        );
    }
    // Up MMAs (reuses %b0..%b7 & %sfb0..%sfb3!)
    out.push_str(
        "    ld.shared.b32 %a0, [%rd26 +   0]; ld.shared.b32 %a2, [%rd26 +  16];\n\
             ld.shared.b32 %a1, [%rd26 + 256]; ld.shared.b32 %a3, [%rd26 + 272];\n\
             ld.shared.b32 %sfa, [%rd28];\n",
    );
    for bm in 0..4usize {
        let c = bm * 4;
        let b0 = bm * 2;
        let b1 = b0 + 1;
        let _ = writeln!(
            out,
            "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cu{}, %cu{}, %cu{}, %cu{}}}, {{%a0, %a1, %a2, %a3}}, {{%b{b0}, %b{b1}}}, {{%cu{}, %cu{}, %cu{}, %cu{}}}, %sfa, {{0, 0}}, %sfb{bm}, {{0, 0}};",
            c, c + 1, c + 2, c + 3, c, c + 1, c + 2, c + 3
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r32, %r32, 1;\n\
             bra L_MSW_KB;\n\
         L_MSW_EPI:\n\
             add.u32 %r28, %r5, %r7; add.u32 %r28, %r28, %r3;\n\
             add.u32 %r29, %r28, 8;\n\
             setp.lt.u32 %p4, %r28, %r11;\n\
             setp.lt.u32 %p5, %r29, %r11;\n",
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
            "    shl.b32 %r30, %r4, 1; add.u32 %r30, %r30, %r6; add.u32 %r30, %r30, %r8; add.u32 %r30, %r30, {m_off};\n\
             \x20   setp.lt.u32 %p6, %r30, %r10;\n\
             \x20   @!%p6 bra L_MSW_E{bm}_R1;\n\
             \x20   mul.wide.u32 %rd25, %r30, %r11; cvt.u64.u32 %rd26, %r28; add.u64 %rd25, %rd25, %rd26;\n\
             \x20   shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd6, %rd25;\n\
             \x20   @%p4 st.global.f32 [%rd25 +  0], %cg{c0};\n\
             \x20   @%p5 st.global.f32 [%rd25 + 32], %cg{c2};\n\
             L_MSW_E{bm}_R1:\n\
             \x20   add.u32 %r30, %r30, 1;\n\
             \x20   setp.lt.u32 %p7, %r30, %r10;\n\
             \x20   @!%p7 bra L_MSW_E{bm}_DN;\n\
             \x20   mul.wide.u32 %rd25, %r30, %r11; cvt.u64.u32 %rd26, %r28; add.u64 %rd25, %rd25, %rd26;\n\
             \x20   shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd6, %rd25;\n\
             \x20   @%p4 st.global.f32 [%rd25 +  0], %cg{c1};\n\
             \x20   @%p5 st.global.f32 [%rd25 + 32], %cg{c3};\n\
             L_MSW_E{bm}_DN:",
            c0 = c,
            c1 = c + 1,
            c2 = c + 2,
            c3 = c + 3
        );
    }
    out.push_str("    ret;\n}\n");
    out
}

/// Build native Blackwell PTX 8.7 (`sm_120a` or `sm_121a`) with hardware `cvt.rn.f16x2.e2m1x2` + `mxf4nvf4` prefill!
pub fn build_native_blackwell_ptx(target_arch: &str) -> String {
    let raw = build_raw_moe_ptx();
    let extra = build_sm120_mxf4_prefill_ptx();
    let mut out = String::with_capacity(raw.len() + extra.len() + 4096);
    for line in raw.lines() {
        let trim = line.trim();
        if trim == ".version 8.0" {
            out.push_str(".version 8.7\n");
            continue;
        }
        if trim == ".target sm_80" {
            let _ = writeln!(out, ".target {target_arch}");
            continue;
        }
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
    out.push_str(&extra);
    out
}

/// Build portable SM80/SM86/SM89 fallback PTX (MoE decode kernels only; bit-exact PRMT decode).
pub fn build_portable_ptx(cc_major: u32, cc_minor: u32) -> String {
    let raw = build_raw_moe_ptx();
    let mut pre = String::with_capacity(raw.len() + 4096);
    for line in raw.lines() {
        let trim = line.trim();
        if let Some(rest) = trim.strip_prefix("// @SM120_E2M1X4_F16X2 ") {
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 3);
            let _ = writeln!(
                pre,
                "    // @E2M1X4_F16X2 {} {} {} %r38 %r39 %r40",
                t[0], t[1], t[2]
            );
            continue;
        }
        pre.push_str(line);
        pre.push('\n');
    }
    crate::build_sm80_safe_fp8_fp4_ptx(&pre, cc_major, cc_minor)
}
