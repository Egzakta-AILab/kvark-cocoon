//! Isolated High-Occupancy Non-Hopper Decode Kernels (`ptx_sm120_decode.rs`).
//!
//! Targets Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), and Blackwell (`sm_120`/`sm_121`).
//! Never loaded on Hopper (`use_hopper_wgmma`), leaving all frozen Hopper PTX module hashes
//! and H200 `Qwen4` numerics 0-ULP untouched.
//!
//! Kernels (all pure ASCII PTX 8.0, explicit `.rn` rounding, 0-ULP batch-invariant across `B=1..=64`):
//! 1. `sm120_fp8_decode_bn4_sk4_bm8_f32`       - BN=4, BM=8, 4-warp Split-K zero-W-SMEM FP8 block-128 decode
//!                                               (4x more CTAs than BN=16, 512 B SMEM, saturates 170-188 SMs!)
//! 2. `sm120_fp8_multi3_decode_bn4_sk4_bm8_f32`- Fused 2- or 3-matrix FP8 block-128 decode sharing input `X`
//!                                               (fuses qkv+z, q+k+v, router+sh_gate+sh_up into 1 launch!)
//! 3. `sm120_hc_down_inj_bn1_sk4_bm8_f32`      - 1-launch fused HC.down (FP8) + HC.inject (BF16) + SiLU/2*sigmoid
//!                                               (260 CTAs, 128 B SMEM, zero stage-2 split-K round-trip!)
//! 4. `sm120_hc_up_gate_mix_bn4_bm8_f32`       - 1-launch fused HC.up (FP8, K=256) + sigmoid + mean_c(g * xn)
//!                                               (512 CTAs, 512 B SMEM, zero d_hc_up DRAM round-trip!)
//! 5. `sm120_nvfp4_decode_bn4_sk4_bm8_f32`     - Zero-shuffle, 128B coalesced NVFP4-g16 decode (BN=4, BM=8, SK=4, K%256==0)
//!                                               (uses native `cvt.rn.f16x2.e2m1x2` on sm_120a/sm_121a; PRMT on sm_89/sm_80!)
//! 6. `sm120_nvfp4_swiglu_gu_bn2_sk4_bm8_f32`  - Zero-shuffle fused Gate+Up+SwiGLU NVFP4-g16 decode (BN=2, BM=8, SK=4, K%256==0)
//!                                               (loads X once for gate+up; eliminates intermediate DRAM round-trip!)

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_decode.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

/// Emit `4`-byte FP8 E4M3FN -> 4x F32 unpack (`%rw` -> `%fw0..%fw3`) via `// @E4M3X2_F16X2`
/// (expands to 1-instruction `cvt.rn.f16x2.e4m3x2` on SM89/SM120/SM121 and bit-exact SIMD PRMT on SM80).
fn emit_unpack_fp8x4(out: &mut String) {
    let _ = writeln!(
        out,
        "    mov.b32 {{%he0, %he1}}, %rw;\n\
         \x20   // @E4M3X2_F16X2 %he0 %hf0\n\
         \x20   // @E4M3X2_F16X2 %he1 %hf1\n\
         \x20   mov.b32 {{%hs0, %hs1}}, %hf0;\n\
         \x20   mov.b32 {{%hs2, %hs3}}, %hf1;\n\
         \x20   cvt.f32.f16 %fw0, %hs0; cvt.f32.f16 %fw1, %hs1;\n\
         \x20   cvt.f32.f16 %fw2, %hs2; cvt.f32.f16 %fw3, %hs3;"
    );
}

/// Emit shared FP8 BN=4 SK=4 BM=8 body after `(rd0=X, rd1=W, rd2=S, rd3=OUT, rd4=ACCUM, r10=M, r11=N, r12=K, r5=cta_n, r6=cta_m)` are loaded.
fn emit_fp8_bn4_body(out: &mut String, pfx: &str) {
    let _ = writeln!(
        out,
        "    mov.u32 %r0, %tid.x;\n\
         \x20   shr.u32 %r1, %r0, 5;                  // warp 0..3\n\
         \x20   and.b32 %r2, %r0, 31;                 // lane 0..31\n\
         \x20   sub.u32 %r13, %r10, %r6;\n\
         \x20   min.u32 %r13, %r13, 8;                // r_lim in 1..8\n\
         \x20   shr.u32 %r14, %r5, 7;                 // rb = cta_n / 128\n\
         \x20   shr.u32 %r15, %r12, 7;                // bk = K / 128\n\
         \x20   mul.wide.u32 %rd6, %r14, %r15; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n\
         \x20   add.u32 %r16, %r5, 0; setp.lt.u32 %pn0, %r16, %r11;\n\
         \x20   add.u32 %r16, %r5, 1; setp.lt.u32 %pn1, %r16, %r11;\n\
         \x20   add.u32 %r16, %r5, 2; setp.lt.u32 %pn2, %r16, %r11;\n\
         \x20   add.u32 %r16, %r5, 3; setp.lt.u32 %pn3, %r16, %r11;\n\
         \x20   // Base W ptrs for col 0..3 at lane*4\n\
         \x20   shl.b32 %r17, %r2, 2;                 // lane * 4\n\
         \x20   cvt.u64.u32 %rd10, %r12;              // K bytes stride\n\
         \x20   mul.wide.u32 %rd11, %r5, %r12; cvt.u64.u32 %rd12, %r17; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   add.u64 %rd_w0, %rd1, %rd11;\n\
         \x20   add.u64 %rd_w1, %rd_w0, %rd10;\n\
         \x20   add.u64 %rd_w2, %rd_w1, %rd10;\n\
         \x20   add.u64 %rd_w3, %rd_w2, %rd10;\n\
         \x20   // Base X ptr for row cta_m at lane*4 floats\n\
         \x20   mul.wide.u32 %rd13, %r6, %r12; add.u64 %rd13, %rd13, %rd12; shl.b64 %rd13, %rd13, 2;\n\
         \x20   add.u64 %rd_x0, %rd0, %rd13;\n\
         \x20   shl.b64 %rd_xs, %rd10, 2;             // K * 4 bytes per X row"
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    setp.eq.u32 %p_m1, %r13, 1;\n\
         \x20   mov.u32 %r20, %r1;                    // kb = warp, step +4\n\
         \x20   @!%p_m1 bra L_{pfx}_KB_GEN;\n\
         L_{pfx}_KB_M1:\n\
         \x20   setp.ge.u32 %p0, %r20, %r15;\n\
         \x20   @%p0 bra L_{pfx}_RED;\n\
         \x20   cvt.u64.u32 %rd14, %r20; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd6, %rd14;\n\
         \x20   ld.global.nc.f32 %fws, [%rd14];\n\
         \x20   shl.b32 %r21, %r20, 7; cvt.u64.u32 %rd15, %r21;     // kb * 128 B\n\
         \x20   shl.b64 %rd16, %rd15, 2; add.u64 %rd17, %rd_x0, %rd16;\n\
         \x20   ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd17];"
    );
    for j in 0..4 {
        let _ = writeln!(
            out,
            "    mov.u32 %rw, 0;\n\
             \x20   add.u64 %rd18, %rd_w{j}, %rd15;\n\
             \x20   @%pn{j} ld.global.nc.u32 %rw, [%rd18];"
        );
        emit_unpack_fp8x4(out);
        let _ = writeln!(
            out,
            "    mul.rn.f32 %ft0, %fw0, %fx0;\n\
             \x20   fma.rn.f32 %ft0, %fw1, %fx1, %ft0;\n\
             \x20   fma.rn.f32 %ft0, %fw2, %fx2, %ft0;\n\
             \x20   fma.rn.f32 %ft0, %fw3, %fx3, %ft0;\n\
             \x20   fma.rn.f32 %fa{j}, %ft0, %fws, %fa{j};"
        );
    }
    let _ = writeln!(
        out,
        "    add.u32 %r20, %r20, 4;\n\
         \x20   bra L_{pfx}_KB_M1;\n\
         L_{pfx}_KB_GEN:\n\
         \x20   setp.ge.u32 %p0, %r20, %r15;\n\
         \x20   @%p0 bra L_{pfx}_RED;\n\
         \x20   cvt.u64.u32 %rd14, %r20; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd6, %rd14;\n\
         \x20   ld.global.nc.f32 %fws, [%rd14];\n\
         \x20   shl.b32 %r21, %r20, 7; cvt.u64.u32 %rd15, %r21;\n\
         \x20   shl.b64 %rd16, %rd15, 2; add.u64 %rd17, %rd_x0, %rd16;"
    );
    // Load X rows r=0..r_lim-1 once per kb or per col from L1 (exact same 5-inst FMA order per (r, j)!)
    for j in 0..4 {
        let _ = writeln!(
            out,
            "    mov.u32 %rw, 0;\n\
             \x20   add.u64 %rd18, %rd_w{j}, %rd15;\n\
             \x20   @%pn{j} ld.global.nc.u32 %rw, [%rd18];"
        );
        emit_unpack_fp8x4(out);
        let _ = writeln!(out, "    mov.u64 %rd19, %rd17;");
        for r in 0..8 {
            let fa = r * 4 + j;
            if r == 0 {
                let _ = writeln!(
                    out,
                    "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd19];\n\
                     \x20   mul.rn.f32 %ft0, %fw0, %fx0;\n\
                     \x20   fma.rn.f32 %ft0, %fw1, %fx1, %ft0;\n\
                     \x20   fma.rn.f32 %ft0, %fw2, %fx2, %ft0;\n\
                     \x20   fma.rn.f32 %ft0, %fw3, %fx3, %ft0;\n\
                     \x20   fma.rn.f32 %fa{fa}, %ft0, %fws, %fa{fa};"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    setp.lt.u32 %p1, {r}, %r13;\n\
                     \x20   @!%p1 bra L_{pfx}_C{j}_DONE;\n\
                     \x20   add.u64 %rd19, %rd19, %rd_xs;\n\
                     \x20   ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd19];\n\
                     \x20   mul.rn.f32 %ft0, %fw0, %fx0;\n\
                     \x20   fma.rn.f32 %ft0, %fw1, %fx1, %ft0;\n\
                     \x20   fma.rn.f32 %ft0, %fw2, %fx2, %ft0;\n\
                     \x20   fma.rn.f32 %ft0, %fw3, %fx3, %ft0;\n\
                     \x20   fma.rn.f32 %fa{fa}, %ft0, %fws, %fa{fa};"
                );
            }
        }
        let _ = writeln!(out, "L_{pfx}_C{j}_DONE:");
    }
    let _ = writeln!(
        out,
        "    add.u32 %r20, %r20, 4;\n\
         \x20   bra L_{pfx}_KB_GEN;\n\
         L_{pfx}_RED:\n\
         \x20   mov.u64 %rd20, s_red;\n\
         \x20   setp.eq.u32 %p2, %r2, 0;"
    );
    // Warp butterfly reduce + lane 0 store into s_red[(r*4 + j)*4 + warp]
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_{pfx}_RED_SYNC;");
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
         \x20   // First 32 threads reduce (w0+w1)+(w2+w3) for (r = tid>>2, j = tid&3) and write output\n\
         \x20   setp.ge.u32 %p3, %r0, 32;\n\
         \x20   @%p3 bra L_{pfx}_EXIT;\n\
         \x20   shr.u32 %r23, %r0, 2;                 // r in 0..7\n\
         \x20   and.b32 %r24, %r0, 3;                 // j in 0..3\n\
         \x20   setp.ge.u32 %p4, %r23, %r13; @%p4 bra L_{pfx}_EXIT;\n\
         \x20   add.u32 %r25, %r5, %r24;              // col = cta_n + j\n\
         \x20   setp.ge.u32 %p5, %r25, %r11; @%p5 bra L_{pfx}_EXIT;\n\
         \x20   shl.b32 %r26, %r0, 4; cvt.u64.u32 %rd22, %r26; add.u64 %rd22, %rd20, %rd22;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd22];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx1;\n\
         \x20   add.rn.f32 %fx2, %fx2, %fx3;\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx2;\n\
         \x20   add.u32 %r27, %r6, %r23;              // row = cta_m + r\n\
         \x20   mul.wide.u32 %rd23, %r27, %r11; cvt.u64.u32 %rd24, %r25; add.u64 %rd23, %rd23, %rd24;\n\
         \x20   shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd3, %rd23;\n\
         \x20   setp.eq.u64 %p6, %rd4, 0;\n\
         \x20   @%p6 bra L_{pfx}_ST;\n\
         \x20   cvt.u64.u32 %rd25, %r27; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;\n\
         \x20   ld.global.nc.f32 %fx1, [%rd25];\n\
         \x20   ld.global.f32 %fx2, [%rd23];\n\
         \x20   fma.rn.f32 %fx0, %fx0, %fx1, %fx2;\n\
         L_{pfx}_ST:\n\
         \x20   st.global.f32 [%rd23], %fx0;\n\
         L_{pfx}_EXIT:\n\
         \x20   ret;\n\
         }}"
    );
}

/// Build the raw unexpanded PTX template (passed through `build_sm80_safe_fp8_fp4_ptx`).
pub fn build_raw_ptx() -> String {
    let mut out = String::with_capacity(32 * 1024);
    let _ = writeln!(
        out,
        ".version 8.0\n\
         .target sm_80\n\
         .address_size 64\n\n\
         // ============================================================================\n\
         // 1. sm120_fp8_decode_bn4_sk4_bm8_f32\n\
         //    Grid: (ceil(N/4), ceil(M/8), 1), Block: 128, SMEM: 512 B\n\
         // ============================================================================\n\
         .visible .entry sm120_fp8_decode_bn4_sk4_bm8_f32(\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_w,\n\
         \x20   .param .u64 p_s,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_accum_scale,\n\
         \x20   .param .u32 p_M,\n\
         \x20   .param .u32 p_N,\n\
         \x20   .param .u32 p_K\n\
         )\n\
         {{\n\
         \x20   .shared .align 16 .f32 s_red[128];\n\
         \x20   .reg .pred %p<8>, %pn<4>, %p_m1;\n\
         \x20   .reg .b16  %he<2>, %hs<4>;\n\
         \x20   .reg .b32  %hf<2>;\n\
         \x20   .reg .u32  %r<32>, %rw;\n\
         \x20   .reg .u64  %rd<28>, %rd_w<4>, %rd_x0, %rd_xs;\n\
         \x20   .reg .f32  %fa<32>, %fw<4>, %fx<4>, %ft0, %fws;\n\
         \x20   ld.param.u64 %rd0, [p_x];\n\
         \x20   ld.param.u64 %rd1, [p_w];\n\
         \x20   ld.param.u64 %rd2, [p_s];\n\
         \x20   ld.param.u64 %rd3, [p_out];\n\
         \x20   ld.param.u64 %rd4, [p_accum_scale];\n\
         \x20   ld.param.u32 %r10, [p_M];\n\
         \x20   ld.param.u32 %r11, [p_N];\n\
         \x20   ld.param.u32 %r12, [p_K];\n\
         \x20   mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 2;\n\
         \x20   mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;"
    );
    emit_fp8_bn4_body(&mut out, "S1");

    // Kernel 2: fused 2- or 3-matrix FP8 decode sharing X (0-ULP identical to Kernel 1!)
    let _ = writeln!(
        out,
        "\n// ============================================================================\n\
         // 2. sm120_fp8_multi3_decode_bn4_sk4_bm8_f32\n\
         //    Grid: (N0/4 + N1/4 + N2/4, ceil(M/8), 1), Block: 128, SMEM: 512 B\n\
         // ============================================================================\n\
         .visible .entry sm120_fp8_multi3_decode_bn4_sk4_bm8_f32(\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_w0, .param .u64 p_s0, .param .u64 p_o0, .param .u32 p_n0,\n\
         \x20   .param .u64 p_w1, .param .u64 p_s1, .param .u64 p_o1, .param .u32 p_n1,\n\
         \x20   .param .u64 p_w2, .param .u64 p_s2, .param .u64 p_o2, .param .u32 p_n2,\n\
         \x20   .param .u32 p_M,\n\
         \x20   .param .u32 p_K\n\
         )\n\
         {{\n\
         \x20   .shared .align 16 .f32 s_red[128];\n\
         \x20   .reg .pred %p<8>, %pn<4>, %p_m1;\n\
         \x20   .reg .b16  %he<2>, %hs<4>;\n\
         \x20   .reg .b32  %hf<2>;\n\
         \x20   .reg .u32  %r<32>, %rw, %rm<4>;\n\
         \x20   .reg .u64  %rd<28>, %rd_w<4>, %rd_x0, %rd_xs;\n\
         \x20   .reg .f32  %fa<32>, %fw<4>, %fx<4>, %ft0, %fws;\n\
         \x20   ld.param.u64 %rd0, [p_x];\n\
         \x20   mov.u64 %rd4, 0;\n\
         \x20   ld.param.u32 %r10, [p_M];\n\
         \x20   ld.param.u32 %r12, [p_K];\n\
         \x20   ld.param.u32 %rm0, [p_n0]; shr.u32 %rm1, %rm0, 2;\n\
         \x20   ld.param.u32 %rm2, [p_n1]; shr.u32 %rm3, %rm2, 2;\n\
         \x20   mov.u32 %r5, %ctaid.x;\n\
         \x20   mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
         \x20   setp.lt.u32 %p0, %r5, %rm1;\n\
         \x20   @!%p0 bra L_M3_TRY1;\n\
         \x20   ld.param.u64 %rd1, [p_w0]; ld.param.u64 %rd2, [p_s0]; ld.param.u64 %rd3, [p_o0]; mov.u32 %r11, %rm0;\n\
         \x20   shl.b32 %r5, %r5, 2;\n\
         \x20   bra L_M3_GO;\n\
         L_M3_TRY1:\n\
         \x20   sub.u32 %r5, %r5, %rm1;\n\
         \x20   setp.lt.u32 %p0, %r5, %rm3;\n\
         \x20   @!%p0 bra L_M3_TRY2;\n\
         \x20   ld.param.u64 %rd1, [p_w1]; ld.param.u64 %rd2, [p_s1]; ld.param.u64 %rd3, [p_o1]; mov.u32 %r11, %rm2;\n\
         \x20   shl.b32 %r5, %r5, 2;\n\
         \x20   bra L_M3_GO;\n\
         L_M3_TRY2:\n\
         \x20   sub.u32 %r5, %r5, %rm3;\n\
         \x20   ld.param.u64 %rd1, [p_w2]; ld.param.u64 %rd2, [p_s2]; ld.param.u64 %rd3, [p_o2]; ld.param.u32 %r11, [p_n2];\n\
         \x20   shl.b32 %r5, %r5, 2;\n\
         L_M3_GO:"
    );
    emit_fp8_bn4_body(&mut out, "M3");

    // Kernel 3: 1-launch fused HC.down (FP8) + HC.inject (BF16) + SiLU / 2*sigmoid
    let _ = writeln!(
        out,
        "\n// ============================================================================\n\
         // 3. sm120_hc_down_inj_bn1_sk4_bm8_f32\n\
         //    Grid: (N_dn + N_inj, ceil(M/8), 1), Block: 128, SMEM: 128 B\n\
         // ============================================================================\n\
         .visible .entry sm120_hc_down_inj_bn1_sk4_bm8_f32(\n\
         \x20   .param .u64 p_xn,\n\
         \x20   .param .u64 p_w_dn,\n\
         \x20   .param .u64 p_s_dn,\n\
         \x20   .param .u64 p_o_dn,\n\
         \x20   .param .u64 p_w_inj,\n\
         \x20   .param .u64 p_o_inj,\n\
         \x20   .param .u32 p_M,\n\
         \x20   .param .u32 p_N_dn,\n\
         \x20   .param .u32 p_N_inj,\n\
         \x20   .param .u32 p_K,\n\
         \x20   .param .f32 p_inv_hc\n\
         )\n\
         {{\n\
         \x20   .shared .align 16 .f32 s_red[32];\n\
         \x20   .reg .pred %p<8>, %p_inj, %p_m1;\n\
         \x20   .reg .b16  %he<2>, %hs<4>;\n\
         \x20   .reg .b32  %hf<2>;\n\
         \x20   .reg .u32  %r<32>, %rw, %rb<4>;\n\
         \x20   .reg .u64  %rd<28>, %rd_x0, %rd_xs;\n\
         \x20   .reg .f32  %fa<8>, %fw<4>, %fx<4>, %ft0, %fws, %finv;\n\
         \x20   ld.param.u64 %rd0, [p_xn];\n\
         \x20   ld.param.u64 %rd1, [p_w_dn];\n\
         \x20   ld.param.u64 %rd2, [p_s_dn];\n\
         \x20   ld.param.u64 %rd3, [p_o_dn];\n\
         \x20   ld.param.u64 %rd4, [p_w_inj];\n\
         \x20   ld.param.u64 %rd5, [p_o_inj];\n\
         \x20   ld.param.u32 %r10, [p_M];\n\
         \x20   ld.param.u32 %r11, [p_N_dn];\n\
         \x20   ld.param.u32 %r12, [p_N_inj];\n\
         \x20   ld.param.u32 %r13, [p_K];\n\
         \x20   ld.param.f32 %finv, [p_inv_hc];\n\
         \x20   mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
         \x20   mov.u32 %r5, %ctaid.x;\n\
         \x20   mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
         \x20   sub.u32 %r14, %r10, %r6; min.u32 %r14, %r14, 8; // r_lim in 1..8\n\
         \x20   shr.u32 %r15, %r13, 7;                          // bk = K / 128\n\
         \x20   shl.b32 %r16, %r2, 2;                           // lane * 4\n\
         \x20   cvt.u64.u32 %rd10, %r13; shl.b64 %rd_xs, %rd10, 2;\n\
         \x20   mul.wide.u32 %rd11, %r6, %r13; cvt.u64.u32 %rd12, %r16; add.u64 %rd11, %rd11, %rd12; shl.b64 %rd11, %rd11, 2;\n\
         \x20   add.u64 %rd_x0, %rd0, %rd11;\n\
         \x20   mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
         \x20   mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;\n\
         \x20   setp.ge.u32 %p_inj, %r5, %r11;\n\
         \x20   setp.eq.u32 %p_m1, %r14, 1;\n\
         \x20   @%p_inj bra L_HCD_INJ;\n\
         \x20   // FP8 block-128 hc.down row r5\n\
         \x20   shr.u32 %r17, %r5, 7; mul.wide.u32 %rd6, %r17, %r15; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n\
         \x20   mul.wide.u32 %rd7, %r5, %r13; add.u64 %rd7, %rd7, %rd12; add.u64 %rd7, %rd1, %rd7;\n\
         \x20   mov.u32 %r20, %r1;\n\
         L_HCD_FP8_KB:\n\
         \x20   setp.ge.u32 %p0, %r20, %r15; @%p0 bra L_HCD_RED;\n\
         \x20   cvt.u64.u32 %rd14, %r20; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd6, %rd14;\n\
         \x20   ld.global.nc.f32 %fws, [%rd14];\n\
         \x20   shl.b32 %r21, %r20, 7; cvt.u64.u32 %rd15, %r21;\n\
         \x20   add.u64 %rd16, %rd7, %rd15; ld.global.nc.u32 %rw, [%rd16];"
    );
    emit_unpack_fp8x4(&mut out);
    let _ = writeln!(
        out,
        "    shl.b64 %rd17, %rd15, 2; add.u64 %rd18, %rd_x0, %rd17;"
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r14; @!%p1 bra L_HCD_FP8_NEXT;\n    add.u64 %rd18, %rd18, %rd_xs;");
        }
        let _ = writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd18];\n\
             \x20   mul.rn.f32 %ft0, %fw0, %fx0;\n\
             \x20   fma.rn.f32 %ft0, %fw1, %fx1, %ft0;\n\
             \x20   fma.rn.f32 %ft0, %fw2, %fx2, %ft0;\n\
             \x20   fma.rn.f32 %ft0, %fw3, %fx3, %ft0;\n\
             \x20   fma.rn.f32 %fa{r}, %ft0, %fws, %fa{r};"
        );
    }
    let _ = writeln!(
        out,
        "L_HCD_FP8_NEXT:\n\
         \x20   add.u32 %r20, %r20, 4; bra L_HCD_FP8_KB;\n\
         L_HCD_INJ:\n\
         \x20   sub.u32 %r18, %r5, %r11;\n\
         \x20   setp.ge.u32 %p0, %r18, %r12; @%p0 bra L_HCD_EXIT;\n\
         \x20   setp.eq.u64 %p0, %rd4, 0; @%p0 bra L_HCD_EXIT;\n\
         \x20   mul.wide.u32 %rd7, %r18, %r13; add.u64 %rd7, %rd7, %rd12; shl.b64 %rd7, %rd7, 1; add.u64 %rd7, %rd4, %rd7;\n\
         \x20   mov.u32 %r20, %r1;\n\
         L_HCD_BF16_KB:\n\
         \x20   setp.ge.u32 %p0, %r20, %r15; @%p0 bra L_HCD_RED;\n\
         \x20   shl.b32 %r21, %r20, 7; cvt.u64.u32 %rd15, %r21;\n\
         \x20   shl.b64 %rd16, %rd15, 1; add.u64 %rd16, %rd7, %rd16;\n\
         \x20   ld.global.nc.v2.u32 {{%rb0, %rb1}}, [%rd16];\n\
         \x20   and.b32 %rb2, %rb0, 0xFFFF; shl.b32 %rb2, %rb2, 16; mov.b32 %fw0, %rb2;\n\
         \x20   and.b32 %rb2, %rb0, 0xFFFF0000; mov.b32 %fw1, %rb2;\n\
         \x20   and.b32 %rb2, %rb1, 0xFFFF; shl.b32 %rb2, %rb2, 16; mov.b32 %fw2, %rb2;\n\
         \x20   and.b32 %rb2, %rb1, 0xFFFF0000; mov.b32 %fw3, %rb2;\n\
         \x20   shl.b64 %rd17, %rd15, 2; add.u64 %rd18, %rd_x0, %rd17;"
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r14; @!%p1 bra L_HCD_BF16_NEXT;\n    add.u64 %rd18, %rd18, %rd_xs;");
        }
        let _ = writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd18];\n\
             \x20   fma.rn.f32 %fa{r}, %fw0, %fx0, %fa{r};\n\
             \x20   fma.rn.f32 %fa{r}, %fw1, %fx1, %fa{r};\n\
             \x20   fma.rn.f32 %fa{r}, %fw2, %fx2, %fa{r};\n\
             \x20   fma.rn.f32 %fa{r}, %fw3, %fx3, %fa{r};"
        );
    }
    let _ = writeln!(
        out,
        "L_HCD_BF16_NEXT:\n\
         \x20   add.u32 %r20, %r20, 4; bra L_HCD_BF16_KB;\n\
         L_HCD_RED:\n\
         \x20   mov.u64 %rd20, s_red; setp.eq.u32 %p2, %r2, 0;"
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r14; @!%p1 bra L_HCD_SYNC;");
        }
        let base = r * 4;
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft0, %fa{r}, 16, 0x1f, 0xffffffff; add.rn.f32 %fa{r}, %fa{r}, %ft0;\n\
             \x20   shfl.sync.bfly.b32 %ft0, %fa{r},  8, 0x1f, 0xffffffff; add.rn.f32 %fa{r}, %fa{r}, %ft0;\n\
             \x20   shfl.sync.bfly.b32 %ft0, %fa{r},  4, 0x1f, 0xffffffff; add.rn.f32 %fa{r}, %fa{r}, %ft0;\n\
             \x20   shfl.sync.bfly.b32 %ft0, %fa{r},  2, 0x1f, 0xffffffff; add.rn.f32 %fa{r}, %fa{r}, %ft0;\n\
             \x20   shfl.sync.bfly.b32 %ft0, %fa{r},  1, 0x1f, 0xffffffff; add.rn.f32 %fa{r}, %fa{r}, %ft0;\n\
             \x20   add.u32 %r22, %r1, {base}; cvt.u64.u32 %rd21, %r22; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd20, %rd21;\n\
             \x20   @%p2 st.shared.f32 [%rd21], %fa{r};"
        );
    }
    let _ = writeln!(
        out,
        "L_HCD_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ge.u32 %p3, %r0, %r14; @%p3 bra L_HCD_EXIT;\n\
         \x20   shl.b32 %r23, %r0, 4; cvt.u64.u32 %rd22, %r23; add.u64 %rd22, %rd20, %rd22;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd22];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;\n\
         \x20   mul.rn.f32 %fx0, %fx0, %finv;\n\
         \x20   mul.rn.f32 %fx1, %fx0, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx1; add.rn.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx3, %fx2;\n\
         \x20   add.u32 %r24, %r6, %r0;\n\
         \x20   @%p_inj bra L_HCD_ST_INJ;\n\
         \x20   mul.rn.f32 %fx0, %fx0, %fx3;\n\
         \x20   mul.wide.u32 %rd23, %r24, %r11; cvt.u64.u32 %rd24, %r5; add.u64 %rd23, %rd23, %rd24; shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd3, %rd23;\n\
         \x20   st.global.f32 [%rd23], %fx0;\n\
         \x20   bra L_HCD_EXIT;\n\
         L_HCD_ST_INJ:\n\
         \x20   add.rn.f32 %fx3, %fx3, %fx3;\n\
         \x20   sub.u32 %r18, %r5, %r11;\n\
         \x20   mul.wide.u32 %rd23, %r24, %r12; cvt.u64.u32 %rd24, %r18; add.u64 %rd23, %rd23, %rd24; shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd5, %rd23;\n\
         \x20   st.global.f32 [%rd23], %fx3;\n\
         L_HCD_EXIT:\n\
         \x20   ret;\n\
         }}"
    );

    // Kernel 4: 1-launch fused HC.up (FP8, K=256, hc_count=4) + sigmoid + mean_c(g * xn)
    // Grid: (H / 4, ceil(M / 8), 1), Block: 128 (4 warps = 1 warp per HC stream c=0..3!), SMEM: 512 B
    let _ = writeln!(
        out,
        "\n// ============================================================================\n\
         // 4. sm120_hc_up_gate_mix_bn4_bm8_f32\n\
         //    Grid: (H/4, ceil(M/8), 1), Block: 128 (warp = hc stream c=0..3), SMEM: 512 B\n\
         //    Supports K=256, hc_count=4, H % 4 == 0, B=1..64 0-ULP batch-invariant.\n\
         // ============================================================================\n\
         .visible .entry sm120_hc_up_gate_mix_bn4_bm8_f32(\n\
         \x20   .param .u64 p_down,\n\
         \x20   .param .u64 p_w_up,\n\
         \x20   .param .u64 p_s_up,\n\
         \x20   .param .u64 p_xn,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u32 p_M,\n\
         \x20   .param .u32 p_H\n\
         )\n\
         {{\n\
         \x20   .shared .align 16 .f32 s_red[128];\n\
         \x20   .reg .pred %p<6>;\n\
         \x20   .reg .b16  %he<2>, %hs<4>;\n\
         \x20   .reg .b32  %hf<2>;\n\
         \x20   .reg .u32  %r<28>, %rw;\n\
         \x20   .reg .u64  %rd<28>, %rd_w<4>;\n\
         \x20   .reg .f32  %fa<32>, %fw<4>, %fx<4>, %ft0, %fws0, %fws1;\n\
         \x20   ld.param.u64 %rd0, [p_down];\n\
         \x20   ld.param.u64 %rd1, [p_w_up];\n\
         \x20   ld.param.u64 %rd2, [p_s_up];\n\
         \x20   ld.param.u64 %rd3, [p_xn];\n\
         \x20   ld.param.u64 %rd4, [p_out];\n\
         \x20   ld.param.u32 %r10, [p_M];\n\
         \x20   ld.param.u32 %r11, [p_H];\n\
         \x20   mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31; // warp=c(0..3), lane(0..31)\n\
         \x20   mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 2;                     // h_base = ctaid.x * 4\n\
         \x20   mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;                     // cta_m = ctaid.y * 8\n\
         \x20   sub.u32 %r12, %r10, %r6; min.u32 %r12, %r12, 8;                 // r_lim in 1..8\n\
         \x20   // Row in W_up [4*H, 256]: row0 = c * H + h_base\n\
         \x20   mad.lo.u32 %r13, %r1, %r11, %r5;\n\
         \x20   // Scale block rb = row0 >> 7, bk = 2 (K=256)\n\
         \x20   shr.u32 %r14, %r13, 7; shl.b32 %r14, %r14, 1; cvt.u64.u32 %rd6, %r14; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n\
         \x20   ld.global.nc.f32 %fws0, [%rd6 + 0];\n\
         \x20   ld.global.nc.f32 %fws1, [%rd6 + 4];\n\
         \x20   // W ptrs for col 0..3 at lane*4 (stride 256 B per row)\n\
         \x20   shl.b32 %r15, %r2, 2;\n\
         \x20   mul.wide.u32 %rd7, %r13, 256; cvt.u64.u32 %rd8, %r15; add.u64 %rd7, %rd7, %rd8;\n\
         \x20   add.u64 %rd_w0, %rd1, %rd7;\n\
         \x20   add.u64 %rd_w1, %rd_w0, 256;\n\
         \x20   add.u64 %rd_w2, %rd_w1, 256;\n\
         \x20   add.u64 %rd_w3, %rd_w2, 256;\n\
         \x20   // Down ptr for row cta_m at lane*4 floats (stride 1024 B per row)\n\
         \x20   mul.wide.u32 %rd9, %r6, 256; add.u64 %rd9, %rd9, %rd8; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd0, %rd9;"
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    // Only 2 kb blocks (kb=0 at +0 B/+0 B, kb=1 at +128 B/+512 B)! Unroll completely!
    for kb in 0..2 {
        let w_off = kb * 128;
        let x_off = kb * 512;
        for j in 0..4 {
            let _ = writeln!(out, "    ld.global.nc.u32 %rw, [%rd_w{j} + {w_off}];");
            emit_unpack_fp8x4(&mut out);
            let _ = writeln!(out, "    add.u64 %rd10, %rd9, {x_off};");
            for r in 0..8 {
                let fa = r * 4 + j;
                if r > 0 {
                    let _ = writeln!(out, "    setp.lt.u32 %p0, {r}, %r12; @!%p0 bra L_HCU_K{kb}C{j}_D;\n    add.u64 %rd10, %rd10, 1024;");
                }
                let _ = writeln!(
                    out,
                    "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd10];\n\
                     \x20   mul.rn.f32 %ft0, %fw0, %fx0;\n\
                     \x20   fma.rn.f32 %ft0, %fw1, %fx1, %ft0;\n\
                     \x20   fma.rn.f32 %ft0, %fw2, %fx2, %ft0;\n\
                     \x20   fma.rn.f32 %ft0, %fw3, %fx3, %ft0;\n\
                     \x20   fma.rn.f32 %fa{fa}, %ft0, %fws{kb}, %fa{fa};"
                );
            }
            let _ = writeln!(out, "L_HCU_K{kb}C{j}_D:");
        }
    }
    // Warp butterfly reduce -> lane 0 applies sigmoid(dot) * xn[(cta_m+r)*4*H + c*H + h_base + j] -> store to s_red[(r*4+j)*4 + c]
    let _ = writeln!(
        out,
        "    mov.u64 %rd20, s_red; setp.eq.u32 %p1, %r2, 0;\n\
         \x20   shl.b32 %r16, %r11, 2; // 4 * H"
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p0, {r}, %r12; @!%p0 bra L_HCU_SYNC;");
        }
        let _ = writeln!(
            out,
            "    add.u32 %r17, %r6, {r}; mul.lo.u32 %r18, %r17, %r16; add.u32 %r18, %r18, %r13;\n\
             \x20   cvt.u64.u32 %rd11, %r18; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;"
        );
        for j in 0..4 {
            let fa = r * 4 + j;
            let base = fa * 4;
            let j_off = j * 4;
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %ft0, %fa{fa}, 16, 0x1f, 0xffffffff; add.rn.f32 %fa{fa}, %fa{fa}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fa{fa},  8, 0x1f, 0xffffffff; add.rn.f32 %fa{fa}, %fa{fa}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fa{fa},  4, 0x1f, 0xffffffff; add.rn.f32 %fa{fa}, %fa{fa}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fa{fa},  2, 0x1f, 0xffffffff; add.rn.f32 %fa{fa}, %fa{fa}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fa{fa},  1, 0x1f, 0xffffffff; add.rn.f32 %fa{fa}, %fa{fa}, %ft0;\n\
                 \x20   @%p1 ld.global.nc.f32 %fx0, [%rd11 + {j_off}];\n\
                 \x20   mul.rn.f32 %fx1, %fa{fa}, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx1; add.rn.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx3, %fx2;\n\
                 \x20   mul.rn.f32 %fx0, %fx0, %fx3;\n\
                 \x20   add.u32 %r19, %r1, {base}; cvt.u64.u32 %rd12, %r19; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd20, %rd12;\n\
                 \x20   @%p1 st.shared.f32 [%rd12], %fx0;"
            );
        }
    }
    let _ = writeln!(
        out,
        "L_HCU_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ge.u32 %p2, %r0, 32; @%p2 bra L_HCU_EXIT;\n\
         \x20   shr.u32 %r20, %r0, 2; and.b32 %r21, %r0, 3;\n\
         \x20   setp.ge.u32 %p3, %r20, %r12; @%p3 bra L_HCU_EXIT;\n\
         \x20   shl.b32 %r22, %r0, 4; cvt.u64.u32 %rd13, %r22; add.u64 %rd13, %rd20, %rd13;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd13];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;\n\
         \x20   mul.rn.f32 %fx0, %fx0, 0f3E800000; // * 0.25 (1/hc_count)\n\
         \x20   add.u32 %r23, %r6, %r20; add.u32 %r24, %r5, %r21;\n\
         \x20   mul.wide.u32 %rd14, %r23, %r11; cvt.u64.u32 %rd15, %r24; add.u64 %rd14, %rd14, %rd15; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd4, %rd14;\n\
         \x20   st.global.f32 [%rd14], %fx0;\n\
         L_HCU_EXIT:\n\
         \x20   ret;\n\
         }}"
    );

    // Helper closure to unpack 8 FP4 E2M1 nibbles in %rw -> %fw0..%fw7 (F32) and 1 E4M3FN byte %rs * scale2 -> %fws
    let emit_unpack_nvfp4x8 = |out: &mut String, scale2_reg: &str| {
        let _ = writeln!(
            out,
            "    cvt.u16.u32 %he0, %rs;\n\
             \x20   // @E4M3X2_F16X2 %he0 %hf0\n\
             \x20   mov.b32 {{%hs0, %hs1}}, %hf0;\n\
             \x20   cvt.f32.f16 %fws, %hs0;\n\
             \x20   mul.rn.f32 %fws, %fws, {scale2_reg};\n\
             \x20   // @SM120_E2M1X4_F16X2 %rw %hf0 %hf1\n\
             \x20   shr.u32 %rw_hi, %rw, 16;\n\
             \x20   // @SM120_E2M1X4_F16X2 %rw_hi %hf2 %hf3\n\
             \x20   mov.b32 {{%hs0, %hs1}}, %hf0; mov.b32 {{%hs2, %hs3}}, %hf1;\n\
             \x20   cvt.f32.f16 %fw0, %hs0; cvt.f32.f16 %fw1, %hs1;\n\
             \x20   cvt.f32.f16 %fw2, %hs2; cvt.f32.f16 %fw3, %hs3;\n\
             \x20   mov.b32 {{%hs0, %hs1}}, %hf2; mov.b32 {{%hs2, %hs3}}, %hf3;\n\
             \x20   cvt.f32.f16 %fw4, %hs0; cvt.f32.f16 %fw5, %hs1;\n\
             \x20   cvt.f32.f16 %fw6, %hs2; cvt.f32.f16 %fw7, %hs3;"
        );
    };

    // Kernel 5: sm120_nvfp4_decode_bn4_sk4_bm8_f32
    // Zero-shuffle, 128B coalesced NVFP4-g16 decode (K % 256 == 0, BN=4, BM=8, SK=4, 512 B SMEM).
    let _ = writeln!(
        out,
        "\n// ============================================================================\n\
         // 5. sm120_nvfp4_decode_bn4_sk4_bm8_f32\n\
         //    Grid: (ceil(N/4), ceil(M/8), 1), Block: 128, SMEM: 512 B, K % 256 == 0\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_decode_bn4_sk4_bm8_f32(\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_w,\n\
         \x20   .param .u64 p_s,\n\
         \x20   .param .f32 p_scale2,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_accum_scale,\n\
         \x20   .param .u32 p_M,\n\
         \x20   .param .u32 p_N,\n\
         \x20   .param .u32 p_K\n\
         )\n\
         {{\n\
         \x20   .shared .align 16 .f32 s_red[128];\n\
         \x20   .reg .pred %p<8>, %pn<4>, %p_m1;\n\
         \x20   .reg .b16  %he<2>, %hs<4>;\n\
         \x20   .reg .b32  %hf<4>;\n\
         \x20   .reg .u32  %r<44>, %rw, %rw_hi, %rs;\n\
         \x20   .reg .u64  %rd<28>, %rd_w<4>, %rd_s<4>, %rd_x0, %rd_xs;\n\
         \x20   .reg .f32  %fa<32>, %fw<8>, %fx<8>, %ft0, %fws, %fsc2;\n\
         \x20   ld.param.u64 %rd0, [p_x];\n\
         \x20   ld.param.u64 %rd1, [p_w];\n\
         \x20   ld.param.u64 %rd2, [p_s];\n\
         \x20   ld.param.f32 %fsc2, [p_scale2];\n\
         \x20   ld.param.u64 %rd3, [p_out];\n\
         \x20   ld.param.u64 %rd4, [p_accum_scale];\n\
         \x20   ld.param.u32 %r10, [p_M];\n\
         \x20   ld.param.u32 %r11, [p_N];\n\
         \x20   ld.param.u32 %r12, [p_K];\n\
         \x20   mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
         \x20   mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 2;\n\
         \x20   mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
         \x20   sub.u32 %r13, %r10, %r6; min.u32 %r13, %r13, 8;\n\
         \x20   shr.u32 %r14, %r12, 8; // nb_k = K / 256\n\
         \x20   shr.u32 %r15, %r12, 1; // K / 2 (W row stride B)\n\
         \x20   shr.u32 %r16, %r12, 4; // K / 16 (S row stride B)\n\
         \x20   add.u32 %r17, %r5, 0; setp.lt.u32 %pn0, %r17, %r11;\n\
         \x20   add.u32 %r17, %r5, 1; setp.lt.u32 %pn1, %r17, %r11;\n\
         \x20   add.u32 %r17, %r5, 2; setp.lt.u32 %pn2, %r17, %r11;\n\
         \x20   add.u32 %r17, %r5, 3; setp.lt.u32 %pn3, %r17, %r11;\n\
         \x20   shl.b32 %r17, %r2, 2;  // lane * 4 B (W)\n\
         \x20   shr.u32 %r18, %r2, 1;  // lane >> 1 B (S)\n\
         \x20   shl.b32 %r19, %r2, 3;  // lane * 8 floats (X)\n\
         \x20   cvt.u64.u32 %rd10, %r15;\n\
         \x20   mul.wide.u32 %rd11, %r5, %r15; cvt.u64.u32 %rd12, %r17; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   add.u64 %rd_w0, %rd1, %rd11;\n\
         \x20   add.u64 %rd_w1, %rd_w0, %rd10;\n\
         \x20   add.u64 %rd_w2, %rd_w1, %rd10;\n\
         \x20   add.u64 %rd_w3, %rd_w2, %rd10;\n\
         \x20   cvt.u64.u32 %rd10, %r16;\n\
         \x20   mul.wide.u32 %rd11, %r5, %r16; cvt.u64.u32 %rd12, %r18; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   add.u64 %rd_s0, %rd2, %rd11;\n\
         \x20   add.u64 %rd_s1, %rd_s0, %rd10;\n\
         \x20   add.u64 %rd_s2, %rd_s1, %rd10;\n\
         \x20   add.u64 %rd_s3, %rd_s2, %rd10;\n\
         \x20   cvt.u64.u32 %rd12, %r19; mul.wide.u32 %rd13, %r6, %r12; add.u64 %rd13, %rd13, %rd12; shl.b64 %rd13, %rd13, 2;\n\
         \x20   add.u64 %rd_x0, %rd0, %rd13;\n\
         \x20   cvt.u64.u32 %rd_xs, %r12; shl.b64 %rd_xs, %rd_xs, 2;"
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    setp.eq.u32 %p_m1, %r13, 1;\n\
         \x20   mov.u32 %r20, %r1;\n\
         \x20   @!%p_m1 bra L_N4_KB_GEN;\n\
         L_N4_KB_M1:\n\
         \x20   setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_N4_RED;\n\
         \x20   shl.b32 %r21, %r20, 7; cvt.u64.u32 %rd15, %r21;\n\
         \x20   shl.b32 %r22, %r20, 4; cvt.u64.u32 %rd16, %r22;\n\
         \x20   shl.b32 %r23, %r20, 10; cvt.u64.u32 %rd17, %r23; add.u64 %rd17, %rd_x0, %rd17;\n\
         \x20   ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd17 +  0];\n\
         \x20   ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd17 + 16];"
    );
    for j in 0..4 {
        let _ = writeln!(
            out,
            "    mov.u32 %rw, 0; mov.u32 %rs, 0;\n\
             \x20   add.u64 %rd18, %rd_w{j}, %rd15; @%pn{j} ld.global.nc.u32 %rw, [%rd18];\n\
             \x20   add.u64 %rd19, %rd_s{j}, %rd16; @%pn{j} ld.global.nc.u8  %rs, [%rd19];"
        );
        emit_unpack_nvfp4x8(&mut out, "%fsc2");
        let _ = writeln!(
            out,
            "    mul.rn.f32 %ft0, %fw0, %fx0;\n\
             \x20   fma.rn.f32 %ft0, %fw1, %fx1, %ft0;\n\
             \x20   fma.rn.f32 %ft0, %fw2, %fx2, %ft0;\n\
             \x20   fma.rn.f32 %ft0, %fw3, %fx3, %ft0;\n\
             \x20   fma.rn.f32 %ft0, %fw4, %fx4, %ft0;\n\
             \x20   fma.rn.f32 %ft0, %fw5, %fx5, %ft0;\n\
             \x20   fma.rn.f32 %ft0, %fw6, %fx6, %ft0;\n\
             \x20   fma.rn.f32 %ft0, %fw7, %fx7, %ft0;\n\
             \x20   fma.rn.f32 %fa{j}, %ft0, %fws, %fa{j};"
        );
    }
    let _ = writeln!(
        out,
        "    add.u32 %r20, %r20, 4; bra L_N4_KB_M1;\n\
         L_N4_KB_GEN:\n\
         \x20   setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_N4_RED;\n\
         \x20   shl.b32 %r21, %r20, 7; cvt.u64.u32 %rd15, %r21;\n\
         \x20   shl.b32 %r22, %r20, 4; cvt.u64.u32 %rd16, %r22;\n\
         \x20   shl.b32 %r23, %r20, 10; cvt.u64.u32 %rd17, %r23; add.u64 %rd17, %rd_x0, %rd17;"
    );
    for j in 0..4 {
        let _ = writeln!(
            out,
            "    mov.u32 %rw, 0; mov.u32 %rs, 0;\n\
             \x20   add.u64 %rd18, %rd_w{j}, %rd15; @%pn{j} ld.global.nc.u32 %rw, [%rd18];\n\
             \x20   add.u64 %rd19, %rd_s{j}, %rd16; @%pn{j} ld.global.nc.u8  %rs, [%rd19];"
        );
        emit_unpack_nvfp4x8(&mut out, "%fsc2");
        let _ = writeln!(out, "    mov.u64 %rd19, %rd17;");
        for r in 0..8 {
            let fa = r * 4 + j;
            if r > 0 {
                let _ = writeln!(
                    out,
                    "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_N4_C{j}_DONE;\n\
                     \x20   add.u64 %rd19, %rd19, %rd_xs;"
                );
            }
            let _ = writeln!(
                out,
                "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd19 +  0];\n\
                 \x20   ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd19 + 16];\n\
                 \x20   mul.rn.f32 %ft0, %fw0, %fx0;\n\
                 \x20   fma.rn.f32 %ft0, %fw1, %fx1, %ft0;\n\
                 \x20   fma.rn.f32 %ft0, %fw2, %fx2, %ft0;\n\
                 \x20   fma.rn.f32 %ft0, %fw3, %fx3, %ft0;\n\
                 \x20   fma.rn.f32 %ft0, %fw4, %fx4, %ft0;\n\
                 \x20   fma.rn.f32 %ft0, %fw5, %fx5, %ft0;\n\
                 \x20   fma.rn.f32 %ft0, %fw6, %fx6, %ft0;\n\
                 \x20   fma.rn.f32 %ft0, %fw7, %fx7, %ft0;\n\
                 \x20   fma.rn.f32 %fa{fa}, %ft0, %fws, %fa{fa};"
            );
        }
        let _ = writeln!(out, "L_N4_C{j}_DONE:");
    }
    let _ = writeln!(
        out,
        "    add.u32 %r20, %r20, 4; bra L_N4_KB_GEN;\n\
         L_N4_RED:\n\
         \x20   mov.u64 %rd20, s_red; setp.eq.u32 %p2, %r2, 0;"
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_N4_RED_SYNC;");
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
        "L_N4_RED_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ge.u32 %p3, %r0, 32; @%p3 bra L_N4_EXIT;\n\
         \x20   shr.u32 %r23, %r0, 2; and.b32 %r24, %r0, 3;\n\
         \x20   setp.ge.u32 %p4, %r23, %r13; @%p4 bra L_N4_EXIT;\n\
         \x20   add.u32 %r25, %r5, %r24; setp.ge.u32 %p5, %r25, %r11; @%p5 bra L_N4_EXIT;\n\
         \x20   shl.b32 %r26, %r0, 4; cvt.u64.u32 %rd22, %r26; add.u64 %rd22, %rd20, %rd22;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd22];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;\n\
         \x20   add.u32 %r27, %r6, %r23;\n\
         \x20   mul.wide.u32 %rd23, %r27, %r11; cvt.u64.u32 %rd24, %r25; add.u64 %rd23, %rd23, %rd24;\n\
         \x20   shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd3, %rd23;\n\
         \x20   setp.eq.u64 %p6, %rd4, 0; @%p6 bra L_N4_ST;\n\
         \x20   cvt.u64.u32 %rd25, %r27; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;\n\
         \x20   ld.global.nc.f32 %fx1, [%rd25]; ld.global.f32 %fx2, [%rd23];\n\
         \x20   fma.rn.f32 %fx0, %fx0, %fx1, %fx2;\n\
         L_N4_ST:\n\
         \x20   st.global.f32 [%rd23], %fx0;\n\
         L_N4_EXIT:\n\
         \x20   ret;\n\
         }}"
    );

    // Kernel 6: sm120_nvfp4_swiglu_gu_bn2_sk4_bm8_f32
    // Zero-shuffle fused Gate+Up+SwiGLU NVFP4-g16 decode (BN=2, BM=8, SK=4, K % 256 == 0, 512 B SMEM).
    let _ = writeln!(
        out,
        "\n// ============================================================================\n\
         // 6. sm120_nvfp4_swiglu_gu_bn2_sk4_bm8_f32\n\
         //    Grid: (ceil(N/2), ceil(M/8), 1), Block: 128, SMEM: 512 B, K % 256 == 0\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_swiglu_gu_bn2_sk4_bm8_f32(\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_wg, .param .u64 p_sg, .param .f32 p_s2g,\n\
         \x20   .param .u64 p_wu, .param .u64 p_su, .param .f32 p_s2u,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u32 p_M,\n\
         \x20   .param .u32 p_N,\n\
         \x20   .param .u32 p_K\n\
         )\n\
         {{\n\
         \x20   .shared .align 16 .f32 s_red[128];\n\
         \x20   .reg .pred %p<6>, %pn<2>, %p_m1;\n\
         \x20   .reg .b16  %he<2>, %hs<4>;\n\
         \x20   .reg .b32  %hf<4>;\n\
         \x20   .reg .u32  %r<44>, %rw, %rw_hi, %rs;\n\
         \x20   .reg .u64  %rd<28>, %rd_wg<2>, %rd_sg<2>, %rd_wu<2>, %rd_su<2>, %rd_x0, %rd_xs;\n\
         \x20   .reg .f32  %fg<16>, %fu<16>, %fw<8>, %fx<8>, %ft0, %ft1, %fws, %fs2g, %fs2u;\n\
         \x20   ld.param.u64 %rd0, [p_x];\n\
         \x20   ld.param.u64 %rd1, [p_wg]; ld.param.u64 %rd2, [p_sg]; ld.param.f32 %fs2g, [p_s2g];\n\
         \x20   ld.param.u64 %rd4, [p_wu]; ld.param.u64 %rd5, [p_su]; ld.param.f32 %fs2u, [p_s2u];\n\
         \x20   ld.param.u64 %rd3, [p_out];\n\
         \x20   ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
         \x20   mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
         \x20   mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 1; // cta_n = ctaid.x * 2\n\
         \x20   mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3; // cta_m = ctaid.y * 8\n\
         \x20   sub.u32 %r13, %r10, %r6; min.u32 %r13, %r13, 8;\n\
         \x20   shr.u32 %r14, %r12, 8; shr.u32 %r15, %r12, 1; shr.u32 %r16, %r12, 4;\n\
         \x20   add.u32 %r17, %r5, 0; setp.lt.u32 %pn0, %r17, %r11;\n\
         \x20   add.u32 %r17, %r5, 1; setp.lt.u32 %pn1, %r17, %r11;\n\
         \x20   shl.b32 %r17, %r2, 2; shr.u32 %r18, %r2, 1; shl.b32 %r19, %r2, 3;\n\
         \x20   cvt.u64.u32 %rd10, %r15;\n\
         \x20   mul.wide.u32 %rd11, %r5, %r15; cvt.u64.u32 %rd12, %r17; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   add.u64 %rd_wg0, %rd1, %rd11; add.u64 %rd_wg1, %rd_wg0, %rd10;\n\
         \x20   add.u64 %rd_wu0, %rd4, %rd11; add.u64 %rd_wu1, %rd_wu0, %rd10;\n\
         \x20   cvt.u64.u32 %rd10, %r16;\n\
         \x20   mul.wide.u32 %rd11, %r5, %r16; cvt.u64.u32 %rd12, %r18; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   add.u64 %rd_sg0, %rd2, %rd11; add.u64 %rd_sg1, %rd_sg0, %rd10;\n\
         \x20   add.u64 %rd_su0, %rd5, %rd11; add.u64 %rd_su1, %rd_su0, %rd10;\n\
         \x20   cvt.u64.u32 %rd12, %r19; mul.wide.u32 %rd13, %r6, %r12; add.u64 %rd13, %rd13, %rd12; shl.b64 %rd13, %rd13, 2;\n\
         \x20   add.u64 %rd_x0, %rd0, %rd13;\n\
         \x20   cvt.u64.u32 %rd_xs, %r12; shl.b64 %rd_xs, %rd_xs, 2;"
    );
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fg{i}, 0.0; mov.f32 %fu{i}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    setp.eq.u32 %p_m1, %r13, 1;\n\
         \x20   mov.u32 %r20, %r1;\n\
         \x20   @!%p_m1 bra L_SW_KB_GEN;\n\
         L_SW_KB_M1:\n\
         \x20   setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_SW_RED;\n\
         \x20   shl.b32 %r21, %r20, 7; cvt.u64.u32 %rd15, %r21;\n\
         \x20   shl.b32 %r22, %r20, 4; cvt.u64.u32 %rd16, %r22;\n\
         \x20   shl.b32 %r23, %r20, 10; cvt.u64.u32 %rd17, %r23; add.u64 %rd17, %rd_x0, %rd17;\n\
         \x20   ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd17 +  0];\n\
         \x20   ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd17 + 16];"
    );
    for (is_u, w_pfx, s_pfx, s2r, acc_pfx) in [
        (false, "%rd_wg", "%rd_sg", "%fs2g", "%fg"),
        (true, "%rd_wu", "%rd_su", "%fs2u", "%fu"),
    ] {
        let _ = is_u;
        for j in 0..2 {
            let _ = writeln!(
                out,
                "    mov.u32 %rw, 0; mov.u32 %rs, 0;\n\
                 \x20   add.u64 %rd18, {w_pfx}{j}, %rd15; @%pn{j} ld.global.nc.u32 %rw, [%rd18];\n\
                 \x20   add.u64 %rd19, {s_pfx}{j}, %rd16; @%pn{j} ld.global.nc.u8  %rs, [%rd19];"
            );
            emit_unpack_nvfp4x8(&mut out, s2r);
            let _ = writeln!(
                out,
                "    mul.rn.f32 %ft0, %fw0, %fx0;\n\
                 \x20   fma.rn.f32 %ft0, %fw1, %fx1, %ft0;\n\
                 \x20   fma.rn.f32 %ft0, %fw2, %fx2, %ft0;\n\
                 \x20   fma.rn.f32 %ft0, %fw3, %fx3, %ft0;\n\
                 \x20   fma.rn.f32 %ft0, %fw4, %fx4, %ft0;\n\
                 \x20   fma.rn.f32 %ft0, %fw5, %fx5, %ft0;\n\
                 \x20   fma.rn.f32 %ft0, %fw6, %fx6, %ft0;\n\
                 \x20   fma.rn.f32 %ft0, %fw7, %fx7, %ft0;\n\
                 \x20   fma.rn.f32 {acc_pfx}{j}, %ft0, %fws, {acc_pfx}{j};"
            );
        }
    }
    let _ = writeln!(
        out,
        "    add.u32 %r20, %r20, 4; bra L_SW_KB_M1;\n\
         L_SW_KB_GEN:\n\
         \x20   setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_SW_RED;\n\
         \x20   shl.b32 %r21, %r20, 7; cvt.u64.u32 %rd15, %r21;\n\
         \x20   shl.b32 %r22, %r20, 4; cvt.u64.u32 %rd16, %r22;\n\
         \x20   shl.b32 %r23, %r20, 10; cvt.u64.u32 %rd17, %r23; add.u64 %rd17, %rd_x0, %rd17;"
    );
    for (tag, w_pfx, s_pfx, s2r, acc_pfx) in [
        ("G", "%rd_wg", "%rd_sg", "%fs2g", "%fg"),
        ("U", "%rd_wu", "%rd_su", "%fs2u", "%fu"),
    ] {
        for j in 0..2 {
            let _ = writeln!(
                out,
                "    mov.u32 %rw, 0; mov.u32 %rs, 0;\n\
                 \x20   add.u64 %rd18, {w_pfx}{j}, %rd15; @%pn{j} ld.global.nc.u32 %rw, [%rd18];\n\
                 \x20   add.u64 %rd19, {s_pfx}{j}, %rd16; @%pn{j} ld.global.nc.u8  %rs, [%rd19];"
            );
            emit_unpack_nvfp4x8(&mut out, s2r);
            let _ = writeln!(out, "    mov.u64 %rd19, %rd17;");
            for r in 0..8 {
                let fa = r * 2 + j;
                if r > 0 {
                    let _ = writeln!(
                        out,
                        "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_SW_{tag}{j}_DONE;\n\
                         \x20   add.u64 %rd19, %rd19, %rd_xs;"
                    );
                }
                let _ = writeln!(
                    out,
                    "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd19 +  0];\n\
                     \x20   ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd19 + 16];\n\
                     \x20   mul.rn.f32 %ft0, %fw0, %fx0;\n\
                     \x20   fma.rn.f32 %ft0, %fw1, %fx1, %ft0;\n\
                     \x20   fma.rn.f32 %ft0, %fw2, %fx2, %ft0;\n\
                     \x20   fma.rn.f32 %ft0, %fw3, %fx3, %ft0;\n\
                     \x20   fma.rn.f32 %ft0, %fw4, %fx4, %ft0;\n\
                     \x20   fma.rn.f32 %ft0, %fw5, %fx5, %ft0;\n\
                     \x20   fma.rn.f32 %ft0, %fw6, %fx6, %ft0;\n\
                     \x20   fma.rn.f32 %ft0, %fw7, %fx7, %ft0;\n\
                     \x20   fma.rn.f32 {acc_pfx}{fa}, %ft0, %fws, {acc_pfx}{fa};"
                );
            }
            let _ = writeln!(out, "L_SW_{tag}{j}_DONE:");
        }
    }
    let _ = writeln!(
        out,
        "    add.u32 %r20, %r20, 4; bra L_SW_KB_GEN;\n\
         L_SW_RED:\n\
         \x20   mov.u64 %rd20, s_red; setp.eq.u32 %p2, %r2, 0;"
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_SW_RED_SYNC;");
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
        "L_SW_RED_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ge.u32 %p3, %r0, 16; @%p3 bra L_SW_EXIT;\n\
         \x20   shr.u32 %r23, %r0, 1; and.b32 %r24, %r0, 1;\n\
         \x20   setp.ge.u32 %p4, %r23, %r13; @%p4 bra L_SW_EXIT;\n\
         \x20   add.u32 %r25, %r5, %r24; setp.ge.u32 %p5, %r25, %r11; @%p5 bra L_SW_EXIT;\n\
         \x20   shl.b32 %r26, %r0, 4; cvt.u64.u32 %rd22, %r26; add.u64 %rd22, %rd20, %rd22;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd22 +   0];\n\
         \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd22 + 256];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;\n\
         \x20   add.rn.f32 %fx4, %fx4, %fx5; add.rn.f32 %fx6, %fx6, %fx7; add.rn.f32 %fx4, %fx4, %fx6;\n\
         \x20   mul.rn.f32 %ft0, %fx0, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft0; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1;\n\
         \x20   mul.rn.f32 %fx0, %fx0, %ft1;\n\
         \x20   mul.rn.f32 %fx0, %fx0, %fx4;\n\
         \x20   add.u32 %r27, %r6, %r23;\n\
         \x20   mul.wide.u32 %rd23, %r27, %r11; cvt.u64.u32 %rd24, %r25; add.u64 %rd23, %rd23, %rd24;\n\
         \x20   shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd3, %rd23;\n\
         \x20   st.global.f32 [%rd23], %fx0;\n\
         L_SW_EXIT:\n\
         \x20   ret;\n\
         }}"
    );

    out
}

/// Build native Blackwell PTX 8.7 (`sm_120a` or `sm_121a`) with hardware `cvt.rn.f16x2.e4m3x2` + `cvt.rn.f16x2.e2m1x2`.
pub fn build_native_blackwell_ptx(target_arch: &str) -> String {
    let raw = build_raw_ptx();
    let mut out = String::with_capacity(raw.len() + 4096);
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
    out
}

/// Build portable SM80/SM86/SM89 fallback PTX (reuses `build_sm80_safe_fp8_fp4_ptx` for bit-exact PRMT decode).
pub fn build_portable_ptx(cc_major: u32, cc_minor: u32) -> String {
    let raw = build_raw_ptx();
    let mut pre = String::with_capacity(raw.len() + 4096);
    for line in raw.lines() {
        let trim = line.trim();
        if let Some(rest) = trim.strip_prefix("// @SM120_E2M1X4_F16X2 ") {
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 3);
            let _ = writeln!(pre, "    // @E2M1X4_F16X2 {} {} {} %r38 %r39 %r40", t[0], t[1], t[2]);
            continue;
        }
        pre.push_str(line);
        pre.push('\n');
    }
    crate::build_sm80_safe_fp8_fp4_ptx(&pre, cc_major, cc_minor)
}
