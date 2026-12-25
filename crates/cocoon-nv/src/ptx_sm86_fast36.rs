//! Ampere `sm_86` fast36 decode kernels (`cycle3-r113`, strict 0-ULP bit-identical to `fast29`/`fast31`):
//!
//! 1. `sm86_bf16_smalln_pair_bn4_bm8_f32`:
//!    - Replaces `sm86_bf16_smalln_pair_bm8_f32` (`Grid=(64,1,1)`, 4-way uncoalesced `X` read 64x per layer,
//!      `0.580 ms` across 30 GDN layers in `r112_rtx3090_b8_profile.log`) with a `BN=4` cooperative-SMEM
//!      kernel (`Grid=((na+nb)/4, 1, 1)`, `Block=128`, `s_x[8192]` = 32 KiB).
//!    - Loads `X` (`[M, 1024]` chunk) with 100%-coalesced `ld.global.nc.v4.f32` ONCE per 4 output rows
//!      (16x fewer `X` L2/DRAM transactions) while preserving exact per-thread FMA order, warp butterfly,
//!      and 4-warp tree reduction -> strict 0-ULP bit-identical to `q4_bf16_gemm_ab_pair_f32`.
//! 2. `sm86_nvfp4_moe_ptrtbl_zstc_down_bn128_256_v5_f32`:
//!    - Upgrades `sm86_nvfp4_moe_ptrtbl_zstc_down_bn64_v4_f32` (`Grid=(H/64, grid_y, 1)`, `Block=128`,
//!      `0.802 ms` in `r112`) to a 2-quad `256`-thread `BN=128` kernel (`Grid=(H/128, grid_y, 1)`, `Block=256`).
//!    - Halves total MoE down CTAs (`2048 -> 1024`) and halves `d_moe_act` F32->FP16 loads/conversions via
//!      cooperative 256-thread staging into `s_buf[0..8192]` (reused as `2 x 8192 B` `s_red` in epilogue).
//!    - Identical MMA operand order, split-K=4 tree reduction, and `scale2`/`weight` scaling -> strict 0-ULP.

use std::fmt::Write;

pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm86_fast36.rs").replace("\r\n", "\n").into_bytes()
}

pub fn build_sm86_fast36_ptx(cc_major: u32, cc_minor: u32) -> String {
    let mut out = String::with_capacity(96 * 1024);
    out.push_str(
        ".version 8.0\n\
         .target sm_80\n\
         .address_size 64\n\n",
    );

    // ========================================================================
    // 1. sm86_bf16_smalln_pair_bn4_bm8_f32
    //    Grid: ((na + nb) / 4, 1, 1), Block: (128, 1, 1).
    //    Requires: 1 <= M <= 8, na % 4 == 0, nb % 4 == 0, K % 8 == 0.
    //    0-ULP bit-identical to `sm86_bf16_smalln_pair_bm8_f32` & `q4_bf16_gemm_ab_pair_f32`.
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_bf16_smalln_pair_bn4_bm8_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wa, .param .u64 p_oa, .param .u32 p_na,\n\
             .param .u64 p_wb, .param .u64 p_ob, .param .u32 p_nb,\n\
             .param .u32 p_M, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .f32 s_x[8192];\n\
             .reg .pred %p<6>, %pq<8>;\n\
             .reg .u32 %r<32>;\n\
             .reg .u64 %rd<22>;\n\
             .reg .f32 %fa0_<8>, %fa1_<8>, %fa2_<8>, %fa3_<8>;\n\
             .reg .f32 %fw<8>, %fx<8>, %ft<4>;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r13, [p_na];\n\
             mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 2;\n\
             setp.lt.u32 %p0, %r3, %r13;\n\
             @%p0 bra L_BP4_A;\n\
             sub.u32 %r3, %r3, %r13;\n\
             ld.param.u64 %rd1, [p_wb]; ld.param.u64 %rd2, [p_ob]; ld.param.u32 %r11, [p_nb];\n\
             bra L_BP4_SEL;\n\
         L_BP4_A:\n\
             ld.param.u64 %rd1, [p_wa]; ld.param.u64 %rd2, [p_oa]; mov.u32 %r11, %r13;\n\
         L_BP4_SEL:\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             // W row stride in bytes = K * 2; base ptr for row r3\n\
             cvt.u64.u32 %rd13, %r12; shl.b64 %rd13, %rd13, 1;\n\
             mul.wide.u32 %rd4, %r3, %r12; shl.b64 %rd4, %rd4, 1; add.u64 %rd4, %rd1, %rd4;\n\
             // X row stride in bytes = K * 4\n\
             cvt.u64.u32 %rd14, %r12; shl.b64 %rd14, %rd14, 2;\n\
             // SMEM pointers: coalesced store at tid*4 floats (16B), per-thread FMA read at tid*8 floats (32B)\n\
             mov.u64 %rd15, s_x;\n\
             shl.b32 %r6, %r0, 4; cvt.u64.u32 %rd16, %r6; add.u64 %rd16, %rd15, %rd16;\n\
             shl.b32 %r7, %r0, 5; cvt.u64.u32 %rd17, %r7; add.u64 %rd17, %rd15, %rd17;\n",
    );
    for mi in 0..8usize {
        let _ = writeln!(
            out,
            "    setp.lt.u32 %pq{mi}, {mi}, %r10;\n\
             \x20   mov.f32 %fa0_{mi}, 0.0; mov.f32 %fa1_{mi}, 0.0; mov.f32 %fa2_{mi}, 0.0; mov.f32 %fa3_{mi}, 0.0;"
        );
    }
    out.push_str(
        "    mov.u32 %r15, 0;\n\
         L_BP4_KLOOP:\n\
             setp.ge.u32 %p0, %r15, %r12;\n\
             @%p0 bra L_BP4_RED;\n\
             // 1. Coalesced cooperative load of X[0..M, r15 .. r15+1024) into s_x[8][1024]\n\
             shl.b32 %r16, %r0, 2; add.u32 %r16, %r15, %r16;\n\
             add.u32 %r17, %r16, 512;\n\
             setp.lt.u32 %p2, %r16, %r12;\n\
             setp.lt.u32 %p3, %r17, %r12;\n\
             cvt.u64.u32 %rd8, %r16; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd0, %rd8;\n",
    );
    for mi in 0..8usize {
        let sm_off0 = mi * 4096;
        let sm_off1 = sm_off0 + 2048;
        let _ = writeln!(
            out,
            "    and.pred %p4, %pq{mi}, %p2;\n\
             \x20   and.pred %p5, %pq{mi}, %p3;\n\
             \x20   @%p4 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd8];\n\
             \x20   @%p5 ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd8 + 2048];\n\
             \x20   @%p4 st.shared.v4.f32 [%rd16 + {sm_off0}], {{%fx0, %fx1, %fx2, %fx3}};\n\
             \x20   @%p5 st.shared.v4.f32 [%rd16 + {sm_off1}], {{%fx4, %fx5, %fx6, %fx7}};"
        );
        if mi < 7 {
            out.push_str("    add.u64 %rd8, %rd8, %rd14;\n");
        }
    }
    out.push_str(
        "    bar.sync 0;\n\
             // 2. Thread tid processes k = r15 + tid*8 .. +7 across 4 W rows (exact 0-ULP order)\n\
             shl.b32 %r5, %r0, 3; add.u32 %r5, %r15, %r5;\n\
             setp.lt.u32 %p1, %r5, %r12;\n\
             @!%p1 bra L_BP4_KNEXT;\n\
             cvt.u64.u32 %rd6, %r5; shl.b64 %rd6, %rd6, 1; add.u64 %rd7, %rd4, %rd6;\n",
    );
    for row in 0..4usize {
        out.push_str(
            "    ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd7];\n\
                 shl.b32 %r24, %r20, 16; mov.b32 %fw0, %r24; and.b32 %r24, %r20, 0xFFFF0000; mov.b32 %fw1, %r24;\n\
                 shl.b32 %r24, %r21, 16; mov.b32 %fw2, %r24; and.b32 %r24, %r21, 0xFFFF0000; mov.b32 %fw3, %r24;\n\
                 shl.b32 %r24, %r22, 16; mov.b32 %fw4, %r24; and.b32 %r24, %r22, 0xFFFF0000; mov.b32 %fw5, %r24;\n\
                 shl.b32 %r24, %r23, 16; mov.b32 %fw6, %r24; and.b32 %r24, %r23, 0xFFFF0000; mov.b32 %fw7, %r24;\n",
        );
        for mi in 0..8usize {
            let so0 = mi * 4096;
            let so1 = so0 + 16;
            let _ = writeln!(
                out,
                "    @%pq{mi} ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd17 + {so0}];\n\
                 \x20   @%pq{mi} ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd17 + {so1}];\n\
                 \x20   @%pq{mi} fma.rn.f32 %fa{row}_{mi}, %fw0, %fx0, %fa{row}_{mi}; @%pq{mi} fma.rn.f32 %fa{row}_{mi}, %fw1, %fx1, %fa{row}_{mi};\n\
                 \x20   @%pq{mi} fma.rn.f32 %fa{row}_{mi}, %fw2, %fx2, %fa{row}_{mi}; @%pq{mi} fma.rn.f32 %fa{row}_{mi}, %fw3, %fx3, %fa{row}_{mi};\n\
                 \x20   @%pq{mi} fma.rn.f32 %fa{row}_{mi}, %fw4, %fx4, %fa{row}_{mi}; @%pq{mi} fma.rn.f32 %fa{row}_{mi}, %fw5, %fx5, %fa{row}_{mi};\n\
                 \x20   @%pq{mi} fma.rn.f32 %fa{row}_{mi}, %fw6, %fx6, %fa{row}_{mi}; @%pq{mi} fma.rn.f32 %fa{row}_{mi}, %fw7, %fx7, %fa{row}_{mi};"
            );
        }
        if row < 3 {
            out.push_str("    add.u64 %rd7, %rd7, %rd13;\n");
        }
    }
    out.push_str(
        "L_BP4_KNEXT:\n\
             bar.sync 0;\n\
             add.u32 %r15, %r15, 1024;\n\
             bra L_BP4_KLOOP;\n\
         L_BP4_RED:\n\
             setp.eq.u32 %p1, %r2, 0;\n\
             cvt.u64.u32 %rd10, %r1; shl.b64 %rd10, %rd10, 2; add.u64 %rd9, %rd15, %rd10;\n",
    );
    for row in 0..4usize {
        for mi in 0..8usize {
            let off = (row * 8 + mi) * 16;
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %ft0, %fa{row}_{mi}, 16, 0x1f, 0xffffffff; add.f32 %fa{row}_{mi}, %fa{row}_{mi}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fa{row}_{mi},  8, 0x1f, 0xffffffff; add.f32 %fa{row}_{mi}, %fa{row}_{mi}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fa{row}_{mi},  4, 0x1f, 0xffffffff; add.f32 %fa{row}_{mi}, %fa{row}_{mi}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fa{row}_{mi},  2, 0x1f, 0xffffffff; add.f32 %fa{row}_{mi}, %fa{row}_{mi}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fa{row}_{mi},  1, 0x1f, 0xffffffff; add.f32 %fa{row}_{mi}, %fa{row}_{mi}, %ft0;\n\
                 \x20   @%p1 st.shared.f32 [%rd9 + {off}], %fa{row}_{mi};"
            );
        }
    }
    out.push_str(
        "    bar.sync 0;\n\
             setp.ge.u32 %p2, %r0, 32;\n\
             @%p2 bra L_BP4_EXIT;\n\
             shr.u32 %r25, %r0, 3;\n\
             and.b32 %r26, %r0, 7;\n\
             setp.ge.u32 %p3, %r26, %r10;\n\
             @%p3 bra L_BP4_EXIT;\n\
             cvt.u64.u32 %rd10, %r0; shl.b64 %rd10, %rd10, 4; add.u64 %rd9, %rd15, %rd10;\n\
             ld.shared.f32 %ft0, [%rd9 +  0]; ld.shared.f32 %ft1, [%rd9 +  4];\n\
             ld.shared.f32 %ft2, [%rd9 +  8]; ld.shared.f32 %ft3, [%rd9 + 12];\n\
             add.f32 %ft0, %ft0, %ft1; add.f32 %ft2, %ft2, %ft3; add.f32 %ft0, %ft0, %ft2;\n\
             add.u32 %r27, %r3, %r25;\n\
             mul.wide.u32 %rd11, %r26, %r11; cvt.u64.u32 %rd12, %r27; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd2, %rd11;\n\
             st.global.f32 [%rd11], %ft0;\n\
         L_BP4_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 2. sm86_nvfp4_moe_ptrtbl_zstc_down_bn128_256_v5_f32
    //    Grid: (H / 128, grid_y, 1), Block: (256, 1, 1) (2 quads x 4 warps = 128 cols/CTA).
    //    Requires: H % 128 == 0, I == 512.
    //    0-ULP bit-identical to `sm86_nvfp4_moe_ptrtbl_zstc_down_bn64_v4_f32`.
    // ========================================================================
    let emit_moe_xb_substeps = |out: &mut String, w_pfx: &str, acc: &str| {
        for sub in 0..8usize {
            let wa = format!("{w_pfx}{}", sub >> 1);
            let wb = format!("{w_pfx}{}", 4 + (sub >> 1));
            let is_hi = (sub & 1) != 0;
            let sca = if sub < 4 { "%sca0" } else { "%sca1" };
            let scb = if sub < 4 { "%scb0" } else { "%scb1" };
            let (b0, b1) = (sub * 2, sub * 2 + 1);
            if is_hi {
                let _ = writeln!(
                    out,
                    "    shr.u32 %r42, {wa}, 16;\n\
                     \x20   // @E2M1X4_F16X2 %r42 %ma0 %ma2 %rt0 %rt1 %rt2\n\
                     \x20   shr.u32 %r42, {wb}, 16;\n\
                     \x20   // @E2M1X4_F16X2 %r42 %ma1 %ma3 %rt0 %rt1 %rt2"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    // @E2M1X4_F16X2 {wa} %ma0 %ma2 %rt0 %rt1 %rt2\n\
                     \x20   // @E2M1X4_F16X2 {wb} %ma1 %ma3 %rt0 %rt1 %rt2"
                );
            }
            let _ = writeln!(
                out,
                "    mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{b0}, %xb{b1}}}, {acc};"
            );
        }
    };

    out.push_str(
        ".visible .entry sm86_nvfp4_moe_ptrtbl_zstc_down_bn128_256_v5_f32(\n\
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
             .shared .align 16 .b8 s_buf[16384];\n\
             .reg .pred %p<10>, %pr0;\n\
             .reg .b16  %hsa0, %hsa1, %hsna0, %hsna1;\n\
             .reg .b32  %ma<4>, %xb<16>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<44>, %rw<8>, %rwn<8>, %rt<3>;\n\
             .reg .u64  %rd<26>;\n\
             .reg .f32  %fa<4>, %fx<8>, %fsc2, %fw;\n\
             ld.param.u64 %rd0,  [p_act_in];\n\
             ld.param.u64 %rd1,  [p_slab];\n\
             ld.param.u64 %rd20, [p_ptrs];\n\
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
             setp.eq.u32 %p0, %r35, 0xffffffff; @%p0 bra L_MDN36_EXIT;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_MDN36_EXIT;\n\
             setp.ne.u64 %p0, %rd20, 0; @%p0 bra L_MDN36_PTRS;\n\
             cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd18; add.u64 %rd8, %rd1, %rd8;\n\
             bra L_MDN36_BASE_OK;\n\
         L_MDN36_PTRS:\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd20, %rd8;\n\
             ld.global.nc.u64 %rd8, [%rd8];\n\
             setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_MDN36_EXIT;\n\
         L_MDN36_BASE_OK:\n\
             mul.lo.u32 %r37, %r35, 3;\n\
             cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;\n\
             ld.global.nc.f32 %fsc2, [%rd9 + 8];\n\
             // Thread geometry: 2 quads (r38=0..1), local warp r1=0..3, lane r2=0..31\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r38, %r0, 7; and.b32 %r39, %r0, 127;\n\
             shr.u32 %r1, %r39, 5; and.b32 %r2, %r39, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             // Cooperative X load geometry: 8 rows (r40 = tid >> 5), 32 threads/row (r41 = tid & 31, 16 floats/thr)\n\
             shr.u32 %r40, %r0, 5; and.b32 %r41, %r0, 31;\n\
             // Output column base = ctaid.x * 128 + quad * 64\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 7;\n\
             shl.b32 %r42, %r38, 6; add.u32 %r5, %r5, %r42;\n\
             add.u32 %r7, %r5, %r3;\n\
             shl.b32 %r8, %r1, 4; add.u32 %r8, %r7, %r8;\n\
             shl.b32 %r9, %r1, 6; shl.b32 %r16, %r4, 4; add.u32 %r9, %r9, %r16;\n\
             mul.wide.u32 %rd9, %r7, 256; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;\n\
             cvt.u64.u32 %rd5, %r26; add.u64 %rd5, %rd8, %rd5; add.u64 %rd5, %rd5, %rd9;\n\
             shl.b32 %r9, %r1, 3; shl.b32 %r16, %r4, 1; add.u32 %r9, %r9, %r16;\n\
             mul.wide.u32 %rd9, %r7, 32; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;\n\
             cvt.u64.u32 %rd6, %r27; add.u64 %rd6, %rd8, %rd6; add.u64 %rd6, %rd6, %rd9;\n\
             mul.wide.u32 %rd9, %r35, %r34; shl.b64 %rd9, %rd9, 2;\n\
             add.u64 %rd14, %rd3, %rd9; add.u64 %rd15, %rd4, %rd9;\n\
             mov.u64 %rd19, s_buf;\n\
             // Cooperative X store ptr: s_buf + r40*1024 + r41*32\n\
             shl.b32 %r28, %r40, 10; shl.b32 %r29, %r41, 5; add.u32 %r28, %r28, %r29;\n\
             cvt.u64.u32 %rd23, %r28; add.u64 %rd23, %rd19, %rd23;\n\
             // Quad X read ptr: s_buf + r3*1024 + (r1*128 + r4*32)*2 = s_buf + r3*1024 + r1*256 + r4*64\n\
             shl.b32 %r28, %r3, 10; shl.b32 %r29, %r1, 8; add.u32 %r28, %r28, %r29;\n\
             shl.b32 %r29, %r4, 6; add.u32 %r28, %r28, %r29;\n\
             cvt.u64.u32 %rd24, %r28; add.u64 %rd24, %rd19, %rd24;\n\
             // Disjoint 8 KiB reduction buffers per quad: base = s_buf + quad*8192\n\
             shl.b32 %r43, %r38, 13; cvt.u64.u32 %rd25, %r43; add.u64 %rd25, %rd19, %rd25;\n\
             shl.b32 %r28, %r1, 9; shl.b32 %r29, %r2, 4; add.u32 %r28, %r28, %r29;\n\
             cvt.u64.u32 %rd21, %r28; add.u64 %rd21, %rd25, %rd21;\n\
             shl.b32 %r28, %r1, 11; add.u32 %r28, %r28, %r29;\n\
             cvt.u64.u32 %rd22, %r28; add.u64 %rd22, %rd25, %rd22;\n\
             mov.u32 %r6, 0;\n\
         L_MDN36_T0:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_MDN36_EXIT;\n\
             // Hoist tile 0 W+S DRAM loads for both quads BEFORE cooperative X staging!\n\
             ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd5 +    0];\n\
             ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd5 + 2048];\n\
             ld.global.nc.b16 %hsa0, [%rd6 +   0];\n\
             ld.global.nc.b16 %hsa1, [%rd6 + 256];\n\
             // Cooperative 256-thread load of X[r6..r6+8, 0..512) -> FP16 in s_buf[0..8192]\n\
             add.u32 %r17, %r6, %r40; setp.lt.u32 %pr0, %r17, %r10;\n\
             mov.b32 %xb0, 0; mov.b32 %xb1, 0; mov.b32 %xb2, 0; mov.b32 %xb3, 0;\n\
             mov.b32 %xb4, 0; mov.b32 %xb5, 0; mov.b32 %xb6, 0; mov.b32 %xb7, 0;\n\
             @!%pr0 bra L_MDN36_XST;\n\
             cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd14, %rd9;\n\
             ld.global.nc.u32 %r17, [%rd9];\n\
             shl.b32 %r18, %r41, 4;\n\
             mul.wide.u32 %rd7, %r17, 512; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd7 +  0];\n\
             cvt.rn.f16x2.f32 %xb0, %fx1, %fx0; cvt.rn.f16x2.f32 %xb1, %fx3, %fx2;\n\
             ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd7 + 16];\n\
             cvt.rn.f16x2.f32 %xb2, %fx5, %fx4; cvt.rn.f16x2.f32 %xb3, %fx7, %fx6;\n\
             ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd7 + 32];\n\
             cvt.rn.f16x2.f32 %xb4, %fx1, %fx0; cvt.rn.f16x2.f32 %xb5, %fx3, %fx2;\n\
             ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd7 + 48];\n\
             cvt.rn.f16x2.f32 %xb6, %fx5, %fx4; cvt.rn.f16x2.f32 %xb7, %fx7, %fx6;\n\
         L_MDN36_XST:\n\
             st.shared.v4.b32 [%rd23 +  0], {%xb0, %xb1, %xb2, %xb3};\n\
             st.shared.v4.b32 [%rd23 + 16], {%xb4, %xb5, %xb6, %xb7};\n\
             bar.sync 0;\n\
             ld.shared.v4.b32 {%xb0,  %xb1,  %xb2,  %xb3},  [%rd24 +  0];\n\
             ld.shared.v4.b32 {%xb4,  %xb5,  %xb6,  %xb7},  [%rd24 + 16];\n\
             ld.shared.v4.b32 {%xb8,  %xb9,  %xb10, %xb11}, [%rd24 + 32];\n\
             ld.shared.v4.b32 {%xb12, %xb13, %xb14, %xb15}, [%rd24 + 48];\n\
             bar.sync 0;\n",
    );
    for tile in 0..4usize {
        let sr = tile * 2048;
        let (cw, ch0, ch1, nw, nh0, nh1) = if (tile & 1) == 0 {
            ("%rw", "%hsa0", "%hsa1", "%rwn", "%hsna0", "%hsna1")
        } else {
            ("%rwn", "%hsna0", "%hsna1", "%rw", "%hsa0", "%hsa1")
        };
        if tile < 3 {
            let nw0 = (tile + 1) * 4096;
            let nw8 = nw0 + 2048;
            let ns0 = (tile + 1) * 512;
            let ns8 = ns0 + 256;
            let _ = writeln!(
                out,
                "    ld.global.nc.v4.u32 {{{nw}0, {nw}1, {nw}2, {nw}3}}, [%rd5 + {nw0}];\n\
                 \x20   ld.global.nc.v4.u32 {{{nw}4, {nw}5, {nw}6, {nw}7}}, [%rd5 + {nw8}];\n\
                 \x20   ld.global.nc.b16 {nh0}, [%rd6 + {ns0}];\n\
                 \x20   ld.global.nc.b16 {nh1}, [%rd6 + {ns8}];"
            );
        }
        let _ = writeln!(
            out,
            "    // @E4M3X2_F16X2 {ch0} %sca\n\
             \x20   // @E4M3X2_F16X2 {ch1} %scb\n\
             \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             \x20   prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n\
             \x20   mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;"
        );
        emit_moe_xb_substeps(&mut out, cw, "{%fa0, %fa1, %fa2, %fa3}");
        let _ = writeln!(
            out,
            "    st.shared.v4.f32 [%rd21 + {sr}], {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
             ld.shared.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd22 +    0];\n\
             ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd22 +  512];\n\
             add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
             add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;\n\
             ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd22 + 1024];\n\
             ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd22 + 1536];\n\
             add.rn.f32 %fx4, %fx4, %fx0; add.rn.f32 %fx5, %fx5, %fx1;\n\
             add.rn.f32 %fx6, %fx6, %fx2; add.rn.f32 %fx7, %fx7, %fx3;\n\
             add.rn.f32 %fa0, %fa0, %fx4; add.rn.f32 %fa1, %fa1, %fx5;\n\
             add.rn.f32 %fa2, %fa2, %fx6; add.rn.f32 %fa3, %fa3, %fx7;\n\
             mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             shl.b32 %r28, %r4, 1; add.u32 %r28, %r6, %r28;\n\
             setp.lt.u32 %p3, %r28, %r10; @!%p3 bra L_MDN36_NEXT;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2;\n\
             add.u64 %rd12, %rd14, %rd11; ld.global.nc.u32 %r29, [%rd12];\n\
             add.u64 %rd12, %rd15, %rd11; ld.global.nc.f32 %fw,  [%rd12];\n\
             mul.rn.f32 %fa0, %fa0, %fw; mul.rn.f32 %fa2, %fa2, %fw;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fa0;\n\
             st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r10; @!%p4 bra L_MDN36_NEXT;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2;\n\
             add.u64 %rd12, %rd14, %rd11; ld.global.nc.u32 %r29, [%rd12];\n\
             add.u64 %rd12, %rd15, %rd11; ld.global.nc.f32 %fw,  [%rd12];\n\
             mul.rn.f32 %fa1, %fa1, %fw; mul.rn.f32 %fa3, %fa3, %fw;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fa1;\n\
             st.global.f32 [%rd11 + 32], %fa3;\n\
         L_MDN36_NEXT:\n\
             add.u32 %r6, %r6, 8;\n\
             setp.ge.u32 %p7, %r6, %r10; @%p7 bra L_MDN36_EXIT;\n\
             bar.sync 0;\n\
             bra L_MDN36_T0;\n\
         L_MDN36_EXIT:\n\
             ret;\n}\n\n",
    );

    crate::build_sm80_safe_fp8_fp4_ptx(&out, cc_major, cc_minor)
}
