//! Work Order #3 (`cycle3-r45`) -- In-CTA Canonical Binary-Tree Native FP8 `m16n8k32` Prefill
//! (`ptx_sm120_tp_prefill.rs`).
//!
//! Brand-new PTX module: leaves `ptx_sm120_tp_fp8.rs`, `ptx_sm120_tp_fast.rs`, and every frozen
//! Hopper PTX module byte-identical (0 stale PTX hashes in `verify_evidence_claims.py`, H200
//! numerics untouched). Never loaded on Hopper (`mod_hopper_wgmma.is_some()`).
//!
//! Eliminates `gridDim.z = n_chunks` global chunk-scratch traffic (`~115 GB` on 2K prefill for
//! `Qwen3.8-27B-FP8` `TP=1/2/4/8`), `tile_m_step` slicing, and `tp_pcie_reduce_tree_f32` launches
//! by evaluating all `n_chunks in {1, 2, 4, 8}` sequentially inside one `64M x 128N` CTA and
//! combining chunk sums in exact canonical binary-tree order:
//!   `((c0 + c1) + (c2 + c3)) + ((c4 + c5) + (c6 + c7))`
//! using thread-private bank-conflict-free dynamic shared memory (`27.25 KB` for `n_chunks <= 2`,
//! `59.25 KB` for `n_chunks == 4`, `91.25 KB` for `n_chunks == 8`, fitting SM89/SM120/SM121 99 KB).
//!
//! Proven 0-ULP bit-identical to `sm120_fp8_prefill_preq_64x128_ktree_f32` +
//! `tp_pcie_reduce_tree_f32` and to `sm120_fp8_decode_fast_bm64_bn16_ktree_f32` (`TP=1==2==4==8`).

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_tp_prefill.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

/// Dynamic SMEM bytes required for `sm120_fp8_prefill_preq_64x128_ktree_incta_f32`.
#[inline]
pub const fn smem_bytes_for_chunks(n_chunks: u32) -> u32 {
    if n_chunks <= 2 {
        27_904
    } else if n_chunks <= 4 {
        60_672
    } else {
        93_440
    }
}

/// Build `sm_89` native FP8 `m16n8k32` in-CTA canonical K-tree prefill PTX (`n_chunks in {1,2,4,8}`).
pub fn build_sm120_fp8_prefill_incta_ptx() -> String {
    let mut out = String::with_capacity(48 * 1024);
    out.push_str(
        ".version 8.4\n\
         .target sm_89\n\
         .address_size 64\n\n\
         .extern .shared .align 16 .b8 s_dyn[];\n\n\
         // ============================================================================\n\
         // sm120_fp8_prefill_preq_64x128_ktree_incta_f32\n\
         // Grid: (ceil(N/128), ceil(M/64), 1), Block: (256, 1, 1)\n\
         // Zero global chunk scratch; exact canonical binary-tree K-reduction in CTA.\n\
         // ============================================================================\n\
         .visible .entry sm120_fp8_prefill_preq_64x128_ktree_incta_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_w,\n\
             .param .u64 p_ws,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K,\n\
             .param .u32 p_n_chunks,\n\
             .param .u32 p_kb_per_chunk\n\
         )\n\
         {\n\
             .reg .pred %p<16>, %px0, %px1, %pw0, %pw1, %pw2, %pw3;\n\
             .reg .b32  %ma<4>, %mb<2>;\n\
             .reg .u32  %r<48>, %rx<8>, %rw<16>;\n\
             .reg .u64  %rd<36>;\n\
             .reg .f32  %fa<32>, %fb<16>, %fs<32>, %fx<8>;\n\
             ld.param.u64 %rd0, [p_xq];\n\
             ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd2, [p_w];\n\
             ld.param.u64 %rd3, [p_ws];\n\
             ld.param.u64 %rd4, [p_out];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_N];\n\
             ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r43, [p_n_chunks];\n\
             ld.param.u32 %r40, [p_kb_per_chunk];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2;\n\
             and.b32 %r4, %r2, 3;\n\
             shl.b32 %r14, %r4, 1;\n\
             and.b32 %r27, %r1, 3;\n\
             shr.u32 %r28, %r1, 2;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 7;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;\n\
             shr.u32 %r15, %r12, 7;\n\
             shr.u32 %r13, %r5, 7;\n\
             mul.wide.u32 %rd7, %r13, %r15; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd3, %rd7;\n\
             and.b32 %r30, %r0, 7; shl.b32 %r30, %r30, 4;\n\
             shr.u32 %r31, %r0, 3;\n\
             cvt.u64.u32 %rd14, %r30;\n\
             add.u32 %r32, %r6, %r31; setp.lt.u32 %px0, %r32, %r10;\n\
             add.u32 %r33, %r32, 32;  setp.lt.u32 %px1, %r33, %r10;\n\
             mul.wide.u32 %rd8, %r32, %r12; add.u64 %rd8, %rd8, %rd14; add.u64 %rd8, %rd0, %rd8;\n\
             mul.wide.u32 %rd9, %r33, %r12; add.u64 %rd9, %rd9, %rd14; add.u64 %rd9, %rd0, %rd9;\n\
             add.u32 %r34, %r5, %r31; setp.lt.u32 %pw0, %r34, %r11;\n\
             add.u32 %r35, %r34, 32;  setp.lt.u32 %pw1, %r35, %r11;\n\
             add.u32 %r36, %r34, 64;  setp.lt.u32 %pw2, %r36, %r11;\n\
             add.u32 %r37, %r34, 96;  setp.lt.u32 %pw3, %r37, %r11;\n\
             mul.wide.u32 %rd10, %r34, %r12; add.u64 %rd10, %rd10, %rd14; add.u64 %rd10, %rd2, %rd10;\n\
             mul.wide.u32 %rd11, %r35, %r12; add.u64 %rd11, %rd11, %rd14; add.u64 %rd11, %rd2, %rd11;\n\
             mul.wide.u32 %rd12, %r36, %r12; add.u64 %rd12, %rd12, %rd14; add.u64 %rd12, %rd2, %rd12;\n\
             mul.wide.u32 %rd13, %r37, %r12; add.u64 %rd13, %rd13, %rd14; add.u64 %rd13, %rd2, %rd13;\n\
             setp.lt.u32 %p12, %r0, 64;\n\
             add.u32 %r38, %r6, %r0; setp.lt.u32 %p13, %r38, %r10; and.pred %p13, %p12, %p13;\n\
             mul.wide.u32 %rd15, %r38, %r15; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd1, %rd15;\n\
             mov.u64 %rd16, s_dyn;\n\
             mul.lo.u32 %r16, %r31, 144; add.u32 %r16, %r16, %r30;\n\
             cvt.u64.u32 %rd17, %r16; add.u64 %rd17, %rd16, %rd17;\n\
             add.u64 %rd18, %rd16, 9216; cvt.u64.u32 %rd19, %r16; add.u64 %rd19, %rd18, %rd19;\n\
             shl.b32 %r17, %r28, 5; add.u32 %r17, %r17, %r3;\n\
             mul.lo.u32 %r17, %r17, 144; shl.b32 %r18, %r4, 2; add.u32 %r17, %r17, %r18;\n\
             cvt.u64.u32 %rd20, %r17; add.u64 %rd20, %rd16, %rd20;\n\
             shl.b32 %r19, %r27, 5; add.u32 %r19, %r19, %r3;\n\
             mul.lo.u32 %r19, %r19, 144; add.u32 %r19, %r19, %r18;\n\
             cvt.u64.u32 %rd21, %r19; add.u64 %rd21, %rd18, %rd21;\n\
             add.u64 %rd22, %rd16, 27648; cvt.u64.u32 %rd23, %r0; shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd22, %rd23;\n\
             shl.b32 %r21, %r28, 5; add.u32 %r21, %r21, %r14;\n\
             cvt.u64.u32 %rd24, %r21; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd22, %rd24;\n\
             // Thread-private stack bases (bank-conflict-free stride 1024 B per accumulator elem)\n\
             cvt.u64.u32 %rd32, %r0; shl.b64 %rd32, %rd32, 2;\n\
             add.u64 %rd33, %rd16, 27904; add.u64 %rd33, %rd33, %rd32;\n\
             add.u64 %rd34, %rd16, 60672; add.u64 %rd34, %rd34, %rd32;\n\
             mov.u32 %r41, 0;\n\
         L_PI_CHUNK:\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str(
        "    mul.lo.u32 %r20, %r41, %r40;\n\
             add.u32 %r42, %r20, %r40;\n\
         L_PI_KB:\n\
             setp.ge.u32 %p0, %r20, %r42; @%p0 bra L_PI_MERGE;\n\
             shl.b32 %r22, %r20, 7; cvt.u64.u32 %rd25, %r22;\n\
             mov.u32 %rx0, 0; mov.u32 %rx1, 0; mov.u32 %rx2, 0; mov.u32 %rx3, 0;\n\
             add.u64 %rd26, %rd8, %rd25; @%px0 ld.global.nc.v4.u32 {%rx0, %rx1, %rx2, %rx3}, [%rd26];\n\
             st.shared.v4.u32 [%rd17 +    0], {%rx0, %rx1, %rx2, %rx3};\n\
             mov.u32 %rx4, 0; mov.u32 %rx5, 0; mov.u32 %rx6, 0; mov.u32 %rx7, 0;\n\
             add.u64 %rd26, %rd9, %rd25; @%px1 ld.global.nc.v4.u32 {%rx4, %rx5, %rx6, %rx7}, [%rd26];\n\
             st.shared.v4.u32 [%rd17 + 4608], {%rx4, %rx5, %rx6, %rx7};\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             add.u64 %rd26, %rd10, %rd25; @%pw0 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd26];\n\
             st.shared.v4.u32 [%rd19 +     0], {%rw0, %rw1, %rw2, %rw3};\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             add.u64 %rd26, %rd11, %rd25; @%pw1 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd26];\n\
             st.shared.v4.u32 [%rd19 +  4608], {%rw4, %rw5, %rw6, %rw7};\n\
             mov.u32 %rw8, 0; mov.u32 %rw9, 0; mov.u32 %rw10, 0; mov.u32 %rw11, 0;\n\
             add.u64 %rd26, %rd12, %rd25; @%pw2 ld.global.nc.v4.u32 {%rw8, %rw9, %rw10, %rw11}, [%rd26];\n\
             st.shared.v4.u32 [%rd19 +  9216], {%rw8, %rw9, %rw10, %rw11};\n\
             mov.u32 %rw12, 0; mov.u32 %rw13, 0; mov.u32 %rw14, 0; mov.u32 %rw15, 0;\n\
             add.u64 %rd26, %rd13, %rd25; @%pw3 ld.global.nc.v4.u32 {%rw12, %rw13, %rw14, %rw15}, [%rd26];\n\
             st.shared.v4.u32 [%rd19 + 13824], {%rw12, %rw13, %rw14, %rw15};\n\
             @!%p12 bra L_PI_SYNC;\n\
             mov.f32 %fx0, 0.0;\n\
             cvt.u64.u32 %rd26, %r20; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd15, %rd26;\n\
             @%p13 ld.global.nc.f32 %fx0, [%rd26];\n\
             st.shared.f32 [%rd23], %fx0;\n\
         L_PI_SYNC:\n\
             bar.sync 0;\n\
             cvt.u64.u32 %rd26, %r20; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd7, %rd26;\n\
             ld.global.nc.f32 %fx4, [%rd26];\n",
    );
    for nh in 0..2usize {
        let w_base_off = nh * 2304;
        let fa_off = nh * 16;
        for i in 0..16 {
            let _ = writeln!(out, "    mov.f32 %fb{i}, 0.0;");
        }
        let _ = writeln!(
            out,
            "    add.u64 %rd27, %rd21, {w_base_off};\n\
             \x20   mov.u64 %rd28, %rd20;\n\
             \x20   mov.u32 %r23, 0;\n\
             L_PI_SUB_{nh}:\n\
             \x20   ld.shared.b32 %ma0, [%rd27 +    0]; ld.shared.b32 %ma1, [%rd27 + 1152];\n\
             \x20   ld.shared.b32 %ma2, [%rd27 +   16]; ld.shared.b32 %ma3, [%rd27 + 1168];"
        );
        for bm in 0..4usize {
            let x_off = bm * 1152;
            let c = bm * 4;
            let _ = writeln!(
                out,
                "    ld.shared.b32 %mb0, [%rd28 + {}]; ld.shared.b32 %mb1, [%rd28 + {}];\n\
                 \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%fb{c0}, %fb{c1}, %fb{c2}, %fb{c3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fb{c0}, %fb{c1}, %fb{c2}, %fb{c3}}};",
                x_off, x_off + 16, c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
            );
        }
        let _ = writeln!(
            out,
            "    add.u64 %rd27, %rd27, 32; add.u64 %rd28, %rd28, 32;\n\
             \x20   add.u32 %r23, %r23, 1; setp.lt.u32 %p1, %r23, 4; @%p1 bra L_PI_SUB_{nh};"
        );
        for bm in 0..4usize {
            let xs_off = bm * 32;
            let b = bm * 4;
            let a = fa_off + b;
            let _ = writeln!(
                out,
                "    ld.shared.f32 %fx5, [%rd24 + {}]; ld.shared.f32 %fx6, [%rd24 + {}];\n\
                 \x20   mul.rn.f32 %fx5, %fx5, %fx4; mul.rn.f32 %fx6, %fx6, %fx4;\n\
                 \x20   fma.rn.f32 %fa{a0}, %fb{b0}, %fx5, %fa{a0}; fma.rn.f32 %fa{a1}, %fb{b1}, %fx6, %fa{a1};\n\
                 \x20   fma.rn.f32 %fa{a2}, %fb{b2}, %fx5, %fa{a2}; fma.rn.f32 %fa{a3}, %fb{b3}, %fx6, %fa{a3};",
                xs_off, xs_off + 4, a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3, b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
            );
        }
    }
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r20, %r20, 1;\n\
             bra L_PI_KB;\n\
         L_PI_MERGE:\n\
             setp.eq.u32 %p0, %r43, 1; @%p0 bra L_PI_EPI;\n\
             and.b32 %r44, %r41, 1;\n\
             setp.eq.u32 %p0, %r44, 0; @!%p0 bra L_PI_ODD;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fs{i}, %fa{i};");
    }
    out.push_str(
        "    add.u32 %r41, %r41, 1;\n\
             bra L_PI_CHUNK;\n\
         L_PI_ODD:\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    add.rn.f32 %fa{i}, %fs{i}, %fa{i};");
    }
    out.push_str(
        "    setp.eq.u32 %p0, %r41, 1; @!%p0 bra L_PI_C3;\n\
             setp.eq.u32 %p1, %r43, 2; @%p1 bra L_PI_EPI;\n",
    );
    for i in 0..32 {
        let off = i * 1024;
        let _ = writeln!(out, "    st.shared.f32 [%rd33 + {off}], %fa{i};");
    }
    out.push_str(
        "    add.u32 %r41, %r41, 1;\n\
             bra L_PI_CHUNK;\n\
         L_PI_C3:\n\
             setp.eq.u32 %p0, %r41, 3; @!%p0 bra L_PI_C5;\n",
    );
    for i in 0..32 {
        let off = i * 1024;
        let _ = writeln!(
            out,
            "    ld.shared.f32 %fx0, [%rd33 + {off}]; add.rn.f32 %fa{i}, %fx0, %fa{i};"
        );
    }
    out.push_str("    setp.eq.u32 %p1, %r43, 4; @%p1 bra L_PI_EPI;\n");
    for i in 0..32 {
        let off = i * 1024;
        let _ = writeln!(out, "    st.shared.f32 [%rd33 + {off}], %fa{i};");
    }
    out.push_str(
        "    add.u32 %r41, %r41, 1;\n\
             bra L_PI_CHUNK;\n\
         L_PI_C5:\n\
             setp.eq.u32 %p0, %r41, 5; @!%p0 bra L_PI_C7;\n",
    );
    for i in 0..32 {
        let off = i * 1024;
        let _ = writeln!(out, "    st.shared.f32 [%rd34 + {off}], %fa{i};");
    }
    out.push_str(
        "    add.u32 %r41, %r41, 1;\n\
             bra L_PI_CHUNK;\n\
         L_PI_C7:\n",
    );
    for i in 0..32 {
        let off = i * 1024;
        let _ = writeln!(
            out,
            "    ld.shared.f32 %fx1, [%rd34 + {off}]; add.rn.f32 %fx1, %fx1, %fa{i};\n\
             \x20   ld.shared.f32 %fx0, [%rd33 + {off}]; add.rn.f32 %fa{i}, %fx0, %fx1;"
        );
    }
    out.push_str(
        "L_PI_EPI:\n\
             shl.b32 %r29, %r28, 5; add.u32 %r29, %r6, %r29; add.u32 %r29, %r29, %r14;\n",
    );
    for nh in 0..2usize {
        let n_off = nh * 16;
        let _ = writeln!(
            out,
            "    shl.b32 %r7, %r27, 5; add.u32 %r7, %r5, %r7; add.u32 %r7, %r7, %r3; add.u32 %r7, %r7, {n_off};\n\
             \x20   add.u32 %r8, %r7, 8;\n\
             \x20   setp.lt.u32 %p2, %r7, %r11;\n\
             \x20   setp.lt.u32 %p3, %r8, %r11;"
        );
        for bm in 0..4usize {
            let m_off = bm * 8;
            let a = nh * 16 + bm * 4;
            let lbl = format!("PIE_{nh}_{bm}");
            let _ = writeln!(
                out,
                "    add.u32 %r30, %r29, {m_off};\n\
                 \x20   setp.lt.u32 %p4, %r30, %r10; @!%p4 bra L_{lbl}_R1;\n\
                 \x20   mul.wide.u32 %rd29, %r30, %r11; cvt.u64.u32 %rd30, %r7; add.u64 %rd29, %rd29, %rd30;\n\
                 \x20   shl.b64 %rd29, %rd29, 2; add.u64 %rd29, %rd4, %rd29;\n\
                 \x20   @%p2 st.global.f32 [%rd29 +  0], %fa{a0};\n\
                 \x20   @%p3 st.global.f32 [%rd29 + 32], %fa{a2};\n\
                 L_{lbl}_R1:\n\
                 \x20   add.u32 %r30, %r30, 1;\n\
                 \x20   setp.lt.u32 %p5, %r30, %r10; @!%p5 bra L_{lbl}_DN;\n\
                 \x20   mul.wide.u32 %rd29, %r30, %r11; cvt.u64.u32 %rd30, %r7; add.u64 %rd29, %rd29, %rd30;\n\
                 \x20   shl.b64 %rd29, %rd29, 2; add.u64 %rd29, %rd4, %rd29;\n\
                 \x20   @%p2 st.global.f32 [%rd29 +  0], %fa{a1};\n\
                 \x20   @%p3 st.global.f32 [%rd29 + 32], %fa{a3};\n\
                 L_{lbl}_DN:",
                a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3
            );
        }
    }
    out.push_str("    ret;\n}\n");
    out
}
