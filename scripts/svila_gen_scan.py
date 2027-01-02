#!/usr/bin/env python3
"""Generates the Svila guided exact top-512 selector PTX (`svila_scan.ptx`, embedded in
`crates/cocoon-nv/src/ptx_svila_scan.rs`) for long prefill chunks.

Stages per tile of up to 256 query rows:
  svila_sample  scores a stratified 1/16 sample of the block index
  svila_guess   per row: threshold = rank-80 score of the sample, rounded down
  svila_scan    scores the whole index once, keeps only blocks at or above the threshold
  svila_order   puts the survivors back into index order; a row with <512 or >CAP survivors is flagged
  (q4_qsa_topk_radix picks the exact 512 of the survivors)
  svila_pick    maps survivor positions to block ids
  svila_rescore full scores, only for 16-row groups that contain a flagged row

Any block of the true top-512 scores at least as much as the 512th of >=512 survivors, so the result is exact.
The arithmetic of sample/scan/rescore matches `sm120_qsa_scores_bf16_tc_f32`.

Usage:
  python3 scripts/svila_gen_scan.py --out svila_scan.ptx
  python3 scripts/svila_gen_scan.py --check-rs crates/cocoon-nv/src/ptx_svila_scan.rs
"""
from __future__ import annotations

import argparse
import pathlib
import sys

CAP = 4096
RANK = 80


def scorer(name: str, mode: str) -> str:
    o: list[str] = []
    w = o.append
    extra = {
        "sample": "",
        "scan": ",\n    .param .u64 p_thr, .param .u64 p_cnt, .param .u64 p_dir, .param .u64 p_list, .param .u32 p_words",
        "gated": ",\n    .param .u64 p_flag",
    }[mode]
    w(f""".visible .entry {name}(
    .param .u64 p_q, .param .u64 p_k_comp_bf16, .param .u64 p_block_tables, .param .u64 p_slot_ids, .param .u64 p_pos_arr,
    .param .u64 p_scores, .param .u32 p_row_off, .param .u32 p_tile_m, .param .u32 p_score_stride, .param .u32 p_max_blocks, .param .u32 p_topk{extra}
)
{{
    .shared .align 16 .b8 s_k[8704];
    .reg .pred %p<12>, %p_qu, %p_ql, %p_pg, %p_v0, %p_v1, %q<20>;
    .reg .b32 %qa<32>, %mb<2>;
    .reg .u32 %r<44>, %rw<4>, %x<40>;
    .reg .u64 %rd<24>, %y<20>;
    .reg .f32 %fa<16>, %fx<4>, %ft<4>, %th0, %th1;
    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_k_comp_bf16];
    ld.param.u64 %rd2, [p_block_tables];
    ld.param.u64 %rd3, [p_slot_ids];
    ld.param.u64 %rd4, [p_pos_arr];
    ld.param.u64 %rd5, [p_scores];
    ld.param.u32 %r10, [p_row_off];
    ld.param.u32 %r11, [p_tile_m];
    ld.param.u32 %r12, [p_score_stride];
    ld.param.u32 %r13, [p_max_blocks];
    ld.param.u32 %r14, [p_topk];""")
    # scan/sample: x = row group, y = index chunk, so neighbouring groups read the same index bytes from L2
    if mode == "gated":
        w("    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 8;\n    mov.u32 %r7, %ctaid.y; shl.b32 %r7, %r7, 4;")
    elif mode == "scan":
        w("    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 8;\n    mov.u32 %r7, %ctaid.x; shl.b32 %r7, %r7, 4;")
    else:
        w("    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 12;\n    mov.u32 %r7, %ctaid.x; shl.b32 %r7, %r7, 4;")
    w("""    setp.ge.u32 %p0, %r7, %r11; @%p0 bra L_EXIT;
    ld.global.u32 %r15, [%rd4];
    add.u32 %r16, %r7, 16; min.u32 %r16, %r16, %r11;
    sub.u32 %r16, %r16, 1;
    add.u32 %r17, %r15, %r10; add.u32 %r17, %r17, %r16;
    add.u32 %r17, %r17, 1; shr.u32 %r17, %r17, 2;
    setp.le.u32 %p0, %r17, %r14;
    setp.ge.u32 %p1, %r6, %r17;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_EXIT;
    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;""")
    if mode == "gated":
        w("""    // leave at once unless one of my 16 rows was flagged
    ld.param.u64 %y0, [p_flag];
    and.b32 %x0, %r0, 15; add.u32 %x0, %x0, %r7;
    mov.u32 %x1, 0;
    setp.lt.u32 %q0, %x0, %r11;
    mul.wide.u32 %y1, %x0, 4; add.u64 %y1, %y0, %y1;
    @%q0 ld.global.u32 %x1, [%y1];
    setp.ne.u32 %q1, %x1, 0;
    vote.sync.any.pred %q2, %q1, 0xffffffff;
    @!%q2 bra L_EXIT;""")
    w("""    shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;
    shl.b32 %r18, %r1, 2; shr.u32 %r19, %r3, 2; add.u32 %r18, %r18, %r19; add.u32 %r18, %r7, %r18;
    add.u32 %r19, %r18, 2;
    and.b32 %r20, %r3, 3;
    setp.lt.u32 %p_qu, %r18, %r11;
    setp.lt.u32 %p_ql, %r19, %r11;
    add.u32 %r21, %r10, %r18; shl.b32 %r21, %r21, 9; shl.b32 %r22, %r20, 7; add.u32 %r21, %r21, %r22;
    shl.b32 %r23, %r4, 1; add.u32 %r21, %r21, %r23;
    cvt.u64.u32 %rd6, %r21; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd0, %rd6;
    add.u64 %rd7, %rd6, 4096;""")
    for ks in range(8):
        a = [ks * 4 + i for i in range(4)]
        o0, o1 = ks * 64, ks * 64 + 32
        w(f"    mov.b32 %qa{a[0]}, 0; mov.b32 %qa{a[1]}, 0; mov.b32 %qa{a[2]}, 0; mov.b32 %qa{a[3]}, 0;")
        for pr, base, i0, i1 in (("%p_qu", "%rd6", a[0], a[2]), ("%p_ql", "%rd7", a[1], a[3])):
            w(f"    @{pr} ld.global.nc.v2.f32 {{%fx0, %fx1}}, [{base} + {o0}];\n    @{pr} cvt.rn.bf16x2.f32 %qa{i0}, %fx1, %fx0;")
            w(f"    @{pr} ld.global.nc.v2.f32 {{%fx2, %fx3}}, [{base} + {o1}];\n    @{pr} cvt.rn.bf16x2.f32 %qa{i1}, %fx3, %fx2;")
    w("""    add.u32 %r24, %r15, %r10;
    add.u32 %r25, %r24, %r18; add.u32 %r25, %r25, 1; shr.u32 %r25, %r25, 2;
    add.u32 %r26, %r24, %r19; add.u32 %r26, %r26, 1; shr.u32 %r26, %r26, 2;
    setp.eq.u32 %p2, %r20, 0;
    setp.gt.u32 %p3, %r25, %r14; and.pred %p_v0, %p_qu, %p3; and.pred %p_v0, %p_v0, %p2;
    setp.gt.u32 %p4, %r26, %r14; and.pred %p_v1, %p_ql, %p4; and.pred %p_v1, %p_v1, %p2;
    mul.wide.u32 %rd16, %r18, %r12; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd5, %rd16;
    mul.wide.u32 %rd17, %r19, %r12; shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd5, %rd17;
    sub.u32 %r27, %r17, 1;
    setp.ne.u64 %p_pg, %rd2, 0;
    mov.u32 %r28, 0;
    @%p_pg ld.global.u32 %r28, [%rd3];
    mul.lo.u32 %r29, %r28, %r13; cvt.u64.u32 %rd12, %r29; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd2, %rd12;
    shr.u32 %r30, %r0, 4; and.b32 %r31, %r0, 15; shl.b32 %r31, %r31, 4;
    cvt.u64.u32 %rd13, %r31;
    mov.u64 %rd10, s_k;
    mul.lo.u32 %r32, %r30, 272; add.u32 %r32, %r32, %r31; cvt.u64.u32 %rd11, %r32; add.u64 %rd11, %rd10, %rd11;
    mul.lo.u32 %r33, %r3, 272; shl.b32 %r34, %r4, 2; add.u32 %r33, %r33, %r34;
    cvt.u64.u32 %rd18, %r33; add.u64 %rd18, %rd10, %rd18;
    shl.b32 %r35, %r4, 1;""")
    if mode == "scan":
        w(f"""    // per-row threshold, survivor counter, word directory and survivor list
    ld.param.u64 %y0, [p_thr]; ld.param.u64 %y1, [p_cnt]; ld.param.u64 %y2, [p_dir]; ld.param.u64 %y3, [p_list];
    ld.param.u32 %x0, [p_words];
    mov.f32 %th0, 0f7F800000; mov.f32 %th1, 0f7F800000;
    mul.wide.u32 %y4, %r18, 4; mul.wide.u32 %y5, %r19, 4;
    add.u64 %y6, %y0, %y4; @%p_qu ld.global.f32 %th0, [%y6];
    add.u64 %y6, %y0, %y5; @%p_ql ld.global.f32 %th1, [%y6];
    add.u64 %y7, %y1, %y4;                      // &cnt[tok0]
    add.u64 %y8, %y1, %y5;                      // &cnt[tok1]
    mul.wide.u32 %y9, %r18, %x0; shl.b64 %y9, %y9, 2; add.u64 %y9, %y2, %y9;       // &dir[tok0][0]
    mul.wide.u32 %y10, %r19, %x0; shl.b64 %y10, %y10, 2; add.u64 %y10, %y2, %y10;  // &dir[tok1][0]
    mul.wide.u32 %y11, %r18, {CAP * 8}; add.u64 %y11, %y3, %y11;                    // &list[tok0][0]
    mul.wide.u32 %y12, %r19, {CAP * 8}; add.u64 %y12, %y3, %y12;                    // &list[tok1][0]
    and.b32 %x1, %r2, 15; setp.eq.u32 %q0, %x1, 0;                                  // one lane per (token, warp half)
    and.b32 %x2, %r2, 16;                                                           // its lane id
    setp.lt.u32 %q1, %r18, %r11; and.pred %q1, %q1, %q0;
    setp.lt.u32 %q2, %r19, %r11; and.pred %q2, %q2, %q0;""")
    w("    mov.u32 %r36, 0;\nL_PASS:")
    if mode == "sample":
        w("""    shl.b32 %x3, %r36, 9; add.u32 %x3, %r6, %x3;      // group of 512 blocks
    setp.ge.u32 %p5, %x3, %r17; @%p5 bra L_EXIT;
    shr.u32 %x4, %x3, 9;                               // group number
    mul.lo.u32 %x5, %x4, 2654435761; shr.u32 %x5, %x5, 28; shl.b32 %x5, %x5, 5;
    add.u32 %r37, %x3, %x5;                            // its sampled run of 32 blocks""")
    else:
        w("    shl.b32 %r37, %r36, 5; add.u32 %r37, %r6, %r37;\n    setp.ge.u32 %p5, %r37, %r17; @%p5 bra L_EXIT;")
    w("""    mov.u64 %rd19, %rd11;
    mov.u32 %r38, 0;
L_LDK:
    shl.b32 %r39, %r38, 3; add.u32 %r39, %r39, %r30;
    add.u32 %r40, %r37, %r39; min.u32 %r40, %r40, %r27;
    @%p_pg bra L_KPAGED;
    cvt.u64.u32 %rd14, %r40; shl.b64 %rd14, %rd14, 8; add.u64 %rd14, %rd14, %rd13; add.u64 %rd14, %rd1, %rd14;
    bra L_KLD;
L_KPAGED:
    shr.u32 %r41, %r40, 4; and.b32 %r42, %r40, 15;
    cvt.u64.u32 %rd15, %r41; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd12, %rd15;
    ld.global.nc.u32 %r41, [%rd15];
    cvt.u64.u32 %rd14, %r41; shl.b64 %rd14, %rd14, 12;
    cvt.u64.u32 %rd15, %r42; shl.b64 %rd15, %rd15, 8; add.u64 %rd14, %rd14, %rd15;
    add.u64 %rd14, %rd14, %rd13; add.u64 %rd14, %rd1, %rd14;
L_KLD:
    ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd14];
    st.shared.v4.u32 [%rd19], {%rw0, %rw1, %rw2, %rw3};
    add.u64 %rd19, %rd19, 2176;
    add.u32 %r38, %r38, 1;
    setp.lt.u32 %p6, %r38, 4; @%p6 bra L_LDK;
    bar.sync 0;""")
    for i in range(16):
        w(f"    mov.f32 %fa{i}, 0f00000000;")
    for ks in range(8):
        a = [ks * 4 + i for i in range(4)]
        for nt in range(4):
            f = [nt * 4 + i for i in range(4)]
            b0 = nt * 2176 + ks * 32
            w(f"    ld.shared.b32 %mb0, [%rd18 + {b0}]; ld.shared.b32 %mb1, [%rd18 + {b0 + 16}];")
            F = ", ".join(f"%fa{x}" for x in f)
            w(f"    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{{F}}}, {{%qa{a[0]}, %qa{a[1]}, %qa{a[2]}, %qa{a[3]}}}, {{%mb0, %mb1}}, {{{F}}};")
    for nt in range(4):
        for i in range(4):
            x = nt * 4 + i
            w(f"    max.f32 %fa{x}, %fa{x}, 0f00000000;")
            w(f"    shfl.sync.bfly.b32 %ft{i}, %fa{x}, 4, 0x1f, 0xffffffff; add.rn.f32 %fa{x}, %fa{x}, %ft{i};")
            w(f"    shfl.sync.bfly.b32 %ft{i}, %fa{x}, 8, 0x1f, 0xffffffff; add.rn.f32 %fa{x}, %fa{x}, %ft{i};")
            w(f"    mul.rn.f32 %fa{x}, %fa{x}, 0f3DB504F3;")
    if mode in ("gated", "sample"):
        if mode == "sample":
            w("    shl.b32 %x6, %x4, 5; add.u32 %x6, %x6, %r35;       // column in the sample matrix")
            w("    cvt.u64.u32 %rd20, %x6; shl.b64 %rd20, %rd20, 2;")
        else:
            w("    add.u32 %r39, %r37, %r35;\n    cvt.u64.u32 %rd20, %r39; shl.b64 %rd20, %rd20, 2;")
        w("    add.u64 %rd21, %rd16, %rd20;\n    add.u64 %rd22, %rd17, %rd20;\n    add.u32 %r39, %r37, %r35;")
        for nt in range(4):
            f = [nt * 4 + i for i in range(4)]
            w(f"    add.u32 %r40, %r39, {nt * 8}; add.u32 %r41, %r40, 1;")
            for j, vis, pv, rdx, ff, bo in (
                ("%r40", "%r25", "%p_v0", "%rd21", f[0], 0),
                ("%r41", "%r25", "%p_v0", "%rd21", f[1], 4),
                ("%r40", "%r26", "%p_v1", "%rd22", f[2], 0),
                ("%r41", "%r26", "%p_v1", "%rd22", f[3], 4),
            ):
                w(f"    setp.lt.u32 %p7, {j}, {vis}; and.pred %p7, %p7, {pv}; @%p7 st.global.f32 [{rdx} + {nt * 32 + bo}], %fa{ff};")
    else:
        w("    add.u32 %r39, %r37, %r35;                          // block of column 0\n    shr.u32 %x7, %r37, 5;                              // word number\n    mul.wide.u32 %y13, %x7, 4;")
        for tok, (vis, th, cnt, dr, lst, own, c0) in enumerate((("%r25", "%th0", "%y7", "%y9", "%y11", "%q1", 0), ("%r26", "%th1", "%y8", "%y10", "%y12", "%q2", 2))):
            w("    mov.u32 %x8, 0;")
            for nt in range(4):
                for c in range(2):
                    x = nt * 4 + c0 + c
                    w(f"    add.u32 %x9, %r39, {nt * 8 + c}; setp.lt.u32 %q3, %x9, {vis}; setp.ge.and.f32 %q3, %fa{x}, {th}, %q3; selp.b32 %x10, 1, 0, %q3; shl.b32 %x10, %x10, {nt * 8 + c}; or.b32 %x8, %x8, %x10;")
            w("""    shl.b32 %x8, %x8, %r35;                            // my columns sit at t*2
    shfl.sync.bfly.b32 %x9, %x8, 1, 0x1f, 0xffffffff; or.b32 %x8, %x8, %x9;
    shfl.sync.bfly.b32 %x9, %x8, 2, 0x1f, 0xffffffff; or.b32 %x8, %x8, %x9;
    popc.b32 %x11, %x8;
    mov.u32 %x12, 0;""")
            w(f"""    setp.ne.u32 %q4, %x11, 0; and.pred %q5, %q4, {own};
    @%q5 atom.global.add.u32 %x12, [{cnt}], %x11;
    shl.b32 %x13, %x12, 8; or.b32 %x13, %x13, %x11;
    add.u32 %x14, %x12, %x11; setp.gt.u32 %q6, %x14, {CAP}; selp.b32 %x13, 0, %x13, %q6;
    add.u64 %y14, {dr}, %y13;
    @{own} st.global.u32 [%y14], %x13;
    shfl.sync.idx.b32 %x12, %x12, %x2, 0x1f, 0xffffffff;
    setp.eq.and.u32 %q7, %r20, 0, %q4;
    @!%q7 bra L_T{tok}_DONE;""")
            for nt in range(4):
                for c in range(2):
                    x = nt * 4 + c0 + c
                    w(f"""    add.u32 %x15, %r35, {nt * 8 + c}; mov.u32 %x16, 1; shl.b32 %x16, %x16, %x15; and.b32 %x17, %x8, %x16; setp.eq.u32 %q8, %x17, 0;
    @%q8 bra L_T{tok}_{nt}{c};
    sub.u32 %x16, %x16, 1; and.b32 %x17, %x8, %x16; popc.b32 %x17, %x17; add.u32 %x17, %x12, %x17;
    setp.ge.u32 %q9, %x17, {CAP}; @%q9 bra L_T{tok}_{nt}{c};
    mul.wide.u32 %y15, %x17, 8; add.u64 %y15, {lst}, %y15;
    add.u32 %x18, %r37, %x15; mov.b32 %x19, %fa{x};
    st.global.v2.u32 [%y15], {{%x18, %x19}};
L_T{tok}_{nt}{c}:""")
            w(f"L_T{tok}_DONE:")
    w("""    add.u32 %r36, %r36, 1;
    setp.lt.u32 %p8, %r36, 8; @!%p8 bra L_EXIT;
    bar.sync 0;
    bra L_PASS;
L_EXIT:
    ret;
}
""")
    return "\n".join(o)


GUESS = f""".visible .entry svila_guess(
    .param .u64 p_sample, .param .u64 p_pos, .param .u64 p_thr, .param .u64 p_cnt, .param .u32 p_row_off, .param .u32 p_stride)
{{
    // bins: 256 per octave from 1.0 up; coarse = 64 fine bins
    .shared .align 4 .b8 s_f[16384];
    .shared .align 4 .b8 s_c[256];
    .reg .u32 %r<40>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<4>;
    .reg .pred %p<8>;
    ld.param.u64 %rd0, [p_sample]; ld.param.u64 %rd1, [p_pos]; ld.param.u64 %rd2, [p_thr]; ld.param.u64 %rd3, [p_cnt];
    ld.param.u32 %r0, [p_row_off]; ld.param.u32 %r1, [p_stride];
    mov.u32 %r2, %ctaid.x; mov.u32 %r3, %tid.x;
    ld.global.u32 %r4, [%rd1];
    add.u32 %r4, %r4, %r0; add.u32 %r4, %r4, %r2; add.u32 %r4, %r4, 1; shr.u32 %r4, %r4, 2;   // visible blocks
    mov.u64 %rd4, s_f; mov.u64 %rd5, s_c;
    mov.u32 %r5, 0; mov.u32 %r6, %r3;
L_Z:
    mul.wide.u32 %rd6, %r6, 4; add.u64 %rd6, %rd4, %rd6; st.shared.u32 [%rd6], %r5;
    add.u32 %r6, %r6, 256; setp.lt.u32 %p0, %r6, 4096; @%p0 bra L_Z;
    setp.lt.u32 %p0, %r3, 64; mul.wide.u32 %rd6, %r3, 4; add.u64 %rd6, %rd5, %rd6; @%p0 st.shared.u32 [%rd6], %r5;
    bar.sync 0;
    mul.wide.u32 %rd7, %r2, %r1; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;             // &sample[row][0]
    add.u32 %r7, %r4, 511; shr.u32 %r7, %r7, 9; shl.b32 %r7, %r7, 5;                          // samples of this row
    mov.u32 %r8, %r3; mov.u32 %r20, 1;
L_S:
    setp.ge.u32 %p1, %r8, %r7; @%p1 bra L_SD;
    shr.u32 %r9, %r8, 5; and.b32 %r10, %r8, 31;
    mul.lo.u32 %r11, %r9, 2654435761; shr.u32 %r11, %r11, 28; shl.b32 %r11, %r11, 5;
    shl.b32 %r12, %r9, 9; add.u32 %r12, %r12, %r11; add.u32 %r12, %r12, %r10;                 // block id of this sample
    setp.ge.u32 %p2, %r12, %r4; @%p2 bra L_SN;
    mul.wide.u32 %rd8, %r8, 4; add.u64 %rd8, %rd7, %rd8; ld.global.u32 %r13, [%rd8];
    shr.u32 %r13, %r13, 15; max.u32 %r13, %r13, 32512; sub.u32 %r13, %r13, 32512; min.u32 %r13, %r13, 4095;
    mul.wide.u32 %rd9, %r13, 4; add.u64 %rd9, %rd4, %rd9; atom.shared.add.u32 %r14, [%rd9], %r20;
    shr.u32 %r15, %r13, 6; mul.wide.u32 %rd9, %r15, 4; add.u64 %rd9, %rd5, %rd9; atom.shared.add.u32 %r14, [%rd9], %r20;
L_SN:
    add.u32 %r8, %r8, 256; bra L_S;
L_SD:
    bar.sync 0;
    setp.ne.u32 %p3, %r3, 0; @%p3 bra L_END;
    mov.u32 %r21, 64; mov.u32 %r22, 0;                                                         // walk down from the top
L_C:
    setp.eq.u32 %p4, %r21, 0; @%p4 bra L_LOW;
    sub.u32 %r21, %r21, 1; mul.wide.u32 %rd10, %r21, 4; add.u64 %rd10, %rd5, %rd10; ld.shared.u32 %r23, [%rd10];
    add.u32 %r24, %r22, %r23; setp.ge.u32 %p5, %r24, {RANK}; @%p5 bra L_F0;
    mov.u32 %r22, %r24; bra L_C;
L_F0:
    shl.b32 %r25, %r21, 6; add.u32 %r25, %r25, 64;
L_F:
    sub.u32 %r25, %r25, 1; mul.wide.u32 %rd10, %r25, 4; add.u64 %rd10, %rd4, %rd10; ld.shared.u32 %r23, [%rd10];
    add.u32 %r22, %r22, %r23; setp.lt.u32 %p5, %r22, {RANK}; @%p5 bra L_F;
    bra L_W;
L_LOW:
    mov.u32 %r25, 0;
L_W:
    add.u32 %r26, %r25, 32512; shl.b32 %r26, %r26, 15; setp.eq.u32 %p6, %r25, 0; @%p6 mov.u32 %r26, 0;
    mul.wide.u32 %rd11, %r2, 4; add.u64 %rd12, %rd2, %rd11; st.global.u32 [%rd12], %r26;
    add.u64 %rd12, %rd3, %rd11; st.global.u32 [%rd12], %r5;
L_END:
    ret;
}}
"""

pre = "\n".join(
    f"    shfl.sync.up.b32 %r22, %r21, {k}, 0, 0xffffffff; setp.ge.u32 %p1, %r5, {k}; @%p1 add.u32 %r21, %r21, %r22;"
    for k in (1, 2, 4, 8, 16)
)
warps = "\n".join(
    f"    ld.shared.u32 %r23, [%rd10+{4 * k}]; add.u32 %r25, %r25, %r23; setp.gt.u32 %p1, %r4, {k}; @%p1 add.u32 %r24, %r24, %r23;"
    for k in range(16)
)

ORDER = f""".visible .entry svila_order(
    .param .u64 p_pos, .param .u64 p_cnt, .param .u64 p_dir, .param .u64 p_list, .param .u64 p_cs, .param .u64 p_ci,
    .param .u64 p_pa, .param .u64 p_pb, .param .u64 p_stat, .param .u32 p_row_off, .param .u32 p_words)
{{
    .shared .align 4 .b8 s_w[64];
    .reg .u32 %r<40>;
    .reg .u64 %rd<24>;
    .reg .pred %p<8>;
    ld.param.u64 %rd0, [p_pos]; ld.param.u64 %rd1, [p_cnt]; ld.param.u64 %rd2, [p_dir]; ld.param.u64 %rd3, [p_list];
    ld.param.u64 %rd4, [p_cs]; ld.param.u64 %rd5, [p_ci]; ld.param.u64 %rd6, [p_pa]; ld.param.u64 %rd7, [p_pb]; ld.param.u64 %rd8, [p_stat];
    ld.param.u32 %r0, [p_row_off]; ld.param.u32 %r1, [p_words];
    mov.u32 %r2, %ctaid.x; mov.u32 %r3, %tid.x; shr.u32 %r4, %r3, 5; and.b32 %r5, %r3, 31;
    ld.global.u32 %r6, [%rd0]; add.u32 %r6, %r6, %r0; add.u32 %r6, %r6, %r2;                  // position of this row
    add.u32 %r7, %r6, 1; shr.u32 %r7, %r7, 2; add.u32 %r7, %r7, 31; shr.u32 %r7, %r7, 5;      // words to walk
    mul.wide.u32 %rd9, %r2, 4;
    add.u64 %rd11, %rd1, %rd9; ld.global.u32 %r8, [%rd11];                                    // survivors
    mov.u32 %r9, 0; shl.b32 %r10, %r8, 2; sub.u32 %r10, %r10, 1;
    setp.lt.u32 %p0, %r8, 512; setp.gt.or.u32 %p0, %r8, {CAP}, %p0;
    @%p0 mov.u32 %r9, %r6; @%p0 mov.u32 %r10, 0;
    setp.eq.u32 %p2, %r3, 0;
    add.u64 %rd12, %rd6, %rd9; @%p2 st.global.u32 [%rd12], %r10;
    add.u64 %rd12, %rd7, %rd9; @%p2 st.global.u32 [%rd12], %r9;
    mov.u32 %r11, 1; and.pred %p3, %p2, %p0; @%p2 atom.global.add.u32 %r12, [%rd8], %r11; @%p3 atom.global.add.u32 %r12, [%rd8+4], %r11;
    @%p0 bra L_END;
    mov.u64 %rd10, s_w;
    mul.wide.u32 %rd13, %r2, %r1; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd2, %rd13;        // &dir[row][0]
    mul.wide.u32 %rd14, %r2, {CAP * 8}; add.u64 %rd14, %rd3, %rd14;
    mul.wide.u32 %rd15, %r2, {CAP * 4}; add.u64 %rd16, %rd4, %rd15; add.u64 %rd17, %rd5, %rd15;
    mov.u32 %r13, 0; mov.u32 %r14, %r3;                                                        // written so far, my word
L_LOOP:
    mov.u32 %r15, 0; setp.lt.u32 %p4, %r14, %r7;
    mul.wide.u32 %rd18, %r14, 4; add.u64 %rd18, %rd13, %rd18; @%p4 ld.global.u32 %r15, [%rd18];
    and.b32 %r20, %r15, 255; shr.u32 %r16, %r15, 8; mov.u32 %r21, %r20;
{pre}
    mul.wide.u32 %rd19, %r4, 4; add.u64 %rd19, %rd10, %rd19; setp.eq.u32 %p5, %r5, 31; @%p5 st.shared.u32 [%rd19], %r21;
    bar.sync 0;
    sub.u32 %r24, %r21, %r20; add.u32 %r24, %r24, %r13; mov.u32 %r25, 0;
{warps}
    add.u32 %r13, %r13, %r25;
    setp.eq.u32 %p6, %r20, 0; @%p6 bra L_NEXT;
L_COPY:
    mul.wide.u32 %rd20, %r16, 8; add.u64 %rd20, %rd14, %rd20; ld.global.v2.u32 {{%r26, %r27}}, [%rd20];
    mul.wide.u32 %rd21, %r24, 4; add.u64 %rd22, %rd16, %rd21; st.global.u32 [%rd22], %r27; add.u64 %rd22, %rd17, %rd21; st.global.u32 [%rd22], %r26;
    add.u32 %r16, %r16, 1; add.u32 %r24, %r24, 1; sub.u32 %r20, %r20, 1; setp.ne.u32 %p6, %r20, 0; @%p6 bra L_COPY;
L_NEXT:
    bar.sync 0;
    add.u32 %r14, %r14, 512; sub.u32 %r28, %r14, %r3; setp.lt.u32 %p7, %r28, %r7; @%p7 bra L_LOOP;
L_END:
    ret;
}}
.visible .entry svila_pick(
    .param .u64 p_ci, .param .u64 p_tmp, .param .u64 p_pa, .param .u64 p_out)
{{
    .reg .u32 %r<16>;
    .reg .u64 %rd<16>;
    .reg .pred %p<4>;
    ld.param.u64 %rd0, [p_ci]; ld.param.u64 %rd1, [p_tmp]; ld.param.u64 %rd2, [p_pa]; ld.param.u64 %rd3, [p_out];
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd4, %r0, 4; add.u64 %rd4, %rd2, %rd4; ld.global.u32 %r2, [%rd4];
    setp.eq.u32 %p0, %r2, 0; @%p0 bra L_END;                                                   // flagged: the full selector writes this row
    add.u32 %r2, %r2, 1; shr.u32 %r2, %r2, 2;
    shl.b32 %r3, %r0, 9; add.u32 %r3, %r3, %r1; mul.wide.u32 %rd5, %r3, 4;
    mov.u32 %r4, %r1; setp.gt.u32 %p1, %r2, 512; add.u64 %rd6, %rd1, %rd5; @%p1 ld.global.u32 %r4, [%rd6];
    mul.wide.u32 %rd7, %r0, {CAP * 4}; add.u64 %rd7, %rd0, %rd7; mul.wide.u32 %rd8, %r4, 4; add.u64 %rd7, %rd7, %rd8;
    ld.global.u32 %r5, [%rd7]; add.u64 %rd9, %rd3, %rd5; st.global.u32 [%rd9], %r5;
L_END:
    ret;
}}
"""


def generate_ptx() -> str:
    return (
        ".version 8.0\n.target sm_80\n.address_size 64\n\n"
        + scorer("svila_sample", "sample")
        + GUESS
        + scorer("svila_scan", "scan")
        + ORDER
        + scorer("svila_rescore", "gated")
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate or check Svila guided scan PTX (`svila_scan.ptx`).")
    ap.add_argument("--out", help="Write generated PTX to this file (default: stdout)")
    ap.add_argument(
        "--check-rs",
        help="Verify that the generated PTX matches PTX_SVILA_SCAN_SRC inside the given Rust file",
    )
    args = ap.parse_args()

    ptx = generate_ptx()
    if args.check_rs:
        rs_path = pathlib.Path(args.check_rs)
        txt = rs_path.read_text(encoding="utf-8")
        marker = 'pub const PTX_SVILA_SCAN_SRC: &str = r#"'
        start = txt.find(marker)
        if start < 0:
            print(f"ERROR: could not locate PTX_SVILA_SCAN_SRC in {rs_path}", file=sys.stderr)
            return 1
        start += len(marker)
        end = txt.find('"#;', start)
        if end < 0:
            print(f"ERROR: unterminated raw string in {rs_path}", file=sys.stderr)
            return 1
        embedded = txt[start:end].replace("\r\n", "\n").strip()
        if embedded != ptx.replace("\r\n", "\n").strip():
            print(f"ERROR: generated PTX differs from {rs_path}", file=sys.stderr)
            return 1
        print(f"PASS: scripts/svila_gen_scan.py matches {rs_path} ({len(ptx)} bytes, ASCII={ptx.isascii()}).")
        return 0

    if args.out:
        out_p = pathlib.Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(ptx, encoding="utf-8", newline="\n")
        print(f"Wrote {out_p} ({len(ptx)} bytes)")
    else:
        sys.stdout.write(ptx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
