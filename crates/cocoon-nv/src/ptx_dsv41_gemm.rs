//! High-Throughput `sm_80`+ 2-Stage `cp.async` + `ldmatrix.x4` FP16->FP32 Prefill GEMM
//! Kernels for DeepSeek-V4.1-Flash (`ptx_dsv41_gemm.rs`).
//!
//! Owned exclusively by E1 (`DeepSeek-V4.1-Flash-1214`). Leaves all frozen PTX modules
//! (`ptx_sm120*`, `ptx_sm89*`, `ptx_sm86*`, `ptx_exl3.rs`, `ptx_v115_fast.rs`) untouched.
//!
//! Kernels (strict ASCII, portable `sm_80..sm_120`: RTX 4090 / 6000 Ada / 5090 / PRO 6000):
//! 1. `dsv41_f32_to_f16_2d`                     - Vectorized 2D F32->F16 cast (`cvt.rn.f16x2.f32`).
//! 2. `dsv41_f16_gemm_tc_128x64_2s_f32`         - `BM=128, BN=64, BK=32`, 8 warps (256 threads),
//!    2-stage `cp.async.cg`, zero-bank-conflict `Swizzle<2,4,3>`, `ldmatrix.sync.aligned.m8n8.x4`,
//!    32 f32 accumulators/thread (zero register spill, 24 KiB SMEM -> 3-4 CTAs/SM), exact sequential
//!    K-order `m16n8k16` (`0-ULP` bit-identical to `dsv41_f16_gemm_tc_64x32_f32`!).
//! 3. `dsv41_f16_gemm_tc_128x64_2s_grouped_f32` - 3D-grid (`grid_z = o_groups`) variant for
//!    single-launch `wo_a` (`8 x [M, 4096] x [1024, 4096]^T`).
//! 4. `dsv41_rope_tail_strided_f32`             - Strided RoPE tail for compressed KV.
//! 5. `dsv41_mqa_sparse_attn_tc_32h_f32`        - 256-thread (8-warp, 32-head/CTA) Tensor Core
//!    Flash-MQA prefill kernel with 2x shared-KV reuse, iota fast-path (0 index barrier), and
//!    warp-ballot sparse mask (`0-ULP` bit-identical to `dsv41_mqa_sparse_attn_tc_f32`!).

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_dsv41_gemm.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

fn emit_gemm_128x64_2s(out: &mut String, entry: &str, grouped: bool) {
    let lbl = if grouped { "L_G128G" } else { "L_G128" };
    let group_offset_code = if grouped {
        "    // Group offset via ctaid.z:\n\
         \x20   //   A_g = A + g * M * K * 2\n\
         \x20   //   B_g = B + g * N * K * 2\n\
         \x20   //   Y_g = Y + g * M * y_stride * 4\n\
         \x20   mov.u32 %r35, %ctaid.z;\n\
         \x20   mul.wide.u32 %rd20, %r35, %r0;\n\
         \x20   cvt.u64.u32 %rd21, %r2;\n\
         \x20   mul.lo.u64 %rd22, %rd20, %rd21;\n\
         \x20   shl.b64 %rd22, %rd22, 1;\n\
         \x20   add.u64 %rd0, %rd0, %rd22;\n\
         \x20   mul.wide.u32 %rd22, %r35, %r1;\n\
         \x20   mul.lo.u64 %rd22, %rd22, %rd21;\n\
         \x20   shl.b64 %rd22, %rd22, 1;\n\
         \x20   add.u64 %rd1, %rd1, %rd22;\n\
         \x20   cvt.u64.u32 %rd21, %r3;\n\
         \x20   mul.lo.u64 %rd22, %rd20, %rd21;\n\
         \x20   shl.b64 %rd22, %rd22, 2;\n\
         \x20   add.u64 %rd2, %rd2, %rd22;\n"
    } else {
        ""
    };

    let _ = write!(
        out,
        ".visible .entry {entry}(\n\
         \x20   .param .u64 p_a_f16,\n\
         \x20   .param .u64 p_b_f16,\n\
         \x20   .param .u64 p_y_f32,\n\
         \x20   .param .u32 p_m,\n\
         \x20   .param .u32 p_n,\n\
         \x20   .param .u32 p_k,\n\
         \x20   .param .u32 p_y_stride\n\
         )\n\
         {{\n\
         \x20   .shared .align 64 .b8 s_A[16384];\n\
         \x20   .shared .align 64 .b8 s_B[8192];\n\
         \x20   .reg .pred %p<14>;\n\
         \x20   .reg .u32 %r<44>;\n\
         \x20   .reg .u32 %r_sza0, %r_sza1, %r_szb0;\n\
         \x20   .reg .u32 %r_sa_st, %r_sb_st, %r_sa_rd0, %r_sa_rd1, %r_sb_rd0, %r_sb_rd1;\n\
         \x20   .reg .u32 %r_stg_a, %r_stg_b, %r_stg_an, %r_stg_bn;\n\
         \x20   .reg .u32 %r_ca, %r_cb, %r_st_a, %r_st_b;\n\
         \x20   .reg .b32 %am<8>, %bn<8>;\n\
         \x20   .reg .u64 %rd<26>;\n\
         \x20   .reg .f32 %c<32>;\n\
         \n\
         \x20   ld.param.u64 %rd0, [p_a_f16];\n\
         \x20   ld.param.u64 %rd1, [p_b_f16];\n\
         \x20   ld.param.u64 %rd2, [p_y_f32];\n\
         \x20   ld.param.u32 %r0, [p_m];\n\
         \x20   ld.param.u32 %r1, [p_n];\n\
         \x20   ld.param.u32 %r2, [p_k];\n\
         \x20   ld.param.u32 %r3, [p_y_stride];\n\
         {group_offset_code}\n\
         \x20   mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 6;   // n_blk = ctaid.x * 64\n\
         \x20   mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 7;   // m_blk = ctaid.y * 128\n\
         \x20   setp.ge.u32 %p0, %r4, %r1; @%p0 bra {lbl}_EXIT;\n\
         \x20   setp.ge.u32 %p0, %r5, %r0; @%p0 bra {lbl}_EXIT;\n\
         \n\
         \x20   mov.u32 %r6, %tid.x;\n\
         \x20   shr.u32 %r7, %r6, 5;                          // warp 0..7\n\
         \x20   and.b32 %r8, %r6, 31;                         // lane 0..31\n\
         \x20   shr.u32 %r9, %r7, 1; shl.b32 %r9, %r9, 5;     // wm = (warp>>1) * 32 (0,32,64,96)\n\
         \x20   and.b32 %r10, %r7, 1; shl.b32 %r10, %r10, 5;  // wn = (warp&1)  * 32 (0,32)\n\
         \n\
         \x20   // Cooperative cp.async store coords: r_ld = tid>>2 (0..63), c16 = tid&3 (0..3)\n\
         \x20   // Swizzle<2,4,3>: off(r, c) = (r << 6) | ((c ^ ((r >> 1) & 3)) << 4)\n\
         \x20   shr.u32 %r11, %r6, 2;\n\
         \x20   and.b32 %r12, %r6, 3;\n\
         \x20   shr.u32 %r13, %r11, 1; and.b32 %r13, %r13, 3;\n\
         \x20   xor.b32 %r13, %r12, %r13; shl.b32 %r13, %r13, 4;\n\
         \x20   shl.b32 %r14, %r11, 6; add.u32 %r13, %r13, %r14;\n\
         \x20   mov.u32 %r15, s_A; add.u32 %r_sa_st, %r15, %r13;\n\
         \x20   mov.u32 %r15, s_B; add.u32 %r_sb_st, %r15, %r13;\n\
         \n\
         \x20   // Global pointers for A (2 rows/thread: m_blk + r_ld and +64)\n\
         \x20   shl.b32 %r16, %r12, 4; cvt.u64.u32 %rd3, %r16; // c16 * 16 bytes\n\
         \x20   sub.u32 %r17, %r0, 1;                          // M - 1\n\
         \x20   add.u32 %r18, %r5, %r11;\n\
         \x20   setp.lt.u32 %p1, %r18, %r0; selp.u32 %r_sza0, 16, 0, %p1;\n\
         \x20   min.u32 %r19, %r18, %r17;\n\
         \x20   mul.wide.u32 %rd4, %r19, %r2; shl.b64 %rd4, %rd4, 1;\n\
         \x20   add.u64 %rd4, %rd4, %rd3; add.u64 %rd4, %rd0, %rd4;  // ga0\n\
         \n\
         \x20   add.u32 %r18, %r18, 64;\n\
         \x20   setp.lt.u32 %p1, %r18, %r0; selp.u32 %r_sza1, 16, 0, %p1;\n\
         \x20   min.u32 %r19, %r18, %r17;\n\
         \x20   mul.wide.u32 %rd5, %r19, %r2; shl.b64 %rd5, %rd5, 1;\n\
         \x20   add.u64 %rd5, %rd5, %rd3; add.u64 %rd5, %rd0, %rd5;  // ga1\n\
         \n\
         \x20   // Global pointer for B (1 row/thread: n_blk + r_ld)\n\
         \x20   sub.u32 %r17, %r1, 1;                          // N - 1\n\
         \x20   add.u32 %r18, %r4, %r11;\n\
         \x20   setp.lt.u32 %p1, %r18, %r1; selp.u32 %r_szb0, 16, 0, %p1;\n\
         \x20   min.u32 %r19, %r18, %r17;\n\
         \x20   mul.wide.u32 %rd6, %r19, %r2; shl.b64 %rd6, %rd6, 1;\n\
         \x20   add.u64 %rd6, %rd6, %rd3; add.u64 %rd6, %rd1, %rd6;  // gb0\n\
         \n\
         \x20   // ldmatrix.x4 shared base addresses for A (16x16 per load; +1024 for m+16)\n\
         \x20   // mat = lane>>3 (0..3), sub = lane&7 (0..7)\n\
         \x20   // A: r_off = ((mat&1)<<3) + sub, c0 = mat>>1 (0..1), c1 = c0 ^ 2\n\
         \x20   shr.u32 %r20, %r8, 3; and.b32 %r21, %r8, 7;\n\
         \x20   and.b32 %r22, %r20, 1; shl.b32 %r22, %r22, 3; add.u32 %r22, %r22, %r21;\n\
         \x20   shr.u32 %r23, %r20, 1;\n\
         \x20   shr.u32 %r24, %r22, 1; and.b32 %r24, %r24, 3;\n\
         \x20   add.u32 %r25, %r9, %r22; shl.b32 %r25, %r25, 6;\n\
         \x20   xor.b32 %r26, %r23, %r24; shl.b32 %r26, %r26, 4;\n\
         \x20   mov.u32 %r15, s_A; add.u32 %r_sa_rd0, %r15, %r25; add.u32 %r_sa_rd0, %r_sa_rd0, %r26;\n\
         \x20   xor.b32 %r27, %r23, 2; xor.b32 %r27, %r27, %r24; shl.b32 %r27, %r27, 4;\n\
         \x20   add.u32 %r_sa_rd1, %r15, %r25; add.u32 %r_sa_rd1, %r_sa_rd1, %r27;\n\
         \n\
         \x20   // ldmatrix.x4 shared base addresses for B (2x8x16 = 16x16 per load; +1024 for n+16)\n\
         \x20   // B: r_off = ((mat&2)<<2) + sub, c0 = mat&1 (0..1), c1 = c0 ^ 2\n\
         \x20   and.b32 %r22, %r20, 2; shl.b32 %r22, %r22, 2; add.u32 %r22, %r22, %r21;\n\
         \x20   and.b32 %r23, %r20, 1;\n\
         \x20   shr.u32 %r24, %r22, 1; and.b32 %r24, %r24, 3;\n\
         \x20   add.u32 %r25, %r10, %r22; shl.b32 %r25, %r25, 6;\n\
         \x20   xor.b32 %r26, %r23, %r24; shl.b32 %r26, %r26, 4;\n\
         \x20   mov.u32 %r15, s_B; add.u32 %r_sb_rd0, %r15, %r25; add.u32 %r_sb_rd0, %r_sb_rd0, %r26;\n\
         \x20   xor.b32 %r27, %r23, 2; xor.b32 %r27, %r27, %r24; shl.b32 %r27, %r27, 4;\n\
         \x20   add.u32 %r_sb_rd1, %r15, %r25; add.u32 %r_sb_rd1, %r_sb_rd1, %r27;\n\n"
    );

    for i in 0..32usize {
        let _ = writeln!(out, "    mov.f32 %c{i}, 0.0;");
    }

    let _ = write!(
        out,
        "\n\
         \x20   shr.u32 %r28, %r2, 5;                          // n_k32 = K / 32\n\
         \x20   setp.eq.u32 %p0, %r28, 0; @%p0 bra {lbl}_STORE;\n\
         \x20   mov.u32 %r29, 0;                               // k_idx\n\
         \x20   mov.u32 %r_stg_a, 0;\n\
         \x20   mov.u32 %r_stg_b, 0;\n\
         \n\
         \x20   // Prologue: async-load k_idx = 0 into stage 0\n\
         \x20   cp.async.cg.shared.global [%r_sa_st +    0], [%rd4], 16, %r_sza0;\n\
         \x20   cp.async.cg.shared.global [%r_sa_st + 4096], [%rd5], 16, %r_sza1;\n\
         \x20   cp.async.cg.shared.global [%r_sb_st +    0], [%rd6], 16, %r_szb0;\n\
         \x20   cp.async.commit_group;\n\
         \x20   cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \n\
         {lbl}_KLOOP:\n\
         \x20   add.u32 %r30, %r29, 1;\n\
         \x20   setp.lt.u32 %p12, %r30, %r28;\n\
         \x20   xor.b32 %r_stg_an, %r_stg_a, 8192;\n\
         \x20   xor.b32 %r_stg_bn, %r_stg_b, 4096;\n\
         \x20   @!%p12 bra {lbl}_NOCP;\n\
         \x20   add.u64 %rd4, %rd4, 64;\n\
         \x20   add.u64 %rd5, %rd5, 64;\n\
         \x20   add.u64 %rd6, %rd6, 64;\n\
         \x20   add.u32 %r_st_a, %r_sa_st, %r_stg_an;\n\
         \x20   add.u32 %r_st_b, %r_sb_st, %r_stg_bn;\n\
         \x20   cp.async.cg.shared.global [%r_st_a +    0], [%rd4], 16, %r_sza0;\n\
         \x20   cp.async.cg.shared.global [%r_st_a + 4096], [%rd5], 16, %r_sza1;\n\
         \x20   cp.async.cg.shared.global [%r_st_b +    0], [%rd6], 16, %r_szb0;\n\
         \x20   cp.async.commit_group;\n\
         {lbl}_NOCP:\n"
    );

    // Compute k_half = 0 (k=0..15) then k_half = 1 (k=16..31) in strict K order (0-ULP!)
    for (sa_rd, sb_rd) in [("%r_sa_rd0", "%r_sb_rd0"), ("%r_sa_rd1", "%r_sb_rd1")] {
        let _ = write!(
            out,
            "    add.u32 %r_ca, {sa_rd}, %r_stg_a;\n\
             \x20   add.u32 %r_cb, {sb_rd}, %r_stg_b;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am0, %am1, %am2, %am3}}, [%r_ca +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am4, %am5, %am6, %am7}}, [%r_ca + 1024];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0, %bn1, %bn2, %bn3}}, [%r_cb +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn4, %bn5, %bn6, %bn7}}, [%r_cb + 1024];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c0,  %c1,  %c2,  %c3}},  {{%am0, %am1, %am2, %am3}}, {{%bn0, %bn1}}, {{%c0,  %c1,  %c2,  %c3}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c4,  %c5,  %c6,  %c7}},  {{%am0, %am1, %am2, %am3}}, {{%bn2, %bn3}}, {{%c4,  %c5,  %c6,  %c7}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c8,  %c9,  %c10, %c11}}, {{%am0, %am1, %am2, %am3}}, {{%bn4, %bn5}}, {{%c8,  %c9,  %c10, %c11}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c12, %c13, %c14, %c15}}, {{%am0, %am1, %am2, %am3}}, {{%bn6, %bn7}}, {{%c12, %c13, %c14, %c15}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c16, %c17, %c18, %c19}}, {{%am4, %am5, %am6, %am7}}, {{%bn0, %bn1}}, {{%c16, %c17, %c18, %c19}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c20, %c21, %c22, %c23}}, {{%am4, %am5, %am6, %am7}}, {{%bn2, %bn3}}, {{%c20, %c21, %c22, %c23}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c24, %c25, %c26, %c27}}, {{%am4, %am5, %am6, %am7}}, {{%bn4, %bn5}}, {{%c24, %c25, %c26, %c27}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c28, %c29, %c30, %c31}}, {{%am4, %am5, %am6, %am7}}, {{%bn6, %bn7}}, {{%c28, %c29, %c30, %c31}};\n"
        );
    }

    let _ = write!(
        out,
        "    @!%p12 bra {lbl}_STORE;\n\
         \x20   cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   mov.u32 %r_stg_a, %r_stg_an;\n\
         \x20   mov.u32 %r_stg_b, %r_stg_bn;\n\
         \x20   mov.u32 %r29, %r30;\n\
         \x20   bra {lbl}_KLOOP;\n\
         \n\
         {lbl}_STORE:\n\
         \x20   // Store 32 f32 accumulators as 16 coalesced v2.f32 stores (N must be even)\n\
         \x20   shr.u32 %r31, %r8, 2;                          // g = lane>>2 (0..7)\n\
         \x20   and.b32 %r32, %r8, 3; shl.b32 %r32, %r32, 1;   // 2*t (0,2,4,6)\n\
         \x20   add.u32 %r33, %r5, %r9; add.u32 %r33, %r33, %r31; // m0\n\
         \x20   add.u32 %r34, %r33, 8;                            // m1\n\
         \x20   add.u32 %r35, %r33, 16;                           // m2\n\
         \x20   add.u32 %r36, %r33, 24;                           // m3\n\
         \x20   add.u32 %r37, %r4, %r10; add.u32 %r37, %r37, %r32; // n0\n\
         \x20   add.u32 %r38, %r37, 8;                             // n1\n\
         \x20   add.u32 %r39, %r37, 16;                            // n2\n\
         \x20   add.u32 %r40, %r37, 24;                            // n3\n\
         \n\
         \x20   setp.lt.u32 %p2, %r37, %r1;\n\
         \x20   setp.lt.u32 %p3, %r38, %r1;\n\
         \x20   setp.lt.u32 %p4, %r39, %r1;\n\
         \x20   setp.lt.u32 %p5, %r40, %r1;\n\
         \n\
         \x20   cvt.u64.u32 %rd10, %r3; shl.b64 %rd10, %rd10, 2;   // y_row_bytes\n\
         \x20   shl.b64 %rd11, %rd10, 3;                           // 8 * y_row_bytes\n\
         \x20   mul.wide.u32 %rd12, %r33, %r3;\n\
         \x20   cvt.u64.u32 %rd13, %r37;\n\
         \x20   add.u64 %rd12, %rd12, %rd13; shl.b64 %rd12, %rd12, 2;\n\
         \x20   add.u64 %rd12, %rd2, %rd12;                        // gy(m0, n0)\n\
         \x20   add.u64 %rd13, %rd12, %rd11;                       // gy(m1, n0)\n\
         \x20   add.u64 %rd14, %rd13, %rd11;                       // gy(m2, n0)\n\
         \x20   add.u64 %rd15, %rd14, %rd11;                       // gy(m3, n0)\n\
         \n\
         \x20   setp.lt.u32 %p6, %r33, %r0;\n\
         \x20   and.pred %p10, %p6, %p2; @%p10 st.global.v2.f32 [%rd12 +  0], {{%c0,  %c1}};\n\
         \x20   and.pred %p10, %p6, %p3; @%p10 st.global.v2.f32 [%rd12 + 32], {{%c4,  %c5}};\n\
         \x20   and.pred %p10, %p6, %p4; @%p10 st.global.v2.f32 [%rd12 + 64], {{%c8,  %c9}};\n\
         \x20   and.pred %p10, %p6, %p5; @%p10 st.global.v2.f32 [%rd12 + 96], {{%c12, %c13}};\n\
         \n\
         \x20   setp.lt.u32 %p7, %r34, %r0;\n\
         \x20   and.pred %p10, %p7, %p2; @%p10 st.global.v2.f32 [%rd13 +  0], {{%c2,  %c3}};\n\
         \x20   and.pred %p10, %p7, %p3; @%p10 st.global.v2.f32 [%rd13 + 32], {{%c6,  %c7}};\n\
         \x20   and.pred %p10, %p7, %p4; @%p10 st.global.v2.f32 [%rd13 + 64], {{%c10, %c11}};\n\
         \x20   and.pred %p10, %p7, %p5; @%p10 st.global.v2.f32 [%rd13 + 96], {{%c14, %c15}};\n\
         \n\
         \x20   setp.lt.u32 %p8, %r35, %r0;\n\
         \x20   and.pred %p10, %p8, %p2; @%p10 st.global.v2.f32 [%rd14 +  0], {{%c16, %c17}};\n\
         \x20   and.pred %p10, %p8, %p3; @%p10 st.global.v2.f32 [%rd14 + 32], {{%c20, %c21}};\n\
         \x20   and.pred %p10, %p8, %p4; @%p10 st.global.v2.f32 [%rd14 + 64], {{%c24, %c25}};\n\
         \x20   and.pred %p10, %p8, %p5; @%p10 st.global.v2.f32 [%rd14 + 96], {{%c28, %c29}};\n\
         \n\
         \x20   setp.lt.u32 %p9, %r36, %r0;\n\
         \x20   and.pred %p10, %p9, %p2; @%p10 st.global.v2.f32 [%rd15 +  0], {{%c18, %c19}};\n\
         \x20   and.pred %p10, %p9, %p3; @%p10 st.global.v2.f32 [%rd15 + 32], {{%c22, %c23}};\n\
         \x20   and.pred %p10, %p9, %p4; @%p10 st.global.v2.f32 [%rd15 + 64], {{%c26, %c27}};\n\
         \x20   and.pred %p10, %p9, %p5; @%p10 st.global.v2.f32 [%rd15 + 96], {{%c30, %c31}};\n\
         \n\
         {lbl}_EXIT:\n\
         \x20   ret;\n\
         }}\n\n"
    );
}

/// Build the `ptx_dsv41_gemm` PTX module (`sm_80`+).
pub fn build_ptx() -> String {
    let mut out = String::with_capacity(28 * 1024);
    out.push_str(
        ".version 8.0\n\
         .target sm_80\n\
         .address_size 64\n\n\
         // 1. dsv41_f32_to_f16_2d: converts [M, K] F32 (row stride src_stride) -> contiguous [M, K] F16.\n\
         //    Requires K % 4 == 0. Grid = (ceil((K/4)/256), M, 1), Block = (256, 1, 1).\n\
         .visible .entry dsv41_f32_to_f16_2d(\n\
         \x20   .param .u64 p_src_f32,\n\
         \x20   .param .u64 p_dst_f16,\n\
         \x20   .param .u32 p_m,\n\
         \x20   .param .u32 p_k,\n\
         \x20   .param .u32 p_src_stride\n\
         )\n\
         {\n\
         \x20   .reg .pred %p<2>;\n\
         \x20   .reg .u32 %r<8>;\n\
         \x20   .reg .b32 %h<2>;\n\
         \x20   .reg .f32 %f<4>;\n\
         \x20   .reg .u64 %rd<8>;\n\
         \n\
         \x20   ld.param.u64 %rd0, [p_src_f32];\n\
         \x20   ld.param.u64 %rd1, [p_dst_f16];\n\
         \x20   ld.param.u32 %r0, [p_m];\n\
         \x20   ld.param.u32 %r1, [p_k];\n\
         \x20   ld.param.u32 %r2, [p_src_stride];\n\
         \n\
         \x20   mov.u32 %r3, %ctaid.y;\n\
         \x20   setp.ge.u32 %p0, %r3, %r0; @%p0 bra L_CAST_RET;\n\
         \x20   mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 8;\n\
         \x20   mov.u32 %r5, %tid.x; add.u32 %r4, %r4, %r5;\n\
         \x20   shl.b32 %r4, %r4, 2;\n\
         \x20   setp.ge.u32 %p1, %r4, %r1; @%p1 bra L_CAST_RET;\n\
         \n\
         \x20   mul.wide.u32 %rd2, %r3, %r2;\n\
         \x20   cvt.u64.u32 %rd3, %r4;\n\
         \x20   add.u64 %rd2, %rd2, %rd3; shl.b64 %rd2, %rd2, 2;\n\
         \x20   add.u64 %rd2, %rd0, %rd2;\n\
         \x20   ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd2];\n\
         \x20   cvt.rn.f16x2.f32 %h0, %f1, %f0;\n\
         \x20   cvt.rn.f16x2.f32 %h1, %f3, %f2;\n\
         \n\
         \x20   mul.wide.u32 %rd4, %r3, %r1;\n\
         \x20   add.u64 %rd4, %rd4, %rd3; shl.b64 %rd4, %rd4, 1;\n\
         \x20   add.u64 %rd4, %rd1, %rd4;\n\
         \x20   st.global.v2.u32 [%rd4], {%h0, %h1};\n\
         L_CAST_RET:\n\
         \x20   ret;\n\
         }\n\n",
    );

    emit_gemm_128x64_2s(&mut out, "dsv41_f16_gemm_tc_128x64_2s_f32", false);
    emit_gemm_128x64_2s(&mut out, "dsv41_f16_gemm_tc_128x64_2s_grouped_f32", true);
    out.push_str(
        "// 4. dsv41_rope_tail_strided_f32: single-launch strided RoPE for CSA2 ratio>=2 compressed KV/idx.\n\
         //    pos(m) = base_pos + m * pos_step. 0-ULP bit-identical to m=1 loop of dsv41_rope_tail_f32.\n\
         //    Grid = (m * num_heads, 1, 1), Block = (rope_dim / 2, 1, 1).\n\
         .visible .entry dsv41_rope_tail_strided_f32(\n\
         \x20   .param .u64 p_vec,\n\
         \x20   .param .u64 p_cos,\n\
         \x20   .param .u64 p_sin,\n\
         \x20   .param .u32 p_base_pos,\n\
         \x20   .param .u32 p_pos_step,\n\
         \x20   .param .u32 p_num_heads,\n\
         \x20   .param .u32 p_head_dim,\n\
         \x20   .param .u32 p_rope_dim,\n\
         \x20   .param .u32 p_inverse\n\
         )\n\
         {\n\
         \x20   .reg .pred %p<3>;\n\
         \x20   .reg .u32 %r<14>;\n\
         \x20   .reg .u64 %rd<10>;\n\
         \x20   .reg .f32 %f<8>;\n\
         \n\
         \x20   ld.param.u64 %rd0, [p_vec];\n\
         \x20   ld.param.u64 %rd1, [p_cos];\n\
         \x20   ld.param.u64 %rd2, [p_sin];\n\
         \x20   ld.param.u32 %r0, [p_base_pos];\n\
         \x20   ld.param.u32 %r12, [p_pos_step];\n\
         \x20   ld.param.u32 %r1, [p_num_heads];\n\
         \x20   ld.param.u32 %r2, [p_head_dim];\n\
         \x20   ld.param.u32 %r3, [p_rope_dim];\n\
         \x20   ld.param.u32 %r4, [p_inverse];\n\
         \n\
         \x20   mov.u32 %r5, %ctaid.x;\n\
         \x20   mov.u32 %r6, %tid.x;\n\
         \x20   shr.u32 %r7, %r3, 1;\n\
         \x20   setp.ge.u32 %p0, %r6, %r7;\n\
         \x20   @%p0 bra L_RTS_EX;\n\
         \n\
         \x20   div.u32 %r8, %r5, %r1;\n\
         \x20   mad.lo.u32 %r9, %r8, %r12, %r0;\n\
         \n\
         \x20   mad.lo.u32 %r10, %r9, %r7, %r6;\n\
         \x20   cvt.u64.u32 %rd3, %r10; shl.b64 %rd3, %rd3, 2;\n\
         \x20   add.u64 %rd4, %rd1, %rd3;\n\
         \x20   add.u64 %rd5, %rd2, %rd3;\n\
         \x20   ld.global.nc.f32 %f0, [%rd4];\n\
         \x20   ld.global.nc.f32 %f1, [%rd5];\n\
         \x20   setp.ne.u32 %p1, %r4, 0;\n\
         \x20   @%p1 neg.f32 %f1, %f1;\n\
         \n\
         \x20   sub.u32 %r10, %r2, %r3;\n\
         \x20   shl.b32 %r11, %r6, 1;\n\
         \x20   add.u32 %r10, %r10, %r11;\n\
         \x20   mad.lo.u32 %r11, %r5, %r2, %r10;\n\
         \x20   cvt.u64.u32 %rd6, %r11; shl.b64 %rd6, %rd6, 2;\n\
         \x20   add.u64 %rd7, %rd0, %rd6;\n\
         \n\
         \x20   ld.global.f32 %f2, [%rd7];\n\
         \x20   ld.global.f32 %f3, [%rd7 + 4];\n\
         \x20   mul.f32 %f4, %f2, %f0;\n\
         \x20   mul.f32 %f5, %f3, %f1;\n\
         \x20   sub.f32 %f4, %f4, %f5;\n\
         \x20   mul.f32 %f6, %f2, %f1;\n\
         \x20   fma.rn.f32 %f6, %f3, %f0, %f6;\n\
         \x20   st.global.f32 [%rd7], %f4;\n\
         \x20   st.global.f32 [%rd7 + 4], %f6;\n\
         L_RTS_EX:\n\
         \x20   ret;\n\
         }\n\n",
    );
    emit_mqa_sparse_attn_tc_32h(&mut out);
    emit_q8_gemm_k8(&mut out, "dsv41_q8_gemm_splitk_f32", 1);
    emit_q8_gemm_k8(&mut out, "dsv41_q8_dual_gemm_k8_f32", 2);
    emit_q8_gemm_k8(&mut out, "dsv41_q8_triple_gemm_k8_f32", 3);
    emit_q8_gemm_4row_splitk(&mut out);
    emit_f16_gemm_8row(&mut out);
    emit_reduce_splitk_dual(&mut out);
    out
}

fn emit_mqa_sparse_attn_tc_32h(out: &mut String) {
    out.push_str(
        "// 5. dsv41_mqa_sparse_attn_tc_32h_f32:\n\
         //    256-thread (8-warp = 2 warp-groups x 16 heads = 32 heads/CTA) Flash-MQA TC!\n\
         //    - 2x shared-KV reuse across 32 Q-heads (2x fewer global KV reads + f32->f16 casts)\n\
         //    - Zero-barrier iota fast-path when idx_stride_elems == 0\n\
         //    - Single-instruction vote.sync.ballot valid_mask for sparse compressed KV\n\
         //    - 0-ULP bit-identical math to dsv41_mqa_sparse_attn_tc_f32.\n\
         //    grid = (num_heads / 32, batch_m), block = 256.\n\
         .visible .entry dsv41_mqa_sparse_attn_tc_32h_f32(\n\
         \x20   .param .u64 p_q_all,\n\
         \x20   .param .u64 p_w_ring,\n\
         \x20   .param .u64 p_comp,\n\
         \x20   .param .u64 p_c_idx_base,\n\
         \x20   .param .u64 p_sink,\n\
         \x20   .param .u64 p_out_all,\n\
         \x20   .param .u32 p_base_pos,\n\
         \x20   .param .u32 p_sliding_window,\n\
         \x20   .param .u32 p_ring_size,\n\
         \x20   .param .u32 p_idx_stride_elems,\n\
         \x20   .param .u64 p_n_comp_lo,\n\
         \x20   .param .u64 p_n_comp_hi,\n\
         \x20   .param .u32 p_num_heads,\n\
         \x20   .param .u32 p_head_dim,\n\
         \x20   .param .u32 p_pos_step,\n\
         \x20   .param .u64 p_inv_cos,\n\
         \x20   .param .u64 p_inv_sin,\n\
         \x20   .param .u64 p_ubo,\n\
         \x20   .param .u32 p_ubo_ncomp_off\n\
         )\n\
         {\n\
         \x20   .shared .align 16 .u16 s_k[8320];\n\
         \x20   .shared .align 16 .f32 s_red[2048];\n\
         \x20   .shared .align 4  .s32 s_idx[16];\n\
         \x20   .shared .align 4  .u32 s_vmask[1];\n\
         \x20   .reg .pred %p<12>;\n\
         \x20   .reg .u32 %r<46>;\n\
         \x20   .reg .s32 %si<4>;\n\
         \x20   .reg .u64 %rd<30>;\n\
         \x20   .reg .b32 %qa<32>;\n\
         \x20   .reg .b32 %mb<2>;\n\
         \x20   .reg .b32 %pa<4>;\n\
         \x20   .reg .f32 %o<64>;\n\
         \x20   .reg .f32 %d<4>;\n\
         \x20   .reg .f32 %e<4>;\n\
         \x20   .reg .f32 %f<16>;\n\
         \x20   .reg .f32 %mc0, %mc1, %lc0, %lc1, %mn0, %mn1, %al0, %al1, %invd;\n\
         \n\
         \x20   ld.param.u64 %rd0,  [p_q_all];\n\
         \x20   ld.param.u64 %rd1,  [p_w_ring];\n\
         \x20   ld.param.u64 %rd2,  [p_comp];\n\
         \x20   ld.param.u64 %rd3,  [p_c_idx_base];\n\
         \x20   ld.param.u64 %rd4,  [p_sink];\n\
         \x20   ld.param.u64 %rd5,  [p_out_all];\n\
         \x20   ld.param.u32 %r10,  [p_base_pos];\n\
         \x20   ld.param.u32 %r11,  [p_sliding_window];\n\
         \x20   ld.param.u32 %r2,   [p_ring_size];\n\
         \x20   ld.param.u32 %r12,  [p_idx_stride_elems];\n\
         \x20   ld.param.u64 %rd14, [p_n_comp_lo];\n\
         \x20   ld.param.u64 %rd15, [p_n_comp_hi];\n\
         \x20   ld.param.u32 %r13,  [p_num_heads];\n\
         \x20   ld.param.u32 %r14,  [p_pos_step];\n\
         \x20   ld.param.u64 %rd18, [p_inv_cos];\n\
         \x20   ld.param.u64 %rd19, [p_inv_sin];\n\
         \x20   ld.param.u64 %rd20, [p_ubo];\n\
         \x20   ld.param.u32 %r18,  [p_ubo_ncomp_off];\n\
         \n\
         \x20   setp.ne.u64 %p6, %rd20, 0;\n\
         \x20   @%p6 ld.global.nc.u32 %r10, [%rd20];\n\
         \n\
         \x20   sub.u32 %r22, %r2, 1;\n\
         \x20   mov.u32 %r23, %tid.x;\n\
         \x20   shr.u32 %r41, %r23, 7;\n\
         \x20   and.b32 %r42, %r23, 127;\n\
         \x20   shr.u32 %r24, %r42, 5;\n\
         \x20   and.b32 %r6,  %r23, 31;\n\
         \x20   shr.u32 %r25, %r6, 2;\n\
         \x20   and.b32 %r26, %r6, 3;\n\
         \x20   shl.b32 %r27, %r26, 1;\n\
         \n\
         \x20   mov.u32 %r5,  %ctaid.x;\n\
         \x20   shl.b32 %r5,  %r5, 5;\n\
         \x20   shl.b32 %r44, %r41, 4;\n\
         \x20   or.b32  %r5,  %r5, %r44;\n\
         \x20   mov.u32 %r15, %ctaid.y;\n\
         \n\
         \x20   setp.eq.u32 %p4, %r14, 0;\n\
         \x20   @%p4 bra L_MTC32_BIDIR;\n\
         \x20   add.u32 %r16, %r10, %r15;\n\
         \x20   sub.u32 %r17, %r11, 1;\n\
         \x20   setp.gt.u32 %p5, %r16, %r17;\n\
         \x20   sub.u32 %r0, %r16, %r17;\n\
         \x20   selp.u32 %r0, %r0, 0, %p5;\n\
         \x20   add.u32 %r1, %r16, 1;\n\
         \x20   bra L_MTC32_NCOMP;\n\
         L_MTC32_BIDIR:\n\
         \x20   setp.gt.u32 %p5, %r10, %r11;\n\
         \x20   sub.u32 %r0, %r10, %r11;\n\
         \x20   selp.u32 %r0, %r0, 0, %p5;\n\
         \x20   mov.u32 %r1, %r10;\n\
         \n\
         L_MTC32_NCOMP:\n\
         \x20   setp.ne.u64 %p6, %rd20, 0;\n\
         \x20   setp.ne.u32 %p7, %r18, 0;\n\
         \x20   and.pred %p6, %p6, %p7;\n\
         \x20   @!%p6 bra L_MTC32_NCOMP_IMM;\n\
         \x20   shl.b32 %r19, %r15, 2;\n\
         \x20   add.u32 %r19, %r19, %r18;\n\
         \x20   cvt.u64.u32 %rd21, %r19;\n\
         \x20   add.u64 %rd21, %rd20, %rd21;\n\
         \x20   ld.global.nc.u32 %r3, [%rd21];\n\
         \x20   bra L_MTC32_NCOMP_DONE;\n\
         L_MTC32_NCOMP_IMM:\n\
         \x20   setp.lt.u32 %p3, %r15, 4;\n\
         \x20   selp.u64 %rd16, %rd14, %rd15, %p3;\n\
         \x20   and.b32 %r16, %r15, 3;\n\
         \x20   shl.b32 %r16, %r16, 4;\n\
         \x20   shr.u64 %rd16, %rd16, %r16;\n\
         \x20   cvt.u32.u64 %r3, %rd16;\n\
         \x20   and.b32 %r3, %r3, 0xFFFF;\n\
         L_MTC32_NCOMP_DONE:\n\
         \n\
         \x20   mul.wide.u32 %rd17, %r15, %r12;\n\
         \x20   shl.b64 %rd17, %rd17, 2;\n\
         \x20   add.u64 %rd3, %rd3, %rd17;\n\
         \n\
         \x20   add.u32 %r28, %r5, %r25;\n\
         \x20   mad.lo.u32 %r16, %r15, %r13, %r28;\n\
         \x20   cvt.u64.u32 %rd6, %r16; shl.b64 %rd6, %rd6, 11;\n\
         \x20   shl.b32 %r19, %r24, 9;\n\
         \x20   shl.b32 %r20, %r27, 2;\n\
         \x20   add.u32 %r19, %r19, %r20;\n\
         \x20   cvt.u64.u32 %rd7, %r19;\n\
         \x20   add.u64 %rd6, %rd6, %rd7;\n\
         \x20   add.u64 %rd7, %rd0, %rd6;\n\
         \x20   add.u64 %rd8, %rd5, %rd6;\n\
         \x20   add.u64 %rd9, %rd7, 16384;\n\
         \n",
    );
    for i in 0..16u32 {
        let off = i * 32;
        let q0 = i * 2;
        let q1 = q0 + 1;
        let _ = write!(
            out,
            "    ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd7 + {off}]; cvt.rn.f16x2.f32 %qa{q0}, %f1, %f0;\n\
             \x20   ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + {off}]; cvt.rn.f16x2.f32 %qa{q1}, %f3, %f2;\n"
        );
    }
    out.push_str(
        "    cvt.u64.u32 %rd10, %r28; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd4, %rd10;\n\
         \x20   ld.global.nc.f32 %mc0, [%rd10 +  0];\n\
         \x20   ld.global.nc.f32 %mc1, [%rd10 + 32];\n\
         \x20   mov.f32 %lc0, 1.0;\n\
         \x20   mov.f32 %lc1, 1.0;\n\
         \x20   mov.f32 %invd, 0f3D3504F3;\n\n",
    );
    for i in 0..64u32 {
        let _ = write!(out, "    mov.f32 %o{i}, 0.0;");
        if i % 4 == 3 {
            out.push('\n');
        }
    }
    out.push_str(
        "    mov.u64 %rd21, s_k;\n\
         \x20   mul.lo.u32 %r29, %r41, 1040;\n\
         \x20   shl.b32 %r30, %r42, 3;\n\
         \x20   add.u32 %r29, %r29, %r30;\n\
         \x20   cvt.u64.u32 %rd22, %r29; add.u64 %rd24, %rd21, %rd22;\n\
         \x20   cvt.u64.u32 %rd25, %r42; shl.b64 %rd25, %rd25, 4;\n\
         \n\
         \x20   mul.lo.u32 %r29, %r25, 1040;\n\
         \x20   shl.b32 %r30, %r24, 8;\n\
         \x20   shl.b32 %r31, %r26, 2;\n\
         \x20   add.u32 %r29, %r29, %r30; add.u32 %r29, %r29, %r31;\n\
         \x20   cvt.u64.u32 %rd26, %r29; add.u64 %rd26, %rd21, %rd26;\n\
         \n\
         \x20   and.b32 %r31, %r6, 15;\n\
         \x20   mul.lo.u32 %r29, %r31, 1040;\n\
         \x20   add.u32 %r29, %r29, %r30;\n\
         \x20   cvt.u64.u32 %rd27, %r29; add.u64 %rd27, %rd21, %rd27;\n\
         \n\
         \x20   mov.u64 %rd22, s_red;\n\
         \x20   shl.b32 %r29, %r41, 12;\n\
         \x20   shl.b32 %r30, %r6, 5;\n\
         \x20   add.u32 %r29, %r29, %r30;\n\
         \x20   cvt.u64.u32 %rd23, %r29; add.u64 %rd29, %rd22, %rd23;\n\
         \x20   shl.b32 %r30, %r24, 10;\n\
         \x20   cvt.u64.u32 %rd23, %r30; add.u64 %rd28, %rd29, %rd23;\n\
         \n\
         \x20   mov.u32 %r43, 0;\n\
         \x20   mov.u32 %r7, %r0;\n\
         L_MTC32_PHASE_CHECK:\n\
         \x20   setp.eq.u32 %p0, %r43, 0;\n\
         \x20   @%p0 bra L_MTC32_WIN_HEAD;\n\
         \x20   setp.ge.u32 %p0, %r7, %r3;\n\
         \x20   @%p0 bra L_MTC32_STORE;\n\
         \x20   bra L_MTC32_LOAD_COMP;\n\
         \n\
         L_MTC32_WIN_HEAD:\n\
         \x20   setp.ge.u32 %p0, %r7, %r1;\n\
         \x20   @!%p0 bra L_MTC32_LOAD_WIN;\n\
         \x20   mov.u32 %r43, 1;\n\
         \x20   mov.u32 %r7, 0;\n\
         \x20   setp.ge.u32 %p0, %r7, %r3;\n\
         \x20   @%p0 bra L_MTC32_STORE;\n\
         \x20   bra L_MTC32_LOAD_COMP;\n\
         \n\
         L_MTC32_LOAD_WIN:\n\
         \x20   sub.u32 %r32, %r1, %r7;\n\
         \x20   min.u32 %r32, %r32, 16;\n\
         \x20   mov.u32 %r33, 1;\n\
         \x20   shl.b32 %r34, %r33, %r32;\n\
         \x20   sub.u32 %r40, %r34, 1;\n",
    );
    // Unrolled 2x 4-way MLP cooperative window loads (wg=0: even keys, wg=1: odd keys)
    for burst in 0..2u32 {
        let base_k = burst * 8;
        let smem_base = burst * 8320;
        let _ = write!(
            out,
            "    add.u32 %r36, %r41, {k0}; setp.lt.u32 %p1, %r36, %r32;\n\
             \x20   add.u32 %r36, %r41, {k1}; setp.lt.u32 %p2, %r36, %r32;\n\
             \x20   add.u32 %r36, %r41, {k2}; setp.lt.u32 %p3, %r36, %r32;\n\
             \x20   add.u32 %r36, %r41, {k3}; setp.lt.u32 %p8, %r36, %r32;\n\
             \x20   mov.f32 %f0,  0.0; mov.f32 %f1,  0.0; mov.f32 %f2,  0.0; mov.f32 %f3,  0.0;\n\
             \x20   mov.f32 %f4,  0.0; mov.f32 %f5,  0.0; mov.f32 %f6,  0.0; mov.f32 %f7,  0.0;\n\
             \x20   mov.f32 %f8,  0.0; mov.f32 %f9,  0.0; mov.f32 %f10, 0.0; mov.f32 %f11, 0.0;\n\
             \x20   mov.f32 %f12, 0.0; mov.f32 %f13, 0.0; mov.f32 %f14, 0.0; mov.f32 %f15, 0.0;\n\
             \x20   add.u32 %r36, %r7, %r41; add.u32 %r36, %r36, {base_k};\n\
             \x20   and.b32 %r37, %r36, %r22; cvt.u64.u32 %rd10, %r37; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd1, %rd10;\n\
             \x20   @%p1 ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd10];\n\
             \x20   add.u32 %r36, %r36, 2; and.b32 %r37, %r36, %r22; cvt.u64.u32 %rd10, %r37; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd1, %rd10;\n\
             \x20   @%p2 ld.global.nc.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd10];\n\
             \x20   add.u32 %r36, %r36, 2; and.b32 %r37, %r36, %r22; cvt.u64.u32 %rd10, %r37; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd1, %rd10;\n\
             \x20   @%p3 ld.global.nc.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd10];\n\
             \x20   add.u32 %r36, %r36, 2; and.b32 %r37, %r36, %r22; cvt.u64.u32 %rd10, %r37; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd1, %rd10;\n\
             \x20   @%p8 ld.global.nc.v4.f32 {{%f12, %f13, %f14, %f15}}, [%rd10];\n\
             \x20   cvt.rn.f16x2.f32 %mb0, %f1,  %f0;  cvt.rn.f16x2.f32 %mb1, %f3,  %f2;  st.shared.v2.b32 [%rd24 + {s0}], {{%mb0, %mb1}};\n\
             \x20   cvt.rn.f16x2.f32 %mb0, %f5,  %f4;  cvt.rn.f16x2.f32 %mb1, %f7,  %f6;  st.shared.v2.b32 [%rd24 + {s1}], {{%mb0, %mb1}};\n\
             \x20   cvt.rn.f16x2.f32 %mb0, %f9,  %f8;  cvt.rn.f16x2.f32 %mb1, %f11, %f10; st.shared.v2.b32 [%rd24 + {s2}], {{%mb0, %mb1}};\n\
             \x20   cvt.rn.f16x2.f32 %mb0, %f13, %f12; cvt.rn.f16x2.f32 %mb1, %f15, %f14; st.shared.v2.b32 [%rd24 + {s3}], {{%mb0, %mb1}};\n",
            k0 = base_k,
            k1 = base_k + 2,
            k2 = base_k + 4,
            k3 = base_k + 6,
            s0 = smem_base,
            s1 = smem_base + 2080,
            s2 = smem_base + 4160,
            s3 = smem_base + 6240,
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
         \x20   bra L_MTC32_COMPUTE_TILE;\n\
         \n\
         L_MTC32_LOAD_COMP:\n\
         \x20   setp.eq.u32 %p9, %r12, 0;\n\
         \x20   @%p9 bra L_MTC32_LOAD_COMP_IOTA;\n\
         \x20   setp.lt.u32 %p10, %r23, 32;\n\
         \x20   @!%p10 bra L_MTC32_C_IDXSYNC;\n\
         \x20   setp.lt.u32 %p8, %r23, 16;\n\
         \x20   add.u32 %r36, %r7, %r23;\n\
         \x20   setp.lt.u32 %p9, %r36, %r3;\n\
         \x20   and.pred %p9, %p9, %p8;\n\
         \x20   mov.s32 %si0, -1;\n\
         \x20   cvt.u64.u32 %rd12, %r36; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
         \x20   @%p9 ld.global.nc.s32 %si0, [%rd12];\n\
         \x20   mov.u64 %rd13, s_idx;\n\
         \x20   cvt.u64.u32 %rd12, %r23; shl.b64 %rd12, %rd12, 2; add.u64 %rd13, %rd13, %rd12;\n\
         \x20   @%p8 st.shared.s32 [%rd13], %si0;\n\
         \x20   setp.ge.s32 %p1, %si0, 0;\n\
         \x20   and.pred %p1, %p1, %p8;\n\
         \x20   vote.sync.ballot.b32 %r40, %p1, 0xffffffff;\n\
         \x20   setp.eq.u32 %p11, %r23, 0;\n\
         \x20   mov.u64 %rd13, s_vmask;\n\
         \x20   @%p11 st.shared.u32 [%rd13], %r40;\n\
         L_MTC32_C_IDXSYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   mov.u64 %rd13, s_vmask;\n\
         \x20   ld.shared.u32 %r40, [%rd13];\n\
         \x20   setp.eq.u32 %p1, %r40, 0;\n\
         \x20   @%p1 bra L_MTC32_TILE_NEXT;\n\
         \x20   mov.u64 %rd13, s_idx;\n\
         \x20   cvt.u64.u32 %rd12, %r41; shl.b64 %rd12, %rd12, 2; add.u64 %rd13, %rd13, %rd12;\n",
    );
    for burst in 0..2u32 {
        let idx_base = burst * 32;
        let smem_base = burst * 8320;
        let _ = write!(
            out,
            "    ld.shared.s32 %si0, [%rd13 + {i0}]; setp.ge.s32 %p1, %si0, 0;\n\
             \x20   ld.shared.s32 %si1, [%rd13 + {i1}]; setp.ge.s32 %p2, %si1, 0;\n\
             \x20   ld.shared.s32 %si2, [%rd13 + {i2}]; setp.ge.s32 %p3, %si2, 0;\n\
             \x20   ld.shared.s32 %si3, [%rd13 + {i3}]; setp.ge.s32 %p8, %si3, 0;\n\
             \x20   mov.f32 %f0,  0.0; mov.f32 %f1,  0.0; mov.f32 %f2,  0.0; mov.f32 %f3,  0.0;\n\
             \x20   mov.f32 %f4,  0.0; mov.f32 %f5,  0.0; mov.f32 %f6,  0.0; mov.f32 %f7,  0.0;\n\
             \x20   mov.f32 %f8,  0.0; mov.f32 %f9,  0.0; mov.f32 %f10, 0.0; mov.f32 %f11, 0.0;\n\
             \x20   mov.f32 %f12, 0.0; mov.f32 %f13, 0.0; mov.f32 %f14, 0.0; mov.f32 %f15, 0.0;\n\
             \x20   cvt.u64.s32 %rd10, %si0; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd2, %rd10;\n\
             \x20   @%p1 ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd10];\n\
             \x20   cvt.u64.s32 %rd10, %si1; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd2, %rd10;\n\
             \x20   @%p2 ld.global.nc.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd10];\n\
             \x20   cvt.u64.s32 %rd10, %si2; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd2, %rd10;\n\
             \x20   @%p3 ld.global.nc.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd10];\n\
             \x20   cvt.u64.s32 %rd10, %si3; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd2, %rd10;\n\
             \x20   @%p8 ld.global.nc.v4.f32 {{%f12, %f13, %f14, %f15}}, [%rd10];\n\
             \x20   cvt.rn.f16x2.f32 %mb0, %f1,  %f0;  cvt.rn.f16x2.f32 %mb1, %f3,  %f2;  st.shared.v2.b32 [%rd24 + {s0}], {{%mb0, %mb1}};\n\
             \x20   cvt.rn.f16x2.f32 %mb0, %f5,  %f4;  cvt.rn.f16x2.f32 %mb1, %f7,  %f6;  st.shared.v2.b32 [%rd24 + {s1}], {{%mb0, %mb1}};\n\
             \x20   cvt.rn.f16x2.f32 %mb0, %f9,  %f8;  cvt.rn.f16x2.f32 %mb1, %f11, %f10; st.shared.v2.b32 [%rd24 + {s2}], {{%mb0, %mb1}};\n\
             \x20   cvt.rn.f16x2.f32 %mb0, %f13, %f12; cvt.rn.f16x2.f32 %mb1, %f15, %f14; st.shared.v2.b32 [%rd24 + {s3}], {{%mb0, %mb1}};\n",
            i0 = idx_base,
            i1 = idx_base + 8,
            i2 = idx_base + 16,
            i3 = idx_base + 24,
            s0 = smem_base,
            s1 = smem_base + 2080,
            s2 = smem_base + 4160,
            s3 = smem_base + 6240,
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
         \x20   bra L_MTC32_COMPUTE_TILE;\n\
         \n\
         L_MTC32_LOAD_COMP_IOTA:\n\
         \x20   sub.u32 %r32, %r3, %r7;\n\
         \x20   min.u32 %r32, %r32, 16;\n\
         \x20   mov.u32 %r33, 1;\n\
         \x20   shl.b32 %r34, %r33, %r32;\n\
         \x20   sub.u32 %r40, %r34, 1;\n",
    );
    for burst in 0..2u32 {
        let base_k = burst * 8;
        let smem_base = burst * 8320;
        let _ = write!(
            out,
            "    add.u32 %r36, %r41, {k0}; setp.lt.u32 %p1, %r36, %r32;\n\
             \x20   add.u32 %r36, %r41, {k1}; setp.lt.u32 %p2, %r36, %r32;\n\
             \x20   add.u32 %r36, %r41, {k2}; setp.lt.u32 %p3, %r36, %r32;\n\
             \x20   add.u32 %r36, %r41, {k3}; setp.lt.u32 %p8, %r36, %r32;\n\
             \x20   mov.f32 %f0,  0.0; mov.f32 %f1,  0.0; mov.f32 %f2,  0.0; mov.f32 %f3,  0.0;\n\
             \x20   mov.f32 %f4,  0.0; mov.f32 %f5,  0.0; mov.f32 %f6,  0.0; mov.f32 %f7,  0.0;\n\
             \x20   mov.f32 %f8,  0.0; mov.f32 %f9,  0.0; mov.f32 %f10, 0.0; mov.f32 %f11, 0.0;\n\
             \x20   mov.f32 %f12, 0.0; mov.f32 %f13, 0.0; mov.f32 %f14, 0.0; mov.f32 %f15, 0.0;\n\
             \x20   add.u32 %r36, %r7, %r41; add.u32 %r36, %r36, {base_k};\n\
             \x20   cvt.u64.u32 %rd10, %r36; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd2, %rd10;\n\
             \x20   @%p1 ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd10];\n\
             \x20   add.u32 %r36, %r36, 2; cvt.u64.u32 %rd10, %r36; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd2, %rd10;\n\
             \x20   @%p2 ld.global.nc.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd10];\n\
             \x20   add.u32 %r36, %r36, 2; cvt.u64.u32 %rd10, %r36; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd2, %rd10;\n\
             \x20   @%p3 ld.global.nc.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd10];\n\
             \x20   add.u32 %r36, %r36, 2; cvt.u64.u32 %rd10, %r36; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd2, %rd10;\n\
             \x20   @%p8 ld.global.nc.v4.f32 {{%f12, %f13, %f14, %f15}}, [%rd10];\n\
             \x20   cvt.rn.f16x2.f32 %mb0, %f1,  %f0;  cvt.rn.f16x2.f32 %mb1, %f3,  %f2;  st.shared.v2.b32 [%rd24 + {s0}], {{%mb0, %mb1}};\n\
             \x20   cvt.rn.f16x2.f32 %mb0, %f5,  %f4;  cvt.rn.f16x2.f32 %mb1, %f7,  %f6;  st.shared.v2.b32 [%rd24 + {s1}], {{%mb0, %mb1}};\n\
             \x20   cvt.rn.f16x2.f32 %mb0, %f9,  %f8;  cvt.rn.f16x2.f32 %mb1, %f11, %f10; st.shared.v2.b32 [%rd24 + {s2}], {{%mb0, %mb1}};\n\
             \x20   cvt.rn.f16x2.f32 %mb0, %f13, %f12; cvt.rn.f16x2.f32 %mb1, %f15, %f14; st.shared.v2.b32 [%rd24 + {s3}], {{%mb0, %mb1}};\n",
            k0 = base_k,
            k1 = base_k + 2,
            k2 = base_k + 4,
            k3 = base_k + 6,
            s0 = smem_base,
            s1 = smem_base + 2080,
            s2 = smem_base + 4160,
            s3 = smem_base + 6240,
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
         \n\
         L_MTC32_COMPUTE_TILE:\n\
         \x20   mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;\n\
         \x20   mov.f32 %e0, 0.0; mov.f32 %e1, 0.0; mov.f32 %e2, 0.0; mov.f32 %e3, 0.0;\n",
    );
    for ki in 0..8u32 {
        let a0 = ki * 4;
        let a1 = a0 + 1;
        let a2 = a0 + 2;
        let a3 = a0 + 3;
        let b0 = ki * 32;
        let b1 = b0 + 16;
        let c0 = 8320 + b0;
        let c1 = 8320 + b1;
        let _ = write!(
            out,
            "    ld.shared.b32 %mb0, [%rd26 + {b0}]; ld.shared.b32 %mb1, [%rd26 + {b1}];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%d0, %d1, %d2, %d3}}, {{%qa{a0}, %qa{a1}, %qa{a2}, %qa{a3}}}, {{%mb0, %mb1}}, {{%d0, %d1, %d2, %d3}};\n\
             \x20   ld.shared.b32 %mb0, [%rd26 + {c0}]; ld.shared.b32 %mb1, [%rd26 + {c1}];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%e0, %e1, %e2, %e3}}, {{%qa{a0}, %qa{a1}, %qa{a2}, %qa{a3}}}, {{%mb0, %mb1}}, {{%e0, %e1, %e2, %e3}};\n"
        );
    }
    out.push_str(
        "    st.shared.v4.f32 [%rd28 +  0], {%d0, %d1, %d2, %d3};\n\
         \x20   st.shared.v4.f32 [%rd28 + 16], {%e0, %e1, %e2, %e3};\n\
         \x20   bar.sync 0;\n\
         \n\
         \x20   ld.shared.v4.f32 {%d0, %d1, %d2, %d3}, [%rd29 +    0];\n\
         \x20   ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd29 + 1024];\n\
         \x20   add.f32 %d0, %d0, %f0; add.f32 %d1, %d1, %f1; add.f32 %d2, %d2, %f2; add.f32 %d3, %d3, %f3;\n\
         \x20   ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd29 + 2048];\n\
         \x20   add.f32 %d0, %d0, %f0; add.f32 %d1, %d1, %f1; add.f32 %d2, %d2, %f2; add.f32 %d3, %d3, %f3;\n\
         \x20   ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd29 + 3072];\n\
         \x20   add.f32 %d0, %d0, %f0; add.f32 %d1, %d1, %f1; add.f32 %d2, %d2, %f2; add.f32 %d3, %d3, %f3;\n\
         \n\
         \x20   ld.shared.v4.f32 {%e0, %e1, %e2, %e3}, [%rd29 +   16];\n\
         \x20   ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd29 + 1040];\n\
         \x20   add.f32 %e0, %e0, %f0; add.f32 %e1, %e1, %f1; add.f32 %e2, %e2, %f2; add.f32 %e3, %e3, %f3;\n\
         \x20   ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd29 + 2064];\n\
         \x20   add.f32 %e0, %e0, %f0; add.f32 %e1, %e1, %f1; add.f32 %e2, %e2, %f2; add.f32 %e3, %e3, %f3;\n\
         \x20   ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd29 + 3088];\n\
         \x20   add.f32 %e0, %e0, %f0; add.f32 %e1, %e1, %f1; add.f32 %e2, %e2, %f2; add.f32 %e3, %e3, %f3;\n\
         \n\
         \x20   mul.f32 %d0, %d0, %invd; mul.f32 %d1, %d1, %invd; mul.f32 %d2, %d2, %invd; mul.f32 %d3, %d3, %invd;\n\
         \x20   mul.f32 %e0, %e0, %invd; mul.f32 %e1, %e1, %invd; mul.f32 %e2, %e2, %invd; mul.f32 %e3, %e3, %invd;\n\
         \n\
         \x20   shr.u32 %r36, %r40, %r27;\n\
         \x20   and.b32 %r37, %r36, 1; setp.ne.u32 %p4, %r37, 0;\n\
         \x20   and.b32 %r37, %r36, 2; setp.ne.u32 %p5, %r37, 0;\n\
         \x20   shr.u32 %r36, %r36, 8;\n\
         \x20   and.b32 %r37, %r36, 1; setp.ne.u32 %p6, %r37, 0;\n\
         \x20   and.b32 %r37, %r36, 2; setp.ne.u32 %p7, %r37, 0;\n\
         \n\
         \x20   @!%p4 mov.f32 %d0, 0fFF7FFFFF; @!%p4 mov.f32 %d2, 0fFF7FFFFF;\n\
         \x20   @!%p5 mov.f32 %d1, 0fFF7FFFFF; @!%p5 mov.f32 %d3, 0fFF7FFFFF;\n\
         \x20   @!%p6 mov.f32 %e0, 0fFF7FFFFF; @!%p6 mov.f32 %e2, 0fFF7FFFFF;\n\
         \x20   @!%p7 mov.f32 %e1, 0fFF7FFFFF; @!%p7 mov.f32 %e3, 0fFF7FFFFF;\n\
         \n\
         \x20   max.f32 %f0, %d0, %d1; max.f32 %f1, %e0, %e1; max.f32 %mn0, %f0, %f1;\n\
         \x20   shfl.sync.bfly.b32 %f2, %mn0, 1, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f2;\n\
         \x20   shfl.sync.bfly.b32 %f2, %mn0, 2, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f2;\n\
         \x20   max.f32 %mn0, %mc0, %mn0;\n\
         \n\
         \x20   max.f32 %f0, %d2, %d3; max.f32 %f1, %e2, %e3; max.f32 %mn1, %f0, %f1;\n\
         \x20   shfl.sync.bfly.b32 %f2, %mn1, 1, 0x1f, 0xffffffff; max.f32 %mn1, %mn1, %f2;\n\
         \x20   shfl.sync.bfly.b32 %f2, %mn1, 2, 0x1f, 0xffffffff; max.f32 %mn1, %mn1, %f2;\n\
         \x20   max.f32 %mn1, %mc1, %mn1;\n\
         \n\
         \x20   sub.f32 %al0, %mc0, %mn0; mul.f32 %al0, %al0, 0f3FB8AA3B; ex2.approx.f32 %al0, %al0;\n\
         \x20   sub.f32 %al1, %mc1, %mn1; mul.f32 %al1, %al1, 0f3FB8AA3B; ex2.approx.f32 %al1, %al1;\n\
         \n\
         \x20   sub.f32 %d0, %d0, %mn0; mul.f32 %d0, %d0, 0f3FB8AA3B; ex2.approx.f32 %d0, %d0; @!%p4 mov.f32 %d0, 0.0;\n\
         \x20   sub.f32 %d1, %d1, %mn0; mul.f32 %d1, %d1, 0f3FB8AA3B; ex2.approx.f32 %d1, %d1; @!%p5 mov.f32 %d1, 0.0;\n\
         \x20   sub.f32 %e0, %e0, %mn0; mul.f32 %e0, %e0, 0f3FB8AA3B; ex2.approx.f32 %e0, %e0; @!%p6 mov.f32 %e0, 0.0;\n\
         \x20   sub.f32 %e1, %e1, %mn0; mul.f32 %e1, %e1, 0f3FB8AA3B; ex2.approx.f32 %e1, %e1; @!%p7 mov.f32 %e1, 0.0;\n\
         \n\
         \x20   sub.f32 %d2, %d2, %mn1; mul.f32 %d2, %d2, 0f3FB8AA3B; ex2.approx.f32 %d2, %d2; @!%p4 mov.f32 %d2, 0.0;\n\
         \x20   sub.f32 %d3, %d3, %mn1; mul.f32 %d3, %d3, 0f3FB8AA3B; ex2.approx.f32 %d3, %d3; @!%p5 mov.f32 %d3, 0.0;\n\
         \x20   sub.f32 %e2, %e2, %mn1; mul.f32 %e2, %e2, 0f3FB8AA3B; ex2.approx.f32 %e2, %e2; @!%p6 mov.f32 %e2, 0.0;\n\
         \x20   sub.f32 %e3, %e3, %mn1; mul.f32 %e3, %e3, 0f3FB8AA3B; ex2.approx.f32 %e3, %e3; @!%p7 mov.f32 %e3, 0.0;\n\
         \n\
         \x20   add.f32 %f0, %d0, %d1; add.f32 %f1, %e0, %e1; add.f32 %f0, %f0, %f1;\n\
         \x20   shfl.sync.bfly.b32 %f2, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
         \x20   shfl.sync.bfly.b32 %f2, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
         \x20   fma.rn.f32 %lc0, %lc0, %al0, %f0;\n\
         \x20   mov.f32 %mc0, %mn0;\n\
         \n\
         \x20   add.f32 %f0, %d2, %d3; add.f32 %f1, %e2, %e3; add.f32 %f0, %f0, %f1;\n\
         \x20   shfl.sync.bfly.b32 %f2, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
         \x20   shfl.sync.bfly.b32 %f2, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
         \x20   fma.rn.f32 %lc1, %lc1, %al1, %f0;\n\
         \x20   mov.f32 %mc1, %mn1;\n\
         \n\
         \x20   cvt.rn.f16x2.f32 %pa0, %d1, %d0;\n\
         \x20   cvt.rn.f16x2.f32 %pa1, %d3, %d2;\n\
         \x20   cvt.rn.f16x2.f32 %pa2, %e1, %e0;\n\
         \x20   cvt.rn.f16x2.f32 %pa3, %e3, %e2;\n\n",
    );
    for nj in 0..16u32 {
        let o0 = nj * 4;
        let o1 = o0 + 1;
        let o2 = o0 + 2;
        let o3 = o0 + 3;
        let off = nj * 16;
        let _ = write!(
            out,
            "    mul.f32 %o{o0}, %o{o0}, %al0; mul.f32 %o{o1}, %o{o1}, %al0; mul.f32 %o{o2}, %o{o2}, %al1; mul.f32 %o{o3}, %o{o3}, %al1;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {{%mb0, %mb1}}, [%rd27 + {off}];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%o{o0}, %o{o1}, %o{o2}, %o{o3}}}, {{%pa0, %pa1, %pa2, %pa3}}, {{%mb0, %mb1}}, {{%o{o0}, %o{o1}, %o{o2}, %o{o3}}};\n"
        );
    }
    out.push_str(
        "L_MTC32_TILE_NEXT:\n\
         \x20   bar.sync 0;\n\
         \x20   add.u32 %r7, %r7, 16;\n\
         \x20   bra L_MTC32_PHASE_CHECK;\n\
         \n\
         L_MTC32_STORE:\n\
         \x20   rcp.approx.f32 %al0, %lc0;\n\
         \x20   rcp.approx.f32 %al1, %lc1;\n\
         \x20   add.u64 %rd9, %rd8, 16384;\n\n",
    );
    for nj in 0..8u32 {
        let o0 = nj * 4;
        let o1 = o0 + 1;
        let o2 = o0 + 2;
        let o3 = o0 + 3;
        let off = nj * 32;
        let _ = write!(
            out,
            "    mul.f32 %o{o0}, %o{o0}, %al0; mul.f32 %o{o1}, %o{o1}, %al0; st.global.v2.f32 [%rd8 + {off}], {{%o{o0}, %o{o1}}};\n\
             \x20   mul.f32 %o{o2}, %o{o2}, %al1; mul.f32 %o{o3}, %o{o3}, %al1; st.global.v2.f32 [%rd9 + {off}], {{%o{o2}, %o{o3}}};\n"
        );
    }
    for nj in 8..16u32 {
        let o0 = nj * 4;
        let o1 = o0 + 1;
        let o2 = o0 + 2;
        let o3 = o0 + 3;
        let _ = write!(
            out,
            "    mul.f32 %o{o0}, %o{o0}, %al0; mul.f32 %o{o1}, %o{o1}, %al0; mul.f32 %o{o2}, %o{o2}, %al1; mul.f32 %o{o3}, %o{o3}, %al1;\n"
        );
    }
    out.push_str(
        "    setp.eq.u32 %p6, %r24, 3;\n\
         \x20   setp.ne.u64 %p7, %rd18, 0;\n\
         \x20   and.pred %p6, %p6, %p7;\n\
         \x20   @!%p6 bra L_MTC32_STORE_TAIL;\n\
         \n\
         \x20   add.u32 %r19, %r10, %r15;\n\
         \x20   shl.b32 %r19, %r19, 5;\n\
         \x20   add.u32 %r19, %r19, %r26;\n\
         \x20   cvt.u64.u32 %rd21, %r19; shl.b64 %rd21, %rd21, 2;\n\
         \x20   add.u64 %rd22, %rd18, %rd21;\n\
         \x20   add.u64 %rd23, %rd19, %rd21;\n\n",
    );
    for j in 0..8u32 {
        let o0 = 32 + j * 4;
        let o1 = o0 + 1;
        let o2 = o0 + 2;
        let o3 = o0 + 3;
        let off = j * 16;
        let _ = write!(
            out,
            "    ld.global.nc.f32 %f0, [%rd22 + {off}]; ld.global.nc.f32 %f1, [%rd23 + {off}]; neg.f32 %f2, %f1;\n\
             \x20   mul.f32 %f4, %o{o0}, %f0; fma.rn.f32 %f4, %o{o1}, %f1, %f4; mul.f32 %f5, %o{o1}, %f0; fma.rn.f32 %f5, %o{o0}, %f2, %f5; mov.f32 %o{o0}, %f4; mov.f32 %o{o1}, %f5;\n\
             \x20   mul.f32 %f4, %o{o2}, %f0; fma.rn.f32 %f4, %o{o3}, %f1, %f4; mul.f32 %f5, %o{o3}, %f0; fma.rn.f32 %f5, %o{o2}, %f2, %f5; mov.f32 %o{o2}, %f4; mov.f32 %o{o3}, %f5;\n"
        );
    }
    out.push_str("L_MTC32_STORE_TAIL:\n");
    for nj in 8..16u32 {
        let o0 = nj * 4;
        let o1 = o0 + 1;
        let o2 = o0 + 2;
        let o3 = o0 + 3;
        let off = nj * 32;
        let _ = write!(
            out,
            "    st.global.v2.f32 [%rd8 + {off}], {{%o{o0}, %o{o1}}};\n\
             \x20   st.global.v2.f32 [%rd9 + {off}], {{%o{o2}, %o{o3}}};\n"
        );
    }
    out.push_str("    ret;\n}\n\n");
}

fn emit_q8_word(out: &mut String, w_reg: &str, byte_off: u32, lbl: &str) {
    let _ = write!(
        out,
        "    bfe.s32 %s0, {w_reg},  0, 8; cvt.rn.f32.s32 %f0, %s0;\n\
         \x20   bfe.s32 %s1, {w_reg},  8, 8; cvt.rn.f32.s32 %f1, %s1;\n\
         \x20   bfe.s32 %s2, {w_reg}, 16, 8; cvt.rn.f32.s32 %f2, %s2;\n\
         \x20   bfe.s32 %s3, {w_reg}, 24, 8; cvt.rn.f32.s32 %f3, %s3;\n\
         \x20   add.u64 %rd7, %rd6, {byte_off};\n\
         \x20   ld.global.nc.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd7];\n\
         \x20   fma.rn.f32 %a0, %f0, %f4, %a0; fma.rn.f32 %a0, %f1, %f5, %a0;\n\
         \x20   fma.rn.f32 %a0, %f2, %f6, %a0; fma.rn.f32 %a0, %f3, %f7, %a0;\n\
         \x20   setp.le.u32 %p2, %r2, 1; @%p2 bra {lbl};\n"
    );
    for m in 1..8u32 {
        let _ = write!(
            out,
            "    add.u64 %rd7, %rd7, %rd10;\n\
             \x20   ld.global.nc.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd7];\n\
             \x20   fma.rn.f32 %a{m}, %f0, %f4, %a{m}; fma.rn.f32 %a{m}, %f1, %f5, %a{m};\n\
             \x20   fma.rn.f32 %a{m}, %f2, %f6, %a{m}; fma.rn.f32 %a{m}, %f3, %f7, %a{m};\n"
        );
        if m < 7 {
            let next_m = m + 1;
            let _ = write!(out, "    setp.le.u32 %p2, %r2, {next_m}; @%p2 bra {lbl};\n");
        }
    }
    let _ = write!(out, "{lbl}:\n");
}

fn emit_q8_gemm_k8(out: &mut String, entry: &str, n_mats: u32) {
    let pfx = match n_mats {
        1 => "L_Q8K1",
        2 => "L_Q8K2",
        _ => "L_Q8K3",
    };
    let params = match n_mats {
        1 => {
            "    .param .u64 p_w0,\n\
             \x20   .param .u64 p_s0,\n\
             \x20   .param .u64 p_x,\n\
             \x20   .param .u64 p_y0,\n"
        }
        2 => {
            "    .param .u64 p_w0,\n\
             \x20   .param .u64 p_s0,\n\
             \x20   .param .u64 p_w1,\n\
             \x20   .param .u64 p_s1,\n\
             \x20   .param .u64 p_x,\n\
             \x20   .param .u64 p_y0,\n\
             \x20   .param .u64 p_y1,\n"
        }
        _ => {
            "    .param .u64 p_w0,\n\
             \x20   .param .u64 p_s0,\n\
             \x20   .param .u64 p_w1,\n\
             \x20   .param .u64 p_s1,\n\
             \x20   .param .u64 p_w2,\n\
             \x20   .param .u64 p_s2,\n\
             \x20   .param .u64 p_x,\n\
             \x20   .param .u64 p_y0,\n\
             \x20   .param .u64 p_y1,\n\
             \x20   .param .u64 p_y2,\n"
        }
    };
    let load_mats = match n_mats {
        1 => {
            "    ld.param.u64 %rd0, [p_w0];\n\
             \x20   ld.param.u64 %rd1, [p_s0];\n\
             \x20   ld.param.u64 %rd2, [p_x];\n\
             \x20   ld.param.u64 %rd3, [p_y0];\n\
             \x20   mov.u32 %r11, %ctaid.y;\n\
             \x20   mov.u32 %r12, %nctaid.y;\n"
        }
        2 => {
            "    mov.u32 %r10, %ctaid.y;\n\
             \x20   setp.eq.u32 %p0, %r10, 0;\n\
             \x20   ld.param.u64 %rd12, [p_w0]; ld.param.u64 %rd13, [p_w1]; selp.u64 %rd0, %rd12, %rd13, %p0;\n\
             \x20   ld.param.u64 %rd12, [p_s0]; ld.param.u64 %rd13, [p_s1]; selp.u64 %rd1, %rd12, %rd13, %p0;\n\
             \x20   ld.param.u64 %rd2,  [p_x];\n\
             \x20   ld.param.u64 %rd12, [p_y0]; ld.param.u64 %rd13, [p_y1]; selp.u64 %rd3, %rd12, %rd13, %p0;\n\
             \x20   mov.u32 %r11, 0;\n\
             \x20   mov.u32 %r12, 1;\n"
        }
        _ => {
            "    mov.u32 %r10, %ctaid.y;\n\
             \x20   setp.eq.u32 %p0, %r10, 0;\n\
             \x20   setp.eq.u32 %p1, %r10, 1;\n\
             \x20   ld.param.u64 %rd12, [p_w0]; ld.param.u64 %rd13, [p_w1]; ld.param.u64 %rd14, [p_w2];\n\
             \x20   selp.u64 %rd0, %rd13, %rd14, %p1; selp.u64 %rd0, %rd12, %rd0, %p0;\n\
             \x20   ld.param.u64 %rd12, [p_s0]; ld.param.u64 %rd13, [p_s1]; ld.param.u64 %rd14, [p_s2];\n\
             \x20   selp.u64 %rd1, %rd13, %rd14, %p1; selp.u64 %rd1, %rd12, %rd1, %p0;\n\
             \x20   ld.param.u64 %rd2,  [p_x];\n\
             \x20   ld.param.u64 %rd12, [p_y0]; ld.param.u64 %rd13, [p_y1]; ld.param.u64 %rd14, [p_y2];\n\
             \x20   selp.u64 %rd3, %rd13, %rd14, %p1; selp.u64 %rd3, %rd12, %rd3, %p0;\n\
             \x20   mov.u32 %r11, 0;\n\
             \x20   mov.u32 %r12, 1;\n"
        }
    };
    let _ = write!(
        out,
        ".visible .entry {entry}(\n\
         {params}\
         \x20   .param .u32 p_rows,\n\
         \x20   .param .u32 p_cols,\n\
         \x20   .param .u32 p_batch_m\n\
         )\n\
         {{\n\
         \x20   .shared .align 16 .f32 s_red[64];\n\
         \x20   .reg .pred %p<6>;\n\
         \x20   .reg .s32 %s<4>;\n\
         \x20   .reg .u32 %r<24>;\n\
         \x20   .reg .u64 %rd<16>;\n\
         \x20   .reg .f32 %f<12>;\n\
         \x20   .reg .f32 %a<8>;\n\
         \n\
         {load_mats}\
         \x20   ld.param.u32 %r0, [p_rows];\n\
         \x20   ld.param.u32 %r1, [p_cols];\n\
         \x20   ld.param.u32 %r2, [p_batch_m];\n\
         \n\
         \x20   mov.u32 %r3, %ctaid.x;\n\
         \x20   setp.ge.u32 %p0, %r3, %r0;\n\
         \x20   @%p0 bra {pfx}_EX;\n\
         \x20   mov.u32 %r4, %tid.x;\n\
         \x20   shr.u32 %r5, %r4, 5;\n\
         \x20   and.b32 %r6, %r4, 31;\n\
         \n\
         \x20   // Compute contiguous 16-aligned K range [k_start, k_end) for split sk=%r11 of %r12\n\
         \x20   shr.u32 %r13, %r1, 4;\n\
         \x20   div.u32 %r14, %r13, %r12;\n\
         \x20   shl.b32 %r14, %r14, 4;\n\
         \x20   mul.lo.u32 %r7, %r11, %r14;\n\
         \x20   add.u32 %r15, %r11, 1;\n\
         \x20   setp.eq.u32 %p3, %r15, %r12;\n\
         \x20   add.u32 %r9, %r7, %r14;\n\
         \x20   selp.u32 %r9, %r1, %r9, %p3;\n\
         \n\
         \x20   mul.wide.u32 %rd4, %r3, %r1;\n\
         \x20   add.u64 %rd4, %rd0, %rd4;\n\
         \x20   cvt.u64.u32 %rd10, %r1; shl.b64 %rd10, %rd10, 2;\n\
         \n\
         \x20   mov.f32 %a0, 0.0; mov.f32 %a1, 0.0; mov.f32 %a2, 0.0; mov.f32 %a3, 0.0;\n\
         \x20   mov.f32 %a4, 0.0; mov.f32 %a5, 0.0; mov.f32 %a6, 0.0; mov.f32 %a7, 0.0;\n\
         \n\
         \x20   shl.b32 %r8, %r4, 4;\n\
         \x20   add.u32 %r8, %r7, %r8;\n\
         {pfx}_LOOP:\n\
         \x20   setp.ge.u32 %p1, %r8, %r9;\n\
         \x20   @%p1 bra {pfx}_RED;\n\
         \x20   cvt.u64.u32 %rd5, %r8;\n\
         \x20   add.u64 %rd8, %rd4, %rd5;\n\
         \x20   ld.global.nc.v4.u32 {{%r16, %r17, %r18, %r19}}, [%rd8];\n\
         \x20   shl.b64 %rd6, %rd5, 2; add.u64 %rd6, %rd2, %rd6;\n"
    );
    emit_q8_word(out, "%r16", 0, &format!("{pfx}_W0"));
    emit_q8_word(out, "%r17", 16, &format!("{pfx}_W1"));
    emit_q8_word(out, "%r18", 32, &format!("{pfx}_W2"));
    emit_q8_word(out, "%r19", 48, &format!("{pfx}_W3"));
    let _ = write!(
        out,
        "    add.u32 %r8, %r8, 4096;\n\
         \x20   bra {pfx}_LOOP;\n\
         \n\
         {pfx}_RED:\n"
    );
    for m in 0..8u32 {
        if m > 0 {
            let _ = write!(out, "    setp.le.u32 %p2, %r2, {m}; @%p2 bra {pfx}_STORE_SMEM;\n");
        }
        for sh in [16u32, 8, 4, 2, 1] {
            let _ = write!(
                out,
                "    shfl.sync.bfly.b32 %f0, %a{m}, {sh}, 0x1f, 0xffffffff; add.f32 %a{m}, %a{m}, %f0;\n"
            );
        }
    }
    let _ = write!(
        out,
        "{pfx}_STORE_SMEM:\n\
         \x20   setp.ne.u32 %p0, %r6, 0;\n\
         \x20   @%p0 bra {pfx}_BAR;\n\
         \x20   mov.u64 %rd8, s_red;\n\
         \x20   cvt.u64.u32 %rd9, %r5; shl.b64 %rd9, %rd9, 2;\n\
         \x20   add.u64 %rd8, %rd8, %rd9;\n"
    );
    for m in 0..8u32 {
        let off = m * 32;
        if m > 0 {
            let _ = write!(out, "    setp.le.u32 %p2, %r2, {m}; @%p2 bra {pfx}_BAR;\n");
        }
        let _ = write!(out, "    st.shared.f32 [%rd8 + {off}], %a{m};\n");
    }
    let _ = write!(
        out,
        "{pfx}_BAR:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ge.u32 %p0, %r4, %r2;\n\
         \x20   @%p0 bra {pfx}_EX;\n\
         \x20   mov.u64 %rd8, s_red;\n\
         \x20   cvt.u64.u32 %rd9, %r4; shl.b64 %rd9, %rd9, 5;\n\
         \x20   add.u64 %rd8, %rd8, %rd9;\n\
         \x20   ld.shared.f32 %f0, [%rd8 +  0]; ld.shared.f32 %f1, [%rd8 +  4];\n\
         \x20   ld.shared.f32 %f2, [%rd8 +  8]; ld.shared.f32 %f3, [%rd8 + 12];\n\
         \x20   add.f32 %f0, %f0, %f1; add.f32 %f2, %f2, %f3; add.f32 %f0, %f0, %f2;\n\
         \x20   ld.shared.f32 %f4, [%rd8 + 16]; ld.shared.f32 %f5, [%rd8 + 20];\n\
         \x20   ld.shared.f32 %f6, [%rd8 + 24]; ld.shared.f32 %f7, [%rd8 + 28];\n\
         \x20   add.f32 %f4, %f4, %f5; add.f32 %f6, %f6, %f7; add.f32 %f4, %f4, %f6;\n\
         \x20   add.f32 %f0, %f0, %f4;\n\
         \x20   cvt.u64.u32 %rd9, %r3; shl.b64 %rd9, %rd9, 2;\n\
         \x20   add.u64 %rd9, %rd1, %rd9;\n\
         \x20   ld.global.nc.f32 %f8, [%rd9];\n\
         \x20   mul.f32 %f0, %f0, %f8;\n\
         \x20   mad.lo.u32 %r20, %r11, %r2, %r4;\n\
         \x20   mad.lo.u32 %r20, %r20, %r0, %r3;\n\
         \x20   cvt.u64.u32 %rd9, %r20; shl.b64 %rd9, %rd9, 2;\n\
         \x20   add.u64 %rd9, %rd3, %rd9;\n\
         \x20   st.global.f32 [%rd9], %f0;\n\
         {pfx}_EX:\n\
         \x20   ret;\n\
         }}\n\n"
    );
}

fn emit_q8_gemm_4row_splitk(out: &mut String) {
    // Shared-x 4-row-per-CTA (1 warp/row, 128 threads, s_x[8][128] = 4 KiB SMEM) Q8 Split-K GEMM!
    // Cuts global x bandwidth 4x on B=8 (`hc_attn`, `hc_ffn`, `gate`), ZERO s_red, 0-ULP K1==K8!
    // Requires: rows % 4 == 0, cols % 128 == 0, (cols / split_k) % 128 == 0, 1 <= batch_m <= 8.
    // grid = (rows / 4, split_k, 1), block = (128, 1, 1).
    let mut m_load = String::new();
    let mut m_fma = String::new();
    let mut m_red = String::new();
    for m in 0..8u32 {
        let sx_off = m * 512;
        if m > 0 {
            let _ = write!(m_load, "    setp.le.u32 %p2, %r2, {m}; @%p2 bra L_Q84R_LD_DONE;\n");
            let _ = write!(m_fma, "    setp.le.u32 %p2, %r2, {m}; @%p2 bra L_Q84R_FMA_DONE;\n");
            let _ = write!(m_red, "    setp.le.u32 %p2, %r2, {m}; @%p2 bra L_Q84R_EX;\n");
        }
        let _ = write!(
            m_load,
            "    ld.global.nc.f32 %f8, [%rd6]; st.shared.f32 [%rd7 + {sx_off}], %f8; add.u64 %rd6, %rd6, %rd10;\n"
        );
        let _ = write!(
            m_fma,
            "    ld.shared.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd8 + {sx_off}];\n\
             \x20   fma.rn.f32 %a{m}, %f0, %f4, %a{m}; fma.rn.f32 %a{m}, %f1, %f5, %a{m};\n\
             \x20   fma.rn.f32 %a{m}, %f2, %f6, %a{m}; fma.rn.f32 %a{m}, %f3, %f7, %a{m};\n"
        );
        for sh in [16u32, 8, 4, 2, 1] {
            let _ = write!(
                m_red,
                "    shfl.sync.bfly.b32 %f0, %a{m}, {sh}, 0x1f, 0xffffffff; add.f32 %a{m}, %a{m}, %f0;\n"
            );
        }
        let _ = write!(
            m_red,
            "    @%p4 mul.f32 %a{m}, %a{m}, %f9; @%p4 st.global.f32 [%rd9], %a{m}; add.u64 %rd9, %rd9, %rd11;\n"
        );
    }
    let _ = write!(
        out,
        ".visible .entry dsv41_q8_gemm_4row_splitk_f32(\n\
         \x20   .param .u64 p_w,\n\
         \x20   .param .u64 p_s,\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_y,\n\
         \x20   .param .u32 p_rows,\n\
         \x20   .param .u32 p_cols,\n\
         \x20   .param .u32 p_batch_m\n\
         )\n\
         {{\n\
         \x20   .shared .align 16 .f32 s_x[1024];\n\
         \x20   .reg .pred %p<6>;\n\
         \x20   .reg .s32 %s<4>;\n\
         \x20   .reg .u32 %r<20>;\n\
         \x20   .reg .u64 %rd<16>;\n\
         \x20   .reg .f32 %f<12>;\n\
         \x20   .reg .f32 %a<8>;\n\
         \n\
         \x20   ld.param.u64 %rd0, [p_w];\n\
         \x20   ld.param.u64 %rd1, [p_s];\n\
         \x20   ld.param.u64 %rd2, [p_x];\n\
         \x20   ld.param.u64 %rd3, [p_y];\n\
         \x20   ld.param.u32 %r0,  [p_rows];\n\
         \x20   ld.param.u32 %r1,  [p_cols];\n\
         \x20   ld.param.u32 %r2,  [p_batch_m];\n\
         \n\
         \x20   mov.u32 %r4, %tid.x;\n\
         \x20   shr.u32 %r5, %r4, 5;           // warp 0..3\n\
         \x20   and.b32 %r6, %r4, 31;          // lane 0..31\n\
         \x20   mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 2; add.u32 %r3, %r3, %r5; // row\n\
         \x20   setp.ge.u32 %p0, %r3, %r0;\n\
         \x20   @%p0 bra L_Q84R_EX;\n\
         \n\
         \x20   mov.u32 %r11, %ctaid.y;\n\
         \x20   mov.u32 %r12, %nctaid.y;\n\
         \x20   shr.u32 %r13, %r1, 7;          // cols / 128\n\
         \x20   div.u32 %r14, %r13, %r12;\n\
         \x20   shl.b32 %r14, %r14, 7;\n\
         \x20   mul.lo.u32 %r7, %r11, %r14;    // k_start\n\
         \x20   add.u32 %r15, %r11, 1;\n\
         \x20   setp.eq.u32 %p3, %r15, %r12;\n\
         \x20   add.u32 %r9, %r7, %r14;\n\
         \x20   selp.u32 %r9, %r1, %r9, %p3;   // k_end\n\
         \n\
         \x20   mul.wide.u32 %rd4, %r3, %r1; add.u64 %rd4, %rd0, %rd4; // w_row\n\
         \x20   cvt.u64.u32 %rd10, %r1; shl.b64 %rd10, %rd10, 2;       // x_stride\n\
         \x20   cvt.u64.u32 %rd11, %r0; shl.b64 %rd11, %rd11, 2;       // y_stride\n\
         \n\
         \x20   // s_x store ptr for tid (0..127), s_x v4 read ptr for lane*16\n\
         \x20   mov.u64 %rd7, s_x; cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2; add.u64 %rd7, %rd7, %rd12;\n\
         \x20   mov.u64 %rd8, s_x; cvt.u64.u32 %rd12, %r6; shl.b64 %rd12, %rd12, 4; add.u64 %rd8, %rd8, %rd12;\n\
         \n\
         \x20   mov.f32 %a0, 0.0; mov.f32 %a1, 0.0; mov.f32 %a2, 0.0; mov.f32 %a3, 0.0;\n\
         \x20   mov.f32 %a4, 0.0; mov.f32 %a5, 0.0; mov.f32 %a6, 0.0; mov.f32 %a7, 0.0;\n\
         \x20   mov.u32 %r8, %r7;\n\
         \x20   shl.b32 %r17, %r6, 2;          // lane * 4\n\
         L_Q84R_LOOP:\n\
         \x20   setp.ge.u32 %p1, %r8, %r9;\n\
         \x20   @%p1 bra L_Q84R_RED;\n\
         \x20   add.u32 %r18, %r8, %r4;\n\
         \x20   cvt.u64.u32 %rd6, %r18; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n\
         {m_load}L_Q84R_LD_DONE:\n\
         \x20   bar.sync 0;\n\
         \x20   add.u32 %r18, %r8, %r17; cvt.u64.u32 %rd5, %r18; add.u64 %rd5, %rd4, %rd5;\n\
         \x20   ld.global.nc.u32 %r16, [%rd5];\n\
         \x20   bfe.s32 %s0, %r16,  0, 8; cvt.rn.f32.s32 %f0, %s0;\n\
         \x20   bfe.s32 %s1, %r16,  8, 8; cvt.rn.f32.s32 %f1, %s1;\n\
         \x20   bfe.s32 %s2, %r16, 16, 8; cvt.rn.f32.s32 %f2, %s2;\n\
         \x20   bfe.s32 %s3, %r16, 24, 8; cvt.rn.f32.s32 %f3, %s3;\n\
         {m_fma}L_Q84R_FMA_DONE:\n\
         \x20   bar.sync 0;\n\
         \x20   add.u32 %r8, %r8, 128;\n\
         \x20   bra L_Q84R_LOOP;\n\
         \n\
         L_Q84R_RED:\n\
         \x20   setp.eq.u32 %p4, %r6, 0;\n\
         \x20   cvt.u64.u32 %rd12, %r3; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd1, %rd12;\n\
         \x20   @%p4 ld.global.nc.f32 %f9, [%rd12];\n\
         \x20   mul.lo.u32 %r18, %r11, %r2;\n\
         \x20   mad.lo.u32 %r18, %r18, %r0, %r3;\n\
         \x20   cvt.u64.u32 %rd9, %r18; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd3, %rd9;\n\
         {m_red}L_Q84R_EX:\n\
         \x20   ret;\n\
         }}\n\n"
    );
}

fn emit_f16_gemm_8row(out: &mut String) {
    // Zero-barrier, zero-SMEM 8-row-per-CTA (1 warp/row, 256 threads) FP16 GEMM!
    // Built for `engram_wkv` (`25600 x 1536` F16): `x` is 6 KiB (B=1) / 48 KiB (B=8) -> 100% L1/L2 broadcast
    // across all 8 warps with ZERO `bar.sync`, ZERO SMEM, 256 B coalesced FP16 warp bursts, and 0-ULP K1==K8!
    // Requires: rows % 8 == 0, cols % 128 == 0, 1 <= batch_m <= 8.
    // grid = (rows / 8, 1, 1), block = (256, 1, 1).
    let mut m_fma = String::new();
    let mut m_red = String::new();
    for m in 0..8u32 {
        if m > 0 {
            let _ = write!(m_fma, "    setp.le.u32 %p2, %r2, {m}; @%p2 bra L_F168R_FMA_DONE;\n");
            let _ = write!(m_red, "    setp.le.u32 %p2, %r2, {m}; @%p2 bra L_F168R_EX;\n");
        }
        let _ = write!(
            m_fma,
            "    ld.global.nc.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd6];\n\
             \x20   fma.rn.f32 %a{m}, %f0, %f4, %a{m}; fma.rn.f32 %a{m}, %f1, %f5, %a{m};\n\
             \x20   fma.rn.f32 %a{m}, %f2, %f6, %a{m}; fma.rn.f32 %a{m}, %f3, %f7, %a{m};\n\
             \x20   add.u64 %rd6, %rd6, %rd10;\n"
        );
        for sh in [16u32, 8, 4, 2, 1] {
            let _ = write!(
                m_red,
                "    shfl.sync.bfly.b32 %f0, %a{m}, {sh}, 0x1f, 0xffffffff; add.f32 %a{m}, %a{m}, %f0;\n"
            );
        }
        let _ = write!(
            m_red,
            "    @%p4 st.global.f32 [%rd9], %a{m}; add.u64 %rd9, %rd9, %rd11;\n"
        );
    }
    let _ = write!(
        out,
        ".visible .entry dsv41_f16_gemm_8row_f32(\n\
         \x20   .param .u64 p_w_f16,\n\
         \x20   .param .u64 p_x_f32,\n\
         \x20   .param .u64 p_y_f32,\n\
         \x20   .param .u32 p_rows,\n\
         \x20   .param .u32 p_cols,\n\
         \x20   .param .u32 p_batch_m\n\
         )\n\
         {{\n\
         \x20   .reg .pred %p<6>;\n\
         \x20   .reg .u16 %rs<4>;\n\
         \x20   .reg .f16 %h<4>;\n\
         \x20   .reg .u32 %r<22>;\n\
         \x20   .reg .u64 %rd<16>;\n\
         \x20   .reg .f32 %f<10>;\n\
         \x20   .reg .f32 %a<8>;\n\
         \n\
         \x20   ld.param.u64 %rd0, [p_w_f16];\n\
         \x20   ld.param.u64 %rd1, [p_x_f32];\n\
         \x20   ld.param.u64 %rd2, [p_y_f32];\n\
         \x20   ld.param.u32 %r0,  [p_rows];\n\
         \x20   ld.param.u32 %r1,  [p_cols];\n\
         \x20   ld.param.u32 %r2,  [p_batch_m];\n\
         \n\
         \x20   mov.u32 %r4, %tid.x;\n\
         \x20   shr.u32 %r5, %r4, 5;           // warp 0..7\n\
         \x20   and.b32 %r6, %r4, 31;          // lane 0..31\n\
         \x20   mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 3; add.u32 %r3, %r3, %r5; // row\n\
         \x20   setp.ge.u32 %p0, %r3, %r0;\n\
         \x20   @%p0 bra L_F168R_EX;\n\
         \n\
         \x20   mul.wide.u32 %rd4, %r3, %r1; shl.b64 %rd4, %rd4, 1; add.u64 %rd4, %rd0, %rd4; // w_row\n\
         \x20   cvt.u64.u32 %rd10, %r1; shl.b64 %rd10, %rd10, 2;       // x_stride\n\
         \x20   cvt.u64.u32 %rd11, %r0; shl.b64 %rd11, %rd11, 2;       // y_stride\n\
         \x20   shl.b32 %r17, %r6, 2;                                  // lane * 4\n\
         \x20   cvt.u64.u32 %rd13, %r17; shl.b64 %rd14, %rd13, 1; add.u64 %rd5, %rd4, %rd14; // w_ptr\n\
         \x20   shl.b64 %rd14, %rd13, 2; add.u64 %rd7, %rd1, %rd14;    // x0_ptr\n\
         \n\
         \x20   mov.f32 %a0, 0.0; mov.f32 %a1, 0.0; mov.f32 %a2, 0.0; mov.f32 %a3, 0.0;\n\
         \x20   mov.f32 %a4, 0.0; mov.f32 %a5, 0.0; mov.f32 %a6, 0.0; mov.f32 %a7, 0.0;\n\
         \x20   mov.u32 %r8, 0;\n\
         L_F168R_LOOP:\n\
         \x20   setp.ge.u32 %p1, %r8, %r1;\n\
         \x20   @%p1 bra L_F168R_RED;\n\
         \x20   ld.global.nc.L2::256B.v2.u32 {{%r11, %r12}}, [%rd5];\n\
         \x20   cvt.u16.u32 %rs0, %r11; mov.b16 %h0, %rs0; cvt.f32.f16 %f0, %h0;\n\
         \x20   shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs1, %r13; mov.b16 %h1, %rs1; cvt.f32.f16 %f1, %h1;\n\
         \x20   cvt.u16.u32 %rs2, %r12; mov.b16 %h2, %rs2; cvt.f32.f16 %f2, %h2;\n\
         \x20   shr.u32 %r14, %r12, 16; cvt.u16.u32 %rs3, %r14; mov.b16 %h3, %rs3; cvt.f32.f16 %f3, %h3;\n\
         \x20   mov.u64 %rd6, %rd7;\n\
         {m_fma}L_F168R_FMA_DONE:\n\
         \x20   add.u64 %rd5, %rd5, 256;\n\
         \x20   add.u64 %rd7, %rd7, 512;\n\
         \x20   add.u32 %r8, %r8, 128;\n\
         \x20   bra L_F168R_LOOP;\n\
         \n\
         L_F168R_RED:\n\
         \x20   setp.eq.u32 %p4, %r6, 0;\n\
         \x20   cvt.u64.u32 %rd9, %r3; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;\n\
         {m_red}L_F168R_EX:\n\
         \x20   ret;\n\
         }}\n\n"
    );
}

fn emit_reduce_splitk_dual(out: &mut String) {
    out.push_str(
        ".visible .entry dsv41_reduce_splitk_dual_f32(\n\
         \x20   .param .u64 p_buf0,\n\
         \x20   .param .u64 p_buf1,\n\
         \x20   .param .u32 p_n0,\n\
         \x20   .param .u32 p_n1,\n\
         \x20   .param .u32 p_split_k\n\
         )\n\
         {\n\
         \x20   .reg .pred %p<2>;\n\
         \x20   .reg .u32 %r<8>;\n\
         \x20   .reg .u64 %rd<7>;\n\
         \x20   .reg .f32 %f<8>;\n\
         \x20   mov.u32 %r5, %ctaid.y;\n\
         \x20   setp.eq.u32 %p0, %r5, 0;\n\
         \x20   ld.param.u64 %rd5, [p_buf0]; ld.param.u64 %rd6, [p_buf1]; selp.u64 %rd0, %rd5, %rd6, %p0;\n\
         \x20   ld.param.u32 %r6,  [p_n0];   ld.param.u32 %r7,  [p_n1];   selp.u32 %r0,  %r6,  %r7,  %p0;\n\
         \x20   ld.param.u32 %r1,  [p_split_k];\n\
         \x20   mov.u32 %r2, %ctaid.x;\n\
         \x20   mov.u32 %r3, %tid.x;\n\
         \x20   mad.lo.u32 %r2, %r2, 256, %r3;\n\
         \x20   shl.b32 %r2, %r2, 2;\n\
         \x20   setp.ge.u32 %p0, %r2, %r0;\n\
         \x20   @%p0 bra L_RSKD_EX;\n\
         \x20   cvt.u64.u32 %rd1, %r2; shl.b64 %rd1, %rd1, 2;\n\
         \x20   add.u64 %rd2, %rd0, %rd1;\n\
         \x20   cvt.u64.u32 %rd3, %r0; shl.b64 %rd3, %rd3, 2;\n\
         \x20   ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd2];\n\
         \x20   mov.u32 %r4, 1;\n\
         \x20   add.u64 %rd4, %rd2, %rd3;\n\
         L_RSKD_LOOP:\n\
         \x20   setp.ge.u32 %p0, %r4, %r1;\n\
         \x20   @%p0 bra L_RSKD_DONE;\n\
         \x20   ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd4];\n\
         \x20   add.f32 %f0, %f0, %f4;\n\
         \x20   add.f32 %f1, %f1, %f5;\n\
         \x20   add.f32 %f2, %f2, %f6;\n\
         \x20   add.f32 %f3, %f3, %f7;\n\
         \x20   add.u64 %rd4, %rd4, %rd3;\n\
         \x20   add.u32 %r4, %r4, 1;\n\
         \x20   bra L_RSKD_LOOP;\n\
         L_RSKD_DONE:\n\
         \x20   st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};\n\
         L_RSKD_EX:\n\
         \x20   ret;\n\
         }\n\n",
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ptx_dsv41_gemm_builds_cleanly() {
        let ptx = build_ptx();
        assert!(ptx.is_ascii(), "PTX must be strictly ASCII");
        for name in [
            "dsv41_f32_to_f16_2d",
            "dsv41_f16_gemm_tc_128x64_2s_f32",
            "dsv41_f16_gemm_tc_128x64_2s_grouped_f32",
            "dsv41_rope_tail_strided_f32",
            "dsv41_mqa_sparse_attn_tc_32h_f32",
            "dsv41_q8_gemm_splitk_f32",
            "dsv41_q8_gemm_4row_splitk_f32",
            "dsv41_f16_gemm_8row_f32",
            "dsv41_q8_dual_gemm_k8_f32",
            "dsv41_q8_triple_gemm_k8_f32",
            "dsv41_reduce_splitk_dual_f32",
        ] {
            assert!(ptx.contains(name), "missing PTX entry {name}");
        }
    }
}
