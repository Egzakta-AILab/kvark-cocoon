//! Cycle 3 r73 portable PTX module (`ptx_sm120_fast16.rs`, `.version 8.0 .target sm_80`).
//!
//! Runs across Ampere (`sm_86`), Ada (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_120`/`sm_121`)
//! without modifying any frozen PTX module.
//!
//! Kernels:
//! 1. `dflash2_extra_vocab_fp8_f32`: computes exact FP8 block-128 `lm_head` logits for up to
//!    `1,024` dynamic context/special token IDs `>= prefix_n` (`d_extra_ids`), writing `-1e6f` for
//!    unused sentinel slots (`0xFFFFFFFF`).
//! 2. `dflash2_extra_vocab_nvfp4_f32`: exact NVFP4 group-16 equivalent for dynamic extra vocab rows.
//! 3. `dflash2_extra_vocab_bf16_f32`: exact BF16 equivalent for dynamic extra vocab rows.
//! 4. `dflash2_topk16_merge_extra_f32`: merges the top-`k` (`k <= 16`) extra-vocab logits into the
//!    sorted `(d_out_vals, d_out_ids)` top-`k` produced over `[0 .. prefix_n)`, preserving exact
//!    descending-value / ascending-id tiebreak order and 100% CUDA Graph capturability.

/// Exact LF-normalized source bytes for canonical `ptx_module_hashes` tracking (Rule 5).
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_fast16.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

/// Emit portable E4M3fn unsigned byte `u32` (low 8 bits in `breg`) -> `f32` in `freg`.
/// Exact IEEE-754 E4M3fn (bias=7, normals + subnormals; 0x7F/0xFF -> 0.0 for safe finite guard).
fn emit_e4m3_byte_to_f32(p: &mut String, breg: &str, freg: &str, tag: &str) {
    // Extract sign, exp (4 bits), mant (3 bits)
    // Uses scratch regs %te_s, %te_e, %te_m, %te_b, %te_p0, %te_p1
    p.push_str(&format!(
        "    and.b32 %te_s, {breg}, 128;\n\
         \tshr.u32 %te_e, {breg}, 3;\n\
         \tand.b32 %te_e, %te_e, 15;\n\
         \tand.b32 %te_m, {breg}, 7;\n\
         \tsetp.eq.u32 %te_p0, %te_e, 0;\n\
         \t@%te_p0 bra L_E4M3_SUB_{tag};\n\
         \tsetp.eq.u32 %te_p1, %te_e, 15;\n\
         \t@!%te_p1 bra L_E4M3_NRM_{tag};\n\
         \tsetp.eq.u32 %te_p1, %te_m, 7;\n\
         \t@%te_p1 mov.f32 {freg}, 0F00000000;\n\
         \t@%te_p1 bra L_E4M3_END_{tag};\n\
         L_E4M3_NRM_{tag}:\n\
         \tadd.u32 %te_e, %te_e, 120;\n\
         \tshl.b32 %te_s, %te_s, 24;\n\
         \tshl.b32 %te_e, %te_e, 23;\n\
         \tshl.b32 %te_m, %te_m, 20;\n\
         \tor.b32 %te_b, %te_s, %te_e;\n\
         \tor.b32 %te_b, %te_b, %te_m;\n\
         \tmov.b32 {freg}, %te_b;\n\
         \tbra L_E4M3_END_{tag};\n\
         L_E4M3_SUB_{tag}:\n\
         \tcvt.rn.f32.u32 {freg}, %te_m;\n\
         \tmul.f32 {freg}, {freg}, 0F3b000000;\n\
         \tsetp.ne.u32 %te_p1, %te_s, 0;\n\
         \t@%te_p1 neg.f32 {freg}, {freg};\n\
         L_E4M3_END_{tag}:\n"
    ));
}

/// Emit exact E2M1 nibble (low 4 bits in `nreg`) -> `f32` in `freg`.
/// Matches E2M1 table: 0, 0.5, 1, 1.5, 2, 3, 4, 6 (and negated for sign bit 8).
fn emit_e2m1_nib_to_f32(p: &mut String, nreg: &str, freg: &str) {
    // Branchless exact E2M1 via bit math:
    //   mag = n & 7
    //   exp = mag >> 1 (0..3), mant = mag & 1
    //   if exp == 0: val = 0.5 * mant  (0.0 or 0.5)
    //   if exp >= 1: f32_bits = ((exp + 126) << 23) | (mant << 22)
    //   then OR sign << 31
    p.push_str(&format!(
        "    and.b32 %tn_m, {nreg}, 1;\n\
         \tshr.u32 %tn_e, {nreg}, 1;\n\
         \tand.b32 %tn_e, %tn_e, 3;\n\
         \tand.b32 %tn_s, {nreg}, 8;\n\
         \tshl.b32 %tn_s, %tn_s, 28;\n\
         \tsetp.eq.u32 %tn_p0, %tn_e, 0;\n\
         \tsetp.ne.u32 %tn_p1, %tn_m, 0;\n\
         \tadd.u32 %tn_e, %tn_e, 126;\n\
         \tshl.b32 %tn_e, %tn_e, 23;\n\
         \tshl.b32 %tn_b, %tn_m, 22;\n\
         \tor.b32 %tn_b, %tn_e, %tn_b;\n\
         \tselp.u32 %tn_sub, 1056964608, 0, %tn_p1;\n\
         \tselp.u32 %tn_b, %tn_sub, %tn_b, %tn_p0;\n\
         \tor.b32 %tn_b, %tn_b, %tn_s;\n\
         \tmov.b32 {freg}, %tn_b;\n"
    ));
}

/// Build the complete portable `.version 8.0 .target sm_80` PTX module for `ptx_sm120_fast16`.
pub fn build_fast16_ptx() -> String {
    let mut p = String::with_capacity(24 * 1024);
    p.push_str(".version 8.0\n.target sm_80\n.address_size 64\n\n");

    // -------------------------------------------------------------------------
    // Kernel 1: dflash2_extra_vocab_fp8_f32
    // Grid: (ceil(n_extra / 4), s_rows), Block: 128 (4 warps, 1 extra row / warp)
    // -------------------------------------------------------------------------
    p.push_str(
        ".visible .entry dflash2_extra_vocab_fp8_f32(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_w,\n\
         \t.param .u64 p_s,\n\
         \t.param .u64 p_ids,\n\
         \t.param .u64 p_out,\n\
         \t.param .u32 p_srows,\n\
         \t.param .u32 p_nextra,\n\
         \t.param .u32 p_k,\n\
         \t.param .u32 p_vocab\n\
         ) {\n\
         \t.reg .pred %p<6>, %te_p<2>;\n\
         \t.reg .b32 %r<24>, %te_s, %te_e, %te_m, %te_b;\n\
         \t.reg .b64 %rd<14>;\n\
         \t.reg .f32 %f<16>;\n\
         \tld.param.u64 %rd0, [p_x];\n\
         \tld.param.u64 %rd1, [p_w];\n\
         \tld.param.u64 %rd2, [p_s];\n\
         \tld.param.u64 %rd3, [p_ids];\n\
         \tld.param.u64 %rd4, [p_out];\n\
         \tld.param.u32 %r0, [p_srows];\n\
         \tld.param.u32 %r1, [p_nextra];\n\
         \tld.param.u32 %r2, [p_k];\n\
         \tld.param.u32 %r3, [p_vocab];\n\
         \tmov.u32 %r4, %tid.x;\n\
         \tshr.u32 %r5, %r4, 5;\n\
         \tand.b32 %r6, %r4, 31;\n\
         \tmov.u32 %r7, %ctaid.x;\n\
         \tshl.b32 %r7, %r7, 2;\n\
         \tadd.u32 %r7, %r7, %r5;\n\
         \tmov.u32 %r8, %ctaid.y;\n\
         \tsetp.ge.u32 %p0, %r7, %r1;\n\
         \t@%p0 bra L_FP8_EXIT;\n\
         \tsetp.ge.u32 %p0, %r8, %r0;\n\
         \t@%p0 bra L_FP8_EXIT;\n\
         \tmul.wide.u32 %rd5, %r7, 4;\n\
         \tadd.u64 %rd5, %rd3, %rd5;\n\
         \tld.global.nc.u32 %r9, [%rd5];\n\
         \t// Output offset: (row * n_extra + j) * 4\n\
         \tmul.lo.u32 %r10, %r8, %r1;\n\
         \tadd.u32 %r10, %r10, %r7;\n\
         \tmul.wide.u32 %rd12, %r10, 4;\n\
         \tadd.u64 %rd12, %rd4, %rd12;\n\
         \tsetp.ge.u32 %p1, %r9, %r3;\n\
         \t@!%p1 bra L_FP8_VALID;\n\
         \tsetp.eq.u32 %p2, %r6, 0;\n\
         \tmov.f32 %f0, 0Fc9742400;\n\
         \t@%p2 st.global.f32 [%rd12], %f0;\n\
         \tbra L_FP8_EXIT;\n\
         L_FP8_VALID:\n\
         \t// Base pointers for x[row, 0], w[tid, 0], s[(tid>>7)*(k>>7)]\n\
         \tmul.wide.u32 %rd6, %r8, %r2;\n\
         \tshl.b64 %rd6, %rd6, 2;\n\
         \tadd.u64 %rd6, %rd0, %rd6;\n\
         \tmul.wide.u32 %rd7, %r9, %r2;\n\
         \tadd.u64 %rd7, %rd1, %rd7;\n\
         \tshr.u32 %r11, %r2, 7;\n\
         \tshr.u32 %r12, %r9, 7;\n\
         \tmul.wide.u32 %rd8, %r12, %r11;\n\
         \tshl.b64 %rd8, %rd8, 2;\n\
         \tadd.u64 %rd8, %rd2, %rd8;\n\
         \tshl.b32 %r13, %r6, 2;\n\
         \tcvt.u64.u32 %rd9, %r13;\n\
         \tshl.b64 %rd10, %rd9, 2;\n\
         \tadd.u64 %rd6, %rd6, %rd10;\n\
         \tadd.u64 %rd7, %rd7, %rd9;\n\
         \tmov.f32 %f0, 0F00000000;\n\
         \tmov.u32 %r14, 0;\n\
         L_FP8_LOOP:\n\
         \tsetp.ge.u32 %p3, %r14, %r11;\n\
         \t@%p3 bra L_FP8_RED;\n\
         \tld.global.nc.f32 %f1, [%rd8];\n\
         \tld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd6];\n\
         \tld.global.nc.u32 %r15, [%rd7];\n\
         \tand.b32 %r16, %r15, 255;\n",
    );
    emit_e4m3_byte_to_f32(&mut p, "%r16", "%f6", "k1b0");
    p.push_str("\tshr.u32 %r16, %r15, 8;\n\tand.b32 %r16, %r16, 255;\n");
    emit_e4m3_byte_to_f32(&mut p, "%r16", "%f7", "k1b1");
    p.push_str("\tshr.u32 %r16, %r15, 16;\n\tand.b32 %r16, %r16, 255;\n");
    emit_e4m3_byte_to_f32(&mut p, "%r16", "%f8", "k1b2");
    p.push_str("\tshr.u32 %r16, %r15, 24;\n");
    emit_e4m3_byte_to_f32(&mut p, "%r16", "%f9", "k1b3");
    p.push_str(
        "\tmul.f32 %f10, %f2, %f6;\n\
         \tfma.rn.f32 %f10, %f3, %f7, %f10;\n\
         \tfma.rn.f32 %f10, %f4, %f8, %f10;\n\
         \tfma.rn.f32 %f10, %f5, %f9, %f10;\n\
         \tfma.rn.f32 %f0, %f10, %f1, %f0;\n\
         \tadd.u64 %rd6, %rd6, 512;\n\
         \tadd.u64 %rd7, %rd7, 128;\n\
         \tadd.u64 %rd8, %rd8, 4;\n\
         \tadd.u32 %r14, %r14, 1;\n\
         \tbra L_FP8_LOOP;\n\
         L_FP8_RED:\n\
         \tshfl.sync.bfly.b32 %f11, %f0, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f0, %f0, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f0, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f0, %f0, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f0, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f0, %f0, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f0, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f0, %f0, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f0, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f0, %f0, %f11;\n\
         \tsetp.eq.u32 %p4, %r6, 0;\n\
         \t@%p4 st.global.f32 [%rd12], %f0;\n\
         L_FP8_EXIT:\n\
         \tret;\n\
         }\n\n",
    );

    // -------------------------------------------------------------------------
    // Kernel 2: dflash2_extra_vocab_nvfp4_f32
    // Grid: (ceil(n_extra / 4), s_rows), Block: 128 (4 warps, 1 extra row / warp)
    // Each lane processes 1 group of 16 weights per iter (32 lanes = 512 elems/iter).
    // -------------------------------------------------------------------------
    p.push_str(
        ".visible .entry dflash2_extra_vocab_nvfp4_f32(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_w,\n\
         \t.param .u64 p_s,\n\
         \t.param .f32 p_sc2,\n\
         \t.param .u64 p_ids,\n\
         \t.param .u64 p_out,\n\
         \t.param .u32 p_srows,\n\
         \t.param .u32 p_nextra,\n\
         \t.param .u32 p_k,\n\
         \t.param .u32 p_vocab\n\
         ) {\n\
         \t.reg .pred %p<6>, %te_p<2>, %tn_p<2>;\n\
         \t.reg .b32 %r<26>, %te_s, %te_e, %te_m, %te_b, %tn_s, %tn_e, %tn_m, %tn_b, %tn_sub;\n\
         \t.reg .b64 %rd<14>;\n\
         \t.reg .f32 %f<20>;\n\
         \tld.param.u64 %rd0, [p_x];\n\
         \tld.param.u64 %rd1, [p_w];\n\
         \tld.param.u64 %rd2, [p_s];\n\
         \tld.param.f32 %f15, [p_sc2];\n\
         \tld.param.u64 %rd3, [p_ids];\n\
         \tld.param.u64 %rd4, [p_out];\n\
         \tld.param.u32 %r0, [p_srows];\n\
         \tld.param.u32 %r1, [p_nextra];\n\
         \tld.param.u32 %r2, [p_k];\n\
         \tld.param.u32 %r3, [p_vocab];\n\
         \tmov.u32 %r4, %tid.x;\n\
         \tshr.u32 %r5, %r4, 5;\n\
         \tand.b32 %r6, %r4, 31;\n\
         \tmov.u32 %r7, %ctaid.x;\n\
         \tshl.b32 %r7, %r7, 2;\n\
         \tadd.u32 %r7, %r7, %r5;\n\
         \tmov.u32 %r8, %ctaid.y;\n\
         \tsetp.ge.u32 %p0, %r7, %r1;\n\
         \t@%p0 bra L_NV4_EXIT;\n\
         \tsetp.ge.u32 %p0, %r8, %r0;\n\
         \t@%p0 bra L_NV4_EXIT;\n\
         \tmul.wide.u32 %rd5, %r7, 4;\n\
         \tadd.u64 %rd5, %rd3, %rd5;\n\
         \tld.global.nc.u32 %r9, [%rd5];\n\
         \tmul.lo.u32 %r10, %r8, %r1;\n\
         \tadd.u32 %r10, %r10, %r7;\n\
         \tmul.wide.u32 %rd12, %r10, 4;\n\
         \tadd.u64 %rd12, %rd4, %rd12;\n\
         \tsetp.ge.u32 %p1, %r9, %r3;\n\
         \t@!%p1 bra L_NV4_VALID;\n\
         \tsetp.eq.u32 %p2, %r6, 0;\n\
         \tmov.f32 %f0, 0Fc9742400;\n\
         \t@%p2 st.global.f32 [%rd12], %f0;\n\
         \tbra L_NV4_EXIT;\n\
         L_NV4_VALID:\n\
         \tshr.u32 %r11, %r2, 4;\n\
         \tshr.u32 %r12, %r2, 1;\n\
         \tmul.wide.u32 %rd6, %r8, %r2;\n\
         \tshl.b64 %rd6, %rd6, 2;\n\
         \tadd.u64 %rd6, %rd0, %rd6;\n\
         \tmul.wide.u32 %rd7, %r9, %r12;\n\
         \tadd.u64 %rd7, %rd1, %rd7;\n\
         \tmul.wide.u32 %rd8, %r9, %r11;\n\
         \tadd.u64 %rd8, %rd2, %rd8;\n\
         \tmov.f32 %f0, 0F00000000;\n\
         \tmov.u32 %r13, %r6;\n\
         L_NV4_LOOP:\n\
         \tsetp.ge.u32 %p3, %r13, %r11;\n\
         \t@%p3 bra L_NV4_RED;\n\
         \tcvt.u64.u32 %rd9, %r13;\n\
         \tadd.u64 %rd10, %rd8, %rd9;\n\
         \tld.global.nc.u8 %r14, [%rd10];\n",
    );
    emit_e4m3_byte_to_f32(&mut p, "%r14", "%f1", "k2sc");
    p.push_str(
        "\tmul.f32 %f1, %f1, %f15;\n\
         \tshl.b64 %rd10, %rd9, 3;\n\
         \tadd.u64 %rd10, %rd7, %rd10;\n\
         \tld.global.nc.v2.u32 {%r15, %r16}, [%rd10];\n\
         \tshl.b64 %rd11, %rd9, 6;\n\
         \tadd.u64 %rd11, %rd6, %rd11;\n\
         \tmov.f32 %f2, 0F00000000;\n",
    );
    // Unpack 16 nibbles (4 groups of 4: low/high nibbles of 8 bytes in %r15, %r16)
    for half in 0..2 {
        let wreg = if half == 0 { "%r15" } else { "%r16" };
        for sub in 0..2 {
            let xoff = (half * 8 + sub * 4) * 4;
            p.push_str(&format!("\tld.global.nc.v4.f32 {{%f3, %f4, %f5, %f6}}, [%rd11+{xoff}];\n"));
            let base_sh = sub * 16;
            for q in 0..4 {
                let sh = base_sh + q * 4;
                if sh == 0 {
                    p.push_str(&format!("\tand.b32 %r17, {wreg}, 15;\n"));
                } else {
                    p.push_str(&format!("\tshr.u32 %r17, {wreg}, {sh};\n\tand.b32 %r17, %r17, 15;\n"));
                }
                emit_e2m1_nib_to_f32(&mut p, "%r17", "%f7");
                let xreg = format!("%f{}", 3 + q);
                p.push_str(&format!("\tfma.rn.f32 %f2, %f7, {xreg}, %f2;\n"));
            }
        }
    }
    p.push_str(
        "\tfma.rn.f32 %f0, %f2, %f1, %f0;\n\
         \tadd.u32 %r13, %r13, 32;\n\
         \tbra L_NV4_LOOP;\n\
         L_NV4_RED:\n\
         \tshfl.sync.bfly.b32 %f11, %f0, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f0, %f0, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f0, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f0, %f0, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f0, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f0, %f0, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f0, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f0, %f0, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f0, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f0, %f0, %f11;\n\
         \tsetp.eq.u32 %p4, %r6, 0;\n\
         \t@%p4 st.global.f32 [%rd12], %f0;\n\
         L_NV4_EXIT:\n\
         \tret;\n\
         }\n\n",
    );

    // -------------------------------------------------------------------------
    // Kernel 3: dflash2_extra_vocab_bf16_f32
    // Grid: (ceil(n_extra / 4), s_rows), Block: 128 (4 warps, 1 extra row / warp)
    // -------------------------------------------------------------------------
    p.push_str(
        ".visible .entry dflash2_extra_vocab_bf16_f32(\n\
         \t.param .u64 p_x,\n\
         \t.param .u64 p_w,\n\
         \t.param .u64 p_ids,\n\
         \t.param .u64 p_out,\n\
         \t.param .u32 p_srows,\n\
         \t.param .u32 p_nextra,\n\
         \t.param .u32 p_k,\n\
         \t.param .u32 p_vocab\n\
         ) {\n\
         \t.reg .pred %p<6>;\n\
         \t.reg .b32 %r<22>;\n\
         \t.reg .b64 %rd<14>;\n\
         \t.reg .f32 %f<12>;\n\
         \tld.param.u64 %rd0, [p_x];\n\
         \tld.param.u64 %rd1, [p_w];\n\
         \tld.param.u64 %rd3, [p_ids];\n\
         \tld.param.u64 %rd4, [p_out];\n\
         \tld.param.u32 %r0, [p_srows];\n\
         \tld.param.u32 %r1, [p_nextra];\n\
         \tld.param.u32 %r2, [p_k];\n\
         \tld.param.u32 %r3, [p_vocab];\n\
         \tmov.u32 %r4, %tid.x;\n\
         \tshr.u32 %r5, %r4, 5;\n\
         \tand.b32 %r6, %r4, 31;\n\
         \tmov.u32 %r7, %ctaid.x;\n\
         \tshl.b32 %r7, %r7, 2;\n\
         \tadd.u32 %r7, %r7, %r5;\n\
         \tmov.u32 %r8, %ctaid.y;\n\
         \tsetp.ge.u32 %p0, %r7, %r1;\n\
         \t@%p0 bra L_BF_EXIT;\n\
         \tsetp.ge.u32 %p0, %r8, %r0;\n\
         \t@%p0 bra L_BF_EXIT;\n\
         \tmul.wide.u32 %rd5, %r7, 4;\n\
         \tadd.u64 %rd5, %rd3, %rd5;\n\
         \tld.global.nc.u32 %r9, [%rd5];\n\
         \tmul.lo.u32 %r10, %r8, %r1;\n\
         \tadd.u32 %r10, %r10, %r7;\n\
         \tmul.wide.u32 %rd12, %r10, 4;\n\
         \tadd.u64 %rd12, %rd4, %rd12;\n\
         \tsetp.ge.u32 %p1, %r9, %r3;\n\
         \t@!%p1 bra L_BF_VALID;\n\
         \tsetp.eq.u32 %p2, %r6, 0;\n\
         \tmov.f32 %f0, 0Fc9742400;\n\
         \t@%p2 st.global.f32 [%rd12], %f0;\n\
         \tbra L_BF_EXIT;\n\
         L_BF_VALID:\n\
         \tmul.wide.u32 %rd6, %r8, %r2;\n\
         \tshl.b64 %rd6, %rd6, 2;\n\
         \tadd.u64 %rd6, %rd0, %rd6;\n\
         \tmul.wide.u32 %rd7, %r9, %r2;\n\
         \tshl.b64 %rd7, %rd7, 1;\n\
         \tadd.u64 %rd7, %rd1, %rd7;\n\
         \tshl.b32 %r11, %r6, 2;\n\
         \tmov.f32 %f0, 0F00000000;\n\
         L_BF_LOOP:\n\
         \tsetp.ge.u32 %p3, %r11, %r2;\n\
         \t@%p3 bra L_BF_RED;\n\
         \tcvt.u64.u32 %rd8, %r11;\n\
         \tshl.b64 %rd9, %rd8, 2;\n\
         \tadd.u64 %rd9, %rd6, %rd9;\n\
         \tshl.b64 %rd10, %rd8, 1;\n\
         \tadd.u64 %rd10, %rd7, %rd10;\n\
         \tld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd9];\n\
         \tld.global.nc.v2.u32 {%r12, %r13}, [%rd10];\n\
         \tshl.b32 %r14, %r12, 16;\n\
         \tmov.b32 %f6, %r14;\n\
         \tand.b32 %r14, %r12, 0xffff0000;\n\
         \tmov.b32 %f7, %r14;\n\
         \tshl.b32 %r14, %r13, 16;\n\
         \tmov.b32 %f8, %r14;\n\
         \tand.b32 %r14, %r13, 0xffff0000;\n\
         \tmov.b32 %f9, %r14;\n\
         \tfma.rn.f32 %f0, %f2, %f6, %f0;\n\
         \tfma.rn.f32 %f0, %f3, %f7, %f0;\n\
         \tfma.rn.f32 %f0, %f4, %f8, %f0;\n\
         \tfma.rn.f32 %f0, %f5, %f9, %f0;\n\
         \tadd.u32 %r11, %r11, 128;\n\
         \tbra L_BF_LOOP;\n\
         L_BF_RED:\n\
         \tshfl.sync.bfly.b32 %f11, %f0, 16, 31, 0xffffffff;\n\
         \tadd.f32 %f0, %f0, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f0, 8, 31, 0xffffffff;\n\
         \tadd.f32 %f0, %f0, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f0, 4, 31, 0xffffffff;\n\
         \tadd.f32 %f0, %f0, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f0, 2, 31, 0xffffffff;\n\
         \tadd.f32 %f0, %f0, %f11;\n\
         \tshfl.sync.bfly.b32 %f11, %f0, 1, 31, 0xffffffff;\n\
         \tadd.f32 %f0, %f0, %f11;\n\
         \tsetp.eq.u32 %p4, %r6, 0;\n\
         \t@%p4 st.global.f32 [%rd12], %f0;\n\
         L_BF_EXIT:\n\
         \tret;\n\
         }\n\n",
    );

    // -------------------------------------------------------------------------
    // Kernel 4: dflash2_topk16_merge_extra_f32
    // Grid: (s_rows, 1), Block: 128. n_extra <= 1024, k <= 16.
    // Merges extra logits into existing sorted descending (d_out_vals, d_out_ids).
    // -------------------------------------------------------------------------
    p.push_str(
        ".visible .entry dflash2_topk16_merge_extra_f32(\n\
         \t.param .u64 p_ev,\n\
         \t.param .u64 p_eid,\n\
         \t.param .u64 p_ov,\n\
         \t.param .u64 p_oid,\n\
         \t.param .u32 p_nextra,\n\
         \t.param .u32 p_k\n\
         ) {\n\
         \t.shared .align 4 .f32 s_ev[1024];\n\
         \t.shared .align 4 .u32 s_ei[1024];\n\
         \t.shared .align 4 .f32 s_rv[128];\n\
         \t.shared .align 4 .u32 s_rj[128];\n\
         \t.shared .align 4 .u32 s_rt[128];\n\
         \t.shared .align 4 .f32 s_ov[16];\n\
         \t.shared .align 4 .u32 s_oi[16];\n\
         \t.reg .pred %p<10>;\n\
         \t.reg .b32 %r<26>;\n\
         \t.reg .b64 %rd<22>;\n\
         \t.reg .f32 %f<10>;\n\
         \tld.param.u64 %rd0, [p_ev];\n\
         \tld.param.u64 %rd1, [p_eid];\n\
         \tld.param.u64 %rd2, [p_ov];\n\
         \tld.param.u64 %rd3, [p_oid];\n\
         \tld.param.u32 %r0, [p_nextra];\n\
         \tld.param.u32 %r1, [p_k];\n\
         \tmov.u32 %r2, %tid.x;\n\
         \tmov.u32 %r3, %ctaid.x;\n\
         \tmov.u64 %rd10, s_ev;\n\
         \tmov.u64 %rd11, s_ei;\n\
         \tmov.u64 %rd12, s_rv;\n\
         \tmov.u64 %rd13, s_rj;\n\
         \tmov.u64 %rd14, s_ov;\n\
         \tmov.u64 %rd15, s_oi;\n\
         \tmov.u64 %rd20, s_rt;\n\
         \t// Row bases\n\
         \tmul.lo.u32 %r4, %r3, %r0;\n\
         \tmul.wide.u32 %rd4, %r4, 4;\n\
         \tadd.u64 %rd0, %rd0, %rd4;\n\
         \tmul.lo.u32 %r5, %r3, %r1;\n\
         \tmul.wide.u32 %rd5, %r5, 4;\n\
         \tadd.u64 %rd2, %rd2, %rd5;\n\
         \tadd.u64 %rd3, %rd3, %rd5;\n\
         \t// Load existing top-k\n\
         \tsetp.lt.u32 %p0, %r2, %r1;\n\
         \t@!%p0 bra L_M_LDEV;\n\
         \tmul.wide.u32 %rd6, %r2, 4;\n\
         \tadd.u64 %rd7, %rd2, %rd6;\n\
         \tld.global.f32 %f0, [%rd7];\n\
         \tadd.u64 %rd7, %rd3, %rd6;\n\
         \tld.global.u32 %r6, [%rd7];\n\
         \tadd.u64 %rd16, %rd14, %rd6;\n\
         \tst.shared.f32 [%rd16], %f0;\n\
         \tadd.u64 %rd16, %rd15, %rd6;\n\
         \tst.shared.u32 [%rd16], %r6;\n\
         L_M_LDEV:\n\
         \t// Load extra logits & ids into shared memory (clamp n_extra <= 1024)\n\
         \tmin.u32 %r0, %r0, 1024;\n\
         \tmov.u32 %r8, %r2;\n\
         L_M_LDEV_LOOP:\n\
         \tsetp.ge.u32 %p1, %r8, %r0;\n\
         \t@%p1 bra L_M_LDEV_DONE;\n\
         \tmul.wide.u32 %rd6, %r8, 4;\n\
         \tadd.u64 %rd7, %rd0, %rd6;\n\
         \tld.global.nc.f32 %f0, [%rd7];\n\
         \tadd.u64 %rd7, %rd1, %rd6;\n\
         \tld.global.nc.u32 %r6, [%rd7];\n\
         \tsetp.eq.u32 %p2, %r6, 0xffffffff;\n\
         \t@%p2 mov.f32 %f0, 0Fff800000;\n\
         \tadd.u64 %rd16, %rd10, %rd6;\n\
         \tst.shared.f32 [%rd16], %f0;\n\
         \tadd.u64 %rd16, %rd11, %rd6;\n\
         \tst.shared.u32 [%rd16], %r6;\n\
         \tadd.u32 %r8, %r8, 128;\n\
         \tbra L_M_LDEV_LOOP;\n\
         L_M_LDEV_DONE:\n\
         \tbar.sync 0;\n\
         \t// k passes: extract global max from s_ev and insert into sorted s_ov/s_oi\n\
         \tmov.u32 %r9, 0;\n\
         L_M_PASS:\n\
         \tsetp.ge.u32 %p1, %r9, %r1;\n\
         \t@%p1 bra L_M_STORE;\n\
         \tmov.f32 %f1, 0Fff800000;\n\
         \tmov.u32 %r10, 0xffffffff;\n\
         \tmov.u32 %r22, 0xffffffff;\n\
         \tmov.u32 %r8, %r2;\n\
         L_M_SCAN:\n\
         \tsetp.ge.u32 %p2, %r8, %r0;\n\
         \t@%p2 bra L_M_SCAN_DONE;\n\
         \tmul.wide.u32 %rd6, %r8, 4;\n\
         \tadd.u64 %rd16, %rd10, %rd6;\n\
         \tld.shared.f32 %f2, [%rd16];\n\
         \tadd.u64 %rd16, %rd11, %rd6;\n\
         \tld.shared.u32 %r23, [%rd16];\n\
         \tsetp.gt.f32 %p3, %f2, %f1;\n\
         \tsetp.eq.f32 %p4, %f2, %f1;\n\
         \tsetp.lt.u32 %p5, %r23, %r22;\n\
         \tand.pred %p4, %p4, %p5;\n\
         \tor.pred %p3, %p3, %p4;\n\
         \t@%p3 mov.f32 %f1, %f2;\n\
         \t@%p3 mov.u32 %r10, %r8;\n\
         \t@%p3 mov.u32 %r22, %r23;\n\
         \tadd.u32 %r8, %r8, 128;\n\
         \tbra L_M_SCAN;\n\
         L_M_SCAN_DONE:\n\
         \tmul.wide.u32 %rd8, %r2, 4;\n\
         \tadd.u64 %rd16, %rd12, %rd8;\n\
         \tst.shared.f32 [%rd16], %f1;\n\
         \tadd.u64 %rd16, %rd13, %rd8;\n\
         \tst.shared.u32 [%rd16], %r10;\n\
         \tadd.u64 %rd16, %rd20, %rd8;\n\
         \tst.shared.u32 [%rd16], %r22;\n\
         \tbar.sync 0;\n\
         \t// Tree reduce 128 -> 1\n\
         \tmov.u32 %r11, 64;\n\
         L_M_TREE:\n\
         \tsetp.eq.u32 %p2, %r11, 0;\n\
         \t@%p2 bra L_M_INS;\n\
         \tsetp.lt.u32 %p3, %r2, %r11;\n\
         \t@!%p3 bra L_M_TREE_SYNC;\n\
         \tadd.u32 %r12, %r2, %r11;\n\
         \tmul.wide.u32 %rd9, %r12, 4;\n\
         \tadd.u64 %rd16, %rd12, %rd9;\n\
         \tld.shared.f32 %f2, [%rd16];\n\
         \tadd.u64 %rd16, %rd13, %rd9;\n\
         \tld.shared.u32 %r14, [%rd16];\n\
         \tadd.u64 %rd16, %rd20, %rd9;\n\
         \tld.shared.u32 %r24, [%rd16];\n\
         \tsetp.gt.f32 %p4, %f2, %f1;\n\
         \tsetp.eq.f32 %p5, %f2, %f1;\n\
         \tsetp.lt.u32 %p6, %r24, %r22;\n\
         \tand.pred %p5, %p5, %p6;\n\
         \tor.pred %p4, %p4, %p5;\n\
         \t@%p4 mov.f32 %f1, %f2;\n\
         \t@%p4 mov.u32 %r10, %r14;\n\
         \t@%p4 mov.u32 %r22, %r24;\n\
         \tadd.u64 %rd16, %rd12, %rd8;\n\
         \t@%p4 st.shared.f32 [%rd16], %f1;\n\
         \tadd.u64 %rd16, %rd13, %rd8;\n\
         \t@%p4 st.shared.u32 [%rd16], %r10;\n\
         \tadd.u64 %rd16, %rd20, %rd8;\n\
         \t@%p4 st.shared.u32 [%rd16], %r22;\n\
         L_M_TREE_SYNC:\n\
         \tbar.sync 0;\n\
         \tshr.u32 %r11, %r11, 1;\n\
         \tbra L_M_TREE;\n\
         L_M_INS:\n\
         \tsetp.ne.u32 %p2, %r2, 0;\n\
         \t@%p2 bra L_M_NEXT;\n\
         \tsetp.eq.u32 %p3, %r10, 0xffffffff;\n\
         \t@%p3 bra L_M_NEXT;\n\
         \t// Mark extracted extra entry as consumed (-inf)\n\
         \tmul.wide.u32 %rd9, %r10, 4;\n\
         \tadd.u64 %rd16, %rd11, %rd9;\n\
         \tld.shared.u32 %r15, [%rd16];\n\
         \tmov.f32 %f3, 0Fff800000;\n\
         \tadd.u64 %rd16, %rd10, %rd9;\n\
         \tst.shared.f32 [%rd16], %f3;\n\
         \tsetp.eq.u32 %p3, %r15, 0xffffffff;\n\
         \t@%p3 bra L_M_NEXT;\n\
         \t// Compare against s_ov[k-1]\n\
         \tsub.u32 %r16, %r1, 1;\n\
         \tmul.wide.u32 %rd17, %r16, 4;\n\
         \tadd.u64 %rd16, %rd14, %rd17;\n\
         \tld.shared.f32 %f4, [%rd16];\n\
         \tadd.u64 %rd18, %rd15, %rd17;\n\
         \tld.shared.u32 %r18, [%rd18];\n\
         \tsetp.gt.f32 %p4, %f1, %f4;\n\
         \tsetp.eq.f32 %p5, %f1, %f4;\n\
         \tsetp.lt.u32 %p6, %r15, %r18;\n\
         \tand.pred %p5, %p5, %p6;\n\
         \tor.pred %p4, %p4, %p5;\n\
         \t@!%p4 bra L_M_NEXT;\n\
         \t// Insert (%f1, %r15) into sorted descending s_ov/s_oi\n\
         \tst.shared.f32 [%rd16], %f1;\n\
         \tst.shared.u32 [%rd18], %r15;\n\
         \tmov.u32 %r19, %r16;\n\
         L_M_SHIFT:\n\
         \tsetp.eq.u32 %p5, %r19, 0;\n\
         \t@%p5 bra L_M_NEXT;\n\
         \tsub.u32 %r20, %r19, 1;\n\
         \tmul.wide.u32 %rd17, %r20, 4;\n\
         \tmul.wide.u32 %rd19, %r19, 4;\n\
         \tadd.u64 %rd16, %rd14, %rd17;\n\
         \tld.shared.f32 %f5, [%rd16];\n\
         \tadd.u64 %rd18, %rd15, %rd17;\n\
         \tld.shared.u32 %r18, [%rd18];\n\
         \tsetp.gt.f32 %p6, %f1, %f5;\n\
         \tsetp.eq.f32 %p7, %f1, %f5;\n\
         \tsetp.lt.u32 %p8, %r15, %r18;\n\
         \tand.pred %p7, %p7, %p8;\n\
         \tor.pred %p6, %p6, %p7;\n\
         \t@!%p6 bra L_M_NEXT;\n\
         \tadd.u64 %rd21, %rd14, %rd19;\n\
         \tst.shared.f32 [%rd21], %f5;\n\
         \tadd.u64 %rd21, %rd15, %rd19;\n\
         \tst.shared.u32 [%rd21], %r18;\n\
         \tst.shared.f32 [%rd16], %f1;\n\
         \tst.shared.u32 [%rd18], %r15;\n\
         \tmov.u32 %r19, %r20;\n\
         \tbra L_M_SHIFT;\n\
         L_M_NEXT:\n\
         \tbar.sync 0;\n\
         \tadd.u32 %r9, %r9, 1;\n\
         \tbra L_M_PASS;\n\
         L_M_STORE:\n\
         \tsetp.lt.u32 %p0, %r2, %r1;\n\
         \t@!%p0 bra L_M_EXIT;\n\
         \tmul.wide.u32 %rd6, %r2, 4;\n\
         \tadd.u64 %rd16, %rd14, %rd6;\n\
         \tld.shared.f32 %f0, [%rd16];\n\
         \tadd.u64 %rd16, %rd15, %rd6;\n\
         \tld.shared.u32 %r6, [%rd16];\n\
         \tadd.u64 %rd7, %rd2, %rd6;\n\
         \tst.global.f32 [%rd7], %f0;\n\
         \tadd.u64 %rd7, %rd3, %rd6;\n\
         \tst.global.u32 [%rd7], %r6;\n\
         L_M_EXIT:\n\
         \tret;\n\
         }\n",
    );

    p
}

fn emit_quant_e2m1_nib_f16(p: &mut String, val_reg: &str, out_reg: &str) {
    p.push_str(&format!(
        "\tabs.f32 %fa, {val_reg};\n\
         \tsetp.ge.f32 %pq, %fa, 0.25; selp.u32 {out_reg}, 1, 0, %pq;\n\
         \tsetp.ge.f32 %pq, %fa, 0.75; selp.u32 {out_reg}, 2, {out_reg}, %pq;\n\
         \tsetp.ge.f32 %pq, %fa, 1.25; selp.u32 {out_reg}, 3, {out_reg}, %pq;\n\
         \tsetp.ge.f32 %pq, %fa, 1.75; selp.u32 {out_reg}, 4, {out_reg}, %pq;\n\
         \tsetp.ge.f32 %pq, %fa, 2.50; selp.u32 {out_reg}, 5, {out_reg}, %pq;\n\
         \tsetp.ge.f32 %pq, %fa, 3.50; selp.u32 {out_reg}, 6, {out_reg}, %pq;\n\
         \tsetp.ge.f32 %pq, %fa, 5.00; selp.u32 {out_reg}, 7, {out_reg}, %pq;\n\
         \tmov.b32 %rsb, {val_reg}; shr.u32 %rsb, %rsb, 28; and.b32 %rsb, %rsb, 8;\n\
         \tor.b32 {out_reg}, {out_reg}, %rsb;\n"
    ));
}

/// Build Ada/Hopper/Blackwell (`.version 8.1 .target sm_89`) fused prefill kernel module:
/// 5. `sm120_hc_combine_norm_nvfp4_inj_f32`:
///    Replaces `q4_hc_combine_norm_v4_quant_f32` + `sm120_quant_f32_to_nvfp4_g16` (hc.down)
///    + `q4_bf16_gemm_n4_f32` (hc.inject) across all 81 HC blocks in NVFP4 prefill.
///    Grid: (M, 1, 1), Block: 128. H=2048, hc_count=4.
///    - Loads `d_blk[m, 0..2048]` ONCE into registers (4x fewer d_blk HBM reads).
///    - Updates `d_h[m, hc, :]` and writes `d_xn[m, hc, :]` 0-ULP bit-identically to `q4_hc_combine_norm_v4_quant_f32`.
///    - Accumulates `d_hc_inj[m, 0..4]` straight from `xn` in registers when `p_w_inj != 0`.
///    - Writes `d_xq` / `d_xs` NVFP4-g16 straight from `xn` in registers 0-ULP bit-identically to `sm120_quant_f32_to_nvfp4_g16`.
pub fn build_sm120_fast16_prefill_ptx() -> String {
    let mut p = String::with_capacity(32768);
    p.push_str(
        ".version 8.1\n\
         .target sm_89\n\
         .address_size 64\n\n\
         .visible .entry sm120_hc_combine_norm_nvfp4_inj_f32(\n\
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
         \t.shared .align 16 .f32 s_warp[16];\n\
         \t.reg .pred %p<8>, %p_nz, %p_s0, %pq;\n\
         \t.reg .b16 %he0, %hs0, %hs1, %hu_out;\n\
         \t.reg .b32 %hf0;\n\
         \t.reg .u32 %r<24>, %q<4>, %rsb;\n\
         \t.reg .u64 %rd<26>;\n\
         \t.reg .f32 %fh<16>, %fb<16>, %fi<4>, %fw<4>, %f<10>;\n\
         \t.reg .f32 %fmax, %ft, %fa, %fsc, %fsq, %finv, %fzero;\n\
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
         \tand.b32 %r9, %r6, 3;\n\
         \tsetp.eq.u32 %p_s0, %r9, 0;\n\
         \tsetp.ne.u32 %p0, %r2, 0;\n\
         \tsetp.ne.u32 %p1, %r3, 0;\n\
         \tsetp.ne.u64 %p5, %rd7, 0;\n\
         \tsetp.ne.u64 %p6, %rd5, 0;\n\
         \tmov.f32 %fzero, 0.0;\n\
         \tmov.f32 %fi0, 0.0; mov.f32 %fi1, 0.0; mov.f32 %fi2, 0.0; mov.f32 %fi3, 0.0;\n\
         \t// Load d_blk[m, :] ONCE into %fb0..%fb15 if do_combine != 0\n\
         \t@!%p0 bra L_F16HC_NOBLK;\n\
         \tcvt.u64.u32 %rd10, %r5; shl.b64 %rd10, %rd10, 13;\n\
         \tcvt.u64.u32 %rd11, %r6; shl.b64 %rd11, %rd11, 4;\n\
         \tadd.u64 %rd10, %rd10, %rd11; add.u64 %rd10, %rd1, %rd10;\n\
         \tld.global.nc.v4.f32 {%fb0,  %fb1,  %fb2,  %fb3},  [%rd10 +    0];\n\
         \tld.global.nc.v4.f32 {%fb4,  %fb5,  %fb6,  %fb7},  [%rd10 + 2048];\n\
         \tld.global.nc.v4.f32 {%fb8,  %fb9,  %fb10, %fb11}, [%rd10 + 4096];\n\
         \tld.global.nc.v4.f32 {%fb12, %fb13, %fb14, %fb15}, [%rd10 + 6144];\n\
         L_F16HC_NOBLK:\n\
         \t// Token base pointers for hc=0\n\
         \t// d_h / d_xn: m * 4 * 2048 * 4 + tid * 16 = (m << 15) + (tid << 4)\n\
         \tcvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 15;\n\
         \tcvt.u64.u32 %rd13, %r6; shl.b64 %rd13, %rd13, 4;\n\
         \tadd.u64 %rd12, %rd12, %rd13;\n\
         \tadd.u64 %rd14, %rd0, %rd12;\n\
         \tadd.u64 %rd15, %rd4, %rd12;\n\
         \t// w_bf16: tid * 4 * 2 = tid << 3\n\
         \tcvt.u64.u32 %rd16, %r6; shl.b64 %rd16, %rd16, 3;\n\
         \tadd.u64 %rd17, %rd3, %rd16;\n\
         \t// d_xq: (m << 12) + (tid << 1)\n\
         \tcvt.u64.u32 %rd18, %r5; shl.b64 %rd18, %rd18, 12;\n\
         \tcvt.u64.u32 %rd19, %r6; shl.b64 %rd19, %rd19, 1;\n\
         \tadd.u64 %rd18, %rd18, %rd19; add.u64 %rd18, %rd5, %rd18;\n\
         \t// d_xs: (m << 9) + (tid >> 2)\n\
         \tcvt.u64.u32 %rd20, %r5; shl.b64 %rd20, %rd20, 9;\n\
         \tshr.u32 %r10, %r6, 2; cvt.u64.u32 %rd21, %r10;\n\
         \tadd.u64 %rd20, %rd20, %rd21; add.u64 %rd20, %rd6, %rd20;\n\
         \t// d_inj_in: p_inj_in + (m * 4) * 4 = p_inj_in + (m << 4)\n\
         \tcvt.u64.u32 %rd22, %r5; shl.b64 %rd22, %rd22, 4; add.u64 %rd22, %rd2, %rd22;\n\
         \t// w_inj row 0 base: p_w_inj + tid * 8\n\
         \tadd.u64 %rd23, %rd7, %rd16;\n\
         \tmov.u32 %r4, 0;\n\
         L_F16HC_LOOP:\n\
         \tsetp.ge.u32 %p2, %r4, 4;\n\
         \t@%p2 bra L_F16HC_DONE;\n\
         \tmov.f32 %f8, 1.0;\n\
         \t@!%p0 bra L_F16HC_NOINJ;\n\
         \t@!%p1 bra L_F16HC_NOINJ;\n\
         \tld.global.nc.f32 %f8, [%rd22];\n\
         L_F16HC_NOINJ:\n\
         \tld.global.v4.f32 {%fh0,  %fh1,  %fh2,  %fh3},  [%rd14 +    0];\n\
         \tld.global.v4.f32 {%fh4,  %fh5,  %fh6,  %fh7},  [%rd14 + 2048];\n\
         \tld.global.v4.f32 {%fh8,  %fh9,  %fh10, %fh11}, [%rd14 + 4096];\n\
         \tld.global.v4.f32 {%fh12, %fh13, %fh14, %fh15}, [%rd14 + 6144];\n\
         \t@!%p0 bra L_F16HC_SQ;\n\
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
         L_F16HC_SQ:\n\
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
         \trsqrt.approx.f32 %f7, %f3;\n\
         \t// Apply (1.0 + w_bf16) * inv_rms and store d_xn (exact 0-ULP vs q4_hc_combine_norm_v4_quant_f32)\n",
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
             \tst.global.v4.f32 [%rd15 + {xn_off}], {{%fh{i0}, %fh{i1}, %fh{i2}, %fh{i3}}};\n"
        ));
    }
    // Fused hc.inject [4, 8192] dot product straight from registers while %fh0..%fh15 hold F32 xn
    p.push_str("\t@!%p5 bra L_F16HC_SKIP_INJ;\n");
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
    p.push_str("L_F16HC_SKIP_INJ:\n");
    // Fused NVFP4-g16 quantization straight from %fh0..%fh15 into d_xq / d_xs (0-ULP vs sm120_quant_f32_to_nvfp4_g16!)
    p.push_str("\t@!%p6 bra L_F16HC_NEXT;\n");
    for (c, (xq_off, xs_off)) in [(0usize, 0usize), (256, 32), (512, 64), (768, 96)].iter().enumerate() {
        let i0 = c * 4;
        let i1 = i0 + 1;
        let i2 = i0 + 2;
        let i3 = i0 + 3;
        p.push_str(&format!(
            "\tabs.f32 %fmax, %fh{i0};\n\
             \tabs.f32 %ft, %fh{i1}; max.f32 %fmax, %fmax, %ft;\n\
             \tabs.f32 %ft, %fh{i2}; max.f32 %fmax, %fmax, %ft;\n\
             \tabs.f32 %ft, %fh{i3}; max.f32 %fmax, %fmax, %ft;\n\
             \tshfl.sync.bfly.b32 %ft, %fmax, 2, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
             \tshfl.sync.bfly.b32 %ft, %fmax, 1, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
             \tmul.rn.f32 %fsc, %fmax, 0f3E2AAAAB;\n\
             \tcvt.rn.satfinite.e4m3x2.f32 %he0, %fzero, %fsc;\n\
             \tcvt.rn.f16x2.e4m3x2 %hf0, %he0;\n\
             \tmov.b32 {{%hs0, %hs1}}, %hf0;\n\
             \tcvt.f32.f16 %fsq, %hs0;\n\
             \tsetp.gt.f32 %p_nz, %fsq, 0.0;\n\
             \tmov.f32 %finv, 0.0;\n\
             \t@%p_nz rcp.rn.f32 %finv, %fsq;\n\
             \tmul.rn.f32 %fh{i0}, %fh{i0}, %finv;\n\
             \tmul.rn.f32 %fh{i1}, %fh{i1}, %finv;\n\
             \tmul.rn.f32 %fh{i2}, %fh{i2}, %finv;\n\
             \tmul.rn.f32 %fh{i3}, %fh{i3}, %finv;\n"
        ));
        emit_quant_e2m1_nib_f16(&mut p, &format!("%fh{i0}"), "%q0");
        emit_quant_e2m1_nib_f16(&mut p, &format!("%fh{i1}"), "%q1");
        emit_quant_e2m1_nib_f16(&mut p, &format!("%fh{i2}"), "%q2");
        emit_quant_e2m1_nib_f16(&mut p, &format!("%fh{i3}"), "%q3");
        p.push_str(&format!(
            "\tshl.b32 %q1, %q1, 4; or.b32 %q0, %q0, %q1;\n\
             \tshl.b32 %q2, %q2, 8; shl.b32 %q3, %q3, 12; or.b32 %q2, %q2, %q3;\n\
             \tor.b32 %q0, %q0, %q2;\n\
             \tcvt.u16.u32 %hu_out, %q0;\n\
             \tst.global.u16 [%rd18 + {xq_off}], %hu_out;\n\
             \tcvt.u32.u16 %r14, %he0;\n\
             \t@%p_s0 st.global.u8 [%rd20 + {xs_off}], %r14;\n"
        ));
    }
    p.push_str(
        "L_F16HC_NEXT:\n\
         \tbar.sync 0;\n\
         \tadd.u64 %rd14, %rd14, 8192;\n\
         \tadd.u64 %rd15, %rd15, 8192;\n\
         \tadd.u64 %rd17, %rd17, 4096;\n\
         \tadd.u64 %rd18, %rd18, 1024;\n\
         \tadd.u64 %rd20, %rd20, 128;\n\
         \tadd.u64 %rd22, %rd22, 4;\n\
         \tadd.u64 %rd23, %rd23, 4096;\n\
         \tadd.u32 %r4, %r4, 1;\n\
         \tbra L_F16HC_LOOP;\n\
         L_F16HC_DONE:\n\
         \t@!%p5 bra L_F16HC_EXIT;\n",
    );
    // Reduce %fi0..%fi3 across 128 threads and store d_o_inj[m, 0..4]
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
         \t@!%p3 bra L_F16HC_INJSYNC;\n\
         \tmov.u64 %rd24, s_warp; cvt.u64.u32 %rd25, %r7; shl.b64 %rd25, %rd25, 4; add.u64 %rd24, %rd24, %rd25;\n\
         \tst.shared.v4.f32 [%rd24], {%fi0, %fi1, %fi2, %fi3};\n\
         L_F16HC_INJSYNC:\n\
         \tbar.sync 0;\n\
         \tsetp.ne.u32 %p4, %r6, 0;\n\
         \t@%p4 bra L_F16HC_EXIT;\n\
         \tld.shared.v4.f32 {%fi0, %fi1, %fi2, %fi3}, [s_warp +  0];\n\
         \tld.shared.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [s_warp + 16];\n\
         \tadd.f32 %fi0, %fi0, %fw0; add.f32 %fi1, %fi1, %fw1; add.f32 %fi2, %fi2, %fw2; add.f32 %fi3, %fi3, %fw3;\n\
         \tld.shared.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [s_warp + 32];\n\
         \tadd.f32 %fi0, %fi0, %fw0; add.f32 %fi1, %fi1, %fw1; add.f32 %fi2, %fi2, %fw2; add.f32 %fi3, %fi3, %fw3;\n\
         \tld.shared.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [s_warp + 48];\n\
         \tadd.f32 %fi0, %fi0, %fw0; add.f32 %fi1, %fi1, %fw1; add.f32 %fi2, %fi2, %fw2; add.f32 %fi3, %fi3, %fw3;\n\
         \tcvt.u64.u32 %rd24, %r5; shl.b64 %rd24, %rd24, 4; add.u64 %rd24, %rd8, %rd24;\n\
         \tst.global.v4.f32 [%rd24], {%fi0, %fi1, %fi2, %fi3};\n\
         L_F16HC_EXIT:\n\
         \tret;\n\
         }\n",
    );

    p
}
