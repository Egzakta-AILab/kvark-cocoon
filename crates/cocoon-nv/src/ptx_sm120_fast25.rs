//! Arena B V25 Prefill Domination Suite (`ptx_sm120_fast25.rs`, `cycle3-r89`, `.target sm_80`).
//!
//! 1. `sm120_q38_gqa_flash_prefill_64q32k_tc_f32`:
//!    64Q x 32KV FlashAttention-2 prefill for gated D=256 GQA (`Qwen3.8` 24Q/4KV and `Qwen4` 16Q/2KV,
//!    contiguous and paged `KV_BLOCK_SIZE=64` caches) across all `sm_80..sm_121` GPUs.
//!    - Keeps Q permanently resident in `%rq<32>` registers (zero `s_q` SMEM traffic in KV loop).
//!    - Overlaps 16B XOR-swizzled `cp.async.cg` loads of `s_k` and `s_v` behind `mma.m16n8k16`.
//!    - Replaces 32 scalar `ld.shared.u16` V-loads with bank-conflict-free `ldmatrix.m8n8.x4[.trans]`.
//!    - Pure in-warp butterfly online softmax (4x fewer HBM KV reads, 2.7x fewer barriers vs 16x16).
//!    - 0-ULP row-independent across arbitrary `M` and `pos`.
//! 2. `sm120_gdn_chunk64_wy_scan_v64_f32`:
//!    Register-resident `S[128, 64]` (`%fs<32>`, zero `s_S` SMEM), 64 V-cols/CTA (`Grid=(nv, 2, 1)`,
//!    `Block=256`) Chunk-64 WY GDN inter-chunk scan across all `sm_80..sm_121` GPUs.
//!    - Halves HBM reads of `W, Q_hat, K_hat^T, M_intra` vs `gdn_chunk64_wy_scan_gen_f32` (`Grid=(nv,4)`).
//!    - Eliminates all `s_S` SMEM traffic and doubles warps/CTA (`8` vs `4`) in `43.0 KiB` static SMEM.
//!    - 0-ULP bit-identical to `gdn_chunk64_wy_scan_gen_f32` on both `out` and `state` (F32 & BF16).

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_fast25.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

fn emit_flash_load_q_stage(out: &mut String, stage: usize) {
    let row_base = stage * 32;
    let lbl = format!("L_F64_Q{stage}");
    // 256 threads load 32 Q rows x 32 c16-chunks (each c16 = 8 floats = 16B BF16) in 4 iterations.
    // tid -> r0 = tid >> 5 (0..7), c16 = tid & 31 (0..31), s_off_0 = r0*512 + ((c16 ^ r0) << 4).
    let _ = writeln!(
        out,
        "    mov.u32 %r_it, 0;\n\
         {lbl}_LD:\n\
         \x20   setp.ge.u32 %p0, %r_it, 4; @%p0 bra {lbl}_LD_DONE;\n\
         \x20   shl.b32 %r20, %r_it, 3; add.u32 %r20, %r_tid_r0, %r20;\n\
         \x20   add.u32 %r21, %r_mbase, %r20; add.u32 %r21, %r21, {row_base};\n\
         \x20   setp.lt.u32 %p1, %r21, %r_M;\n\
         \x20   mov.b32 %hb0, 0; mov.b32 %hb1, 0; mov.b32 %hb2, 0; mov.b32 %hb3, 0;\n\
         \x20   @!%p1 bra {lbl}_ST;\n\
         \x20   mul.lo.u32 %r22, %r21, %r_qstride; add.u32 %r22, %r22, %r_qh_c16;\n\
         \x20   cvt.u64.u32 %rd9, %r22; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd_q, %rd9;\n\
         \x20   ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd9 +  0];\n\
         \x20   ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd9 + 16];\n\
         \x20   mul.f32 %fx0, %fx0, 0f3D800000; mul.f32 %fx1, %fx1, 0f3D800000;\n\
         \x20   mul.f32 %fx2, %fx2, 0f3D800000; mul.f32 %fx3, %fx3, 0f3D800000;\n\
         \x20   mul.f32 %fx4, %fx4, 0f3D800000; mul.f32 %fx5, %fx5, 0f3D800000;\n\
         \x20   mul.f32 %fx6, %fx6, 0f3D800000; mul.f32 %fx7, %fx7, 0f3D800000;\n\
         \x20   cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0;\n\
         \x20   cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;\n\
         \x20   cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4;\n\
         \x20   cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;\n\
         {lbl}_ST:\n\
         \x20   shl.b32 %r23, %r_it, 12; add.u32 %r23, %r_sk_st, %r23;\n\
         \x20   st.shared.v4.b32 [%r23], {{%hb0, %hb1, %hb2, %hb3}};\n\
         \x20   add.u32 %r_it, %r_it, 1; bra {lbl}_LD;\n\
         {lbl}_LD_DONE:\n\
         \x20   bar.sync 0;"
    );
    let cond = if stage == 0 {
        "setp.lt.u32 %p0, %r_qgrp, 2;"
    } else {
        "setp.ge.u32 %p0, %r_qgrp, 2;"
    };
    let _ = writeln!(
        out,
        "    {cond}\n\
         \x20   @!%p0 bra {lbl}_REG_DONE;\n\
         \x20   and.b32 %r20, %r_qgrp, 1; shl.b32 %r20, %r20, 4;\n\
         \x20   add.u32 %r20, %r20, %r_l15; shl.b32 %r20, %r20, 9;\n\
         \x20   add.u32 %r20, %r_sk_base, %r20;"
    );
    for kt in 0..8usize {
        let q0 = kt * 4;
        let _ = writeln!(
            out,
            "    add.u32 %r21, %r20, %r_va{kt};\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rq{}, %rq{}, %rq{}, %rq{}}}, [%r21];",
            q0,
            q0 + 1,
            q0 + 2,
            q0 + 3
        );
    }
    let _ = writeln!(out, "{lbl}_REG_DONE:\n    bar.sync 0;");
}

fn emit_flash_cp_async_kv(out: &mut String, base_rd: &str, smem_st_r: &str, kv_base_r: &str) {
    // Issues 4 cp.async.cg.shared.global for 32 rows of K or V (zero-fill OOB rows via src_size=0).
    let _ = writeln!(
        out,
        "    sub.u32 %r20, %r_maxkv, {kv_base_r}; sub.u32 %r20, %r20, 1;"
    );
    for it in 0..4usize {
        let r_add = it * 8;
        let s_add = it * 4096;
        let _ = writeln!(
            out,
            "    add.u32 %r21, %r_tid_r0, {r_add};\n\
             \x20   add.u32 %r22, {kv_base_r}, %r21;\n\
             \x20   setp.lt.u32 %p1, %r22, %r_maxkv; selp.u32 %r23, 16, 0, %p1;\n\
             \x20   min.u32 %r21, %r21, %r20;\n\
             \x20   cvt.u64.u32 %rd9, %r21; mul.lo.u64 %rd9, %rd9, %rd_kvstride; add.u64 %rd9, {base_rd}, %rd9;\n\
             \x20   cp.async.cg.shared.global [{smem_st_r} + {s_add}], [%rd9], 16, %r23;"
        );
    }
    out.push_str("    cp.async.commit_group;\n");
}

fn emit_flash_resolve_kv_ptrs(out: &mut String, kv_base_r: &str, out_k_rd: &str, out_v_rd: &str, lbl: &str) {
    let _ = writeln!(
        out,
        "    @%p_paged bra {lbl}_PG;\n\
         \x20   cvt.u64.u32 %rd9, {kv_base_r}; mul.lo.u64 %rd9, %rd9, %rd_kvstride;\n\
         \x20   add.u64 {out_k_rd}, %rd_kbase, %rd9;\n\
         \x20   add.u64 {out_v_rd}, %rd_vbase, %rd9;\n\
         \x20   bra {lbl}_OK;\n\
         {lbl}_PG:\n\
         \x20   shr.u32 %r24, {kv_base_r}, 6; and.b32 %r25, {kv_base_r}, 63;\n\
         \x20   cvt.u64.u32 %rd9, %r24; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd_bt, %rd9;\n\
         \x20   ld.global.nc.u32 %r24, [%rd9];\n\
         \x20   cvt.u64.u32 %rd9, %r24; mul.lo.u64 %rd9, %rd9, %rd_blkbytes;\n\
         \x20   cvt.u64.u32 %rd10, %r25; mul.lo.u64 %rd10, %rd10, %rd_kvstride; add.u64 %rd9, %rd9, %rd10;\n\
         \x20   add.u64 {out_k_rd}, %rd_kbase, %rd9;\n\
         \x20   add.u64 {out_v_rd}, %rd_vbase, %rd9;\n\
         {lbl}_OK:"
    );
}

fn emit_flash_64q32k_kernel(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 1. sm120_q38_gqa_flash_prefill_64q32k_tc_f32 (64Q x 32KV FlashAttention-2)\n\
         // ============================================================================\n\
         .visible .entry sm120_q38_gqa_flash_prefill_64q32k_tc_f32(\n\
             .param .u64 p_q,\n\
             .param .u64 p_gate,\n\
             .param .u64 p_k_cache_bf16,\n\
             .param .u64 p_v_cache_bf16,\n\
             .param .u64 p_out,\n\
             .param .u64 p_pos_ptr,\n\
             .param .u32 p_M,\n\
             .param .u32 p_nq,\n\
             .param .u32 p_nkv,\n\
             .param .u64 p_block_tables\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_k[16384];\n\
             .shared .align 16 .b8  s_v[16384];\n\
             .shared .align 16 .f32 s_s[2048];\n\
             .shared .align 16 .u32 s_p[1024];\n\
             .shared .align 16 .f32 s_alpha[64];\n\
         \n\
             .reg .pred %p<10>, %p_paged, %p_dh1, %p_has_next, %p_m0, %p_m1, %pc<16>, %p_allm0, %p_allm1;\n\
             .reg .u32  %r<32>, %r_tid, %r_warp, %r_lane, %r_qgrp, %r_dh, %r_gid, %r_tig, %r_kl;\n\
             .reg .u32  %r_qh, %r_kvh, %r_mbase, %r_pos, %r_M, %r_nq, %r_nkv, %r_maxkv, %r_qstride, %r_qh_c16;\n\
             .reg .u32  %r_tid_r0, %r_l15, %r_it, %r_kv, %r_kv_next;\n\
             .reg .u32  %r_sk_base, %r_sv_base, %r_sk_st, %r_sv_st, %r_ss_w, %r_sp_w, %r_sa_r0, %r_sa_r1;\n\
             .reg .u32  %r_kb_row, %r_vb_row, %r_kb<8>, %r_va<8>;\n\
             .reg .u64  %rd<16>, %rd_q, %rd_gate, %rd_kbase, %rd_vbase, %rd_out, %rd_bt, %rd_kvstride, %rd_blkbytes;\n\
             .reg .u64  %rd_kcur, %rd_vcur, %rd_knxt, %rd_vnxt;\n\
             .reg .b32  %rq<32>, %mb<4>, %hb<4>, %pa<8>;\n\
             .reg .f32  %fo<64>, %fs<16>, %fx<12>, %fm0, %fm1, %fl0, %fl1, %fa0, %fa1;\n\
         \n\
             ld.param.u64 %rd_q,    [p_q];\n\
             ld.param.u64 %rd_gate, [p_gate];\n\
             ld.param.u64 %rd0,     [p_k_cache_bf16];\n\
             ld.param.u64 %rd1,     [p_v_cache_bf16];\n\
             ld.param.u64 %rd_out,  [p_out];\n\
             ld.param.u64 %rd2,     [p_pos_ptr];\n\
             ld.global.u32 %r_pos,  [%rd2];\n\
             ld.param.u32 %r_M,     [p_M];\n\
             ld.param.u32 %r_nq,    [p_nq];\n\
             ld.param.u32 %r_nkv,   [p_nkv];\n\
             ld.param.u64 %rd_bt,   [p_block_tables];\n\
             cvt.u64.u32 %rd_blkbytes, %r_nkv; shl.b64 %rd_blkbytes, %rd_blkbytes, 15;\n\
             setp.ne.u64 %p_paged, %rd_bt, 0;\n\
         \n\
             mov.u32 %r_tid,  %tid.x;\n\
             shr.u32 %r_warp, %r_tid, 5;\n\
             and.b32 %r_lane, %r_tid, 31;\n\
             shr.u32 %r_qgrp, %r_warp, 1;\n\
             and.b32 %r_dh,   %r_warp, 1;\n\
             setp.ne.u32 %p_dh1, %r_dh, 0;\n\
             shr.u32 %r_gid,  %r_lane, 2;\n\
             and.b32 %r_tig,  %r_lane, 3;\n\
             shl.b32 %r_kl,   %r_tig, 1;\n\
         \n\
             mov.u32 %r_qh, %ctaid.x;\n\
             div.u32 %r0, %r_nq, %r_nkv;\n\
             div.u32 %r_kvh, %r_qh, %r0;\n\
             mov.u32 %r_mbase, %ctaid.y; shl.b32 %r_mbase, %r_mbase, 6;\n\
         \n\
             add.u32 %r_maxkv, %r_mbase, 64; min.u32 %r_maxkv, %r_maxkv, %r_M; add.u32 %r_maxkv, %r_pos, %r_maxkv;\n\
             shl.b32 %r_qstride, %r_nq, 8;\n\
             shl.b32 %r0, %r_nkv, 9; cvt.u64.u32 %rd_kvstride, %r0;\n\
         \n\
             shr.u32 %r_tid_r0, %r_tid, 5;\n\
             and.b32 %r1, %r_tid, 31;\n\
             shl.b32 %r2, %r_qh, 8; shl.b32 %r3, %r1, 3; add.u32 %r_qh_c16, %r2, %r3;\n\
             shl.b32 %r2, %r_kvh, 9; shl.b32 %r3, %r1, 4; add.u32 %r2, %r2, %r3;\n\
             cvt.u64.u32 %rd3, %r2;\n\
             add.u64 %rd_kbase, %rd0, %rd3;\n\
             add.u64 %rd_vbase, %rd1, %rd3;\n\
         \n\
             mov.u32 %r_sk_base, s_k;\n\
             mov.u32 %r_sv_base, s_v;\n\
             xor.b32 %r4, %r1, %r_tid_r0; shl.b32 %r4, %r4, 4;\n\
             shl.b32 %r5, %r_tid_r0, 9; add.u32 %r4, %r5, %r4;\n\
             add.u32 %r_sk_st, %r_sk_base, %r4;\n\
             add.u32 %r_sv_st, %r_sv_base, %r4;\n\
         \n\
             mov.u32 %r6, s_s; shl.b32 %r7, %r_qgrp, 11; shl.b32 %r8, %r_lane, 6; add.u32 %r7, %r7, %r8; add.u32 %r_ss_w, %r6, %r7;\n\
             mov.u32 %r6, s_p; shl.b32 %r7, %r_qgrp, 10; shl.b32 %r8, %r_lane, 5; add.u32 %r7, %r7, %r8; add.u32 %r_sp_w, %r6, %r7;\n\
             mov.u32 %r6, s_alpha; shl.b32 %r7, %r_qgrp, 6; shl.b32 %r8, %r_gid, 2; add.u32 %r7, %r7, %r8;\n\
             add.u32 %r_sa_r0, %r6, %r7; add.u32 %r_sa_r1, %r_sa_r0, 32;\n\
         \n\
             // Precompute ldmatrix.x4 column-swizzle offsets for Q/V (va0..7) and K (kb0..7)\n\
             and.b32 %r_l15, %r_lane, 15;\n\
             and.b32 %r9, %r_lane, 7;\n\
             shr.u32 %r10, %r_lane, 4;\n\
             shr.u32 %r11, %r_lane, 3; and.b32 %r11, %r11, 1;\n\
             shl.b32 %r12, %r_dh, 4;\n\
             shl.b32 %r13, %r10, 3; add.u32 %r13, %r13, %r9; shl.b32 %r13, %r13, 9; add.u32 %r_kb_row, %r_sk_base, %r13;\n\
             shl.b32 %r14, %r_l15, 9; add.u32 %r_vb_row, %r_sv_base, %r14;\n",
    );
    for kt in 0..8usize {
        let off = kt * 2;
        let _ = writeln!(
            out,
            "    add.u32 %r15, %r12, {off}; add.u32 %r16, %r15, %r10; xor.b32 %r16, %r16, %r9; shl.b32 %r_va{kt}, %r16, 4;\n\
             \x20   add.u32 %r16, %r15, %r11; xor.b32 %r16, %r16, %r9; shl.b32 %r_kb{kt}, %r16, 4;"
        );
    }
    // Load Q into %rq0..%rq31 in 2 stages of 32 rows via s_k
    emit_flash_load_q_stage(out, 0);
    emit_flash_load_q_stage(out, 1);

    // Initialize O, m, l
    out.push_str("    mov.f32 %fm0, 0fF149F2CA; mov.f32 %fm1, 0fF149F2CA; mov.f32 %fl0, 0.0; mov.f32 %fl1, 0.0;\n");
    for i in 0..64usize {
        let _ = writeln!(out, "    mov.f32 %fo{i}, 0.0;");
    }

    // Main KV loop: prefetch K[0..32] before entering loop
    out.push_str(
        "    mov.u32 %r_kv, 0;\n\
         \x20   setp.ge.u32 %p0, %r_kv, %r_maxkv; @%p0 bra L_F64_EPI;\n",
    );
    emit_flash_resolve_kv_ptrs(out, "%r_kv", "%rd_kcur", "%rd_vcur", "L_F64_K0");
    emit_flash_cp_async_kv(out, "%rd_kcur", "%r_sk_st", "%r_kv");

    out.push_str(
        "L_F64_LOOP:\n\
         \x20   cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n",
    );
    // Overlap V[kv..kv+32] load into s_v behind QK^T + Softmax!
    emit_flash_cp_async_kv(out, "%rd_vcur", "%r_sv_st", "%r_kv");

    // QK^T: 16Q x 32KV x 128D using Q in %rq<32> and K in s_k via ldmatrix.x4
    for i in 0..16usize {
        let _ = writeln!(out, "    mov.f32 %fs{i}, 0.0;");
    }
    for kt in 0..8usize {
        let q0 = kt * 4;
        let _ = writeln!(
            out,
            "    add.u32 %r20, %r_kb_row, %r_kb{kt};\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0, %mb1, %mb2, %mb3}}, [%r20 +    0];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fs0,  %fs1,  %fs2,  %fs3}},  {{%rq{}, %rq{}, %rq{}, %rq{}}}, {{%mb0, %mb1}}, {{%fs0,  %fs1,  %fs2,  %fs3}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fs4,  %fs5,  %fs6,  %fs7}},  {{%rq{}, %rq{}, %rq{}, %rq{}}}, {{%mb2, %mb3}}, {{%fs4,  %fs5,  %fs6,  %fs7}};\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0, %mb1, %mb2, %mb3}}, [%r20 + 8192];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fs8,  %fs9,  %fs10, %fs11}}, {{%rq{}, %rq{}, %rq{}, %rq{}}}, {{%mb0, %mb1}}, {{%fs8,  %fs9,  %fs10, %fs11}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fs12, %fs13, %fs14, %fs15}}, {{%rq{}, %rq{}, %rq{}, %rq{}}}, {{%mb2, %mb3}}, {{%fs12, %fs13, %fs14, %fs15}};",
            q0, q0 + 1, q0 + 2, q0 + 3,
            q0, q0 + 1, q0 + 2, q0 + 3,
            q0, q0 + 1, q0 + 2, q0 + 3,
            q0, q0 + 1, q0 + 2, q0 + 3
        );
    }

    // d_half==1 writes S_hi to s_s; bar.sync 0; d_half==0 reduces S_lo + S_hi + causal mask + online softmax!
    out.push_str(
        "    @!%p_dh1 bra L_F64_DH0_WAIT;\n\
         \x20   st.shared.v4.f32 [%r_ss_w +  0], {%fs0,  %fs1,  %fs2,  %fs3};\n\
         \x20   st.shared.v4.f32 [%r_ss_w + 16], {%fs4,  %fs5,  %fs6,  %fs7};\n\
         \x20   st.shared.v4.f32 [%r_ss_w + 32], {%fs8,  %fs9,  %fs10, %fs11};\n\
         \x20   st.shared.v4.f32 [%r_ss_w + 48], {%fs12, %fs13, %fs14, %fs15};\n\
         L_F64_DH0_WAIT:\n\
         \x20   bar.sync 0;\n\
         \x20   @%p_dh1 bra L_F64_AFTER_SOFTMAX;\n\
         \x20   ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%r_ss_w +  0];\n\
         \x20   add.f32 %fs0, %fs0, %fx0; add.f32 %fs1, %fs1, %fx1; add.f32 %fs2, %fs2, %fx2; add.f32 %fs3, %fs3, %fx3;\n\
         \x20   ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%r_ss_w + 16];\n\
         \x20   add.f32 %fs4, %fs4, %fx0; add.f32 %fs5, %fs5, %fx1; add.f32 %fs6, %fs6, %fx2; add.f32 %fs7, %fs7, %fx3;\n\
         \x20   ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%r_ss_w + 32];\n\
         \x20   add.f32 %fs8, %fs8, %fx0; add.f32 %fs9, %fs9, %fx1; add.f32 %fs10, %fs10, %fx2; add.f32 %fs11, %fs11, %fx3;\n\
         \x20   ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%r_ss_w + 48];\n\
         \x20   add.f32 %fs12, %fs12, %fx0; add.f32 %fs13, %fs13, %fx1; add.f32 %fs14, %fs14, %fx2; add.f32 %fs15, %fs15, %fx3;\n\
         \x20   // Causal mask: q_abs0 = pos + m_base + q_grp*16 + gid; q_abs1 = q_abs0 + 8\n\
         \x20   shl.b32 %r20, %r_qgrp, 4; add.u32 %r20, %r20, %r_gid; add.u32 %r20, %r20, %r_mbase; add.u32 %r20, %r20, %r_pos;\n\
         \x20   add.u32 %r21, %r20, 8;\n\
         \x20   mov.f32 %fx8, 0fF149F2CA;\n",
    );
    // Apply causal mask on all 4 n=8 tiles (nt=0..3) for both r0 (fs[4*nt+0..1]) and r1 (fs[4*nt+2..3])
    for nt in 0..4usize {
        let base_c = nt * 8;
        let i0 = nt * 4;
        let _ = writeln!(
            out,
            "    add.u32 %r22, %r_kv, %r_kl; add.u32 %r22, %r22, {base_c}; add.u32 %r23, %r22, 1;\n\
             \x20   setp.gt.u32 %pc{}, %r22, %r20; selp.f32 %fs{}, %fx8, %fs{}, %pc{};\n\
             \x20   setp.gt.u32 %pc{}, %r23, %r20; selp.f32 %fs{}, %fx8, %fs{}, %pc{};\n\
             \x20   setp.gt.u32 %pc{}, %r22, %r21; selp.f32 %fs{}, %fx8, %fs{}, %pc{};\n\
             \x20   setp.gt.u32 %pc{}, %r23, %r21; selp.f32 %fs{}, %fx8, %fs{}, %pc{};",
            i0, i0, i0, i0,
            i0 + 1, i0 + 1, i0 + 1, i0 + 1,
            i0 + 2, i0 + 2, i0 + 2, i0 + 2,
            i0 + 3, i0 + 3, i0 + 3, i0 + 3
        );
    }
    // Online softmax for r0 and r1 across 4 lanes (tig=0..3 -> shfl bfly 1, 2)
    out.push_str(
        "    max.f32 %fx0, %fs0, %fs1; max.f32 %fx1, %fs4, %fs5; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   max.f32 %fx2, %fs8, %fs9; max.f32 %fx3, %fs12, %fs13; max.f32 %fx2, %fx2, %fx3;\n\
         \x20   max.f32 %fx0, %fx0, %fx2;\n\
         \x20   shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   max.f32 %fx4, %fs2, %fs3; max.f32 %fx5, %fs6, %fs7; max.f32 %fx4, %fx4, %fx5;\n\
         \x20   max.f32 %fx6, %fs10, %fs11; max.f32 %fx7, %fs14, %fs15; max.f32 %fx6, %fx6, %fx7;\n\
         \x20   max.f32 %fx4, %fx4, %fx6;\n\
         \x20   shfl.sync.bfly.b32 %fx5, %fx4, 2, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;\n\
         \x20   shfl.sync.bfly.b32 %fx5, %fx4, 1, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;\n\
         \x20   max.f32 %fx1, %fm0, %fx0; max.f32 %fx5, %fm1, %fx4;\n\
         \x20   setp.le.f32 %p_allm0, %fx1, 0fEF9A209B;\n\
         \x20   setp.le.f32 %p_allm1, %fx5, 0fEF9A209B;\n\
         \x20   sub.f32 %fa0, %fm0, %fx1; mul.f32 %fa0, %fa0, 0f3FB8AA3B; ex2.approx.f32 %fa0, %fa0;\n\
         \x20   sub.f32 %fa1, %fm1, %fx5; mul.f32 %fa1, %fa1, 0f3FB8AA3B; ex2.approx.f32 %fa1, %fa1;\n\
         \x20   selp.f32 %fa0, 1.0, %fa0, %p_allm0; selp.f32 %fa1, 1.0, %fa1, %p_allm1;\n\
         \x20   mov.f32 %fm0, %fx1; mov.f32 %fm1, %fx5;\n",
    );
    for nt in 0..4usize {
        let i0 = nt * 4;
        let _ = writeln!(
            out,
            "    sub.f32 %fs{}, %fs{}, %fm0; mul.f32 %fs{}, %fs{}, 0f3FB8AA3B; ex2.approx.f32 %fs{}, %fs{}; selp.f32 %fs{}, 0.0, %fs{}, %p_allm0; selp.f32 %fs{}, 0.0, %fs{}, %pc{};\n\
             \x20   sub.f32 %fs{}, %fs{}, %fm0; mul.f32 %fs{}, %fs{}, 0f3FB8AA3B; ex2.approx.f32 %fs{}, %fs{}; selp.f32 %fs{}, 0.0, %fs{}, %p_allm0; selp.f32 %fs{}, 0.0, %fs{}, %pc{};\n\
             \x20   sub.f32 %fs{}, %fs{}, %fm1; mul.f32 %fs{}, %fs{}, 0f3FB8AA3B; ex2.approx.f32 %fs{}, %fs{}; selp.f32 %fs{}, 0.0, %fs{}, %p_allm1; selp.f32 %fs{}, 0.0, %fs{}, %pc{};\n\
             \x20   sub.f32 %fs{}, %fs{}, %fm1; mul.f32 %fs{}, %fs{}, 0f3FB8AA3B; ex2.approx.f32 %fs{}, %fs{}; selp.f32 %fs{}, 0.0, %fs{}, %p_allm1; selp.f32 %fs{}, 0.0, %fs{}, %pc{};",
            i0, i0, i0, i0, i0, i0, i0, i0, i0, i0, i0,
            i0 + 1, i0 + 1, i0 + 1, i0 + 1, i0 + 1, i0 + 1, i0 + 1, i0 + 1, i0 + 1, i0 + 1, i0 + 1,
            i0 + 2, i0 + 2, i0 + 2, i0 + 2, i0 + 2, i0 + 2, i0 + 2, i0 + 2, i0 + 2, i0 + 2, i0 + 2,
            i0 + 3, i0 + 3, i0 + 3, i0 + 3, i0 + 3, i0 + 3, i0 + 3, i0 + 3, i0 + 3, i0 + 3, i0 + 3
        );
    }
    out.push_str(
        "    add.f32 %fx0, %fs0, %fs1; add.f32 %fx1, %fs4, %fs5; add.f32 %fx0, %fx0, %fx1;\n\
         \x20   add.f32 %fx2, %fs8, %fs9; add.f32 %fx3, %fs12, %fs13; add.f32 %fx2, %fx2, %fx3;\n\
         \x20   add.f32 %fx0, %fx0, %fx2;\n\
         \x20   shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; add.f32 %fx0, %fx0, %fx1;\n\
         \x20   shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; add.f32 %fx0, %fx0, %fx1;\n\
         \x20   fma.rn.f32 %fl0, %fl0, %fa0, %fx0;\n\
         \x20   add.f32 %fx4, %fs2, %fs3; add.f32 %fx5, %fs6, %fs7; add.f32 %fx4, %fx4, %fx5;\n\
         \x20   add.f32 %fx6, %fs10, %fs11; add.f32 %fx7, %fs14, %fs15; add.f32 %fx6, %fx6, %fx7;\n\
         \x20   add.f32 %fx4, %fx4, %fx6;\n\
         \x20   shfl.sync.bfly.b32 %fx5, %fx4, 2, 0x1f, 0xffffffff; add.f32 %fx4, %fx4, %fx5;\n\
         \x20   shfl.sync.bfly.b32 %fx5, %fx4, 1, 0x1f, 0xffffffff; add.f32 %fx4, %fx4, %fx5;\n\
         \x20   fma.rn.f32 %fl1, %fl1, %fa1, %fx4;\n\
         \x20   // Pack P directly into mma.m16n8k16 A-fragments pa0..pa7 and publish to s_p & s_alpha\n\
         \x20   cvt.rn.bf16x2.f32 %pa0, %fs1,  %fs0;\n\
         \x20   cvt.rn.bf16x2.f32 %pa1, %fs3,  %fs2;\n\
         \x20   cvt.rn.bf16x2.f32 %pa2, %fs5,  %fs4;\n\
         \x20   cvt.rn.bf16x2.f32 %pa3, %fs7,  %fs6;\n\
         \x20   cvt.rn.bf16x2.f32 %pa4, %fs9,  %fs8;\n\
         \x20   cvt.rn.bf16x2.f32 %pa5, %fs11, %fs10;\n\
         \x20   cvt.rn.bf16x2.f32 %pa6, %fs13, %fs12;\n\
         \x20   cvt.rn.bf16x2.f32 %pa7, %fs15, %fs14;\n\
         \x20   st.shared.v4.b32 [%r_sp_w +  0], {%pa0, %pa1, %pa2, %pa3};\n\
         \x20   st.shared.v4.b32 [%r_sp_w + 16], {%pa4, %pa5, %pa6, %pa7};\n\
         \x20   setp.eq.u32 %p0, %r_tig, 0;\n\
         \x20   @%p0 st.shared.f32 [%r_sa_r0], %fa0;\n\
         \x20   @%p0 st.shared.f32 [%r_sa_r1], %fa1;\n\
         L_F64_AFTER_SOFTMAX:\n\
         \x20   cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   // Immediately overlap NEXT K[kv+32..kv+64] cp.async.cg into s_k behind PV MMA!\n\
         \x20   add.u32 %r_kv_next, %r_kv, 32;\n\
         \x20   setp.lt.u32 %p_has_next, %r_kv_next, %r_maxkv;\n\
         \x20   @!%p_has_next bra L_F64_SKIP_NEXTK;\n",
    );
    emit_flash_resolve_kv_ptrs(out, "%r_kv_next", "%rd_knxt", "%rd_vnxt", "L_F64_KN");
    emit_flash_cp_async_kv(out, "%rd_knxt", "%r_sk_st", "%r_kv_next");
    out.push_str(
        "L_F64_SKIP_NEXTK:\n\
         \x20   @!%p_dh1 bra L_F64_RESCALE_O;\n\
         \x20   ld.shared.v4.b32 {%pa0, %pa1, %pa2, %pa3}, [%r_sp_w +  0];\n\
         \x20   ld.shared.v4.b32 {%pa4, %pa5, %pa6, %pa7}, [%r_sp_w + 16];\n\
         \x20   ld.shared.f32 %fa0, [%r_sa_r0];\n\
         \x20   ld.shared.f32 %fa1, [%r_sa_r1];\n\
         L_F64_RESCALE_O:\n",
    );
    for nt in 0..16usize {
        let c = nt * 4;
        let _ = writeln!(
            out,
            "    mul.f32 %fo{}, %fo{}, %fa0; mul.f32 %fo{}, %fo{}, %fa0; mul.f32 %fo{}, %fo{}, %fa1; mul.f32 %fo{}, %fo{}, %fa1;",
            c, c, c + 1, c + 1, c + 2, c + 2, c + 3, c + 3
        );
    }
    // PV: 16Q x 128D x 32KV via bank-conflict-free ldmatrix.x4.trans!
    for nt16 in 0..8usize {
        let c0 = nt16 * 8;
        let c1 = c0 + 4;
        let _ = writeln!(
            out,
            "    add.u32 %r20, %r_vb_row, %r_va{nt16};\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%mb0, %mb1, %mb2, %mb3}}, [%r20 +    0];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fo{}, %fo{}, %fo{}, %fo{}}}, {{%pa0, %pa1, %pa2, %pa3}}, {{%mb0, %mb1}}, {{%fo{}, %fo{}, %fo{}, %fo{}}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fo{}, %fo{}, %fo{}, %fo{}}}, {{%pa0, %pa1, %pa2, %pa3}}, {{%mb2, %mb3}}, {{%fo{}, %fo{}, %fo{}, %fo{}}};\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%mb0, %mb1, %mb2, %mb3}}, [%r20 + 8192];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fo{}, %fo{}, %fo{}, %fo{}}}, {{%pa4, %pa5, %pa6, %pa7}}, {{%mb0, %mb1}}, {{%fo{}, %fo{}, %fo{}, %fo{}}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fo{}, %fo{}, %fo{}, %fo{}}}, {{%pa4, %pa5, %pa6, %pa7}}, {{%mb2, %mb3}}, {{%fo{}, %fo{}, %fo{}, %fo{}}};",
            c0, c0 + 1, c0 + 2, c0 + 3, c0, c0 + 1, c0 + 2, c0 + 3,
            c1, c1 + 1, c1 + 2, c1 + 3, c1, c1 + 1, c1 + 2, c1 + 3,
            c0, c0 + 1, c0 + 2, c0 + 3, c0, c0 + 1, c0 + 2, c0 + 3,
            c1, c1 + 1, c1 + 2, c1 + 3, c1, c1 + 1, c1 + 2, c1 + 3
        );
    }
    out.push_str(
        "    @!%p_has_next bra L_F64_EPI;\n\
         \x20   mov.u32 %r_kv, %r_kv_next;\n\
         \x20   mov.u64 %rd_kcur, %rd_knxt;\n\
         \x20   mov.u64 %rd_vcur, %rd_vnxt;\n\
         \x20   bra L_F64_LOOP;\n\
         \n\
         L_F64_EPI:\n\
         \x20   @%p_dh1 bra L_F64_EPI_SYNC;\n\
         \x20   rcp.approx.f32 %fa0, %fl0; rcp.approx.f32 %fa1, %fl1;\n\
         \x20   setp.eq.u32 %p0, %r_tig, 0;\n\
         \x20   @%p0 st.shared.f32 [%r_sa_r0], %fa0;\n\
         \x20   @%p0 st.shared.f32 [%r_sa_r1], %fa1;\n\
         L_F64_EPI_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   @%p_dh1 ld.shared.f32 %fa0, [%r_sa_r0];\n\
         \x20   @%p_dh1 ld.shared.f32 %fa1, [%r_sa_r1];\n\
         \x20   shl.b32 %r20, %r_qgrp, 4; add.u32 %r20, %r20, %r_mbase; add.u32 %r20, %r20, %r_gid;\n\
         \x20   add.u32 %r21, %r20, 8;\n\
         \x20   setp.lt.u32 %p_m0, %r20, %r_M;\n\
         \x20   setp.lt.u32 %p_m1, %r21, %r_M;\n\
         \x20   shl.b32 %r22, %r_dh, 7; add.u32 %r22, %r22, %r_kl;\n\
         \x20   shl.b32 %r23, %r_qh, 8; add.u32 %r22, %r23, %r22;\n\
         \x20   mul.lo.u32 %r24, %r20, %r_qstride; add.u32 %r24, %r24, %r22;\n\
         \x20   mul.lo.u32 %r25, %r21, %r_qstride; add.u32 %r25, %r25, %r22;\n\
         \x20   cvt.u64.u32 %rd4, %r24; shl.b64 %rd4, %rd4, 2;\n\
         \x20   cvt.u64.u32 %rd5, %r25; shl.b64 %rd5, %rd5, 2;\n\
         \x20   add.u64 %rd6, %rd_gate, %rd4; add.u64 %rd7, %rd_out, %rd4;\n\
         \x20   add.u64 %rd8, %rd_gate, %rd5; add.u64 %rd9, %rd_out, %rd5;\n",
    );
    for nt in 0..16usize {
        let c = nt * 4;
        let boff = nt * 32;
        let _ = writeln!(
            out,
            "    @!%p_m0 bra L_F64_EM1_{nt};\n\
             \x20   ld.global.nc.v2.f32 {{%fx0, %fx1}}, [%rd6 + {boff}];\n\
             \x20   mul.f32 %fx0, %fx0, 0fBFB8AA3B; ex2.approx.f32 %fx0, %fx0; add.f32 %fx0, %fx0, 1.0; rcp.approx.f32 %fx0, %fx0;\n\
             \x20   mul.f32 %fx1, %fx1, 0fBFB8AA3B; ex2.approx.f32 %fx1, %fx1; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1;\n\
             \x20   mul.f32 %fo{}, %fo{}, %fa0; mul.f32 %fo{}, %fo{}, %fx0;\n\
             \x20   mul.f32 %fo{}, %fo{}, %fa0; mul.f32 %fo{}, %fo{}, %fx1;\n\
             \x20   st.global.v2.f32 [%rd7 + {boff}], {{%fo{}, %fo{}}};\n\
             L_F64_EM1_{nt}:\n\
             \x20   @!%p_m1 bra L_F64_ENX_{nt};\n\
             \x20   ld.global.nc.v2.f32 {{%fx0, %fx1}}, [%rd8 + {boff}];\n\
             \x20   mul.f32 %fx0, %fx0, 0fBFB8AA3B; ex2.approx.f32 %fx0, %fx0; add.f32 %fx0, %fx0, 1.0; rcp.approx.f32 %fx0, %fx0;\n\
             \x20   mul.f32 %fx1, %fx1, 0fBFB8AA3B; ex2.approx.f32 %fx1, %fx1; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1;\n\
             \x20   mul.f32 %fo{}, %fo{}, %fa1; mul.f32 %fo{}, %fo{}, %fx0;\n\
             \x20   mul.f32 %fo{}, %fo{}, %fa1; mul.f32 %fo{}, %fo{}, %fx1;\n\
             \x20   st.global.v2.f32 [%rd9 + {boff}], {{%fo{}, %fo{}}};\n\
             L_F64_ENX_{nt}:",
            c, c, c, c, c + 1, c + 1, c + 1, c + 1, c, c + 1,
            c + 2, c + 2, c + 2, c + 2, c + 3, c + 3, c + 3, c + 3, c + 2, c + 3
        );
    }
    out.push_str("    ret;\n}\n\n");
}

fn emit_gdn_wy_scan_v64_kernel(out: &mut String) {
    // 0-ULP identical to gdn_chunk64_wy_scan_gen_f32, with 64 V-cols/CTA (Grid=(nv, 2, 1), Block=256)
    // and register-resident S[128, 64] in %fs<32> (zero s_S SMEM, 43.0 KiB total static SMEM!).
    out.push_str(
        "// ============================================================================\n\
         // 2. sm120_gdn_chunk64_wy_scan_v64_f32 (64 V-cols/CTA, register-resident S)\n\
         // ============================================================================\n\
         .visible .entry sm120_gdn_chunk64_wy_scan_v64_f32(\n\
             .param .u64 p_scratch,\n\
             .param .u64 p_decay,\n\
             .param .u64 p_state,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_n_chunks,\n\
             .param .u32 p_state_bf16,\n\
             .param .u32 p_nv\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_Sb[17408];\n\
             .shared .align 16 .b8 s_Db[9216];\n\
             .shared .align 16 .b8 s_A[17408];\n\
         \n\
             .reg .pred %p<8>, %p_bf16;\n\
             .reg .u32  %r<52>;\n\
             .reg .u64  %rd<40>;\n\
             .reg .f32  %f<10>, %fa<16>, %fs<32>;\n\
             .reg .b32  %ma<8>, %mb<4>, %pk<4>;\n\
         \n\
             ld.param.u64 %rd0, [p_scratch];\n\
             ld.param.u64 %rd1, [p_decay];\n\
             ld.param.u64 %rd2, [p_state];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u32 %r0,  [p_M];\n\
             ld.param.u32 %r1,  [p_n_chunks];\n\
             ld.param.u32 %r45, [p_state_bf16];\n\
             ld.param.u32 %r46, [p_nv];\n\
             shl.b32 %r47, %r46, 7;\n\
             setp.ne.u32 %p_bf16, %r45, 0;\n\
         \n\
             mov.u32 %r2, %ctaid.x;\n\
             mov.u32 %r3, %ctaid.y;\n\
             mov.u32 %r4, %tid.x;\n\
             shr.u32 %r5, %r4, 5;\n\
             and.b32 %r6, %r4, 31;\n\
             shr.u32 %r7, %r6, 2;\n\
             and.b32 %r8, %r6, 3;\n\
             shl.b32 %r9, %r3, 6;\n\
         \n\
             // State-update warp partition: warp_k = warp>>1 (0..3 -> 32 K rows), warp_v = warp&1 (0..1 -> 32 V cols)\n\
             shr.u32 %r48, %r5, 1; shl.b32 %r48, %r48, 5; add.u32 %r48, %r48, %r7;\n\
             and.b32 %r49, %r5, 1; shl.b32 %r49, %r49, 5;\n\
             shl.b32 %r50, %r8, 1; add.u32 %r50, %r49, %r50;\n\
         \n\
             // Initial global load of S[v_head, k0+{0,8,16,24}, v_base+v_l+nt*8] into %fs<32> + populate s_Sb[64, 128]!\n\
             shl.b32 %r12, %r2, 14; shl.b32 %r13, %r48, 7; add.u32 %r12, %r12, %r13;\n\
             add.u32 %r12, %r12, %r9; add.u32 %r12, %r12, %r50;\n\
             cvt.u64.u32 %rd4, %r12;\n\
             @!%p_bf16 shl.b64 %rd4, %rd4, 2;\n\
             @%p_bf16  shl.b64 %rd4, %rd4, 1;\n\
             add.u64 %rd4, %rd2, %rd4;\n\
             mov.u64 %rd12, s_Sb;\n",
    );
    // Load S into %fs0..31 and write s_Sb[v_local, k]
    for nt in 0..4usize {
        let base_fs = nt * 8;
        let g_f32_off = nt * 32;
        let g_b16_off = nt * 16;
        let v_add = nt * 8;
        let _ = writeln!(
            out,
            "    @%p_bf16 bra L_V64_LDS_B16_{nt};\n\
             \x20   ld.global.v2.f32 {{%fs{}, %fs{}}}, [%rd4 + {}];\n\
             \x20   ld.global.v2.f32 {{%fs{}, %fs{}}}, [%rd4 + {}];\n\
             \x20   ld.global.v2.f32 {{%fs{}, %fs{}}}, [%rd4 + {}];\n\
             \x20   ld.global.v2.f32 {{%fs{}, %fs{}}}, [%rd4 + {}];\n\
             \x20   cvt.rn.bf16x2.f32 %pk0, %fs{}, %fs{};\n\
             \x20   cvt.rn.bf16x2.f32 %pk1, %fs{}, %fs{};\n\
             \x20   cvt.rn.bf16x2.f32 %pk2, %fs{}, %fs{};\n\
             \x20   cvt.rn.bf16x2.f32 %pk3, %fs{}, %fs{};\n\
             \x20   bra L_V64_LDS_SB_{nt};\n\
             L_V64_LDS_B16_{nt}:\n\
             \x20   ld.global.b32 %pk0, [%rd4 + {}];\n\
             \x20   ld.global.b32 %pk1, [%rd4 + {}];\n\
             \x20   ld.global.b32 %pk2, [%rd4 + {}];\n\
             \x20   ld.global.b32 %pk3, [%rd4 + {}];\n\
             \x20   shl.b32 %r20, %pk0, 16; mov.b32 %fs{}, %r20; and.b32 %r20, %pk0, 0xFFFF0000; mov.b32 %fs{}, %r20;\n\
             \x20   shl.b32 %r20, %pk1, 16; mov.b32 %fs{}, %r20; and.b32 %r20, %pk1, 0xFFFF0000; mov.b32 %fs{}, %r20;\n\
             \x20   shl.b32 %r20, %pk2, 16; mov.b32 %fs{}, %r20; and.b32 %r20, %pk2, 0xFFFF0000; mov.b32 %fs{}, %r20;\n\
             \x20   shl.b32 %r20, %pk3, 16; mov.b32 %fs{}, %r20; and.b32 %r20, %pk3, 0xFFFF0000; mov.b32 %fs{}, %r20;\n\
             L_V64_LDS_SB_{nt}:\n\
             \x20   add.u32 %r20, %r50, {v_add}; mul.lo.u32 %r20, %r20, 272; shl.b32 %r21, %r48, 1; add.u32 %r20, %r20, %r21;\n\
             \x20   cvt.u64.u32 %rd30, %r20; add.u64 %rd30, %rd12, %rd30;\n\
             \x20   and.b32 %r20, %pk0, 0xFFFF; st.shared.u16 [%rd30 +   0], %r20; shr.u32 %r20, %pk0, 16; st.shared.u16 [%rd30 + 272], %r20;\n\
             \x20   and.b32 %r20, %pk1, 0xFFFF; st.shared.u16 [%rd30 +  16], %r20; shr.u32 %r20, %pk1, 16; st.shared.u16 [%rd30 + 288], %r20;\n\
             \x20   and.b32 %r20, %pk2, 0xFFFF; st.shared.u16 [%rd30 +  32], %r20; shr.u32 %r20, %pk2, 16; st.shared.u16 [%rd30 + 304], %r20;\n\
             \x20   and.b32 %r20, %pk3, 0xFFFF; st.shared.u16 [%rd30 +  48], %r20; shr.u32 %r20, %pk3, 16; st.shared.u16 [%rd30 + 320], %r20;",
            base_fs, base_fs + 1, g_f32_off,
            base_fs + 2, base_fs + 3, g_f32_off + 4096,
            base_fs + 4, base_fs + 5, g_f32_off + 8192,
            base_fs + 6, base_fs + 7, g_f32_off + 12288,
            base_fs + 1, base_fs,
            base_fs + 3, base_fs + 2,
            base_fs + 5, base_fs + 4,
            base_fs + 7, base_fs + 6,
            g_b16_off,
            g_b16_off + 2048,
            g_b16_off + 4096,
            g_b16_off + 6144,
            base_fs, base_fs + 1,
            base_fs + 2, base_fs + 3,
            base_fs + 4, base_fs + 5,
            base_fs + 6, base_fs + 7
        );
    }

    out.push_str(
        "    bar.sync 0;\n\
         \n\
         \x20   // Chunk-op warp partition: warp_m = warp>>2 (0..1 -> 32 rows), warp_n = warp&3 (0..3 -> 16 V cols)\n\
         \x20   shr.u32 %r16, %r5, 2;\n\
         \x20   and.b32 %r17, %r5, 3;\n\
         \x20   shl.b32 %r18, %r16, 5;\n\
         \x20   shl.b32 %r19, %r17, 4;\n\
         \n\
         \x20   mov.u64 %rd10, s_A;\n\
         \x20   mov.u64 %rd15, s_Db;\n\
         \x20   add.u32 %r20, %r18, %r7; mul.lo.u32 %r20, %r20, 272; shl.b32 %r21, %r8, 2; add.u32 %r20, %r20, %r21;\n\
         \x20   cvt.u64.u32 %rd9, %r20; add.u64 %rd9, %rd10, %rd9;\n\
         \x20   add.u32 %r20, %r19, %r7; mul.lo.u32 %r22, %r20, 272; add.u32 %r22, %r22, %r21;\n\
         \x20   cvt.u64.u32 %rd11, %r22; add.u64 %rd11, %rd12, %rd11;\n\
         \n\
         \x20   add.u32 %r20, %r18, %r7; mul.lo.u32 %r20, %r20, 144; add.u32 %r20, %r20, %r21;\n\
         \x20   cvt.u64.u32 %rd13, %r20; add.u64 %rd13, %rd10, %rd13;\n\
         \x20   add.u32 %r20, %r19, %r7; mul.lo.u32 %r22, %r20, 144; add.u32 %r22, %r22, %r21;\n\
         \x20   cvt.u64.u32 %rd14, %r22; add.u64 %rd14, %rd15, %rd14;\n\
         \n\
         \x20   add.u32 %r24, %r18, %r7;\n\
         \x20   shl.b32 %r25, %r8, 1; add.u32 %r25, %r19, %r25;\n\
         \x20   mul.lo.u32 %r26, %r25, 144; shl.b32 %r27, %r24, 1; add.u32 %r26, %r26, %r27;\n\
         \x20   cvt.u64.u32 %rd17, %r26; add.u64 %rd17, %rd15, %rd17;\n\
         \n\
         \x20   // 256-thread cp.async offsets for [64, 128] (4x 16-row stripes: r=tid>>4 in 0..15, col=tid&15)\n\
         \x20   shr.u32 %r26, %r4, 4;\n\
         \x20   and.b32 %r27, %r4, 15; shl.b32 %r27, %r27, 4;\n\
         \x20   shl.b32 %r29, %r26, 8; add.u32 %r29, %r29, %r27; cvt.u64.u32 %rd18, %r29;\n\
         \x20   mul.lo.u32 %r29, %r26, 272; add.u32 %r29, %r29, %r27; cvt.u64.u32 %rd19, %r29; add.u64 %rd19, %rd10, %rd19;\n\
         \n\
         \x20   // 256-thread cp.async offsets for [64, 64] M_intra (2x 32-row stripes) & [128, 64] K_hat^T (4x 32-row stripes)\n\
         \x20   shr.u32 %r26, %r4, 3;\n\
         \x20   and.b32 %r27, %r4, 7; shl.b32 %r29, %r27, 4;\n\
         \x20   shl.b32 %r30, %r26, 7; add.u32 %r31, %r30, %r29; cvt.u64.u32 %rd32, %r31;\n\
         \x20   mul.lo.u32 %r31, %r26, 144; add.u32 %r31, %r31, %r29; cvt.u64.u32 %rd33, %r31; add.u64 %rd33, %rd10, %rd33;\n\
         \x20   and.b32 %r31, %r26, 7; xor.b32 %r31, %r27, %r31; shl.b32 %r31, %r31, 4; add.u32 %r31, %r30, %r31;\n\
         \x20   cvt.u64.u32 %rd35, %r31; add.u64 %rd35, %rd10, %rd35;\n\
         \n\
         \x20   // Precompute K_hat^T read base & XOR mask for S update\n\
         \x20   shl.b32 %r34, %r48, 7; cvt.u64.u32 %rd26, %r34; add.u64 %rd26, %rd10, %rd26;\n\
         \x20   shl.b32 %r33, %r7, 4; shl.b32 %r34, %r8, 2; xor.b32 %r33, %r33, %r34;\n\
         \n\
         \x20   mov.u32 %r28, 0;\n\
         L_V64_CHUNK:\n\
         \x20   setp.ge.u32 %p0, %r28, %r1; @%p0 bra L_V64_STORE_S;\n\
         \x20   mul.lo.u32 %r29, %r28, %r46; add.u32 %r29, %r29, %r2;\n\
         \x20   mul.wide.u32 %rd20, %r29, 73728; add.u64 %rd20, %rd0, %rd20;\n\
         \n\
         \x20   // 2a. Load W[64, 128] -> s_A (4 cp.async per thread)\n\
         \x20   add.u64 %rd21, %rd20, 32768; add.u64 %rd21, %rd21, %rd18;\n\
         \x20   cp.async.cg.shared.global [%rd19 +     0], [%rd21 +     0], 16;\n\
         \x20   cp.async.cg.shared.global [%rd19 +  4352], [%rd21 +  4096], 16;\n\
         \x20   cp.async.cg.shared.global [%rd19 +  8704], [%rd21 +  8192], 16;\n\
         \x20   cp.async.cg.shared.global [%rd19 + 13056], [%rd21 + 12288], 16;\n\
         \x20   cp.async.commit_group; cp.async.wait_group 0; bar.sync 0;\n\
         \n\
         \x20   // 2b. Delta = U - W @ S\n\
         \x20   mov.u64 %rd21, %rd9; mov.u64 %rd22, %rd11;\n\
         \x20   mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0; mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;\n\
         \x20   mov.f32 %fa8, 0.0; mov.f32 %fa9, 0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0; mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;\n\
         \x20   mov.u32 %r30, 0;\n\
         L_V64_WS:\n\
         \x20   ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];\n\
         \x20   ld.shared.b32 %mb2, [%rd22 + 2176]; ld.shared.b32 %mb3, [%rd22 + 2192];\n\
         \x20   ld.shared.b32 %ma0, [%rd21 +    0]; ld.shared.b32 %ma1, [%rd21 + 2176];\n\
         \x20   ld.shared.b32 %ma2, [%rd21 +   16]; ld.shared.b32 %ma3, [%rd21 + 2192];\n\
         \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};\n\
         \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fa4, %fa5, %fa6, %fa7};\n\
         \x20   ld.shared.b32 %ma0, [%rd21 + 4352]; ld.shared.b32 %ma1, [%rd21 + 6528];\n\
         \x20   ld.shared.b32 %ma2, [%rd21 + 4368]; ld.shared.b32 %ma3, [%rd21 + 6544];\n\
         \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa8, %fa9, %fa10, %fa11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa8, %fa9, %fa10, %fa11};\n\
         \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa12, %fa13, %fa14, %fa15}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fa12, %fa13, %fa14, %fa15};\n\
         \x20   add.u64 %rd21, %rd21, 32; add.u64 %rd22, %rd22, 32;\n\
         \x20   add.u32 %r30, %r30, 1; setp.lt.u32 %p1, %r30, 8; @%p1 bra L_V64_WS;\n\
         \x20   bar.sync 0;\n\
         \n\
         \x20   // 2c. Overlap Q_hat[64, 128] -> s_A behind U load + s_Db write\n\
         \x20   add.u64 %rd21, %rd20, %rd18;\n\
         \x20   cp.async.cg.shared.global [%rd19 +     0], [%rd21 +     0], 16;\n\
         \x20   cp.async.cg.shared.global [%rd19 +  4352], [%rd21 +  4096], 16;\n\
         \x20   cp.async.cg.shared.global [%rd19 +  8704], [%rd21 +  8192], 16;\n\
         \x20   cp.async.cg.shared.global [%rd19 + 13056], [%rd21 + 12288], 16;\n\
         \x20   cp.async.commit_group;\n\
         \x20   shl.b32 %r31, %r24, 7; add.u32 %r31, %r31, %r9; add.u32 %r31, %r31, %r25;\n\
         \x20   cvt.u64.u32 %rd23, %r31; shl.b64 %rd23, %rd23, 1; add.u64 %rd23, %rd20, %rd23; add.u64 %rd23, %rd23, 49152;\n\
         \x20   ld.global.nc.b32 %pk0, [%rd23 +    0]; ld.global.nc.b32 %pk1, [%rd23 + 2048];\n\
         \x20   ld.global.nc.b32 %pk2, [%rd23 +   16]; ld.global.nc.b32 %pk3, [%rd23 + 2064];\n\
         \x20   shl.b32 %r32, %pk0, 16; mov.b32 %f0, %r32; sub.rn.f32 %fa0, %f0, %fa0;\n\
         \x20   and.b32 %r32, %pk0, 0xFFFF0000; mov.b32 %f1, %r32; sub.rn.f32 %fa1, %f1, %fa1;\n\
         \x20   shl.b32 %r32, %pk1, 16; mov.b32 %f2, %r32; sub.rn.f32 %fa2, %f2, %fa2;\n\
         \x20   and.b32 %r32, %pk1, 0xFFFF0000; mov.b32 %f3, %r32; sub.rn.f32 %fa3, %f3, %fa3;\n\
         \x20   shl.b32 %r32, %pk2, 16; mov.b32 %f4, %r32; sub.rn.f32 %fa4, %f4, %fa4;\n\
         \x20   and.b32 %r32, %pk2, 0xFFFF0000; mov.b32 %f5, %r32; sub.rn.f32 %fa5, %f5, %fa5;\n\
         \x20   shl.b32 %r32, %pk3, 16; mov.b32 %f6, %r32; sub.rn.f32 %fa6, %f6, %fa6;\n\
         \x20   and.b32 %r32, %pk3, 0xFFFF0000; mov.b32 %f7, %r32; sub.rn.f32 %fa7, %f7, %fa7;\n\
         \x20   cvt.rn.bf16x2.f32 %pk0, %fa1, %fa0; cvt.rn.bf16x2.f32 %pk1, %fa3, %fa2;\n\
         \x20   cvt.rn.bf16x2.f32 %pk2, %fa5, %fa4; cvt.rn.bf16x2.f32 %pk3, %fa7, %fa6;\n\
         \x20   and.b32 %r32, %pk0, 0xFFFF; st.shared.u16 [%rd17 +    0], %r32; shr.u32 %r32, %pk0, 16; st.shared.u16 [%rd17 +  144], %r32;\n\
         \x20   and.b32 %r32, %pk1, 0xFFFF; st.shared.u16 [%rd17 +   16], %r32; shr.u32 %r32, %pk1, 16; st.shared.u16 [%rd17 +  160], %r32;\n\
         \x20   and.b32 %r32, %pk2, 0xFFFF; st.shared.u16 [%rd17 + 1152], %r32; shr.u32 %r32, %pk2, 16; st.shared.u16 [%rd17 + 1296], %r32;\n\
         \x20   and.b32 %r32, %pk3, 0xFFFF; st.shared.u16 [%rd17 + 1168], %r32; shr.u32 %r32, %pk3, 16; st.shared.u16 [%rd17 + 1312], %r32;\n\
         \x20   ld.global.nc.b32 %pk0, [%rd23 + 4096]; ld.global.nc.b32 %pk1, [%rd23 + 6144];\n\
         \x20   ld.global.nc.b32 %pk2, [%rd23 + 4112]; ld.global.nc.b32 %pk3, [%rd23 + 6160];\n\
         \x20   shl.b32 %r32, %pk0, 16; mov.b32 %f0, %r32; sub.rn.f32 %fa8, %f0, %fa8;\n\
         \x20   and.b32 %r32, %pk0, 0xFFFF0000; mov.b32 %f1, %r32; sub.rn.f32 %fa9, %f1, %fa9;\n\
         \x20   shl.b32 %r32, %pk1, 16; mov.b32 %f2, %r32; sub.rn.f32 %fa10, %f2, %fa10;\n\
         \x20   and.b32 %r32, %pk1, 0xFFFF0000; mov.b32 %f3, %r32; sub.rn.f32 %fa11, %f3, %fa11;\n\
         \x20   shl.b32 %r32, %pk2, 16; mov.b32 %f4, %r32; sub.rn.f32 %fa12, %f4, %fa12;\n\
         \x20   and.b32 %r32, %pk2, 0xFFFF0000; mov.b32 %f5, %r32; sub.rn.f32 %fa13, %f5, %fa13;\n\
         \x20   shl.b32 %r32, %pk3, 16; mov.b32 %f6, %r32; sub.rn.f32 %fa14, %f6, %fa14;\n\
         \x20   and.b32 %r32, %pk3, 0xFFFF0000; mov.b32 %f7, %r32; sub.rn.f32 %fa15, %f7, %fa15;\n\
         \x20   cvt.rn.bf16x2.f32 %pk0, %fa9, %fa8; cvt.rn.bf16x2.f32 %pk1, %fa11, %fa10;\n\
         \x20   cvt.rn.bf16x2.f32 %pk2, %fa13, %fa12; cvt.rn.bf16x2.f32 %pk3, %fa15, %fa14;\n\
         \x20   and.b32 %r32, %pk0, 0xFFFF; st.shared.u16 [%rd17 +   32], %r32; shr.u32 %r32, %pk0, 16; st.shared.u16 [%rd17 +  176], %r32;\n\
         \x20   and.b32 %r32, %pk1, 0xFFFF; st.shared.u16 [%rd17 +   48], %r32; shr.u32 %r32, %pk1, 16; st.shared.u16 [%rd17 +  192], %r32;\n\
         \x20   and.b32 %r32, %pk2, 0xFFFF; st.shared.u16 [%rd17 + 1184], %r32; shr.u32 %r32, %pk2, 16; st.shared.u16 [%rd17 + 1328], %r32;\n\
         \x20   and.b32 %r32, %pk3, 0xFFFF; st.shared.u16 [%rd17 + 1200], %r32; shr.u32 %r32, %pk3, 16; st.shared.u16 [%rd17 + 1344], %r32;\n\
         \x20   cp.async.wait_group 0; bar.sync 0;\n\
         \n\
         \x20   // 2d. O_inter = Q_hat @ S\n\
         \x20   mov.u64 %rd21, %rd9; mov.u64 %rd22, %rd11;\n\
         \x20   mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0; mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;\n\
         \x20   mov.f32 %fa8, 0.0; mov.f32 %fa9, 0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0; mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;\n\
         \x20   mov.u32 %r30, 0;\n\
         L_V64_QS:\n\
         \x20   ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];\n\
         \x20   ld.shared.b32 %mb2, [%rd22 + 2176]; ld.shared.b32 %mb3, [%rd22 + 2192];\n\
         \x20   ld.shared.b32 %ma0, [%rd21 +    0]; ld.shared.b32 %ma1, [%rd21 + 2176];\n\
         \x20   ld.shared.b32 %ma2, [%rd21 +   16]; ld.shared.b32 %ma3, [%rd21 + 2192];\n\
         \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};\n\
         \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fa4, %fa5, %fa6, %fa7};\n\
         \x20   ld.shared.b32 %ma0, [%rd21 + 4352]; ld.shared.b32 %ma1, [%rd21 + 6528];\n\
         \x20   ld.shared.b32 %ma2, [%rd21 + 4368]; ld.shared.b32 %ma3, [%rd21 + 6544];\n\
         \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa8, %fa9, %fa10, %fa11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa8, %fa9, %fa10, %fa11};\n\
         \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa12, %fa13, %fa14, %fa15}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fa12, %fa13, %fa14, %fa15};\n\
         \x20   add.u64 %rd21, %rd21, 32; add.u64 %rd22, %rd22, 32;\n\
         \x20   add.u32 %r30, %r30, 1; setp.lt.u32 %p1, %r30, 8; @%p1 bra L_V64_QS;\n\
         \x20   bar.sync 0;\n\
         \n\
         \x20   // 2e. Load M_intra[64, 64] -> s_A (2 cp.async per thread)\n\
         \x20   add.u64 %rd21, %rd20, 65536; add.u64 %rd21, %rd21, %rd32;\n\
         \x20   cp.async.cg.shared.global [%rd33 +    0], [%rd21 +    0], 16;\n\
         \x20   cp.async.cg.shared.global [%rd33 + 4608], [%rd21 + 4096], 16;\n\
         \x20   cp.async.commit_group; cp.async.wait_group 0; bar.sync 0;\n\
         \n\
         \x20   // 2f. O += M_intra @ Delta\n\
         \x20   mov.u64 %rd21, %rd13; mov.u64 %rd22, %rd14;\n\
         \x20   shl.b32 %r31, %r16, 1; add.u32 %r32, %r31, 1;\n\
         \x20   mov.u32 %r30, 0;\n\
         L_V64_MD:\n\
         \x20   setp.gt.u32 %p1, %r30, %r32; @%p1 bra L_V64_MD_DONE;\n\
         \x20   ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];\n\
         \x20   ld.shared.b32 %mb2, [%rd22 + 1152]; ld.shared.b32 %mb3, [%rd22 + 1168];\n\
         \x20   setp.le.u32 %p2, %r30, %r31; @!%p2 bra L_V64_MD_T1;\n\
         \x20   ld.shared.b32 %ma0, [%rd21 +    0]; ld.shared.b32 %ma1, [%rd21 + 1152];\n\
         \x20   ld.shared.b32 %ma2, [%rd21 +   16]; ld.shared.b32 %ma3, [%rd21 + 1168];\n\
         \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};\n\
         \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fa4, %fa5, %fa6, %fa7};\n\
         L_V64_MD_T1:\n\
         \x20   ld.shared.b32 %ma0, [%rd21 + 2304]; ld.shared.b32 %ma1, [%rd21 + 3456];\n\
         \x20   ld.shared.b32 %ma2, [%rd21 + 2320]; ld.shared.b32 %ma3, [%rd21 + 3472];\n\
         \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa8, %fa9, %fa10, %fa11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa8, %fa9, %fa10, %fa11};\n\
         \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa12, %fa13, %fa14, %fa15}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fa12, %fa13, %fa14, %fa15};\n\
         \x20   add.u64 %rd21, %rd21, 32; add.u64 %rd22, %rd22, 32;\n\
         \x20   add.u32 %r30, %r30, 1; setp.lt.u32 %p1, %r30, 4; @%p1 bra L_V64_MD;\n\
         L_V64_MD_DONE:\n\
         \x20   bar.sync 0;\n\
         \n\
         \x20   // 2g. Overlap K_hat^T[128, 64] -> s_A (4 cp.async per thread) behind O global stores!\n\
         \x20   add.u64 %rd21, %rd20, 16384; add.u64 %rd21, %rd21, %rd32;\n\
         \x20   cp.async.cg.shared.global [%rd35 +     0], [%rd21 +     0], 16;\n\
         \x20   cp.async.cg.shared.global [%rd35 +  4096], [%rd21 +  4096], 16;\n\
         \x20   cp.async.cg.shared.global [%rd35 +  8192], [%rd21 +  8192], 16;\n\
         \x20   cp.async.cg.shared.global [%rd35 + 12288], [%rd21 + 12288], 16;\n\
         \x20   cp.async.commit_group;\n\
         \n\
         \x20   shl.b32 %r32, %r28, 6; add.u32 %r32, %r32, %r24;\n\
         \x20   shl.b32 %r35, %r2, 7; add.u32 %r35, %r35, %r9; add.u32 %r35, %r35, %r25;\n\
         \x20   add.u32 %r36, %r32, 0; setp.lt.u32 %p2, %r36, %r0; @!%p2 bra L_V64_O0;\n\
         \x20   mul.lo.u32 %r37, %r36, %r47; add.u32 %r37, %r37, %r35; cvt.u64.u32 %rd24, %r37; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd3, %rd24;\n\
         \x20   st.global.v2.f32 [%rd24 +  0], {%fa0, %fa1}; st.global.v2.f32 [%rd24 + 32], {%fa4, %fa5};\n\
         L_V64_O0:\n\
         \x20   add.u32 %r36, %r32, 8; setp.lt.u32 %p2, %r36, %r0; @!%p2 bra L_V64_O1;\n\
         \x20   mul.lo.u32 %r37, %r36, %r47; add.u32 %r37, %r37, %r35; cvt.u64.u32 %rd24, %r37; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd3, %rd24;\n\
         \x20   st.global.v2.f32 [%rd24 +  0], {%fa2, %fa3}; st.global.v2.f32 [%rd24 + 32], {%fa6, %fa7};\n\
         L_V64_O1:\n\
         \x20   add.u32 %r36, %r32, 16; setp.lt.u32 %p2, %r36, %r0; @!%p2 bra L_V64_O2;\n\
         \x20   mul.lo.u32 %r37, %r36, %r47; add.u32 %r37, %r37, %r35; cvt.u64.u32 %rd24, %r37; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd3, %rd24;\n\
         \x20   st.global.v2.f32 [%rd24 +  0], {%fa8, %fa9}; st.global.v2.f32 [%rd24 + 32], {%fa12, %fa13};\n\
         L_V64_O2:\n\
         \x20   add.u32 %r36, %r32, 24; setp.lt.u32 %p2, %r36, %r0; @!%p2 bra L_V64_O3;\n\
         \x20   mul.lo.u32 %r37, %r36, %r47; add.u32 %r37, %r37, %r35; cvt.u64.u32 %rd24, %r37; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd3, %rd24;\n\
         \x20   st.global.v2.f32 [%rd24 +  0], {%fa10, %fa11}; st.global.v2.f32 [%rd24 + 32], {%fa14, %fa15};\n\
         L_V64_O3:\n\
         \n\
         \x20   // 2h. Register-resident S[128, 64] = dec * S + K_hat^T[128, 64] @ Delta[64, 64]!\n\
         \x20   cvt.u64.u32 %rd25, %r29; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd1, %rd25;\n\
         \x20   ld.global.nc.f32 %f9, [%rd25];\n\
         \x20   cp.async.wait_group 0; bar.sync 0;\n",
    );
    // Multiply all 32 register-resident S elements by decay %f9
    for i in 0..32usize {
        let _ = writeln!(out, "    mul.rn.f32 %fs{i}, %fs{i}, %f9;");
    }
    // 4 k-slices of 16 (kt=0..3): load A once (8 regs: 2 m=16 tiles), reuse across all 4 n=8 V-tiles!
    for kt in 0..4usize {
        let m0 = kt * 32;
        let m1 = m0 + 16;
        let _ = writeln!(
            out,
            "    xor.b32 %r40, %r33, {m0}; cvt.u64.u32 %rd29, %r40; add.u64 %rd29, %rd26, %rd29;\n\
             \x20   xor.b32 %r41, %r33, {m1}; cvt.u64.u32 %rd16, %r41; add.u64 %rd16, %rd26, %rd16;\n\
             \x20   ld.shared.b32 %ma0, [%rd29 +    0]; ld.shared.b32 %ma1, [%rd29 + 1024];\n\
             \x20   ld.shared.b32 %ma2, [%rd16 +    0]; ld.shared.b32 %ma3, [%rd16 + 1024];\n\
             \x20   ld.shared.b32 %ma4, [%rd29 + 2048]; ld.shared.b32 %ma5, [%rd29 + 3072];\n\
             \x20   ld.shared.b32 %ma6, [%rd16 + 2048]; ld.shared.b32 %ma7, [%rd16 + 3072];"
        );
        for nt in 0..4usize {
            let b = nt * 8;
            let v_add = nt * 8;
            let kb0 = kt * 32;
            let kb1 = kb0 + 16;
            let _ = writeln!(
                out,
                "    add.u32 %r36, %r49, {v_add}; add.u32 %r36, %r36, %r7; mul.lo.u32 %r35, %r36, 144; shl.b32 %r36, %r8, 2; add.u32 %r35, %r35, %r36;\n\
                 \x20   cvt.u64.u32 %rd28, %r35; add.u64 %rd28, %rd15, %rd28;\n\
                 \x20   ld.shared.b32 %mb0, [%rd28 + {kb0}]; ld.shared.b32 %mb1, [%rd28 + {kb1}];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fs{}, %fs{}, %fs{}, %fs{}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fs{}, %fs{}, %fs{}, %fs{}}};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fs{}, %fs{}, %fs{}, %fs{}}}, {{%ma4, %ma5, %ma6, %ma7}}, {{%mb0, %mb1}}, {{%fs{}, %fs{}, %fs{}, %fs{}}};",
                b, b + 1, b + 2, b + 3, b, b + 1, b + 2, b + 3,
                b + 4, b + 5, b + 6, b + 7, b + 4, b + 5, b + 6, b + 7
            );
        }
    }
    // Quantize updated %fs<32> to BF16 and refresh s_Sb[64, 128] (and round %fs in-place if p_bf16)
    for nt in 0..4usize {
        let b = nt * 8;
        let v_add = nt * 8;
        let _ = writeln!(
            out,
            "    cvt.rn.bf16x2.f32 %pk0, %fs{}, %fs{};\n\
             \x20   cvt.rn.bf16x2.f32 %pk1, %fs{}, %fs{};\n\
             \x20   cvt.rn.bf16x2.f32 %pk2, %fs{}, %fs{};\n\
             \x20   cvt.rn.bf16x2.f32 %pk3, %fs{}, %fs{};\n\
             \x20   @%p_bf16 shl.b32 %r40, %pk0, 16; @%p_bf16 mov.b32 %fs{}, %r40; @%p_bf16 and.b32 %r40, %pk0, 0xFFFF0000; @%p_bf16 mov.b32 %fs{}, %r40;\n\
             \x20   @%p_bf16 shl.b32 %r40, %pk1, 16; @%p_bf16 mov.b32 %fs{}, %r40; @%p_bf16 and.b32 %r40, %pk1, 0xFFFF0000; @%p_bf16 mov.b32 %fs{}, %r40;\n\
             \x20   @%p_bf16 shl.b32 %r40, %pk2, 16; @%p_bf16 mov.b32 %fs{}, %r40; @%p_bf16 and.b32 %r40, %pk2, 0xFFFF0000; @%p_bf16 mov.b32 %fs{}, %r40;\n\
             \x20   @%p_bf16 shl.b32 %r40, %pk3, 16; @%p_bf16 mov.b32 %fs{}, %r40; @%p_bf16 and.b32 %r40, %pk3, 0xFFFF0000; @%p_bf16 mov.b32 %fs{}, %r40;\n\
             \x20   add.u32 %r35, %r50, {v_add}; mul.lo.u32 %r35, %r35, 272; shl.b32 %r36, %r48, 1; add.u32 %r35, %r35, %r36;\n\
             \x20   cvt.u64.u32 %rd30, %r35; add.u64 %rd30, %rd12, %rd30;\n\
             \x20   and.b32 %r40, %pk0, 0xFFFF; st.shared.u16 [%rd30 +   0], %r40; shr.u32 %r40, %pk0, 16; st.shared.u16 [%rd30 + 272], %r40;\n\
             \x20   and.b32 %r40, %pk1, 0xFFFF; st.shared.u16 [%rd30 +  16], %r40; shr.u32 %r40, %pk1, 16; st.shared.u16 [%rd30 + 288], %r40;\n\
             \x20   and.b32 %r40, %pk2, 0xFFFF; st.shared.u16 [%rd30 +  32], %r40; shr.u32 %r40, %pk2, 16; st.shared.u16 [%rd30 + 304], %r40;\n\
             \x20   and.b32 %r40, %pk3, 0xFFFF; st.shared.u16 [%rd30 +  48], %r40; shr.u32 %r40, %pk3, 16; st.shared.u16 [%rd30 + 320], %r40;",
            b + 1, b, b + 3, b + 2, b + 5, b + 4, b + 7, b + 6,
            b, b + 1, b + 2, b + 3, b + 4, b + 5, b + 6, b + 7
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
         \x20   add.u32 %r28, %r28, 1;\n\
         \x20   bra L_V64_CHUNK;\n\
         \n\
         L_V64_STORE_S:\n",
    );
    // Store register-resident %fs<32> directly to p_state
    for nt in 0..4usize {
        let b = nt * 8;
        let g_f32_off = nt * 32;
        let g_b16_off = nt * 16;
        let _ = writeln!(
            out,
            "    @%p_bf16 bra L_V64_STS_B16_{nt};\n\
             \x20   st.global.v2.f32 [%rd4 + {}], {{%fs{}, %fs{}}};\n\
             \x20   st.global.v2.f32 [%rd4 + {}], {{%fs{}, %fs{}}};\n\
             \x20   st.global.v2.f32 [%rd4 + {}], {{%fs{}, %fs{}}};\n\
             \x20   st.global.v2.f32 [%rd4 + {}], {{%fs{}, %fs{}}};\n\
             \x20   bra L_V64_STS_DONE_{nt};\n\
             L_V64_STS_B16_{nt}:\n\
             \x20   cvt.rn.bf16x2.f32 %pk0, %fs{}, %fs{}; st.global.b32 [%rd4 + {}], %pk0;\n\
             \x20   cvt.rn.bf16x2.f32 %pk1, %fs{}, %fs{}; st.global.b32 [%rd4 + {}], %pk1;\n\
             \x20   cvt.rn.bf16x2.f32 %pk2, %fs{}, %fs{}; st.global.b32 [%rd4 + {}], %pk2;\n\
             \x20   cvt.rn.bf16x2.f32 %pk3, %fs{}, %fs{}; st.global.b32 [%rd4 + {}], %pk3;\n\
             L_V64_STS_DONE_{nt}:",
            g_f32_off, b, b + 1,
            g_f32_off + 4096, b + 2, b + 3,
            g_f32_off + 8192, b + 4, b + 5,
            g_f32_off + 12288, b + 6, b + 7,
            b + 1, b, g_b16_off,
            b + 3, b + 2, g_b16_off + 2048,
            b + 5, b + 4, g_b16_off + 4096,
            b + 7, b + 6, g_b16_off + 6144
        );
    }
    out.push_str("    ret;\n}\n");
}

/// Emit complete PTX 8.0 (`sm_80`) module for `ptx_sm120_fast25`.
pub fn generate_ptx_sm120_fast25() -> String {
    let mut out = String::with_capacity(64 * 1024);
    out.push_str(".version 8.0\n.target sm_80\n.address_size 64\n\n");
    emit_flash_64q32k_kernel(&mut out);
    emit_gdn_wy_scan_v64_kernel(&mut out);
    out
}
