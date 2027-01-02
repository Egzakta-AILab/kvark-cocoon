//! Wave-11 Hopper `sm_90a` Zero-C7511 Native Warpgroup WGMMA Suite (`ptx_dsv41_sm90a_wgmma.rs`)
//! for official `DeepSeek-V4.1-Flash-1214` (formally verified in `proofs/Dsv41PcieRoofline.lean`
//! Theorems 60-71).
//!
//! Eliminates Wave-10's `ptxas (C7511)` WGMMA pipeline serialization and unlocks Hopper H200/H100
//! full Tensor Core + HBM3e throughput across every compute-dominant projection:
//! 1. `dsv41_wgmma_fp8_b32_gemm_x64_n128_f32` & `dsv41_wgmma_fp8_b32_gemm_x64_n64_f32`:
//!    Flipped `A = X (64 toks)`, `B = W (128/64 cols)`, `m64n{128,64}k32`, 2-stage `cp.async.cg`,
//!    ZERO `s_xs` SMEM, ZERO epilogue SMEM transpose, 1 `bar.sync 0` per `K=128`, 2D L2 swizzling,
//!    `.maxntid 128, 1, 1` `.minnctapersm 2` -> `0` spills, `0` `C7511`, `0-ULP` across `M = 1..4096`!
//! 2. `dsv41_wgmma_fp8_b32_grouped_wo_a_x64_n128_f32`:
//!    Flipped `A = X (64 toks)`, `B = W (128 cols)`, `m64n128k32`, `ng in {2, 4, 8}`, ZERO `s_xs`,
//!    ZERO epilogue transpose, 1 `bar.sync 0` per `K=128`, `0-ULP` across `TP = 1/2/4` & `M = 1..4096`!
//! 3. `dsv41_wgmma_bf16_gemm_64x128_f32`:
//!    Native Hopper `sm_90a` `wgmma.m64n128k16.f32.bf16.bf16` BF16 LM-Head (`scale_d = 1`, ZERO `%ft`
//!    temp regs, `48 KiB` static SMEM, 2D L2 swizzling, upper-64 col guard for `N % 64 == 0` covering
//!    `TP=1 (129280)`, `TP=2 (64640)`, `TP=4 (32320)`, and `65536`), `0-ULP` across `M = 1..4096`!
//! 4. `dsv41_wgmma_mxfp4_moe_gu_swiglu_quant_bm{8,32,64}_tc` &
//!    `dsv41_wgmma_mxfp4_moe_down_scatter_bm{8,32,64}_tc`:
//!    True double-buffered `s_w[0..2]` + 3-stage `cp.async.cg` `s_x[0..3]` + 4-subblock interleaved
//!    MXFP4 global-load & `prmt.b32` unpack overlapped 100% behind WGMMA, single `%ft` bank +
//!    `.maxntid 128, 1, 1` -> `0` spills, `0` `C7511`, `<= 45.3 KiB` static SMEM, `0-ULP` across `BM=8/32/64`!
//! 5. `dsv41_wgmma_fp8_b32_gemm_m64_adapt_f32` & `dsv41_wgmma_fp8_b32_grouped_wo_a_m64_adapt_f32`:
//!    Low-M (`M <= 8`) / fallback adaptive `m64n{8,16,32,64}k32` upgraded with `.maxntid 128, 1, 1` and
//!    single `%ft<32>` bank -> `0` `C7511`!
//!
//! All kernels:
//! - Pure ASCII PTX 8.4 / `sm_90a`, explicit `.rn`, zero bare f32 ops
//! - Static SMEM `<= 49,152 B` (`48 KiB`, zero dynamic SMEM)
//! - Loaded and dispatched ONLY on Hopper (`cc == 9.0`); Blackwell `sm_120a` and Ada `sm_89` untouched.

use std::fmt::Write;

pub fn build_dsv41_sm90a_wgmma_ptx() -> String {
    let mut s = String::with_capacity(640 * 1024);
    s.push_str(".version 8.4\n.target sm_90a\n.address_size 64\n\n");
    emit_wgmma_fp8_x64_dense(&mut s, 128, false);
    emit_wgmma_fp8_x64_dense(&mut s, 64, false);
    emit_wgmma_fp8_x64_dense(&mut s, 64, true);
    emit_wgmma_fp8_x64_dense(&mut s, 32, false);
    emit_wgmma_fp8_x64_dual(&mut s, 64, false);
    emit_wgmma_fp8_x64_dual(&mut s, 64, true);
    emit_wgmma_fp8_x64_dual(&mut s, 32, false);
    emit_wgmma_fp8_x64_dual(&mut s, 32, true);
    emit_wgmma_fp8_wo_a_x64(&mut s, 128, false);
    emit_wgmma_fp8_wo_a_x64(&mut s, 64, false);
    emit_wgmma_fp8_wo_a_x64(&mut s, 64, true);
    emit_wgmma_fp8_wo_a_x64(&mut s, 32, false);
    emit_splitk4_reduce_f32(&mut s);
    emit_wgmma_bf16_64x128(&mut s);
    emit_wgmma_bf16_64x16_sk8(&mut s);
    emit_splitk8_reduce_f32(&mut s);
    emit_wgmma_fp8_dense_gemm(&mut s);
    emit_wgmma_fp8_grouped_wo_a(&mut s);
    for bm in [8usize, 16, 32, 64] {
        emit_wgmma_mxfp4_moe_gu(&mut s, bm);
    }
    for bm in [8usize, 16, 32, 64] {
        emit_wgmma_mxfp4_moe_down(&mut s, bm);
    }
    emit_unpack_mxfp4_expert_blob_to_e4m3(&mut s);
    for bm in [32usize, 64] {
        emit_wgmma_fp8_e4m3_moe_gu(&mut s, bm);
    }
    for bm in [32usize, 64] {
        emit_wgmma_fp8_e4m3_moe_down(&mut s, bm);
    }
    s
}

/// Exact IEEE UE8M0 byte -> f32 decode (`0 -> 2^-127 = 0x00400000`, `e > 0 -> e << 23`).
fn emit_ue8m0_to_f32(s: &mut String, byte_reg: &str, tmp_u32: &str, pred: &str, dst_f32: &str) {
    let _ = writeln!(
        s,
        "    setp.eq.u32 {pred}, {byte_reg}, 0; shl.b32 {tmp_u32}, {byte_reg}, 23; selp.u32 {tmp_u32}, 0x00400000, {tmp_u32}, {pred}; mov.b32 {dst_f32}, {tmp_u32};"
    );
}

/// Decode 4 packed UE8M0 bytes in `src_u32` -> `(%f0, %f1, %f2, %f3)`.
fn emit_decode_4_ue8m0(
    s: &mut String,
    src_u32: &str,
    tmp_u32: &str,
    pred: &str,
    f0: &str,
    f1: &str,
    f2: &str,
    f3: &str,
) {
    let _ = writeln!(s, "    and.b32 {tmp_u32}, {src_u32}, 0xFF;");
    emit_ue8m0_to_f32(s, tmp_u32, tmp_u32, pred, f0);
    let _ = writeln!(s, "    bfe.u32 {tmp_u32}, {src_u32}, 8, 8;");
    emit_ue8m0_to_f32(s, tmp_u32, tmp_u32, pred, f1);
    let _ = writeln!(s, "    bfe.u32 {tmp_u32}, {src_u32}, 16, 8;");
    emit_ue8m0_to_f32(s, tmp_u32, tmp_u32, pred, f2);
    let _ = writeln!(s, "    shr.u32 {tmp_u32}, {src_u32}, 24;");
    emit_ue8m0_to_f32(s, tmp_u32, tmp_u32, pred, f3);
}

/// Format comma-separated `%ft{start}..%ft{start+count-1}`.
fn ft_list(start: usize, count: usize) -> String {
    let mut out = String::with_capacity(count * 5);
    for i in 0..count {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "%ft{}", start + i);
    }
    out
}

/// Format comma-separated `%{pfx}{start}..%{pfx}{start+count-1}`.
fn reg_list(pfx: &str, start: usize, count: usize) -> String {
    let mut out = String::with_capacity(count * 5);
    for i in 0..count {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "%{pfx}{}", start + i);
    }
    out
}

/// Emit `wgmma.mma_async.sync.aligned.m64n{n}k32.f32.e4m3.e4m3`.
fn emit_wgmma_inst(s: &mut String, n: usize, ft_start: usize, da: &str, db: &str) {
    let n_regs = n / 2;
    let regs = ft_list(ft_start, n_regs);
    let _ = writeln!(
        s,
        "    wgmma.mma_async.sync.aligned.m64n{n}k32.f32.e4m3.e4m3 {{{regs}}}, {da}, {db}, 0, 1, 1;"
    );
}

/// Emit `wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16` accumulating directly into `%fa0..63`.
fn emit_wgmma_bf16_n128(s: &mut String, da: &str, db: &str) {
    let regs = reg_list("fa", 0, 64);
    let _ = writeln!(
        s,
        "    wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {{{regs}}}, {da}, {db}, 1, 1, 1, 0, 0;"
    );
}

/// Emit `wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16` accumulating directly into `%fa0..7`.
fn emit_wgmma_bf16_n16(s: &mut String, da: &str, db: &str) {
    let regs = reg_list("fa", 0, 8);
    let _ = writeln!(
        s,
        "    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {{{regs}}}, {da}, {db}, 1, 1, 1, 0, 0;"
    );
}

/// Emit scaled FMA for ONE `k32` sub-block of uniform-warp-scale FP8 (`row_lo` & `row_hi` share `fws`).
fn emit_fp8_scale_fma(
    s: &mut String,
    acc_pfx: &str,
    ft_start: usize,
    n_cols: usize,
    fws: &str,
    xs_off: usize,
) {
    let nj = n_cols / 8;
    for j in 0..nj {
        let a = j * 4;
        let t = ft_start + j * 4;
        let off = xs_off + j * 32;
        let _ = writeln!(
            s,
            "    ld.shared.v2.f32 {{%fas0, %fas1}}, [%rd_xsr + {off}];\n\
             \x20   mul.rn.f32 %fsc0, {fws}, %fas0; mul.rn.f32 %fsc1, {fws}, %fas1;\n\
             \x20   fma.rn.f32 %{acc_pfx}{a0}, %ft{t0}, %fsc0, %{acc_pfx}{a0}; fma.rn.f32 %{acc_pfx}{a1}, %ft{t1}, %fsc1, %{acc_pfx}{a1};\n\
             \x20   fma.rn.f32 %{acc_pfx}{a2}, %ft{t2}, %fsc0, %{acc_pfx}{a2}; fma.rn.f32 %{acc_pfx}{a3}, %ft{t3}, %fsc1, %{acc_pfx}{a3};",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
            t0 = t, t1 = t + 1, t2 = t + 2, t3 = t + 3,
        );
    }
}

/// Emit scaled FMA for ONE `k32` sub-block of per-row-scale MXFP4 (`row_lo` uses `fws_lo`, `row_hi` uses `fws_hi`),
/// with Wave-12f uniform zero-divergence `mcnt` early-exit (`@!%p_gt{8*j}`, Lean 4 Theorem 92, `0-ULP`!).
#[allow(clippy::too_many_arguments)]
fn emit_mxfp4_scale_fma(
    s: &mut String,
    end_lbl: &str,
    acc_pfx: &str,
    ft_start: usize,
    n_cols: usize,
    fws_lo: &str,
    fws_hi: &str,
    xs_off: usize,
) {
    let nj = n_cols / 8;
    for j in 0..nj {
        if j > 0 {
            let thresh = j * 8;
            let _ = writeln!(s, "    @!%p_gt{thresh} bra {end_lbl};");
        }
        let a = j * 4;
        let t = ft_start + j * 4;
        let off = xs_off + j * 32;
        let _ = writeln!(
            s,
            "    ld.shared.v2.f32 {{%fas0, %fas1}}, [%rd_xsr + {off}];\n\
             \x20   mul.rn.f32 %fsc0, {fws_lo}, %fas0; mul.rn.f32 %fsc1, {fws_lo}, %fas1;\n\
             \x20   fma.rn.f32 %{acc_pfx}{a0}, %ft{t0}, %fsc0, %{acc_pfx}{a0}; fma.rn.f32 %{acc_pfx}{a1}, %ft{t1}, %fsc1, %{acc_pfx}{a1};\n\
             \x20   mul.rn.f32 %fsc0, {fws_hi}, %fas0; mul.rn.f32 %fsc1, {fws_hi}, %fas1;\n\
             \x20   fma.rn.f32 %{acc_pfx}{a2}, %ft{t2}, %fsc0, %{acc_pfx}{a2}; fma.rn.f32 %{acc_pfx}{a3}, %ft{t3}, %fsc1, %{acc_pfx}{a3};",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
            t0 = t, t1 = t + 1, t2 = t + 2, t3 = t + 3,
        );
    }
    if nj > 1 {
        let _ = writeln!(s, "{end_lbl}:");
    }
}

/// Wave-12f 10-instr `lop3.b32 (0xF8)` MXFP4 unpack: 8 packed bytes `(%raw0, %raw1)` -> 16 exact E4M3 bytes
/// `(%e0..%e3)` using preloaded `%r_lut0 = 0x3C383000`, `%r_lut1 = 0x4C484440`, `%r_m80 = 0x80808080` (Theorem 92!).
fn emit_mxfp4_8b_to_16_e4m3(s: &mut String, raw0: &str, raw1: &str) {
    let _ = writeln!(
        s,
        "    and.b32 %pm0, {raw0}, 0x7777; prmt.b32 %pm2, %r_lut0, %r_lut1, %pm0;\n\
         \x20   shr.u32 %pm1, {raw0}, 16; and.b32 %pm1, %pm1, 0x7777; prmt.b32 %pm3, %r_lut0, %r_lut1, %pm1;\n\
         \x20   shl.b32 %pse, {raw0}, 4; prmt.b32 %psg0, %pse, {raw0}, 0x5140; prmt.b32 %psg1, %pse, {raw0}, 0x7362;\n\
         \x20   lop3.b32 %e0, %pm2, %psg0, %r_m80, 0xF8; lop3.b32 %e1, %pm3, %psg1, %r_m80, 0xF8;\n\
         \x20   and.b32 %pm0, {raw1}, 0x7777; prmt.b32 %pm2, %r_lut0, %r_lut1, %pm0;\n\
         \x20   shr.u32 %pm1, {raw1}, 16; and.b32 %pm1, %pm1, 0x7777; prmt.b32 %pm3, %r_lut0, %r_lut1, %pm1;\n\
         \x20   shl.b32 %pse, {raw1}, 4; prmt.b32 %psg0, %pse, {raw1}, 0x5140; prmt.b32 %psg1, %pse, {raw1}, 0x7362;\n\
         \x20   lop3.b32 %e2, %pm2, %psg0, %r_m80, 0xF8; lop3.b32 %e3, %pm3, %psg1, %r_m80, 0xF8;"
    );
}

/// Wave-12/12f 128-bit Coalesced L2-Streaming (`.cg`) MXFP4 Load & Unpack (`2x ld.global.cg.v4.u32`, Theorems 76 & 92):
/// `4` threads/row x `16 B` = `64 B/row`, `32` rows/load (`%r_wr32 = tid>>2`, `%r_wc4 = tid&3`),
/// `2` loads cover all `64` rows -> `4` bank-conflict-free `st.shared.v4.b32` into 128B-swizzled
/// `sw_lo`/`sw_hi` (`+0` for rows `0..31`, `+4096` for rows `32..63`).
fn emit_load_unpack_mxfp4_64x128_v4(
    s: &mut String,
    w_base: &str,
    kb_w_off: &str,
    sw_lo: &str,
    sw_hi: &str,
) {
    let _ = writeln!(
        s,
        "    add.u64 %rd_wt, {w_base}, {kb_w_off};\n\
         \x20   ld.global.nc.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd_wt];\n\
         \x20   add.u64 %rd_wt, %rd_wt, %rd_wstep;\n\
         \x20   ld.global.nc.v4.u32 {{%rw4, %rw5, %rw6, %rw7}}, [%rd_wt];"
    );
    emit_mxfp4_8b_to_16_e4m3(s, "%rw0", "%rw1");
    let _ = writeln!(s, "    st.shared.v4.b32 [{sw_lo} +    0], {{%e0, %e1, %e2, %e3}};");
    emit_mxfp4_8b_to_16_e4m3(s, "%rw2", "%rw3");
    let _ = writeln!(s, "    st.shared.v4.b32 [{sw_hi} +    0], {{%e0, %e1, %e2, %e3}};");
    emit_mxfp4_8b_to_16_e4m3(s, "%rw4", "%rw5");
    let _ = writeln!(s, "    st.shared.v4.b32 [{sw_lo} + 4096], {{%e0, %e1, %e2, %e3}};");
    emit_mxfp4_8b_to_16_e4m3(s, "%rw6", "%rw7");
    let _ = writeln!(s, "    st.shared.v4.b32 [{sw_hi} + 4096], {{%e0, %e1, %e2, %e3}};");
}

/// Emit ONE stage (`sub in 0..4`) of Wave-12/12f 128-bit `.nc` `v4.u32` deferred-unpack MXFP4 HBM3e overlap:
/// - `sub == 0`: issue ONLY the `2x ld.global.nc.v4.u32 {%rw0..7}` fetches (100% HBM3e latency hidden!).
/// - `sub == 1`: no-op (let 128-bit HBM3e loads complete in flight!).
/// - `sub == 2`: unpack rows `0..31` (`%rw0..3` -> `[sw_lo + 0, sw_hi + 0]`).
/// - `sub == 3`: unpack rows `32..63` (`%rw4..7` -> `[sw_lo + 4096, sw_hi + 4096]`).
#[allow(clippy::too_many_arguments)]
fn emit_mxfp4_overlap_strip_v4(
    s: &mut String,
    pred_guard: Option<&str>,
    w_base: &str,
    kb_w_off: &str,
    sw_lo: &str,
    sw_hi: &str,
    strip: usize,
    lbl_skip: &str,
) {
    if strip == 1 {
        return;
    }
    if let Some(pg) = pred_guard {
        let _ = writeln!(s, "    @!{pg} bra {lbl_skip};");
    }
    match strip {
        0 => {
            let _ = writeln!(
                s,
                "    add.u64 %rd_wt, {w_base}, {kb_w_off};\n\
                 \x20   ld.global.nc.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd_wt];\n\
                 \x20   add.u64 %rd_wt, %rd_wt, %rd_wstep;\n\
                 \x20   ld.global.nc.v4.u32 {{%rw4, %rw5, %rw6, %rw7}}, [%rd_wt];"
            );
        }
        2 => {
            emit_mxfp4_8b_to_16_e4m3(s, "%rw0", "%rw1");
            let _ = writeln!(s, "    st.shared.v4.b32 [{sw_lo} +    0], {{%e0, %e1, %e2, %e3}};");
            emit_mxfp4_8b_to_16_e4m3(s, "%rw2", "%rw3");
            let _ = writeln!(s, "    st.shared.v4.b32 [{sw_hi} +    0], {{%e0, %e1, %e2, %e3}};");
        }
        _ => {
            emit_mxfp4_8b_to_16_e4m3(s, "%rw4", "%rw5");
            let _ = writeln!(s, "    st.shared.v4.b32 [{sw_lo} + 4096], {{%e0, %e1, %e2, %e3}};");
            emit_mxfp4_8b_to_16_e4m3(s, "%rw6", "%rw7");
            let _ = writeln!(s, "    st.shared.v4.b32 [{sw_hi} + 4096], {{%e0, %e1, %e2, %e3}};");
        }
    }
    if pred_guard.is_some() {
        let _ = writeln!(s, "{lbl_skip}:");
    }
}

/// Emit `cp.async.cg` for one `K=128` tile of `X` (`64 x 128`, 4 strips) and `W` (`bn x 128`, `bn/16` strips)
/// in flipped `A = X, B = W` layout (`bn in {64, 128}`).
fn emit_x64_fp8_cp_async(s: &mut String, bn: usize, sx_dst: &str, sw_dst: &str, kbb_reg: &str) {
    let w_strips = bn / 16;
    let _ = writeln!(s, "    add.u64 %rd_wt, %rd_w0, {kbb_reg};");
    for st in 0..w_strips {
        let off = st * 2048;
        if st == 0 {
            let _ = writeln!(s, "    cp.async.cg.shared.global [{sw_dst} + {off:5}], [%rd_wt], 16;");
        } else {
            let _ = writeln!(
                s,
                "    add.u64 %rd_wt, %rd_wt, %rd_ws16; cp.async.cg.shared.global [{sw_dst} + {off:5}], [%rd_wt], 16;"
            );
        }
    }
    let _ = writeln!(
        s,
        "    add.u64 %rd_xt, %rd_x0, {kbb_reg}; cp.async.cg.shared.global [{sx_dst} +     0], [%rd_xt], 16;\n\
         \x20   add.u64 %rd_xt, %rd_x1, {kbb_reg}; cp.async.cg.shared.global [{sx_dst} +  2048], [%rd_xt], 16;\n\
         \x20   add.u64 %rd_xt, %rd_x2, {kbb_reg}; cp.async.cg.shared.global [{sx_dst} +  4096], [%rd_xt], 16;\n\
         \x20   add.u64 %rd_xt, %rd_x3, {kbb_reg}; cp.async.cg.shared.global [{sx_dst} +  6144], [%rd_xt], 16;\n\
         \x20   cp.async.commit_group;"
    );
}

/// 1. Wave-11 Flipped `A = X (64 toks)`, `B = W (bn cols, bn in {64, 128})` Dense FP8 `32x32 UE8M0` WGMMA!
///    - `m64n128k32` (`bn = 128`, `49,152 B` static SMEM = `48 KiB`, `4` CTAs/SM) or
///      `m64n64k32` (`bn = 64`, `32,768 B` static SMEM = `32 KiB`, `7` CTAs/SM).
///    - ZERO `s_xs` SMEM, ZERO `ld.shared` in scale-FMA, ZERO epilogue SMEM transpose,
///      1 `bar.sync 0` per `K=128`, 2D L2 Super-Tile Swizzling (`GROUP_M = 8`), `.maxntid 128, 1, 1`!
///    - `0-ULP` bit-identical across `bn = 64 == 128` and `M = 1..4096`!
///    Grid: `(N / bn, ceil(M / 64), 1)`, Block: `(128, 1, 1)`.
fn emit_wgmma_fp8_x64_dense(s: &mut String, bn: usize, sk4: bool) {
    let n_shift = match bn {
        128 => 7,
        64 => 6,
        _ => 5,
    };
    let sw_bytes = bn * 128 * 2; // 2 stages
    let db_stage_step = (bn * 128) / 16; // 1024 for bn=128, 512 for bn=64, 256 for bn=32
    let acc_n = bn / 2; // 64 for bn=128, 32 for bn=64, 16 for bn=32
    let ft_n = if bn == 32 { 32 } else { acc_n }; // Wave-12b 2-in-flight %ft<32> for bn=32 (Theorem 83)!
    let n_wb = bn / 32; // 4 / 2 / 1 weight-scale blocks
    let nj = bn / 8; // 16 / 8 / 4
    let suf = if sk4 { "_sk4" } else { "" };
    let lbl = if sk4 { format!("WG11F8N{bn}SK4") } else { format!("WG11F8N{bn}") };

    let mut ws_regs = String::new();
    let mut rd_ws_regs = String::new();
    let mut sc_regs = String::new();
    for b in 0..n_wb {
        let _ = write!(ws_regs, ", %r_ws{b}");
        let _ = write!(rd_ws_regs, ", %rd_wsp{b}");
        let _ = write!(sc_regs, ", %fsc0_{b}, %fsc1_{b}");
    }

    let _ = writeln!(
        s,
        r#".visible .entry dsv41_wgmma_fp8_b32_gemm_x64_n{bn}{suf}_f32(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_wq,
    .param .u64 p_ws,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
.maxntid 128, 1, 1
.minnctapersm 2
{{
    .shared .align 1024 .b8 s_x[16384];
    .shared .align 1024 .b8 s_w[{sw_bytes}];
    .reg .pred %p0, %p1, %p_z, %p_even, %p_has1, %p_loop, %p_ret;
    .reg .u32  %r_m, %r_n, %r_k, %r_mlast, %r_kb_tot, %r_k32, %r_sl, %r_kb0;
    .reg .u32  %r_tid, %r_warp, %r_lane, %r_g, %r_t, %r_c, %r_r, %r_sw, %r_soff;
    .reg .u32  %r_gx, %r_gy, %r_lin, %r_gsz, %r_gid, %r_fm, %r_gm, %r_ig, %r_tm, %r_tn;
    .reg .u32  %r_nb, %r_mb, %r_row0, %r_row1, %r_col, %r_kb, %r_kbn, %r_tmp0, %r_tmp1;
    .reg .u32  %r_as0, %r_as1{ws_regs};
    .reg .u64  %rd_aq, %rd_as, %rd_wq, %rd_ws, %rd_out, %rd_koff, %rd_ws16;
    .reg .u64  %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_w0, %rd_as0, %rd_as1{rd_ws_regs};
    .reg .u64  %rd_sx0, %rd_sx1, %rd_sw0, %rd_sw1, %rd_da0, %rd_da1, %rd_db0, %rd_db1;
    .reg .u64  %rd_da, %rd_db, %rd_ta, %rd_tb, %rd_sx_n, %rd_sw_n, %rd_wt, %rd_xt, %rd_kbb;
    .reg .u64  %rd_o0, %rd_o1, %rd_tmp0;
    .reg .f32  %fa<{acc_n}>, %ft<{ft_n}>, %fxs0, %fxs1, %fws{sc_regs};

    ld.param.u64 %rd_aq,  [p_aq];
    ld.param.u64 %rd_as,  [p_as];
    ld.param.u64 %rd_wq,  [p_wq];
    ld.param.u64 %rd_ws,  [p_ws];
    ld.param.u64 %rd_out, [p_out];
    ld.param.u32 %r_m,    [p_m];
    ld.param.u32 %r_n,    [p_n];
    ld.param.u32 %r_k,    [p_k];

    // 2D L2 Super-Tile Swizzling (GROUP_M = 8 -> up to 8x L2 reuse on W!)
    mov.u32 %r_gx, %nctaid.x;
    mov.u32 %r_gy, %nctaid.y;
    mov.u32 %r_lin, %ctaid.y;
    mov.u32 %r_tmp0, %ctaid.x;
    mad.lo.u32 %r_lin, %r_lin, %r_gx, %r_tmp0;
    shl.b32 %r_gsz, %r_gx, 3;
    div.u32 %r_gid, %r_lin, %r_gsz;
    shl.b32 %r_fm, %r_gid, 3;
    sub.u32 %r_gm, %r_gy, %r_fm; min.u32 %r_gm, %r_gm, 8;
    mul.lo.u32 %r_tmp0, %r_gid, %r_gsz; sub.u32 %r_ig, %r_lin, %r_tmp0;
    rem.u32 %r_tmp0, %r_ig, %r_gm; add.u32 %r_tm, %r_fm, %r_tmp0;
    div.u32 %r_tn, %r_ig, %r_gm;

    shl.b32 %r_nb, %r_tn, {n_shift};
    shl.b32 %r_mb, %r_tm, 6;
    setp.ge.u32 %p_ret, %r_nb, %r_n;
    @%p_ret bra L_{lbl}_RET;
    setp.ge.u32 %p_ret, %r_mb, %r_m;
    @%p_ret bra L_{lbl}_RET;

    sub.u32 %r_mlast, %r_m, 1;
    shr.u32 %r_k32, %r_k, 5;"#
    );
    if sk4 {
        s.push_str(
            "    mov.u32 %r_sl, %ctaid.z;\n\
             \x20   shr.u32 %r_kb_tot, %r_k, 9;\n\
             \x20   mul.lo.u32 %r_kb0, %r_sl, %r_kb_tot;\n\
             \x20   mul.wide.u32 %rd_tmp0, %r_m, %r_n; shl.b64 %rd_tmp0, %rd_tmp0, 2;\n\
             \x20   cvt.u64.u32 %rd_wt, %r_sl; mul.lo.u64 %rd_tmp0, %rd_tmp0, %rd_wt;\n\
             \x20   add.u64 %rd_out, %rd_out, %rd_tmp0;\n",
        );
    } else {
        s.push_str("    shr.u32 %r_kb_tot, %r_k, 7;\n    mov.u32 %r_kb0, 0;\n");
    }
    let _ = writeln!(
        s,
        r#"    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_g, %r_lane, 2;
    and.b32 %r_t, %r_lane, 3;

    and.b32 %r_c, %r_tid, 7;
    shr.u32 %r_r, %r_tid, 3;
    and.b32 %r_sw, %r_r, 7; xor.b32 %r_sw, %r_c, %r_sw;
    shl.b32 %r_soff, %r_r, 7; shl.b32 %r_tmp0, %r_sw, 4; add.u32 %r_soff, %r_soff, %r_tmp0;
    shl.b32 %r_tmp0, %r_c, 4; cvt.u64.u32 %rd_koff, %r_tmp0;

    // A = X (4 strips of 16 tokens, clamped to m-1)
    add.u32 %r_tmp0, %r_mb, %r_r; min.u32 %r_tmp0, %r_tmp0, %r_mlast;
    mul.wide.u32 %rd_x0, %r_tmp0, %r_k; add.u64 %rd_x0, %rd_x0, %rd_koff; add.u64 %rd_x0, %rd_aq, %rd_x0;
    add.u32 %r_tmp0, %r_mb, %r_r; add.u32 %r_tmp0, %r_tmp0, 16; min.u32 %r_tmp0, %r_tmp0, %r_mlast;
    mul.wide.u32 %rd_x1, %r_tmp0, %r_k; add.u64 %rd_x1, %rd_x1, %rd_koff; add.u64 %rd_x1, %rd_aq, %rd_x1;
    add.u32 %r_tmp0, %r_mb, %r_r; add.u32 %r_tmp0, %r_tmp0, 32; min.u32 %r_tmp0, %r_tmp0, %r_mlast;
    mul.wide.u32 %rd_x2, %r_tmp0, %r_k; add.u64 %rd_x2, %rd_x2, %rd_koff; add.u64 %rd_x2, %rd_aq, %rd_x2;
    add.u32 %r_tmp0, %r_mb, %r_r; add.u32 %r_tmp0, %r_tmp0, 48; min.u32 %r_tmp0, %r_tmp0, %r_mlast;
    mul.wide.u32 %rd_x3, %r_tmp0, %r_k; add.u64 %rd_x3, %rd_x3, %rd_koff; add.u64 %rd_x3, %rd_aq, %rd_x3;

    // B = W (bn rows, 16-row stride)
    add.u32 %r_tmp0, %r_nb, %r_r;
    mul.wide.u32 %rd_w0, %r_tmp0, %r_k; add.u64 %rd_w0, %rd_w0, %rd_koff; add.u64 %rd_w0, %rd_wq, %rd_w0;
    cvt.u64.u32 %rd_ws16, %r_k; shl.b64 %rd_ws16, %rd_ws16, 4;

    // Per-thread 2 activation-scale pointers (row0, row1) + direct output pointers
    shl.b32 %r_row0, %r_warp, 4; add.u32 %r_row0, %r_row0, %r_g; add.u32 %r_row0, %r_mb, %r_row0;
    add.u32 %r_row1, %r_row0, 8;
    setp.lt.u32 %p0, %r_row0, %r_m;
    setp.lt.u32 %p1, %r_row1, %r_m;
    min.u32 %r_tmp0, %r_row0, %r_mlast;
    min.u32 %r_tmp1, %r_row1, %r_mlast;
    mul.wide.u32 %rd_as0, %r_tmp0, %r_k32; add.u64 %rd_as0, %rd_as, %rd_as0;
    mul.wide.u32 %rd_as1, %r_tmp1, %r_k32; add.u64 %rd_as1, %rd_as, %rd_as1;
    shl.b32 %r_col, %r_t, 1; add.u32 %r_col, %r_nb, %r_col;
    cvt.u64.u32 %rd_tmp0, %r_col;
    mul.wide.u32 %rd_o0, %r_tmp0, %r_n; add.u64 %rd_o0, %rd_o0, %rd_tmp0; shl.b64 %rd_o0, %rd_o0, 2; add.u64 %rd_o0, %rd_out, %rd_o0;
    mul.wide.u32 %rd_o1, %r_tmp1, %r_n; add.u64 %rd_o1, %rd_o1, %rd_tmp0; shl.b64 %rd_o1, %rd_o1, 2; add.u64 %rd_o1, %rd_out, %rd_o1;

    // Uniform 32x32 FP8 weight-scale pointers (n_wb blocks across bn cols)
    shr.u32 %r_tmp0, %r_nb, 5;
    mul.wide.u32 %rd_wsp0, %r_tmp0, %r_k32; add.u64 %rd_wsp0, %rd_ws, %rd_wsp0;
    cvt.u64.u32 %rd_tmp0, %r_k32;"#
    );
    for b in 1..n_wb {
        let prev = b - 1;
        let _ = writeln!(s, "    add.u64 %rd_wsp{b}, %rd_wsp{prev}, %rd_tmp0;");
    }
    if sk4 {
        s.push_str(
            "    cvt.u64.u32 %rd_tmp0, %r_kb0; shl.b64 %rd_tmp0, %rd_tmp0, 2;\n\
             \x20   add.u64 %rd_as0, %rd_as0, %rd_tmp0;\n\
             \x20   add.u64 %rd_as1, %rd_as1, %rd_tmp0;\n",
        );
        for b in 0..n_wb {
            let _ = writeln!(s, "    add.u64 %rd_wsp{b}, %rd_wsp{b}, %rd_tmp0;");
        }
    }
    let _ = writeln!(
        s,
        "    mov.u64 %rd_tmp0, s_x; cvt.u64.u32 %rd_wt, %r_soff;\n\
         \x20   add.u64 %rd_sx0, %rd_tmp0, %rd_wt; add.u64 %rd_sx1, %rd_sx0, 8192;\n\
         \x20   and.b64 %rd_da0, %rd_tmp0, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;\n\
         \x20   add.u64 %rd_da1, %rd_da0, 512;\n\
         \x20   mov.u64 %rd_tmp0, s_w;\n\
         \x20   add.u64 %rd_sw0, %rd_tmp0, %rd_wt; add.u64 %rd_sw1, %rd_sw0, {};\n\
         \x20   and.b64 %rd_db0, %rd_tmp0, 0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000;\n\
         \x20   add.u64 %rd_db1, %rd_db0, {db_stage_step};",
        bn * 128
    );
    for i in 0..acc_n {
        let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0;");
    }
    // Prologue: load kb=kb0 into stage 0
    if sk4 {
        s.push_str("    cvt.u64.u32 %rd_kbb, %r_kb0; shl.b64 %rd_kbb, %rd_kbb, 7;\n");
    } else {
        s.push_str("    mov.u64 %rd_kbb, 0;\n");
    }
    emit_x64_fp8_cp_async(s, bn, "%rd_sx0", "%rd_sw0", "%rd_kbb");
    let _ = writeln!(
        s,
        "    cp.async.wait_group 0;\n\
         \x20   fence.proxy.async.shared::cta;\n\
         \x20   bar.sync 0;\n\
         \x20   mov.u32 %r_kb, 0;\n\
         L_{lbl}_KB:\n\
         \x20   and.b32 %r_tmp0, %r_kb, 1;\n\
         \x20   setp.eq.u32 %p_even, %r_tmp0, 0;\n\
         \x20   selp.u64 %rd_da, %rd_da0, %rd_da1, %p_even;\n\
         \x20   selp.u64 %rd_db, %rd_db0, %rd_db1, %p_even;\n\
         \x20   ld.global.nc.u32 %r_as0, [%rd_as0]; add.u64 %rd_as0, %rd_as0, 4;\n\
         \x20   ld.global.nc.u32 %r_as1, [%rd_as1]; add.u64 %rd_as1, %rd_as1, 4;"
    );
    for b in 0..n_wb {
        let _ = writeln!(s, "    ld.global.nc.u32 %r_ws{b}, [%rd_wsp{b}]; add.u64 %rd_wsp{b}, %rd_wsp{b}, 4;");
    }
    // 4 k32 sub-blocks: overlap kb+1 cp.async.cg inside sub=0 WGMMA, overlap scale decode inside every sub!
    if bn == 32 {
        // Wave-12b 2-in-flight %ft<32> for bn=32 (Lean 4 Theorem 83): halves wgmma.wait_group stalls 4 -> 2, 0-ULP!
        for pair in 0..2usize {
            let s0 = pair * 2;
            let s1 = s0 + 1;
            if pair == 0 {
                s.push_str("    wgmma.fence.sync.aligned;\n");
                emit_wgmma_inst(s, 32, 0, "%rd_da", "%rd_db");
                s.push_str("    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;\n");
                emit_wgmma_inst(s, 32, 16, "%rd_ta", "%rd_tb");
                s.push_str("    wgmma.commit_group.sync.aligned;\n");
                let _ = writeln!(
                    s,
                    "    add.u32 %r_kbn, %r_kb, 1;\n\
                     \x20   setp.lt.u32 %p_has1, %r_kbn, %r_kb_tot;\n\
                     \x20   @!%p_has1 bra L_{lbl}_PF_DONE;\n\
                     \x20   selp.u64 %rd_sx_n, %rd_sx1, %rd_sx0, %p_even;\n\
                     \x20   selp.u64 %rd_sw_n, %rd_sw1, %rd_sw0, %p_even;\n\
                     \x20   add.u64 %rd_kbb, %rd_kbb, 128;"
                );
                emit_x64_fp8_cp_async(s, 32, "%rd_sx_n", "%rd_sw_n", "%rd_kbb");
                let _ = writeln!(s, "L_{lbl}_PF_DONE:");
            } else {
                s.push_str("    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;\n");
                s.push_str("    wgmma.fence.sync.aligned;\n");
                emit_wgmma_inst(s, 32, 0, "%rd_ta", "%rd_tb");
                s.push_str("    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;\n");
                emit_wgmma_inst(s, 32, 16, "%rd_ta", "%rd_tb");
                s.push_str("    wgmma.commit_group.sync.aligned;\n");
            }
            s.push_str("    wgmma.wait_group.sync.aligned 0;\n");
            for (sub, ft_base) in [(s0, 0usize), (s1, 16usize)] {
                let sh = sub * 8;
                let _ = writeln!(s, "    bfe.u32 %r_tmp0, %r_as0, {sh}, 8;");
                emit_ue8m0_to_f32(s, "%r_tmp0", "%r_tmp0", "%p_z", "%fxs0");
                let _ = writeln!(s, "    bfe.u32 %r_tmp0, %r_as1, {sh}, 8;");
                emit_ue8m0_to_f32(s, "%r_tmp0", "%r_tmp0", "%p_z", "%fxs1");
                let _ = writeln!(s, "    bfe.u32 %r_tmp0, %r_ws0, {sh}, 8;");
                emit_ue8m0_to_f32(s, "%r_tmp0", "%r_tmp0", "%p_z", "%fws");
                s.push_str("    mul.rn.f32 %fsc0_0, %fxs0, %fws; mul.rn.f32 %fsc1_0, %fxs1, %fws;\n");
                for j in 0..4usize {
                    let a = j * 4;
                    let t = ft_base + j * 4;
                    let _ = writeln!(
                        s,
                        "    fma.rn.f32 %fa{a0}, %ft{t0}, %fsc0_0, %fa{a0}; fma.rn.f32 %fa{a1}, %ft{t1}, %fsc0_0, %fa{a1}; \
                         fma.rn.f32 %fa{a2}, %ft{t2}, %fsc1_0, %fa{a2}; fma.rn.f32 %fa{a3}, %ft{t3}, %fsc1_0, %fa{a3};",
                        a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
                        t0 = t, t1 = t + 1, t2 = t + 2, t3 = t + 3,
                    );
                }
            }
        }
    } else {
    for sub in 0..4usize {
        if sub == 0 {
            s.push_str("    wgmma.fence.sync.aligned;\n");
            emit_wgmma_inst(s, bn, 0, "%rd_da", "%rd_db");
            s.push_str("    wgmma.commit_group.sync.aligned;\n");
            // Overlap kb+1 cp.async.cg into stage^1 right behind sub=0 WGMMA!
            let _ = writeln!(
                s,
                "    add.u32 %r_kbn, %r_kb, 1;\n\
                 \x20   setp.lt.u32 %p_has1, %r_kbn, %r_kb_tot;\n\
                 \x20   @!%p_has1 bra L_{lbl}_PF_DONE;\n\
                 \x20   selp.u64 %rd_sx_n, %rd_sx1, %rd_sx0, %p_even;\n\
                 \x20   selp.u64 %rd_sw_n, %rd_sw1, %rd_sw0, %p_even;\n\
                 \x20   add.u64 %rd_kbb, %rd_kbb, 128;"
            );
            emit_x64_fp8_cp_async(s, bn, "%rd_sx_n", "%rd_sw_n", "%rd_kbb");
            let _ = writeln!(s, "L_{lbl}_PF_DONE:");
        } else {
            let off = sub * 2;
            let _ = writeln!(s, "    add.u64 %rd_ta, %rd_da, {off}; add.u64 %rd_tb, %rd_db, {off};");
            s.push_str("    wgmma.fence.sync.aligned;\n");
            emit_wgmma_inst(s, bn, 0, "%rd_ta", "%rd_tb");
            s.push_str("    wgmma.commit_group.sync.aligned;\n");
        }
        // Decode activation & weight UE8M0 scales and precompute 2*n_wb combined scales while WGMMA runs!
        let sh = sub * 8;
        let _ = writeln!(s, "    bfe.u32 %r_tmp0, %r_as0, {sh}, 8;");
        emit_ue8m0_to_f32(s, "%r_tmp0", "%r_tmp0", "%p_z", "%fxs0");
        let _ = writeln!(s, "    bfe.u32 %r_tmp0, %r_as1, {sh}, 8;");
        emit_ue8m0_to_f32(s, "%r_tmp0", "%r_tmp0", "%p_z", "%fxs1");
        for b in 0..n_wb {
            let _ = writeln!(s, "    bfe.u32 %r_tmp0, %r_ws{b}, {sh}, 8;");
            emit_ue8m0_to_f32(s, "%r_tmp0", "%r_tmp0", "%p_z", "%fws");
            let _ = writeln!(
                s,
                "    mul.rn.f32 %fsc0_{b}, %fxs0, %fws; mul.rn.f32 %fsc1_{b}, %fxs1, %fws;"
            );
        }
        s.push_str("    wgmma.wait_group.sync.aligned 0;\n");
        for j in 0..nj {
            let a = j * 4;
            let b = j / 4;
            let _ = writeln!(
                s,
                "    fma.rn.f32 %fa{a0}, %ft{a0}, %fsc0_{b}, %fa{a0}; fma.rn.f32 %fa{a1}, %ft{a1}, %fsc0_{b}, %fa{a1}; \
                 fma.rn.f32 %fa{a2}, %ft{a2}, %fsc1_{b}, %fa{a2}; fma.rn.f32 %fa{a3}, %ft{a3}, %fsc1_{b}, %fa{a3};",
                a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
            );
        }
    }
    }
    let _ = writeln!(
        s,
        "    add.u32 %r_kb, %r_kb, 1;\n\
         \x20   setp.lt.u32 %p_loop, %r_kb, %r_kb_tot;\n\
         \x20   @!%p_loop bra L_{lbl}_ST;\n\
         \x20   cp.async.wait_group 0;\n\
         \x20   fence.proxy.async.shared::cta;\n\
         \x20   bar.sync 0;\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_ST:"
    );
    for j in 0..nj {
        let a = j * 4;
        let off = j * 32;
        let _ = writeln!(
            s,
            "    @%p0 st.global.v2.f32 [%rd_o0 + {off:3}], {{%fa{a0}, %fa{a1}}}; @%p1 st.global.v2.f32 [%rd_o1 + {off:3}], {{%fa{a2}, %fa{a3}}};",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
        );
    }
    let _ = writeln!(s, "L_{lbl}_RET:\n    ret;\n}}\n");
}

/// 1b. Wave-12/12b Fused Dual-Projection `A = X (64 toks)`, `B = W (bn cols, bn in {32, 64})` Dense FP8 WGMMA
///     (`dsv41_wgmma_fp8_b32_dual_gemm_x64_n{32,64}_f32`, Lean 4 Theorems 75 & 83):
///     - `bn = 64`: fuses `(sw1, sw3)` (`72 <= 132` CTAs = 1 single wave on H200, `32 KiB` SMEM!)
///     - `bn = 32`: fuses `(wq_a, wkv)` with 2-in-flight `%ft<32>` (`24 KiB` SMEM, `0` spills, `0-ULP`!)
///     Grid: `(n1 / bn + n2 / bn, ceil(M / 64), 1)`, Block: `(128, 1, 1)`.
fn emit_wgmma_fp8_x64_dual(s: &mut String, bn: usize, sk4: bool) {
    let n_shift = if bn == 64 { 6 } else { 5 };
    let sw_bytes = bn * 128 * 2;
    let db_stage_step = (bn * 128) / 16;
    let acc_n = bn / 2; // 32 for bn=64, 16 for bn=32
    let ft_n = 32; // 32 for bn=64 (1-in-flight) & 32 for bn=32 (2-in-flight!)
    let n_wb = bn / 32; // 2 or 1
    let nj = bn / 8; // 8 or 4
    let suf = if sk4 { "_sk4" } else { "" };
    let lbl = if sk4 { format!("WG12DUALN{bn}SK4") } else { format!("WG12DUALN{bn}") };

    let mut ws_regs = String::new();
    let mut rd_ws_regs = String::new();
    let mut sc_regs = String::new();
    for b in 0..n_wb {
        let _ = write!(ws_regs, ", %r_ws{b}");
        let _ = write!(rd_ws_regs, ", %rd_wsp{b}");
        let _ = write!(sc_regs, ", %fsc0_{b}, %fsc1_{b}");
    }
    let _ = writeln!(
        s,
        r#".visible .entry dsv41_wgmma_fp8_b32_dual_gemm_x64_n{bn}{suf}_f32(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_wq1,
    .param .u64 p_ws1,
    .param .u64 p_out1,
    .param .u32 p_n1,
    .param .u64 p_wq2,
    .param .u64 p_ws2,
    .param .u64 p_out2,
    .param .u32 p_n2,
    .param .u32 p_m,
    .param .u32 p_k
)
.maxntid 128, 1, 1
.minnctapersm 2
{{
    .shared .align 1024 .b8 s_x[16384];
    .shared .align 1024 .b8 s_w[{sw_bytes}];
    .reg .pred %p0, %p1, %p_z, %p_even, %p_has1, %p_loop, %p_ret, %p_is1;
    .reg .u32  %r_m, %r_n, %r_n1, %r_n2, %r_n1t, %r_k, %r_mlast, %r_kb_tot, %r_k32, %r_sl, %r_kb0;
    .reg .u32  %r_tid, %r_warp, %r_lane, %r_g, %r_t, %r_c, %r_r, %r_sw, %r_soff;
    .reg .u32  %r_tn, %r_tm, %r_tn2, %r_nb, %r_mb, %r_row0, %r_row1, %r_col, %r_kb, %r_kbn, %r_tmp0, %r_tmp1;
    .reg .u32  %r_as0, %r_as1{ws_regs};
    .reg .u64  %rd_aq, %rd_as, %rd_wq, %rd_ws, %rd_out, %rd_wq1, %rd_ws1, %rd_out1, %rd_wq2, %rd_ws2, %rd_out2;
    .reg .u64  %rd_koff, %rd_ws16, %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_w0, %rd_as0, %rd_as1{rd_ws_regs};
    .reg .u64  %rd_sx0, %rd_sx1, %rd_sw0, %rd_sw1, %rd_da0, %rd_da1, %rd_db0, %rd_db1;
    .reg .u64  %rd_da, %rd_db, %rd_ta, %rd_tb, %rd_sx_n, %rd_sw_n, %rd_wt, %rd_xt, %rd_kbb;
    .reg .u64  %rd_o0, %rd_o1, %rd_tmp0;
    .reg .f32  %fa<{acc_n}>, %ft<{ft_n}>, %fxs0, %fxs1, %fws{sc_regs};

    ld.param.u64 %rd_aq,   [p_aq];
    ld.param.u64 %rd_as,   [p_as];
    ld.param.u64 %rd_wq1,  [p_wq1];
    ld.param.u64 %rd_ws1,  [p_ws1];
    ld.param.u64 %rd_out1, [p_out1];
    ld.param.u32 %r_n1,    [p_n1];
    ld.param.u64 %rd_wq2,  [p_wq2];
    ld.param.u64 %rd_ws2,  [p_ws2];
    ld.param.u64 %rd_out2, [p_out2];
    ld.param.u32 %r_n2,    [p_n2];
    ld.param.u32 %r_m,     [p_m];
    ld.param.u32 %r_k,     [p_k];

    mov.u32 %r_tn, %ctaid.x;
    mov.u32 %r_tm, %ctaid.y;
    shr.u32 %r_n1t, %r_n1, {n_shift};
    setp.lt.u32 %p_is1, %r_tn, %r_n1t;
    sub.u32 %r_tn2, %r_tn, %r_n1t;
    selp.u32 %r_tn,  %r_tn,  %r_tn2,   %p_is1;
    selp.u32 %r_n,   %r_n1,  %r_n2,    %p_is1;
    selp.u64 %rd_wq, %rd_wq1, %rd_wq2, %p_is1;
    selp.u64 %rd_ws, %rd_ws1, %rd_ws2, %p_is1;
    selp.u64 %rd_out, %rd_out1, %rd_out2, %p_is1;

    shl.b32 %r_nb, %r_tn, {n_shift};
    shl.b32 %r_mb, %r_tm, 6;
    setp.ge.u32 %p_ret, %r_nb, %r_n;
    @%p_ret bra L_{lbl}_RET;
    setp.ge.u32 %p_ret, %r_mb, %r_m;
    @%p_ret bra L_{lbl}_RET;

    sub.u32 %r_mlast, %r_m, 1;
    shr.u32 %r_k32, %r_k, 5;"#
    );
    if sk4 {
        s.push_str(
            "    mov.u32 %r_sl, %ctaid.z;\n\
             \x20   shr.u32 %r_kb_tot, %r_k, 9;\n\
             \x20   mul.lo.u32 %r_kb0, %r_sl, %r_kb_tot;\n\
             \x20   mul.wide.u32 %rd_tmp0, %r_m, %r_n; shl.b64 %rd_tmp0, %rd_tmp0, 2;\n\
             \x20   cvt.u64.u32 %rd_wt, %r_sl; mul.lo.u64 %rd_tmp0, %rd_tmp0, %rd_wt;\n\
             \x20   add.u64 %rd_out, %rd_out, %rd_tmp0;\n",
        );
    } else {
        s.push_str("    shr.u32 %r_kb_tot, %r_k, 7;\n    mov.u32 %r_kb0, 0;\n");
    }
    let _ = writeln!(
        s,
        r#"    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_g, %r_lane, 2;
    and.b32 %r_t, %r_lane, 3;

    and.b32 %r_c, %r_tid, 7;
    shr.u32 %r_r, %r_tid, 3;
    and.b32 %r_sw, %r_r, 7; xor.b32 %r_sw, %r_c, %r_sw;
    shl.b32 %r_soff, %r_r, 7; shl.b32 %r_tmp0, %r_sw, 4; add.u32 %r_soff, %r_soff, %r_tmp0;
    shl.b32 %r_tmp0, %r_c, 4; cvt.u64.u32 %rd_koff, %r_tmp0;

    add.u32 %r_tmp0, %r_mb, %r_r; min.u32 %r_tmp0, %r_tmp0, %r_mlast;
    mul.wide.u32 %rd_x0, %r_tmp0, %r_k; add.u64 %rd_x0, %rd_x0, %rd_koff; add.u64 %rd_x0, %rd_aq, %rd_x0;
    add.u32 %r_tmp0, %r_mb, %r_r; add.u32 %r_tmp0, %r_tmp0, 16; min.u32 %r_tmp0, %r_tmp0, %r_mlast;
    mul.wide.u32 %rd_x1, %r_tmp0, %r_k; add.u64 %rd_x1, %rd_x1, %rd_koff; add.u64 %rd_x1, %rd_aq, %rd_x1;
    add.u32 %r_tmp0, %r_mb, %r_r; add.u32 %r_tmp0, %r_tmp0, 32; min.u32 %r_tmp0, %r_tmp0, %r_mlast;
    mul.wide.u32 %rd_x2, %r_tmp0, %r_k; add.u64 %rd_x2, %rd_x2, %rd_koff; add.u64 %rd_x2, %rd_aq, %rd_x2;
    add.u32 %r_tmp0, %r_mb, %r_r; add.u32 %r_tmp0, %r_tmp0, 48; min.u32 %r_tmp0, %r_tmp0, %r_mlast;
    mul.wide.u32 %rd_x3, %r_tmp0, %r_k; add.u64 %rd_x3, %rd_x3, %rd_koff; add.u64 %rd_x3, %rd_aq, %rd_x3;

    add.u32 %r_tmp0, %r_nb, %r_r;
    mul.wide.u32 %rd_w0, %r_tmp0, %r_k; add.u64 %rd_w0, %rd_w0, %rd_koff; add.u64 %rd_w0, %rd_wq, %rd_w0;
    cvt.u64.u32 %rd_ws16, %r_k; shl.b64 %rd_ws16, %rd_ws16, 4;

    shl.b32 %r_row0, %r_warp, 4; add.u32 %r_row0, %r_row0, %r_g; add.u32 %r_row0, %r_mb, %r_row0;
    add.u32 %r_row1, %r_row0, 8;
    setp.lt.u32 %p0, %r_row0, %r_m;
    setp.lt.u32 %p1, %r_row1, %r_m;
    min.u32 %r_tmp0, %r_row0, %r_mlast;
    min.u32 %r_tmp1, %r_row1, %r_mlast;
    mul.wide.u32 %rd_as0, %r_tmp0, %r_k32; add.u64 %rd_as0, %rd_as, %rd_as0;
    mul.wide.u32 %rd_as1, %r_tmp1, %r_k32; add.u64 %rd_as1, %rd_as, %rd_as1;
    shl.b32 %r_col, %r_t, 1; add.u32 %r_col, %r_nb, %r_col;
    cvt.u64.u32 %rd_tmp0, %r_col;
    mul.wide.u32 %rd_o0, %r_tmp0, %r_n; add.u64 %rd_o0, %rd_o0, %rd_tmp0; shl.b64 %rd_o0, %rd_o0, 2; add.u64 %rd_o0, %rd_out, %rd_o0;
    mul.wide.u32 %rd_o1, %r_tmp1, %r_n; add.u64 %rd_o1, %rd_o1, %rd_tmp0; shl.b64 %rd_o1, %rd_o1, 2; add.u64 %rd_o1, %rd_out, %rd_o1;

    shr.u32 %r_tmp0, %r_nb, 5;
    mul.wide.u32 %rd_wsp0, %r_tmp0, %r_k32; add.u64 %rd_wsp0, %rd_ws, %rd_wsp0;
    cvt.u64.u32 %rd_tmp0, %r_k32;"#
    );
    for b in 1..n_wb {
        let prev = b - 1;
        let _ = writeln!(s, "    add.u64 %rd_wsp{b}, %rd_wsp{prev}, %rd_tmp0;");
    }
    if sk4 {
        s.push_str(
            "    cvt.u64.u32 %rd_tmp0, %r_kb0; shl.b64 %rd_tmp0, %rd_tmp0, 2;\n\
             \x20   add.u64 %rd_as0, %rd_as0, %rd_tmp0;\n\
             \x20   add.u64 %rd_as1, %rd_as1, %rd_tmp0;\n",
        );
        for b in 0..n_wb {
            let _ = writeln!(s, "    add.u64 %rd_wsp{b}, %rd_wsp{b}, %rd_tmp0;");
        }
    }
    let _ = writeln!(
        s,
        "    mov.u64 %rd_tmp0, s_x; cvt.u64.u32 %rd_wt, %r_soff;\n\
         \x20   add.u64 %rd_sx0, %rd_tmp0, %rd_wt; add.u64 %rd_sx1, %rd_sx0, 8192;\n\
         \x20   and.b64 %rd_da0, %rd_tmp0, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;\n\
         \x20   add.u64 %rd_da1, %rd_da0, 512;\n\
         \x20   mov.u64 %rd_tmp0, s_w;\n\
         \x20   add.u64 %rd_sw0, %rd_tmp0, %rd_wt; add.u64 %rd_sw1, %rd_sw0, {};\n\
         \x20   and.b64 %rd_db0, %rd_tmp0, 0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000;\n\
         \x20   add.u64 %rd_db1, %rd_db0, {db_stage_step};",
        bn * 128
    );
    for i in 0..acc_n {
        let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0;");
    }
    if sk4 {
        s.push_str("    cvt.u64.u32 %rd_kbb, %r_kb0; shl.b64 %rd_kbb, %rd_kbb, 7;\n");
    } else {
        s.push_str("    mov.u64 %rd_kbb, 0;\n");
    }
    emit_x64_fp8_cp_async(s, bn, "%rd_sx0", "%rd_sw0", "%rd_kbb");
    let _ = writeln!(
        s,
        "    cp.async.wait_group 0;\n\
         \x20   fence.proxy.async.shared::cta;\n\
         \x20   bar.sync 0;\n\
         \x20   mov.u32 %r_kb, 0;\n\
         L_{lbl}_KB:\n\
         \x20   and.b32 %r_tmp0, %r_kb, 1;\n\
         \x20   setp.eq.u32 %p_even, %r_tmp0, 0;\n\
         \x20   selp.u64 %rd_da, %rd_da0, %rd_da1, %p_even;\n\
         \x20   selp.u64 %rd_db, %rd_db0, %rd_db1, %p_even;\n\
         \x20   ld.global.nc.u32 %r_as0, [%rd_as0]; add.u64 %rd_as0, %rd_as0, 4;\n\
         \x20   ld.global.nc.u32 %r_as1, [%rd_as1]; add.u64 %rd_as1, %rd_as1, 4;"
    );
    for b in 0..n_wb {
        let _ = writeln!(s, "    ld.global.nc.u32 %r_ws{b}, [%rd_wsp{b}]; add.u64 %rd_wsp{b}, %rd_wsp{b}, 4;");
    }
    if bn == 32 {
        for pair in 0..2usize {
            let s0 = pair * 2;
            let s1 = s0 + 1;
            if pair == 0 {
                s.push_str("    wgmma.fence.sync.aligned;\n");
                emit_wgmma_inst(s, 32, 0, "%rd_da", "%rd_db");
                s.push_str("    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;\n");
                emit_wgmma_inst(s, 32, 16, "%rd_ta", "%rd_tb");
                s.push_str("    wgmma.commit_group.sync.aligned;\n");
                let _ = writeln!(
                    s,
                    "    add.u32 %r_kbn, %r_kb, 1;\n\
                     \x20   setp.lt.u32 %p_has1, %r_kbn, %r_kb_tot;\n\
                     \x20   @!%p_has1 bra L_{lbl}_PF_DONE;\n\
                     \x20   selp.u64 %rd_sx_n, %rd_sx1, %rd_sx0, %p_even;\n\
                     \x20   selp.u64 %rd_sw_n, %rd_sw1, %rd_sw0, %p_even;\n\
                     \x20   add.u64 %rd_kbb, %rd_kbb, 128;"
                );
                emit_x64_fp8_cp_async(s, 32, "%rd_sx_n", "%rd_sw_n", "%rd_kbb");
                let _ = writeln!(s, "L_{lbl}_PF_DONE:");
            } else {
                s.push_str("    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;\n");
                s.push_str("    wgmma.fence.sync.aligned;\n");
                emit_wgmma_inst(s, 32, 0, "%rd_ta", "%rd_tb");
                s.push_str("    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;\n");
                emit_wgmma_inst(s, 32, 16, "%rd_ta", "%rd_tb");
                s.push_str("    wgmma.commit_group.sync.aligned;\n");
            }
            s.push_str("    wgmma.wait_group.sync.aligned 0;\n");
            for (sub, ft_base) in [(s0, 0usize), (s1, 16usize)] {
                let sh = sub * 8;
                let _ = writeln!(s, "    bfe.u32 %r_tmp0, %r_as0, {sh}, 8;");
                emit_ue8m0_to_f32(s, "%r_tmp0", "%r_tmp0", "%p_z", "%fxs0");
                let _ = writeln!(s, "    bfe.u32 %r_tmp0, %r_as1, {sh}, 8;");
                emit_ue8m0_to_f32(s, "%r_tmp0", "%r_tmp0", "%p_z", "%fxs1");
                let _ = writeln!(s, "    bfe.u32 %r_tmp0, %r_ws0, {sh}, 8;");
                emit_ue8m0_to_f32(s, "%r_tmp0", "%r_tmp0", "%p_z", "%fws");
                s.push_str("    mul.rn.f32 %fsc0_0, %fxs0, %fws; mul.rn.f32 %fsc1_0, %fxs1, %fws;\n");
                for j in 0..4usize {
                    let a = j * 4;
                    let t = ft_base + j * 4;
                    let _ = writeln!(
                        s,
                        "    fma.rn.f32 %fa{a0}, %ft{t0}, %fsc0_0, %fa{a0}; fma.rn.f32 %fa{a1}, %ft{t1}, %fsc0_0, %fa{a1}; \
                         fma.rn.f32 %fa{a2}, %ft{t2}, %fsc1_0, %fa{a2}; fma.rn.f32 %fa{a3}, %ft{t3}, %fsc1_0, %fa{a3};",
                        a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
                        t0 = t, t1 = t + 1, t2 = t + 2, t3 = t + 3,
                    );
                }
            }
        }
    } else {
        for sub in 0..4usize {
            if sub == 0 {
                s.push_str("    wgmma.fence.sync.aligned;\n");
                emit_wgmma_inst(s, bn, 0, "%rd_da", "%rd_db");
                s.push_str("    wgmma.commit_group.sync.aligned;\n");
                let _ = writeln!(
                    s,
                    "    add.u32 %r_kbn, %r_kb, 1;\n\
                     \x20   setp.lt.u32 %p_has1, %r_kbn, %r_kb_tot;\n\
                     \x20   @!%p_has1 bra L_{lbl}_PF_DONE;\n\
                     \x20   selp.u64 %rd_sx_n, %rd_sx1, %rd_sx0, %p_even;\n\
                     \x20   selp.u64 %rd_sw_n, %rd_sw1, %rd_sw0, %p_even;\n\
                     \x20   add.u64 %rd_kbb, %rd_kbb, 128;"
                );
                emit_x64_fp8_cp_async(s, bn, "%rd_sx_n", "%rd_sw_n", "%rd_kbb");
                let _ = writeln!(s, "L_{lbl}_PF_DONE:");
            } else {
                let off = sub * 2;
                let _ = writeln!(s, "    add.u64 %rd_ta, %rd_da, {off}; add.u64 %rd_tb, %rd_db, {off};");
                s.push_str("    wgmma.fence.sync.aligned;\n");
                emit_wgmma_inst(s, bn, 0, "%rd_ta", "%rd_tb");
                s.push_str("    wgmma.commit_group.sync.aligned;\n");
            }
            let sh = sub * 8;
            let _ = writeln!(s, "    bfe.u32 %r_tmp0, %r_as0, {sh}, 8;");
            emit_ue8m0_to_f32(s, "%r_tmp0", "%r_tmp0", "%p_z", "%fxs0");
            let _ = writeln!(s, "    bfe.u32 %r_tmp0, %r_as1, {sh}, 8;");
            emit_ue8m0_to_f32(s, "%r_tmp0", "%r_tmp0", "%p_z", "%fxs1");
            for b in 0..n_wb {
                let _ = writeln!(s, "    bfe.u32 %r_tmp0, %r_ws{b}, {sh}, 8;");
                emit_ue8m0_to_f32(s, "%r_tmp0", "%r_tmp0", "%p_z", "%fws");
                let _ = writeln!(
                    s,
                    "    mul.rn.f32 %fsc0_{b}, %fxs0, %fws; mul.rn.f32 %fsc1_{b}, %fxs1, %fws;"
                );
            }
            s.push_str("    wgmma.wait_group.sync.aligned 0;\n");
            for j in 0..nj {
                let a = j * 4;
                let b = j / 4;
                let _ = writeln!(
                    s,
                    "    fma.rn.f32 %fa{a0}, %ft{a0}, %fsc0_{b}, %fa{a0}; fma.rn.f32 %fa{a1}, %ft{a1}, %fsc0_{b}, %fa{a1}; \
                     fma.rn.f32 %fa{a2}, %ft{a2}, %fsc1_{b}, %fa{a2}; fma.rn.f32 %fa{a3}, %ft{a3}, %fsc1_{b}, %fa{a3};",
                    a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
                );
            }
        }
    }
    let _ = writeln!(
        s,
        "    add.u32 %r_kb, %r_kb, 1;\n\
         \x20   setp.lt.u32 %p_loop, %r_kb, %r_kb_tot;\n\
         \x20   @!%p_loop bra L_{lbl}_ST;\n\
         \x20   cp.async.wait_group 0;\n\
         \x20   fence.proxy.async.shared::cta;\n\
         \x20   bar.sync 0;\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_ST:"
    );
    for j in 0..nj {
        let a = j * 4;
        let off = j * 32;
        let _ = writeln!(
            s,
            "    @%p0 st.global.v2.f32 [%rd_o0 + {off:3}], {{%fa{a0}, %fa{a1}}}; @%p1 st.global.v2.f32 [%rd_o1 + {off:3}], {{%fa{a2}, %fa{a3}}};",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
        );
    }
    let _ = writeln!(s, "L_{lbl}_RET:\n    ret;\n}}\n");
}

/// 2. Wave-11/12 Flipped `A = X (64 toks)`, `B = W (bn cols, bn in {128, 64, 32})` Grouped `wo_a`
///    (`[M, ng, 4096] -> [M, ng, 1024]`, Lean 4 Theorems 67 & 75).
///    Grid: `(1024 / bn, ceil(M / 64), ng)`, Block: `(128, 1, 1)`, Static SMEM: `48 / 32 / 24 KiB`,
///    ZERO `s_xs`, ZERO epilogue transpose, 1 `bar.sync 0` per `K=128`, `0-ULP` across `TP = 1/2/4` & `M = 1..4096`!
fn emit_wgmma_fp8_wo_a_x64(s: &mut String, bn: usize, sk4: bool) {
    let n_shift = match bn {
        128 => 7,
        64 => 6,
        _ => 5,
    };
    let sw_bytes = bn * 128 * 2;
    let sw_stage = bn * 128;
    let db_stage_step = sw_stage / 16;
    let acc_n = bn / 2;
    let ft_n = acc_n;
    let n_wb = bn / 32;
    let nj = bn / 8;
    let suf = if sk4 { "_sk4" } else { "" };
    let lbl = if sk4 { format!("WG11WON{bn}SK4") } else { format!("WG11WON{bn}") };
    let kb_lim = if sk4 { 8usize } else { 32usize };
    let mut ws_regs = String::new();
    let mut rd_ws_regs = String::new();
    let mut sc_regs = String::new();
    for b in 0..n_wb {
        let _ = write!(ws_regs, ", %r_ws{b}");
        let _ = write!(rd_ws_regs, ", %rd_wsp{b}");
        let _ = write!(sc_regs, ", %fsc0_{b}, %fsc1_{b}");
    }
    let _ = writeln!(
        s,
        r#".visible .entry dsv41_wgmma_fp8_b32_grouped_wo_a_x64_n{bn}{suf}_f32(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_wq,
    .param .u64 p_ws,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_ng
)
.maxntid 128, 1, 1
.minnctapersm 2
{{
    .shared .align 1024 .b8 s_x[16384];
    .shared .align 1024 .b8 s_w[{sw_bytes}];
    .reg .pred %p0, %p1, %p_z, %p_even, %p_has1, %p_loop, %p_ret;
    .reg .u32  %r_m, %r_ng, %r_mlast, %r_grp, %r_nb, %r_mb, %r_sl, %r_kb0;
    .reg .u32  %r_aq_rs, %r_as_rs, %r_out_rs;
    .reg .u32  %r_tid, %r_warp, %r_lane, %r_g, %r_t, %r_c, %r_r, %r_sw, %r_soff;
    .reg .u32  %r_row0, %r_row1, %r_col, %r_kb, %r_kbn, %r_tmp0, %r_tmp1;
    .reg .u32  %r_as0, %r_as1{ws_regs};
    .reg .u64  %rd_aq, %rd_as, %rd_wq, %rd_ws, %rd_out, %rd_koff, %rd_ws16, %rd_gaq, %rd_gas;
    .reg .u64  %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_w0, %rd_as0, %rd_as1{rd_ws_regs};
    .reg .u64  %rd_sx0, %rd_sx1, %rd_sw0, %rd_sw1, %rd_da0, %rd_da1, %rd_db0, %rd_db1;
    .reg .u64  %rd_da, %rd_db, %rd_ta, %rd_tb, %rd_sx_n, %rd_sw_n, %rd_wt, %rd_xt, %rd_kbb;
    .reg .u64  %rd_o0, %rd_o1, %rd_tmp0;
    .reg .f32  %fa<{acc_n}>, %ft<{ft_n}>, %fxs0, %fxs1, %fws{sc_regs};

    ld.param.u64 %rd_aq,  [p_aq];
    ld.param.u64 %rd_as,  [p_as];
    ld.param.u64 %rd_wq,  [p_wq];
    ld.param.u64 %rd_ws,  [p_ws];
    ld.param.u64 %rd_out, [p_out];
    ld.param.u32 %r_m,    [p_m];
    ld.param.u32 %r_ng,   [p_ng];

    mov.u32 %r_nb,  %ctaid.x; shl.b32 %r_nb, %r_nb, {n_shift};
    mov.u32 %r_mb,  %ctaid.y; shl.b32 %r_mb, %r_mb, 6;
    setp.ge.u32 %p_ret, %r_mb, %r_m;
    @%p_ret bra L_{lbl}_RET;

    sub.u32 %r_mlast, %r_m, 1;
    shl.b32 %r_aq_rs,  %r_ng, 12;   // ng * 4096
    shl.b32 %r_as_rs,  %r_ng,  7;   // ng * 128
    shl.b32 %r_out_rs, %r_ng, 10;   // ng * 1024"#
    );
    if sk4 {
        s.push_str(
            "    mov.u32 %r_tmp0, %ctaid.z;\n\
             \x20   shr.u32 %r_grp, %r_tmp0, 2;\n\
             \x20   and.b32 %r_sl,  %r_tmp0, 3;\n\
             \x20   shl.b32 %r_kb0, %r_sl,   3;\n\
             \x20   mul.wide.u32 %rd_tmp0, %r_m, %r_out_rs; shl.b64 %rd_tmp0, %rd_tmp0, 2;\n\
             \x20   cvt.u64.u32 %rd_wt, %r_sl; mul.lo.u64 %rd_tmp0, %rd_tmp0, %rd_wt;\n\
             \x20   add.u64 %rd_out, %rd_out, %rd_tmp0;\n",
        );
    } else {
        s.push_str("    mov.u32 %r_grp, %ctaid.z;\n    mov.u32 %r_sl, 0;\n    mov.u32 %r_kb0, 0;\n");
    }
    let _ = writeln!(
        s,
        r#"    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_g, %r_lane, 2;
    and.b32 %r_t, %r_lane, 3;

    and.b32 %r_c, %r_tid, 7;
    shr.u32 %r_r, %r_tid, 3;
    and.b32 %r_sw, %r_r, 7; xor.b32 %r_sw, %r_c, %r_sw;
    shl.b32 %r_soff, %r_r, 7; shl.b32 %r_tmp0, %r_sw, 4; add.u32 %r_soff, %r_soff, %r_tmp0;
    shl.b32 %r_tmp0, %r_c, 4; cvt.u64.u32 %rd_koff, %r_tmp0;

    // X[m, grp, 4096]
    shl.b32 %r_tmp0, %r_grp, 12; cvt.u64.u32 %rd_gaq, %r_tmp0; add.u64 %rd_gaq, %rd_gaq, %rd_koff; add.u64 %rd_gaq, %rd_aq, %rd_gaq;
    shl.b32 %r_tmp0, %r_grp,  7; cvt.u64.u32 %rd_gas, %r_tmp0; add.u64 %rd_gas, %rd_as, %rd_gas;

    add.u32 %r_tmp0, %r_mb, %r_r; min.u32 %r_tmp0, %r_tmp0, %r_mlast; mul.wide.u32 %rd_x0, %r_tmp0, %r_aq_rs; add.u64 %rd_x0, %rd_gaq, %rd_x0;
    add.u32 %r_tmp0, %r_mb, %r_r; add.u32 %r_tmp0, %r_tmp0, 16; min.u32 %r_tmp0, %r_tmp0, %r_mlast; mul.wide.u32 %rd_x1, %r_tmp0, %r_aq_rs; add.u64 %rd_x1, %rd_gaq, %rd_x1;
    add.u32 %r_tmp0, %r_mb, %r_r; add.u32 %r_tmp0, %r_tmp0, 32; min.u32 %r_tmp0, %r_tmp0, %r_mlast; mul.wide.u32 %rd_x2, %r_tmp0, %r_aq_rs; add.u64 %rd_x2, %rd_gaq, %rd_x2;
    add.u32 %r_tmp0, %r_mb, %r_r; add.u32 %r_tmp0, %r_tmp0, 48; min.u32 %r_tmp0, %r_tmp0, %r_mlast; mul.wide.u32 %rd_x3, %r_tmp0, %r_aq_rs; add.u64 %rd_x3, %rd_gaq, %rd_x3;

    // W[grp, 1024, 4096]
    shl.b32 %r_tmp0, %r_grp, 10; add.u32 %r_tmp0, %r_tmp0, %r_nb; add.u32 %r_tmp0, %r_tmp0, %r_r;
    cvt.u64.u32 %rd_w0, %r_tmp0; shl.b64 %rd_w0, %rd_w0, 12; add.u64 %rd_w0, %rd_w0, %rd_koff; add.u64 %rd_w0, %rd_wq, %rd_w0;
    mov.u64 %rd_ws16, 65536;

    // WS[grp, 32, 128]
    shl.b32 %r_tmp0, %r_grp, 5; shr.u32 %r_tmp1, %r_nb, 5; add.u32 %r_tmp0, %r_tmp0, %r_tmp1;
    cvt.u64.u32 %rd_wsp0, %r_tmp0; shl.b64 %rd_wsp0, %rd_wsp0, 7; add.u64 %rd_wsp0, %rd_ws, %rd_wsp0;"#
    );
    for b in 1..n_wb {
        let off = b * 128;
        let _ = writeln!(s, "    add.u64 %rd_wsp{b}, %rd_wsp0, {off};");
    }
    let _ = writeln!(
        s,
        "    shl.b32 %r_row0, %r_warp, 4; add.u32 %r_row0, %r_row0, %r_g; add.u32 %r_row0, %r_mb, %r_row0;\n\
         \x20   add.u32 %r_row1, %r_row0, 8;\n\
         \x20   setp.lt.u32 %p0, %r_row0, %r_m;\n\
         \x20   setp.lt.u32 %p1, %r_row1, %r_m;\n\
         \x20   min.u32 %r_tmp0, %r_row0, %r_mlast;\n\
         \x20   min.u32 %r_tmp1, %r_row1, %r_mlast;\n\
         \x20   mul.wide.u32 %rd_as0, %r_tmp0, %r_as_rs; add.u64 %rd_as0, %rd_gas, %rd_as0;\n\
         \x20   mul.wide.u32 %rd_as1, %r_tmp1, %r_as_rs; add.u64 %rd_as1, %rd_gas, %rd_as1;\n\
         \x20   shl.b32 %r_col, %r_grp, 10; add.u32 %r_col, %r_col, %r_nb; shl.b32 %r_tmp0, %r_t, 1; add.u32 %r_col, %r_col, %r_tmp0;\n\
         \x20   cvt.u64.u32 %rd_tmp0, %r_col;\n\
         \x20   min.u32 %r_tmp0, %r_row0, %r_mlast;\n\
         \x20   mul.wide.u32 %rd_o0, %r_tmp0, %r_out_rs; add.u64 %rd_o0, %rd_o0, %rd_tmp0; shl.b64 %rd_o0, %rd_o0, 2; add.u64 %rd_o0, %rd_out, %rd_o0;\n\
         \x20   mul.wide.u32 %rd_o1, %r_tmp1, %r_out_rs; add.u64 %rd_o1, %rd_o1, %rd_tmp0; shl.b64 %rd_o1, %rd_o1, 2; add.u64 %rd_o1, %rd_out, %rd_o1;"
    );
    if sk4 {
        s.push_str(
            "    cvt.u64.u32 %rd_tmp0, %r_kb0; shl.b64 %rd_tmp0, %rd_tmp0, 2;\n\
             \x20   add.u64 %rd_as0, %rd_as0, %rd_tmp0;\n\
             \x20   add.u64 %rd_as1, %rd_as1, %rd_tmp0;\n",
        );
        for b in 0..n_wb {
            let _ = writeln!(s, "    add.u64 %rd_wsp{b}, %rd_wsp{b}, %rd_tmp0;");
        }
    }
    let _ = writeln!(
        s,
        "    mov.u64 %rd_tmp0, s_x; cvt.u64.u32 %rd_wt, %r_soff;\n\
         \x20   add.u64 %rd_sx0, %rd_tmp0, %rd_wt; add.u64 %rd_sx1, %rd_sx0, 8192;\n\
         \x20   and.b64 %rd_da0, %rd_tmp0, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;\n\
         \x20   add.u64 %rd_da1, %rd_da0, 512;\n\
         \x20   mov.u64 %rd_tmp0, s_w;\n\
         \x20   add.u64 %rd_sw0, %rd_tmp0, %rd_wt; add.u64 %rd_sw1, %rd_sw0, {sw_stage};\n\
         \x20   and.b64 %rd_db0, %rd_tmp0, 0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000;\n\
         \x20   add.u64 %rd_db1, %rd_db0, {db_stage_step};"
    );
    for i in 0..acc_n {
        let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0;");
    }
    if sk4 {
        s.push_str("    cvt.u64.u32 %rd_kbb, %r_kb0; shl.b64 %rd_kbb, %rd_kbb, 7;\n");
    } else {
        s.push_str("    mov.u64 %rd_kbb, 0;\n");
    }
    emit_x64_fp8_cp_async(s, bn, "%rd_sx0", "%rd_sw0", "%rd_kbb");
    let _ = writeln!(
        s,
        "    cp.async.wait_group 0;\n\
         \x20   fence.proxy.async.shared::cta;\n\
         \x20   bar.sync 0;\n\
         \x20   mov.u32 %r_kb, 0;\n\
         L_{lbl}_KB:\n\
         \x20   and.b32 %r_tmp0, %r_kb, 1;\n\
         \x20   setp.eq.u32 %p_even, %r_tmp0, 0;\n\
         \x20   selp.u64 %rd_da, %rd_da0, %rd_da1, %p_even;\n\
         \x20   selp.u64 %rd_db, %rd_db0, %rd_db1, %p_even;\n\
         \x20   ld.global.nc.u32 %r_as0, [%rd_as0]; add.u64 %rd_as0, %rd_as0, 4;\n\
         \x20   ld.global.nc.u32 %r_as1, [%rd_as1]; add.u64 %rd_as1, %rd_as1, 4;"
    );
    for b in 0..n_wb {
        let _ = writeln!(s, "    ld.global.nc.u32 %r_ws{b}, [%rd_wsp{b}]; add.u64 %rd_wsp{b}, %rd_wsp{b}, 4;");
    }
    for sub in 0..4usize {
        if sub == 0 {
            s.push_str("    wgmma.fence.sync.aligned;\n");
            emit_wgmma_inst(s, bn, 0, "%rd_da", "%rd_db");
            s.push_str("    wgmma.commit_group.sync.aligned;\n");
            let _ = writeln!(
                s,
                "    add.u32 %r_kbn, %r_kb, 1;\n\
                 \x20   setp.lt.u32 %p_has1, %r_kbn, {kb_lim};\n\
                 \x20   @!%p_has1 bra L_{lbl}_PF_DONE;\n\
                 \x20   selp.u64 %rd_sx_n, %rd_sx1, %rd_sx0, %p_even;\n\
                 \x20   selp.u64 %rd_sw_n, %rd_sw1, %rd_sw0, %p_even;\n\
                 \x20   add.u64 %rd_kbb, %rd_kbb, 128;"
            );
            emit_x64_fp8_cp_async(s, bn, "%rd_sx_n", "%rd_sw_n", "%rd_kbb");
            let _ = writeln!(s, "L_{lbl}_PF_DONE:");
        } else {
            let off = sub * 2;
            let _ = writeln!(s, "    add.u64 %rd_ta, %rd_da, {off}; add.u64 %rd_tb, %rd_db, {off};");
            s.push_str("    wgmma.fence.sync.aligned;\n");
            emit_wgmma_inst(s, bn, 0, "%rd_ta", "%rd_tb");
            s.push_str("    wgmma.commit_group.sync.aligned;\n");
        }
        let sh = sub * 8;
        let _ = writeln!(s, "    bfe.u32 %r_tmp0, %r_as0, {sh}, 8;");
        emit_ue8m0_to_f32(s, "%r_tmp0", "%r_tmp0", "%p_z", "%fxs0");
        let _ = writeln!(s, "    bfe.u32 %r_tmp0, %r_as1, {sh}, 8;");
        emit_ue8m0_to_f32(s, "%r_tmp0", "%r_tmp0", "%p_z", "%fxs1");
        for b in 0..n_wb {
            let _ = writeln!(s, "    bfe.u32 %r_tmp0, %r_ws{b}, {sh}, 8;");
            emit_ue8m0_to_f32(s, "%r_tmp0", "%r_tmp0", "%p_z", "%fws");
            let _ = writeln!(
                s,
                "    mul.rn.f32 %fsc0_{b}, %fxs0, %fws; mul.rn.f32 %fsc1_{b}, %fxs1, %fws;"
            );
        }
        s.push_str("    wgmma.wait_group.sync.aligned 0;\n");
        for j in 0..nj {
            let a = j * 4;
            let b = j / 4;
            let _ = writeln!(
                s,
                "    fma.rn.f32 %fa{a0}, %ft{a0}, %fsc0_{b}, %fa{a0}; fma.rn.f32 %fa{a1}, %ft{a1}, %fsc0_{b}, %fa{a1}; \
                 fma.rn.f32 %fa{a2}, %ft{a2}, %fsc1_{b}, %fa{a2}; fma.rn.f32 %fa{a3}, %ft{a3}, %fsc1_{b}, %fa{a3};",
                a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
            );
        }
    }
    let _ = writeln!(
        s,
        "    add.u32 %r_kb, %r_kb, 1;\n\
         \x20   setp.lt.u32 %p_loop, %r_kb, {kb_lim};\n\
         \x20   @!%p_loop bra L_{lbl}_ST;\n\
         \x20   cp.async.wait_group 0;\n\
         \x20   fence.proxy.async.shared::cta;\n\
         \x20   bar.sync 0;\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_ST:"
    );
    for j in 0..nj {
        let a = j * 4;
        let off = j * 32;
        let _ = writeln!(
            s,
            "    @%p0 st.global.v2.f32 [%rd_o0 + {off:3}], {{%fa{a0}, %fa{a1}}}; @%p1 st.global.v2.f32 [%rd_o1 + {off:3}], {{%fa{a2}, %fa{a3}}};",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
        );
    }
    let _ = writeln!(s, "L_{lbl}_RET:\n    ret;\n}}\n");
}

/// Wave-12c Canonical 4-Leaf Vectorized `v4.f32` Split-K4 Reductions (Lean 4 Theorem 85: `0-ULP`!).
fn emit_splitk4_reduce_f32(s: &mut String) {
    s.push_str(
        r#".visible .entry dsv41_splitk4_reduce_f32(
    .param .u64 p_part,
    .param .u64 p_out,
    .param .u32 p_total
)
{
    .reg .pred %p0;
    .reg .u32  %r0, %r1, %r2;
    .reg .u64  %rd0, %rd1, %rd2, %rd3, %rd4;
    .reg .f32  %f<16>;

    ld.param.u64 %rd0, [p_part];
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r0,  [p_total];

    mov.u32 %r1, %ctaid.x; shl.b32 %r1, %r1, 8;
    mov.u32 %r2, %tid.x;   add.u32 %r1, %r1, %r2;
    shl.b32 %r1, %r1, 2; // v4 index * 4
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_SK4R_RET;

    cvt.u64.u32 %rd2, %r0; shl.b64 %rd2, %rd2, 2;
    cvt.u64.u32 %rd3, %r1; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.nc.v4.f32 {%f0,  %f1,  %f2,  %f3},  [%rd4]; add.u64 %rd4, %rd4, %rd2;
    ld.global.nc.v4.f32 {%f4,  %f5,  %f6,  %f7},  [%rd4]; add.u64 %rd4, %rd4, %rd2;
    ld.global.nc.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd4]; add.u64 %rd4, %rd4, %rd2;
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd4];
    add.rn.f32 %f0, %f0, %f4; add.rn.f32 %f8,  %f8,  %f12; add.rn.f32 %f0, %f0, %f8;
    add.rn.f32 %f1, %f1, %f5; add.rn.f32 %f9,  %f9,  %f13; add.rn.f32 %f1, %f1, %f9;
    add.rn.f32 %f2, %f2, %f6; add.rn.f32 %f10, %f10, %f14; add.rn.f32 %f2, %f2, %f10;
    add.rn.f32 %f3, %f3, %f7; add.rn.f32 %f11, %f11, %f15; add.rn.f32 %f3, %f3, %f11;
    add.u64 %rd4, %rd1, %rd3;
    st.global.v4.f32 [%rd4], {%f0, %f1, %f2, %f3};
L_SK4R_RET:
    ret;
}

// Wave-12e Fused Split-K4 Reduce + Exact mHC Post (`wo_b` -> `d_h_out`, Theorem 91: 0-ULP!).
// Eliminates 40 `mhc_post` launches + 52.4 MB `d_sub_out` round-trip per step!
.visible .entry dsv41_splitk4_reduce_mhc_post_f32(
    .param .u64 p_part,
    .param .u64 p_h_in,
    .param .u64 p_post,
    .param .u64 p_comb,
    .param .u64 p_h_out,
    .param .u32 p_m,
    .param .u32 p_dim
)
{
    .reg .pred %p0;
    .reg .u32  %r<6>;
    .reg .u64  %rd<16>;
    .reg .f32  %f<16>, %fs<4>;

    ld.param.u64 %rd0, [p_part];
    ld.param.u64 %rd1, [p_h_in];
    ld.param.u64 %rd2, [p_post];
    ld.param.u64 %rd3, [p_comb];
    ld.param.u64 %rd4, [p_h_out];
    ld.param.u32 %r5,  [p_m];
    ld.param.u32 %r0,  [p_dim];

    mov.u32 %r1, %ctaid.y;        // m
    setp.ge.u32 %p0, %r1, %r5;
    @%p0 bra L_SK4MP_RET;
    mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 8;
    mov.u32 %r4, %tid.x; add.u32 %r2, %r2, %r4; // d
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_SK4MP_RET;

    mul.wide.u32 %rd13, %r5, %r0; shl.b64 %rd13, %rd13, 2; // slice_bytes = M * dim * 4
    mul.wide.u32 %rd14, %r1, %r0; cvt.u64.u32 %rd7, %r2; add.u64 %rd14, %rd14, %rd7; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd15, %rd0, %rd14;
    ld.global.nc.f32 %fs0, [%rd15]; add.u64 %rd15, %rd15, %rd13;
    ld.global.nc.f32 %fs1, [%rd15]; add.u64 %rd15, %rd15, %rd13;
    ld.global.nc.f32 %fs2, [%rd15]; add.u64 %rd15, %rd15, %rd13;
    ld.global.nc.f32 %fs3, [%rd15];
    add.rn.f32 %fs0, %fs0, %fs1; add.rn.f32 %fs2, %fs2, %fs3; add.rn.f32 %f0, %fs0, %fs2;

    cvt.u64.u32 %rd5, %r0; shl.b64 %rd5, %rd5, 2;        // dim_bytes
    mul.wide.u32 %rd6, %r1, %r0; shl.b64 %rd6, %rd6, 4;  // m * 4 * dim * 4
    shl.b64 %rd7, %rd7, 2;                               // d * 4
    add.u64 %rd8, %rd1, %rd6; add.u64 %rd8, %rd8, %rd7;  // h_in[m, 0, d]
    add.u64 %rd9, %rd4, %rd6; add.u64 %rd9, %rd9, %rd7;  // h_out[m, 0, d]

    ld.global.nc.f32 %f1, [%rd8];
    add.u64 %rd8, %rd8, %rd5; ld.global.nc.f32 %f2, [%rd8];
    add.u64 %rd8, %rd8, %rd5; ld.global.nc.f32 %f3, [%rd8];
    add.u64 %rd8, %rd8, %rd5; ld.global.nc.f32 %f4, [%rd8];

    cvt.u64.u32 %rd11, %r1; shl.b64 %rd11, %rd11, 4; add.u64 %rd11, %rd2, %rd11; // post[m]
    ld.global.nc.v4.f32 {%f5, %f6, %f7, %f8}, [%rd11];
    cvt.u64.u32 %rd12, %r1; shl.b64 %rd12, %rd12, 6; add.u64 %rd12, %rd3, %rd12; // comb[m]

    // k = 0
    ld.global.nc.f32 %f9,  [%rd12 +  0]; ld.global.nc.f32 %f10, [%rd12 + 16];
    ld.global.nc.f32 %f11, [%rd12 + 32]; ld.global.nc.f32 %f12, [%rd12 + 48];
    mul.f32 %f13, %f5, %f0;
    fma.rn.f32 %f13, %f9,  %f1, %f13; fma.rn.f32 %f13, %f10, %f2, %f13;
    fma.rn.f32 %f13, %f11, %f3, %f13; fma.rn.f32 %f13, %f12, %f4, %f13;
    st.global.f32 [%rd9], %f13;

    // k = 1
    add.u64 %rd9, %rd9, %rd5;
    ld.global.nc.f32 %f9,  [%rd12 +  4]; ld.global.nc.f32 %f10, [%rd12 + 20];
    ld.global.nc.f32 %f11, [%rd12 + 36]; ld.global.nc.f32 %f12, [%rd12 + 52];
    mul.f32 %f13, %f6, %f0;
    fma.rn.f32 %f13, %f9,  %f1, %f13; fma.rn.f32 %f13, %f10, %f2, %f13;
    fma.rn.f32 %f13, %f11, %f3, %f13; fma.rn.f32 %f13, %f12, %f4, %f13;
    st.global.f32 [%rd9], %f13;

    // k = 2
    add.u64 %rd9, %rd9, %rd5;
    ld.global.nc.f32 %f9,  [%rd12 +  8]; ld.global.nc.f32 %f10, [%rd12 + 24];
    ld.global.nc.f32 %f11, [%rd12 + 40]; ld.global.nc.f32 %f12, [%rd12 + 56];
    mul.f32 %f13, %f7, %f0;
    fma.rn.f32 %f13, %f9,  %f1, %f13; fma.rn.f32 %f13, %f10, %f2, %f13;
    fma.rn.f32 %f13, %f11, %f3, %f13; fma.rn.f32 %f13, %f12, %f4, %f13;
    st.global.f32 [%rd9], %f13;

    // k = 3
    add.u64 %rd9, %rd9, %rd5;
    ld.global.nc.f32 %f9,  [%rd12 + 12]; ld.global.nc.f32 %f10, [%rd12 + 28];
    ld.global.nc.f32 %f11, [%rd12 + 44]; ld.global.nc.f32 %f12, [%rd12 + 60];
    mul.f32 %f13, %f8, %f0;
    fma.rn.f32 %f13, %f9,  %f1, %f13; fma.rn.f32 %f13, %f10, %f2, %f13;
    fma.rn.f32 %f13, %f11, %f3, %f13; fma.rn.f32 %f13, %f12, %f4, %f13;
    st.global.f32 [%rd9], %f13;
L_SK4MP_RET:
    ret;
}

// Wave-12e Fused Split-K4 Dual Reduce + Clamped SwiGLU + 8-Lane Sub-Warp b32 Quant (`sw1+sw3` -> `d_sq, d_ss`, Theorem 91: 0-ULP!).
// Eliminates 40 `swiglu_clamped_quant` launches + 47.2 MB `(d_sg, d_su)` round-trip per step!
.visible .entry dsv41_splitk4_dual_reduce_swiglu_quant_b32_f32(
    .param .u64 p_part1,
    .param .u64 p_part2,
    .param .u64 p_yq,
    .param .u64 p_ys,
    .param .u32 p_total,
    .param .f32 p_limit
)
{
    .reg .pred %p<4>;
    .reg .b16  %he0, %he1;
    .reg .u32  %r<16>;
    .reg .u64  %rd<10>;
    .reg .f32  %fg<16>, %fu<16>, %ft<8>, %flim, %fnlim;

    ld.param.u64 %rd0, [p_part1];
    ld.param.u64 %rd8, [p_part2];
    ld.param.u64 %rd1, [p_yq];
    ld.param.u64 %rd5, [p_ys];
    ld.param.u32 %r0,  [p_total];
    ld.param.f32 %flim, [p_limit];
    neg.f32 %fnlim, %flim;

    mov.u32 %r2, %tid.x;
    mov.u32 %r1, %ctaid.x; shl.b32 %r1, %r1, 8; add.u32 %r1, %r1, %r2;
    shl.b32 %r1, %r1, 2; // idx4
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_SK4DSQ_RET;

    cvt.u64.u32 %rd2, %r0; shl.b64 %rd2, %rd2, 2;
    cvt.u64.u32 %rd3, %r1; shl.b64 %rd3, %rd3, 2;

    add.u64 %rd4, %rd0, %rd3;
    ld.global.nc.v4.f32 {%fg0,  %fg1,  %fg2,  %fg3},  [%rd4]; add.u64 %rd4, %rd4, %rd2;
    ld.global.nc.v4.f32 {%fg4,  %fg5,  %fg6,  %fg7},  [%rd4]; add.u64 %rd4, %rd4, %rd2;
    ld.global.nc.v4.f32 {%fg8,  %fg9,  %fg10, %fg11}, [%rd4]; add.u64 %rd4, %rd4, %rd2;
    ld.global.nc.v4.f32 {%fg12, %fg13, %fg14, %fg15}, [%rd4];
    add.rn.f32 %fg0, %fg0, %fg4; add.rn.f32 %fg8,  %fg8,  %fg12; add.rn.f32 %fg0, %fg0, %fg8;
    add.rn.f32 %fg1, %fg1, %fg5; add.rn.f32 %fg9,  %fg9,  %fg13; add.rn.f32 %fg1, %fg1, %fg9;
    add.rn.f32 %fg2, %fg2, %fg6; add.rn.f32 %fg10, %fg10, %fg14; add.rn.f32 %fg2, %fg2, %fg10;
    add.rn.f32 %fg3, %fg3, %fg7; add.rn.f32 %fg11, %fg11, %fg15; add.rn.f32 %fg3, %fg3, %fg11;

    add.u64 %rd9, %rd8, %rd3;
    ld.global.nc.v4.f32 {%fu0,  %fu1,  %fu2,  %fu3},  [%rd9]; add.u64 %rd9, %rd9, %rd2;
    ld.global.nc.v4.f32 {%fu4,  %fu5,  %fu6,  %fu7},  [%rd9]; add.u64 %rd9, %rd9, %rd2;
    ld.global.nc.v4.f32 {%fu8,  %fu9,  %fu10, %fu11}, [%rd9]; add.u64 %rd9, %rd9, %rd2;
    ld.global.nc.v4.f32 {%fu12, %fu13, %fu14, %fu15}, [%rd9];
    add.rn.f32 %fu0, %fu0, %fu4; add.rn.f32 %fu8,  %fu8,  %fu12; add.rn.f32 %fu0, %fu0, %fu8;
    add.rn.f32 %fu1, %fu1, %fu5; add.rn.f32 %fu9,  %fu9,  %fu13; add.rn.f32 %fu1, %fu1, %fu9;
    add.rn.f32 %fu2, %fu2, %fu6; add.rn.f32 %fu10, %fu10, %fu14; add.rn.f32 %fu2, %fu2, %fu10;
    add.rn.f32 %fu3, %fu3, %fu7; add.rn.f32 %fu11, %fu11, %fu15; add.rn.f32 %fu3, %fu3, %fu11;

    // Exact clamped SwiGLU matching dsv41_swiglu_clamped_quant_b32_4w_f32 bit-for-bit (0-ULP!)
    min.f32 %fg0, %fg0, %flim; min.f32 %fu0, %fu0, %flim; max.f32 %fu0, %fu0, %fnlim;
    mul.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0;
    mul.f32 %ft0, %fg0, %ft0; mul.f32 %fg0, %ft0, %fu0;

    min.f32 %fg1, %fg1, %flim; min.f32 %fu1, %fu1, %flim; max.f32 %fu1, %fu1, %fnlim;
    mul.f32 %ft0, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0;
    mul.f32 %ft0, %fg1, %ft0; mul.f32 %fg1, %ft0, %fu1;

    min.f32 %fg2, %fg2, %flim; min.f32 %fu2, %fu2, %flim; max.f32 %fu2, %fu2, %fnlim;
    mul.f32 %ft0, %fg2, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0;
    mul.f32 %ft0, %fg2, %ft0; mul.f32 %fg2, %ft0, %fu2;

    min.f32 %fg3, %fg3, %flim; min.f32 %fu3, %fu3, %flim; max.f32 %fu3, %fu3, %fnlim;
    mul.f32 %ft0, %fg3, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0;
    mul.f32 %ft0, %fg3, %ft0; mul.f32 %fg3, %ft0, %fu3;

    // Exact 8-lane sub-warp b32 UE8M0 quant (0-ULP!)
    abs.f32 %ft1, %fg0; abs.f32 %ft2, %fg1; max.f32 %ft1, %ft1, %ft2;
    abs.f32 %ft2, %fg2; max.f32 %ft1, %ft1, %ft2;
    abs.f32 %ft2, %fg3; max.f32 %ft1, %ft1, %ft2;
    max.f32 %ft1, %ft1, 0f38D1B717;
    shfl.sync.bfly.b32 %ft2, %ft1, 4, 0x1f, 0xffffffff; max.f32 %ft1, %ft1, %ft2;
    shfl.sync.bfly.b32 %ft2, %ft1, 2, 0x1f, 0xffffffff; max.f32 %ft1, %ft1, %ft2;
    shfl.sync.bfly.b32 %ft2, %ft1, 1, 0x1f, 0xffffffff; max.f32 %ft1, %ft1, %ft2;

    mul.rn.f32 %ft3, %ft1, 0f3B124925;
    mov.b32 %r4, %ft3;
    shr.u32 %r5, %r4, 23; and.b32 %r5, %r5, 0xFF;
    and.b32 %r6, %r4, 0x007FFFFF;
    setp.ne.u32 %p1, %r6, 0; selp.u32 %r7, 1, 0, %p1;
    add.u32 %r5, %r5, %r7; max.u32 %r5, %r5, 1; min.u32 %r5, %r5, 253;
    sub.u32 %r8, 254, %r5; shl.b32 %r8, %r8, 23; mov.b32 %ft4, %r8;

    mul.rn.f32 %fg0, %fg0, %ft4; min.f32 %fg0, %fg0, 0f43E00000; max.f32 %fg0, %fg0, 0fC3E00000;
    mul.rn.f32 %fg1, %fg1, %ft4; min.f32 %fg1, %fg1, 0f43E00000; max.f32 %fg1, %fg1, 0fC3E00000;
    mul.rn.f32 %fg2, %fg2, %ft4; min.f32 %fg2, %fg2, 0f43E00000; max.f32 %fg2, %fg2, 0fC3E00000;
    mul.rn.f32 %fg3, %fg3, %ft4; min.f32 %fg3, %fg3, 0f43E00000; max.f32 %fg3, %fg3, 0fC3E00000;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fg1, %fg0;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fg3, %fg2;
    mov.b32 %r9, {%he0, %he1};
    cvt.u64.u32 %rd6, %r1; add.u64 %rd6, %rd1, %rd6;
    st.global.u32 [%rd6], %r9;

    and.b32 %r10, %r2, 7; setp.eq.u32 %p2, %r10, 0;
    @!%p2 bra L_SK4DSQ_RET;
    shr.u32 %r11, %r1, 5; cvt.u64.u32 %rd7, %r11; add.u64 %rd7, %rd5, %rd7;
    st.global.u8 [%rd7], %r5;
L_SK4DSQ_RET:
    ret;
}

// Wave-12d Fused Canonical 4-Leaf Split-K4 Reduce + 8-Lane Sub-Warp b32 Quantization (Theorem 90: 0-ULP!).
// Eliminates 40 standalone `quant_act_b32` launches + 84 MB `d_wo_u` round-trip on `wo_a -> wo_b`!
.visible .entry dsv41_splitk4_reduce_quant_b32_f32(
    .param .u64 p_part,
    .param .u64 p_yq,
    .param .u64 p_ys,
    .param .u32 p_total
)
{
    .reg .pred %p<4>;
    .reg .b16  %he0, %he1;
    .reg .u32  %r<16>;
    .reg .u64  %rd<8>;
    .reg .f32  %f<20>;

    ld.param.u64 %rd0, [p_part];
    ld.param.u64 %rd1, [p_yq];
    ld.param.u64 %rd5, [p_ys];
    ld.param.u32 %r0,  [p_total];

    mov.u32 %r2, %tid.x;
    mov.u32 %r1, %ctaid.x; shl.b32 %r1, %r1, 8; add.u32 %r1, %r1, %r2;
    shl.b32 %r1, %r1, 2; // idx4 = (cta * 256 + tid) * 4
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_SK4RQ_RET;

    cvt.u64.u32 %rd2, %r0; shl.b64 %rd2, %rd2, 2;
    cvt.u64.u32 %rd3, %r1; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.nc.v4.f32 {%f0,  %f1,  %f2,  %f3},  [%rd4]; add.u64 %rd4, %rd4, %rd2;
    ld.global.nc.v4.f32 {%f4,  %f5,  %f6,  %f7},  [%rd4]; add.u64 %rd4, %rd4, %rd2;
    ld.global.nc.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd4]; add.u64 %rd4, %rd4, %rd2;
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd4];
    add.rn.f32 %f0, %f0, %f4; add.rn.f32 %f8,  %f8,  %f12; add.rn.f32 %f0, %f0, %f8;
    add.rn.f32 %f1, %f1, %f5; add.rn.f32 %f9,  %f9,  %f13; add.rn.f32 %f1, %f1, %f9;
    add.rn.f32 %f2, %f2, %f6; add.rn.f32 %f10, %f10, %f14; add.rn.f32 %f2, %f2, %f10;
    add.rn.f32 %f3, %f3, %f7; add.rn.f32 %f11, %f11, %f15; add.rn.f32 %f3, %f3, %f11;

    // Exact 8-lane sub-warp b32 UE8M0 quant (Theorem 88 & 90: 0-ULP == quant_act_b32_4w!)
    abs.f32 %f16, %f0; abs.f32 %f17, %f1; max.f32 %f16, %f16, %f17;
    abs.f32 %f17, %f2; max.f32 %f16, %f16, %f17;
    abs.f32 %f17, %f3; max.f32 %f16, %f16, %f17;
    max.f32 %f16, %f16, 0f38D1B717;
    shfl.sync.bfly.b32 %f17, %f16, 4, 0x1f, 0xffffffff; max.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16, 2, 0x1f, 0xffffffff; max.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16, 1, 0x1f, 0xffffffff; max.f32 %f16, %f16, %f17;

    mul.rn.f32 %f18, %f16, 0f3B124925;
    mov.b32 %r4, %f18;
    shr.u32 %r5, %r4, 23; and.b32 %r5, %r5, 0xFF;
    and.b32 %r6, %r4, 0x007FFFFF;
    setp.ne.u32 %p1, %r6, 0; selp.u32 %r7, 1, 0, %p1;
    add.u32 %r5, %r5, %r7; max.u32 %r5, %r5, 1; min.u32 %r5, %r5, 253;
    sub.u32 %r8, 254, %r5; shl.b32 %r8, %r8, 23; mov.b32 %f19, %r8;

    mul.rn.f32 %f0, %f0, %f19; min.f32 %f0, %f0, 0f43E00000; max.f32 %f0, %f0, 0fC3E00000;
    mul.rn.f32 %f1, %f1, %f19; min.f32 %f1, %f1, 0f43E00000; max.f32 %f1, %f1, 0fC3E00000;
    mul.rn.f32 %f2, %f2, %f19; min.f32 %f2, %f2, 0f43E00000; max.f32 %f2, %f2, 0fC3E00000;
    mul.rn.f32 %f3, %f3, %f19; min.f32 %f3, %f3, 0f43E00000; max.f32 %f3, %f3, 0fC3E00000;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %f1, %f0;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %f3, %f2;
    mov.b32 %r9, {%he0, %he1};
    cvt.u64.u32 %rd6, %r1; add.u64 %rd6, %rd1, %rd6;
    st.global.u32 [%rd6], %r9;

    and.b32 %r10, %r2, 7; setp.eq.u32 %p2, %r10, 0;
    @!%p2 bra L_SK4RQ_RET;
    shr.u32 %r11, %r1, 5; cvt.u64.u32 %rd7, %r11; add.u64 %rd7, %rd5, %rd7;
    st.global.u8 [%rd7], %r5;
L_SK4RQ_RET:
    ret;
}

.visible .entry dsv41_splitk4_dual_reduce_f32(
    .param .u64 p_part1,
    .param .u64 p_out1,
    .param .u32 p_tot1,
    .param .u64 p_part2,
    .param .u64 p_out2,
    .param .u32 p_tot2
)
{
    .reg .pred %p0, %p1;
    .reg .u32  %r<6>;
    .reg .u64  %rd<10>;
    .reg .f32  %f<16>;

    ld.param.u64 %rd0, [p_part1];
    ld.param.u64 %rd1, [p_out1];
    ld.param.u32 %r0,  [p_tot1];
    ld.param.u64 %rd5, [p_part2];
    ld.param.u64 %rd6, [p_out2];
    ld.param.u32 %r3,  [p_tot2];

    mov.u32 %r1, %ctaid.x; shl.b32 %r1, %r1, 8;
    mov.u32 %r2, %tid.x;   add.u32 %r1, %r1, %r2;
    shl.b32 %r1, %r1, 2;
    add.u32 %r4, %r0, %r3;
    setp.ge.u32 %p0, %r1, %r4;
    @%p0 bra L_SK4DR_RET;

    setp.lt.u32 %p1, %r1, %r0;
    sub.u32 %r5, %r1, %r0;
    selp.u32 %r1,  %r1,  %r5,  %p1;
    selp.u32 %r0,  %r0,  %r3,  %p1;
    selp.u64 %rd0, %rd0, %rd5, %p1;
    selp.u64 %rd1, %rd1, %rd6, %p1;

    cvt.u64.u32 %rd2, %r0; shl.b64 %rd2, %rd2, 2;
    cvt.u64.u32 %rd3, %r1; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.nc.v4.f32 {%f0,  %f1,  %f2,  %f3},  [%rd4]; add.u64 %rd4, %rd4, %rd2;
    ld.global.nc.v4.f32 {%f4,  %f5,  %f6,  %f7},  [%rd4]; add.u64 %rd4, %rd4, %rd2;
    ld.global.nc.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd4]; add.u64 %rd4, %rd4, %rd2;
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd4];
    add.rn.f32 %f0, %f0, %f4; add.rn.f32 %f8,  %f8,  %f12; add.rn.f32 %f0, %f0, %f8;
    add.rn.f32 %f1, %f1, %f5; add.rn.f32 %f9,  %f9,  %f13; add.rn.f32 %f1, %f1, %f9;
    add.rn.f32 %f2, %f2, %f6; add.rn.f32 %f10, %f10, %f14; add.rn.f32 %f2, %f2, %f10;
    add.rn.f32 %f3, %f3, %f7; add.rn.f32 %f11, %f11, %f15; add.rn.f32 %f3, %f3, %f11;
    add.u64 %rd4, %rd1, %rd3;
    st.global.v4.f32 [%rd4], {%f0, %f1, %f2, %f3};
L_SK4DR_RET:
    ret;
}

"#,
    );
}

/// 3. Wave-11 Native Hopper `sm_90a` BF16 LM-Head WGMMA (`dsv41_wgmma_bf16_gemm_64x128_f32`).
///    - `wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16`, `scale_d = 1` (ZERO `%ft` regs, ~96 regs!).
///    - Static SMEM = `s_x[16384] + s_w[32768] = 49,152 B` (`48 KiB`, `4` CTAs/SM, zero dynamic SMEM).
///    - 2D L2 Super-Tile Swizzling (`GROUP_M = 8`) + upper-64 col guard (`N % 64 == 0`, `K % 64 == 0`),
///      covering `TP = 1 (129280)`, `TP = 2 (64640)`, `TP = 4 (32320)`, and `65536` at exact `0-ULP` across `M = 1..4096`!
///    Grid: `(ceil(N / 128), ceil(M / 64), 1)`, Block: `(128, 1, 1)`.
fn emit_wgmma_bf16_64x128(s: &mut String) {
    let lbl = "WG11BF16";
    let _ = writeln!(
        s,
        r#".visible .entry dsv41_wgmma_bf16_gemm_64x128_f32(
    .param .u64 p_x,
    .param .u64 p_w_bf16,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
.maxntid 128, 1, 1
.minnctapersm 2
{{
    .shared .align 1024 .b8 s_x[16384];
    .shared .align 1024 .b8 s_w[32768];
    .reg .pred %p0, %p1, %p_nhi, %p0_hi, %p1_hi, %p_even, %p_has1, %p_loop, %p_ret;
    .reg .u32  %r_m, %r_n, %r_k, %r_mlast, %r_kb_tot;
    .reg .u32  %r_tid, %r_warp, %r_lane, %r_g, %r_t, %r_c, %r_r, %r_sw, %r_soff;
    .reg .u32  %r_gx, %r_gy, %r_lin, %r_gsz, %r_gid, %r_fm, %r_gm, %r_ig, %r_tm, %r_tn;
    .reg .u32  %r_nb, %r_mb, %r_row0, %r_row1, %r_col, %r_kb, %r_kbn, %r_tmp0, %r_tmp1;
    .reg .b32  %hb<4>;
    .reg .u64  %rd_x, %rd_w, %rd_out, %rd_koff_b, %rd_koff_f, %rd_ws16;
    .reg .u64  %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_w0;
    .reg .u64  %rd_sx0, %rd_sx1, %rd_sw0, %rd_sw1, %rd_da0, %rd_da1, %rd_db0, %rd_db1;
    .reg .u64  %rd_da, %rd_db, %rd_ta, %rd_tb, %rd_sx_n, %rd_sw_n, %rd_wt, %rd_kbb, %rd_kfx;
    .reg .u64  %rd_o0, %rd_o1, %rd_tmp0;
    .reg .f32  %fa<64>, %fx<8>;

    ld.param.u64 %rd_x,   [p_x];
    ld.param.u64 %rd_w,   [p_w_bf16];
    ld.param.u64 %rd_out, [p_out];
    ld.param.u32 %r_m,    [p_m];
    ld.param.u32 %r_n,    [p_n];
    ld.param.u32 %r_k,    [p_k];

    // 2D L2 Super-Tile Swizzling (GROUP_M = 8 -> keeps 1.32 GB LM-Head L2-hot across M-tiles!)
    mov.u32 %r_gx, %nctaid.x;
    mov.u32 %r_gy, %nctaid.y;
    mov.u32 %r_lin, %ctaid.y;
    mov.u32 %r_tmp0, %ctaid.x;
    mad.lo.u32 %r_lin, %r_lin, %r_gx, %r_tmp0;
    shl.b32 %r_gsz, %r_gx, 3;
    div.u32 %r_gid, %r_lin, %r_gsz;
    shl.b32 %r_fm, %r_gid, 3;
    sub.u32 %r_gm, %r_gy, %r_fm; min.u32 %r_gm, %r_gm, 8;
    mul.lo.u32 %r_tmp0, %r_gid, %r_gsz; sub.u32 %r_ig, %r_lin, %r_tmp0;
    rem.u32 %r_tmp0, %r_ig, %r_gm; add.u32 %r_tm, %r_fm, %r_tmp0;
    div.u32 %r_tn, %r_ig, %r_gm;

    shl.b32 %r_nb, %r_tn, 7;
    shl.b32 %r_mb, %r_tm, 6;
    setp.ge.u32 %p_ret, %r_nb, %r_n;
    @%p_ret bra L_{lbl}_RET;
    setp.ge.u32 %p_ret, %r_mb, %r_m;
    @%p_ret bra L_{lbl}_RET;

    add.u32 %r_tmp0, %r_nb, 64;
    setp.lt.u32 %p_nhi, %r_tmp0, %r_n;

    sub.u32 %r_mlast, %r_m, 1;
    shr.u32 %r_kb_tot, %r_k, 6;             // K / 64

    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_g, %r_lane, 2;
    and.b32 %r_t, %r_lane, 3;

    and.b32 %r_c, %r_tid, 7;
    shr.u32 %r_r, %r_tid, 3;
    and.b32 %r_sw, %r_r, 7; xor.b32 %r_sw, %r_c, %r_sw;
    shl.b32 %r_soff, %r_r, 7; shl.b32 %r_tmp0, %r_sw, 4; add.u32 %r_soff, %r_soff, %r_tmp0;
    shl.b32 %r_tmp0, %r_c, 4; cvt.u64.u32 %rd_koff_b, %r_tmp0; // 16 * c (BF16 bytes)
    shl.b32 %r_tmp0, %r_c, 5; cvt.u64.u32 %rd_koff_f, %r_tmp0; // 32 * c (F32 bytes)

    add.u32 %r_tmp0, %r_mb, %r_r; min.u32 %r_tmp0, %r_tmp0, %r_mlast;
    mul.wide.u32 %rd_x0, %r_tmp0, %r_k; shl.b64 %rd_x0, %rd_x0, 2; add.u64 %rd_x0, %rd_x0, %rd_koff_f; add.u64 %rd_x0, %rd_x, %rd_x0;
    add.u32 %r_tmp0, %r_mb, %r_r; add.u32 %r_tmp0, %r_tmp0, 16; min.u32 %r_tmp0, %r_tmp0, %r_mlast;
    mul.wide.u32 %rd_x1, %r_tmp0, %r_k; shl.b64 %rd_x1, %rd_x1, 2; add.u64 %rd_x1, %rd_x1, %rd_koff_f; add.u64 %rd_x1, %rd_x, %rd_x1;
    add.u32 %r_tmp0, %r_mb, %r_r; add.u32 %r_tmp0, %r_tmp0, 32; min.u32 %r_tmp0, %r_tmp0, %r_mlast;
    mul.wide.u32 %rd_x2, %r_tmp0, %r_k; shl.b64 %rd_x2, %rd_x2, 2; add.u64 %rd_x2, %rd_x2, %rd_koff_f; add.u64 %rd_x2, %rd_x, %rd_x2;
    add.u32 %r_tmp0, %r_mb, %r_r; add.u32 %r_tmp0, %r_tmp0, 48; min.u32 %r_tmp0, %r_tmp0, %r_mlast;
    mul.wide.u32 %rd_x3, %r_tmp0, %r_k; shl.b64 %rd_x3, %rd_x3, 2; add.u64 %rd_x3, %rd_x3, %rd_koff_f; add.u64 %rd_x3, %rd_x, %rd_x3;

    add.u32 %r_tmp0, %r_nb, %r_r;
    mul.wide.u32 %rd_w0, %r_tmp0, %r_k; shl.b64 %rd_w0, %rd_w0, 1; add.u64 %rd_w0, %rd_w0, %rd_koff_b; add.u64 %rd_w0, %rd_w, %rd_w0;
    cvt.u64.u32 %rd_ws16, %r_k; shl.b64 %rd_ws16, %rd_ws16, 5; // 16 * K * 2

    shl.b32 %r_row0, %r_warp, 4; add.u32 %r_row0, %r_row0, %r_g; add.u32 %r_row0, %r_mb, %r_row0;
    add.u32 %r_row1, %r_row0, 8;
    setp.lt.u32 %p0, %r_row0, %r_m;
    setp.lt.u32 %p1, %r_row1, %r_m;
    and.pred %p0_hi, %p0, %p_nhi;
    and.pred %p1_hi, %p1, %p_nhi;
    min.u32 %r_tmp0, %r_row0, %r_mlast;
    min.u32 %r_tmp1, %r_row1, %r_mlast;
    shl.b32 %r_col, %r_t, 1; add.u32 %r_col, %r_nb, %r_col;
    cvt.u64.u32 %rd_tmp0, %r_col;
    mul.wide.u32 %rd_o0, %r_tmp0, %r_n; add.u64 %rd_o0, %rd_o0, %rd_tmp0; shl.b64 %rd_o0, %rd_o0, 2; add.u64 %rd_o0, %rd_out, %rd_o0;
    mul.wide.u32 %rd_o1, %r_tmp1, %r_n; add.u64 %rd_o1, %rd_o1, %rd_tmp0; shl.b64 %rd_o1, %rd_o1, 2; add.u64 %rd_o1, %rd_out, %rd_o1;

    mov.u64 %rd_tmp0, s_x; cvt.u64.u32 %rd_wt, %r_soff;
    add.u64 %rd_sx0, %rd_tmp0, %rd_wt; add.u64 %rd_sx1, %rd_sx0, 8192;
    and.b64 %rd_da0, %rd_tmp0, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;
    add.u64 %rd_da1, %rd_da0, 512;
    mov.u64 %rd_tmp0, s_w;
    add.u64 %rd_sw0, %rd_tmp0, %rd_wt; add.u64 %rd_sw1, %rd_sw0, 16384;
    and.b64 %rd_db0, %rd_tmp0, 0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000;
    add.u64 %rd_db1, %rd_db0, 1024;"#
    );
    for i in 0..64 {
        let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0;");
    }
    let emit_bf16_load = |s: &mut String, sw_dst: &str, sx_dst: &str| {
        let _ = writeln!(
            s,
            "    add.u64 %rd_wt, %rd_w0, %rd_kbb;\n\
             \x20   cp.async.cg.shared.global [{sw_dst} +     0], [%rd_wt], 16;\n\
             \x20   add.u64 %rd_wt, %rd_wt, %rd_ws16; cp.async.cg.shared.global [{sw_dst} +  2048], [%rd_wt], 16;\n\
             \x20   add.u64 %rd_wt, %rd_wt, %rd_ws16; cp.async.cg.shared.global [{sw_dst} +  4096], [%rd_wt], 16;\n\
             \x20   add.u64 %rd_wt, %rd_wt, %rd_ws16; cp.async.cg.shared.global [{sw_dst} +  6144], [%rd_wt], 16;\n\
             \x20   add.u64 %rd_wt, %rd_wt, %rd_ws16; @%p_nhi cp.async.cg.shared.global [{sw_dst} +  8192], [%rd_wt], 16;\n\
             \x20   add.u64 %rd_wt, %rd_wt, %rd_ws16; @%p_nhi cp.async.cg.shared.global [{sw_dst} + 10240], [%rd_wt], 16;\n\
             \x20   add.u64 %rd_wt, %rd_wt, %rd_ws16; @%p_nhi cp.async.cg.shared.global [{sw_dst} + 12288], [%rd_wt], 16;\n\
             \x20   add.u64 %rd_wt, %rd_wt, %rd_ws16; @%p_nhi cp.async.cg.shared.global [{sw_dst} + 14336], [%rd_wt], 16;\n\
             \x20   cp.async.commit_group;\n\
             \x20   add.u64 %rd_wt, %rd_x0, %rd_kfx; ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_wt + 0]; ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd_wt + 16];\n\
             \x20   cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;\n\
             \x20   st.shared.v4.b32 [{sx_dst} +    0], {{%hb0, %hb1, %hb2, %hb3}};\n\
             \x20   add.u64 %rd_wt, %rd_x1, %rd_kfx; ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_wt + 0]; ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd_wt + 16];\n\
             \x20   cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;\n\
             \x20   st.shared.v4.b32 [{sx_dst} + 2048], {{%hb0, %hb1, %hb2, %hb3}};\n\
             \x20   add.u64 %rd_wt, %rd_x2, %rd_kfx; ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_wt + 0]; ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd_wt + 16];\n\
             \x20   cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;\n\
             \x20   st.shared.v4.b32 [{sx_dst} + 4096], {{%hb0, %hb1, %hb2, %hb3}};\n\
             \x20   add.u64 %rd_wt, %rd_x3, %rd_kfx; ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_wt + 0]; ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd_wt + 16];\n\
             \x20   cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;\n\
             \x20   st.shared.v4.b32 [{sx_dst} + 6144], {{%hb0, %hb1, %hb2, %hb3}};"
        );
    };
    s.push_str("    mov.u64 %rd_kbb, 0;\n    mov.u64 %rd_kfx, 0;\n");
    emit_bf16_load(s, "%rd_sw0", "%rd_sx0");
    let _ = writeln!(
        s,
        "    cp.async.wait_group 0;\n\
         \x20   fence.proxy.async.shared::cta;\n\
         \x20   bar.sync 0;\n\
         \x20   mov.u32 %r_kb, 0;\n\
         L_{lbl}_KB:\n\
         \x20   and.b32 %r_tmp0, %r_kb, 1;\n\
         \x20   setp.eq.u32 %p_even, %r_tmp0, 0;\n\
         \x20   selp.u64 %rd_da, %rd_da0, %rd_da1, %p_even;\n\
         \x20   selp.u64 %rd_db, %rd_db0, %rd_db1, %p_even;\n\
         \x20   wgmma.fence.sync.aligned;"
    );
    emit_wgmma_bf16_n128(s, "%rd_da", "%rd_db");
    s.push_str("    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;\n");
    emit_wgmma_bf16_n128(s, "%rd_ta", "%rd_tb");
    s.push_str("    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;\n");
    emit_wgmma_bf16_n128(s, "%rd_ta", "%rd_tb");
    s.push_str("    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;\n");
    emit_wgmma_bf16_n128(s, "%rd_ta", "%rd_tb");
    let _ = writeln!(
        s,
        "    wgmma.commit_group.sync.aligned;\n\
         \x20   add.u32 %r_kbn, %r_kb, 1;\n\
         \x20   setp.lt.u32 %p_has1, %r_kbn, %r_kb_tot;\n\
         \x20   @!%p_has1 bra L_{lbl}_WAIT;\n\
         \x20   selp.u64 %rd_sx_n, %rd_sx1, %rd_sx0, %p_even;\n\
         \x20   selp.u64 %rd_sw_n, %rd_sw1, %rd_sw0, %p_even;\n\
         \x20   add.u64 %rd_kbb, %rd_kbb, 128;\n\
         \x20   add.u64 %rd_kfx, %rd_kfx, 256;"
    );
    emit_bf16_load(s, "%rd_sw_n", "%rd_sx_n");
    let _ = writeln!(
        s,
        "L_{lbl}_WAIT:\n\
         \x20   wgmma.wait_group.sync.aligned 0;\n\
         \x20   add.u32 %r_kb, %r_kb, 1;\n\
         \x20   setp.lt.u32 %p_loop, %r_kb, %r_kb_tot;\n\
         \x20   @!%p_loop bra L_{lbl}_ST;\n\
         \x20   cp.async.wait_group 0;\n\
         \x20   fence.proxy.async.shared::cta;\n\
         \x20   bar.sync 0;\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_ST:"
    );
    for j in 0..16usize {
        let a = j * 4;
        let off = j * 32;
        let (pr0, pr1) = if j < 8 { ("%p0", "%p1") } else { ("%p0_hi", "%p1_hi") };
        let _ = writeln!(
            s,
            "    @{pr0} st.global.v2.f32 [%rd_o0 + {off:3}], {{%fa{a0}, %fa{a1}}}; @{pr1} st.global.v2.f32 [%rd_o1 + {off:3}], {{%fa{a2}, %fa{a3}}};",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
        );
    }
    let _ = writeln!(s, "L_{lbl}_RET:\n    ret;\n}}\n");
}

/// 3b. Wave-12b Native Hopper `sm_90a` BF16 WGMMA `64x16` Split-K8 (`dsv41_wgmma_bf16_gemm_64x16_sk8_f32`,
///     Lean 4 Theorem 81): replaces scalar `dsv41_bf16_gemm_bm32_f32` (`5.38 ms` on Router `N=384` + CSA2 `N=512`)
///     with `192–256` CTAs (`20 KiB` SMEM, `~75` regs, `0` spills, `0` C7511) + fixed 8-leaf canonical binary
///     tree reduction (`0-ULP` batch-invariant across `M = 1..512`!).
///     Requires `N % 16 == 0`, `K % 512 == 0`. Grid: `(N / 16, ceil(M / 64), 8)`, Block: `(128, 1, 1)`.
fn emit_wgmma_bf16_64x16_sk8(s: &mut String) {
    let lbl = "WG12BF16SK8";
    let _ = writeln!(
        s,
        r#".visible .entry dsv41_wgmma_bf16_gemm_64x16_sk8_f32(
    .param .u64 p_x,
    .param .u64 p_w_bf16,
    .param .u64 p_part,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
.maxntid 128, 1, 1
.minnctapersm 2
{{
    .shared .align 1024 .b8 s_x[16384];
    .shared .align 1024 .b8 s_w[4096];
    .reg .pred %p0, %p1, %p_even, %p_has1, %p_loop, %p_ret;
    .reg .u32  %r_m, %r_n, %r_k, %r_mlast, %r_sk, %r_kslice, %r_kb_tot, %r_k0;
    .reg .u32  %r_tid, %r_warp, %r_lane, %r_g, %r_t, %r_c, %r_r, %r_sw, %r_soff;
    .reg .u32  %r_nb, %r_mb, %r_row0, %r_row1, %r_col, %r_kb, %r_kbn, %r_tmp0, %r_tmp1;
    .reg .b32  %hb<4>;
    .reg .u64  %rd_x, %rd_w, %rd_part, %rd_out, %rd_koff_b, %rd_koff_f;
    .reg .u64  %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_w0;
    .reg .u64  %rd_sx0, %rd_sx1, %rd_sw0, %rd_sw1, %rd_da0, %rd_da1, %rd_db0, %rd_db1;
    .reg .u64  %rd_da, %rd_db, %rd_ta, %rd_tb, %rd_sx_n, %rd_sw_n, %rd_wt, %rd_kbb, %rd_kfx;
    .reg .u64  %rd_o0, %rd_o1, %rd_tmp0;
    .reg .f32  %fa<8>, %fx<8>;

    ld.param.u64 %rd_x,    [p_x];
    ld.param.u64 %rd_w,    [p_w_bf16];
    ld.param.u64 %rd_part, [p_part];
    ld.param.u32 %r_m,     [p_m];
    ld.param.u32 %r_n,     [p_n];
    ld.param.u32 %r_k,     [p_k];

    mov.u32 %r_tmp0, %ctaid.x; shl.b32 %r_nb, %r_tmp0, 4;
    mov.u32 %r_tmp0, %ctaid.y; shl.b32 %r_mb, %r_tmp0, 6;
    mov.u32 %r_sk,   %ctaid.z;
    setp.ge.u32 %p_ret, %r_nb, %r_n;
    @%p_ret bra L_{lbl}_RET;
    setp.ge.u32 %p_ret, %r_mb, %r_m;
    @%p_ret bra L_{lbl}_RET;

    sub.u32 %r_mlast, %r_m, 1;
    shr.u32 %r_kslice, %r_k, 3;             // K / 8
    shr.u32 %r_kb_tot, %r_kslice, 6;        // (K / 8) / 64
    mul.lo.u32 %r_k0, %r_sk, %r_kslice;     // sk * (K / 8)

    // Output partial slice base: p_part + sk * M * N * 4
    mul.wide.u32 %rd_tmp0, %r_m, %r_n;
    cvt.u64.u32 %rd_wt, %r_sk;
    mul.lo.u64 %rd_tmp0, %rd_tmp0, %rd_wt;
    shl.b64 %rd_tmp0, %rd_tmp0, 2;
    add.u64 %rd_out, %rd_part, %rd_tmp0;

    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_g, %r_lane, 2;
    and.b32 %r_t, %r_lane, 3;

    and.b32 %r_c, %r_tid, 7;
    shr.u32 %r_r, %r_tid, 3;
    and.b32 %r_sw, %r_r, 7; xor.b32 %r_sw, %r_c, %r_sw;
    shl.b32 %r_soff, %r_r, 7; shl.b32 %r_tmp0, %r_sw, 4; add.u32 %r_soff, %r_soff, %r_tmp0;
    shl.b32 %r_tmp0, %r_c, 4; cvt.u64.u32 %rd_koff_b, %r_tmp0;
    shl.b32 %r_tmp0, %r_c, 5; cvt.u64.u32 %rd_koff_f, %r_tmp0;

    add.u32 %r_tmp0, %r_mb, %r_r; min.u32 %r_tmp0, %r_tmp0, %r_mlast;
    mul.wide.u32 %rd_x0, %r_tmp0, %r_k; shl.b64 %rd_x0, %rd_x0, 2; add.u64 %rd_x0, %rd_x0, %rd_koff_f; add.u64 %rd_x0, %rd_x, %rd_x0;
    add.u32 %r_tmp0, %r_mb, %r_r; add.u32 %r_tmp0, %r_tmp0, 16; min.u32 %r_tmp0, %r_tmp0, %r_mlast;
    mul.wide.u32 %rd_x1, %r_tmp0, %r_k; shl.b64 %rd_x1, %rd_x1, 2; add.u64 %rd_x1, %rd_x1, %rd_koff_f; add.u64 %rd_x1, %rd_x, %rd_x1;
    add.u32 %r_tmp0, %r_mb, %r_r; add.u32 %r_tmp0, %r_tmp0, 32; min.u32 %r_tmp0, %r_tmp0, %r_mlast;
    mul.wide.u32 %rd_x2, %r_tmp0, %r_k; shl.b64 %rd_x2, %rd_x2, 2; add.u64 %rd_x2, %rd_x2, %rd_koff_f; add.u64 %rd_x2, %rd_x, %rd_x2;
    add.u32 %r_tmp0, %r_mb, %r_r; add.u32 %r_tmp0, %r_tmp0, 48; min.u32 %r_tmp0, %r_tmp0, %r_mlast;
    mul.wide.u32 %rd_x3, %r_tmp0, %r_k; shl.b64 %rd_x3, %rd_x3, 2; add.u64 %rd_x3, %rd_x3, %rd_koff_f; add.u64 %rd_x3, %rd_x, %rd_x3;

    add.u32 %r_tmp0, %r_nb, %r_r;
    mul.wide.u32 %rd_w0, %r_tmp0, %r_k; shl.b64 %rd_w0, %rd_w0, 1; add.u64 %rd_w0, %rd_w0, %rd_koff_b; add.u64 %rd_w0, %rd_w, %rd_w0;

    shl.b32 %r_row0, %r_warp, 4; add.u32 %r_row0, %r_row0, %r_g; add.u32 %r_row0, %r_mb, %r_row0;
    add.u32 %r_row1, %r_row0, 8;
    setp.lt.u32 %p0, %r_row0, %r_m;
    setp.lt.u32 %p1, %r_row1, %r_m;
    min.u32 %r_tmp0, %r_row0, %r_mlast;
    min.u32 %r_tmp1, %r_row1, %r_mlast;
    shl.b32 %r_col, %r_t, 1; add.u32 %r_col, %r_nb, %r_col;
    cvt.u64.u32 %rd_tmp0, %r_col;
    mul.wide.u32 %rd_o0, %r_tmp0, %r_n; add.u64 %rd_o0, %rd_o0, %rd_tmp0; shl.b64 %rd_o0, %rd_o0, 2; add.u64 %rd_o0, %rd_out, %rd_o0;
    mul.wide.u32 %rd_o1, %r_tmp1, %r_n; add.u64 %rd_o1, %rd_o1, %rd_tmp0; shl.b64 %rd_o1, %rd_o1, 2; add.u64 %rd_o1, %rd_out, %rd_o1;

    mov.u64 %rd_tmp0, s_x; cvt.u64.u32 %rd_wt, %r_soff;
    add.u64 %rd_sx0, %rd_tmp0, %rd_wt; add.u64 %rd_sx1, %rd_sx0, 8192;
    and.b64 %rd_da0, %rd_tmp0, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;
    add.u64 %rd_da1, %rd_da0, 512;
    mov.u64 %rd_tmp0, s_w;
    add.u64 %rd_sw0, %rd_tmp0, %rd_wt; add.u64 %rd_sw1, %rd_sw0, 2048;
    and.b64 %rd_db0, %rd_tmp0, 0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000;
    add.u64 %rd_db1, %rd_db0, 128;"#
    );
    for i in 0..8 {
        let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0;");
    }
    let emit_bf16_load16 = |s: &mut String, sw_dst: &str, sx_dst: &str| {
        let _ = writeln!(
            s,
            "    add.u64 %rd_wt, %rd_w0, %rd_kbb;\n\
             \x20   cp.async.cg.shared.global [{sw_dst} + 0], [%rd_wt], 16;\n\
             \x20   cp.async.commit_group;\n\
             \x20   add.u64 %rd_wt, %rd_x0, %rd_kfx; ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_wt + 0]; ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd_wt + 16];\n\
             \x20   cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;\n\
             \x20   st.shared.v4.b32 [{sx_dst} +    0], {{%hb0, %hb1, %hb2, %hb3}};\n\
             \x20   add.u64 %rd_wt, %rd_x1, %rd_kfx; ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_wt + 0]; ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd_wt + 16];\n\
             \x20   cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;\n\
             \x20   st.shared.v4.b32 [{sx_dst} + 2048], {{%hb0, %hb1, %hb2, %hb3}};\n\
             \x20   add.u64 %rd_wt, %rd_x2, %rd_kfx; ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_wt + 0]; ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd_wt + 16];\n\
             \x20   cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;\n\
             \x20   st.shared.v4.b32 [{sx_dst} + 4096], {{%hb0, %hb1, %hb2, %hb3}};\n\
             \x20   add.u64 %rd_wt, %rd_x3, %rd_kfx; ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_wt + 0]; ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd_wt + 16];\n\
             \x20   cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;\n\
             \x20   st.shared.v4.b32 [{sx_dst} + 6144], {{%hb0, %hb1, %hb2, %hb3}};"
        );
    };
    s.push_str("    cvt.u64.u32 %rd_kbb, %r_k0; shl.b64 %rd_kbb, %rd_kbb, 1;\n");
    s.push_str("    cvt.u64.u32 %rd_kfx, %r_k0; shl.b64 %rd_kfx, %rd_kfx, 2;\n");
    emit_bf16_load16(s, "%rd_sw0", "%rd_sx0");
    let _ = writeln!(
        s,
        "    cp.async.wait_group 0;\n\
         \x20   fence.proxy.async.shared::cta;\n\
         \x20   bar.sync 0;\n\
         \x20   mov.u32 %r_kb, 0;\n\
         L_{lbl}_KB:\n\
         \x20   and.b32 %r_tmp0, %r_kb, 1;\n\
         \x20   setp.eq.u32 %p_even, %r_tmp0, 0;\n\
         \x20   selp.u64 %rd_da, %rd_da0, %rd_da1, %p_even;\n\
         \x20   selp.u64 %rd_db, %rd_db0, %rd_db1, %p_even;\n\
         \x20   wgmma.fence.sync.aligned;"
    );
    emit_wgmma_bf16_n16(s, "%rd_da", "%rd_db");
    s.push_str("    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;\n");
    emit_wgmma_bf16_n16(s, "%rd_ta", "%rd_tb");
    s.push_str("    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;\n");
    emit_wgmma_bf16_n16(s, "%rd_ta", "%rd_tb");
    s.push_str("    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;\n");
    emit_wgmma_bf16_n16(s, "%rd_ta", "%rd_tb");
    let _ = writeln!(
        s,
        "    wgmma.commit_group.sync.aligned;\n\
         \x20   add.u32 %r_kbn, %r_kb, 1;\n\
         \x20   setp.lt.u32 %p_has1, %r_kbn, %r_kb_tot;\n\
         \x20   @!%p_has1 bra L_{lbl}_WAIT;\n\
         \x20   selp.u64 %rd_sx_n, %rd_sx1, %rd_sx0, %p_even;\n\
         \x20   selp.u64 %rd_sw_n, %rd_sw1, %rd_sw0, %p_even;\n\
         \x20   add.u64 %rd_kbb, %rd_kbb, 128;\n\
         \x20   add.u64 %rd_kfx, %rd_kfx, 256;"
    );
    emit_bf16_load16(s, "%rd_sw_n", "%rd_sx_n");
    let _ = writeln!(
        s,
        "L_{lbl}_WAIT:\n\
         \x20   wgmma.wait_group.sync.aligned 0;\n\
         \x20   add.u32 %r_kb, %r_kb, 1;\n\
         \x20   setp.lt.u32 %p_loop, %r_kb, %r_kb_tot;\n\
         \x20   @!%p_loop bra L_{lbl}_ST;\n\
         \x20   cp.async.wait_group 0;\n\
         \x20   fence.proxy.async.shared::cta;\n\
         \x20   bar.sync 0;\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_ST:"
    );
    for j in 0..2usize {
        let a = j * 4;
        let off = j * 32;
        let _ = writeln!(
            s,
            "    @%p0 st.global.v2.f32 [%rd_o0 + {off:3}], {{%fa{a0}, %fa{a1}}}; @%p1 st.global.v2.f32 [%rd_o1 + {off:3}], {{%fa{a2}, %fa{a3}}};",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
        );
    }
    let _ = writeln!(s, "L_{lbl}_RET:\n    ret;\n}}\n");
}

/// Canonical 8-leaf binary-tree Split-K8 reduction (`((s0+s1)+(s2+s3))+((s4+s5)+(s6+s7))`, Theorem 81).
fn emit_splitk8_reduce_f32(s: &mut String) {
    s.push_str(
        r#".visible .entry dsv41_splitk8_reduce_f32(
    .param .u64 p_part,
    .param .u64 p_out,
    .param .u32 p_total
)
{
    .reg .pred %p0;
    .reg .u32  %r0, %r1, %r2;
    .reg .u64  %rd0, %rd1, %rd2, %rd3, %rd4;
    .reg .f32  %f<8>;

    ld.param.u64 %rd0, [p_part];
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r0,  [p_total];

    mov.u32 %r1, %ctaid.x; shl.b32 %r1, %r1, 8;
    mov.u32 %r2, %tid.x;   add.u32 %r1, %r1, %r2;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_SK8R_RET;

    cvt.u64.u32 %rd2, %r0; shl.b64 %rd2, %rd2, 2; // slice_bytes = total * 4
    cvt.u64.u32 %rd3, %r1; shl.b64 %rd3, %rd3, 2; // elem_off
    add.u64 %rd4, %rd0, %rd3;
    ld.global.nc.f32 %f0, [%rd4]; add.u64 %rd4, %rd4, %rd2;
    ld.global.nc.f32 %f1, [%rd4]; add.u64 %rd4, %rd4, %rd2;
    ld.global.nc.f32 %f2, [%rd4]; add.u64 %rd4, %rd4, %rd2;
    ld.global.nc.f32 %f3, [%rd4]; add.u64 %rd4, %rd4, %rd2;
    ld.global.nc.f32 %f4, [%rd4]; add.u64 %rd4, %rd4, %rd2;
    ld.global.nc.f32 %f5, [%rd4]; add.u64 %rd4, %rd4, %rd2;
    ld.global.nc.f32 %f6, [%rd4]; add.u64 %rd4, %rd4, %rd2;
    ld.global.nc.f32 %f7, [%rd4];
    add.rn.f32 %f0, %f0, %f1; add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f0, %f0, %f2;
    add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f6, %f6, %f7; add.rn.f32 %f4, %f4, %f6;
    add.rn.f32 %f0, %f0, %f4;
    add.u64 %rd4, %rd1, %rd3;
    st.global.f32 [%rd4], %f0;
L_SK8R_RET:
    ret;
}

"#,
    );
}

/// Emit single-shape `m64n64k32` single-`%ft` (zero-C7511!) compute block for uniform-warp FP8.
fn emit_adaptive_fp8_wgmma_4sub(s: &mut String, _lbl: &str) {
    // Single m64n64k32 shape with single %ft<32> bank -> ZERO ptxas C7511!
    for sub in 0..4usize {
        if sub == 0 {
            s.push_str("    wgmma.fence.sync.aligned;\n");
            emit_wgmma_inst(s, 64, 0, "%rd_da", "%rd_db");
        } else {
            let off = sub * 2;
            let _ = writeln!(s, "    add.u64 %rd_ta, %rd_da, {off}; add.u64 %rd_tb, %rd_db, {off};");
            s.push_str("    wgmma.fence.sync.aligned;\n");
            emit_wgmma_inst(s, 64, 0, "%rd_ta", "%rd_tb");
        }
        s.push_str("    wgmma.commit_group.sync.aligned;\n    wgmma.wait_group.sync.aligned 0;\n");
        emit_fp8_scale_fma(s, "fa", 0, 64, &format!("%fws{sub}"), sub * 256);
    }
}

/// Emit `cp.async.cg` for one `K=128` tile of `W` (4 strips) and `X` (up to 4 strips) + `AS` decode into `s_xs`.
fn emit_fp8_issue_stage(s: &mut String, lbl: &str, stage_reg: &str, kbb_reg: &str, as_off_reg: &str, tag: &str) {
    let _ = writeln!(
        s,
        "    shl.b32 %r_tmp0, {stage_reg}, 13; cvt.u64.u32 %rd_tmp0, %r_tmp0;\n\
         \x20   add.u64 %rd_sw_s, %rd_sw0, %rd_tmp0;\n\
         \x20   add.u64 %rd_sx_s, %rd_sx0, %rd_tmp0;\n\
         \x20   add.u64 %rd_wt, %rd_w0, {kbb_reg};\n\
         \x20   cp.async.cg.shared.global [%rd_sw_s +    0], [%rd_wt], 16;\n\
         \x20   add.u64 %rd_wt, %rd_wt, %rd_ws16; cp.async.cg.shared.global [%rd_sw_s + 2048], [%rd_wt], 16;\n\
         \x20   add.u64 %rd_wt, %rd_wt, %rd_ws16; cp.async.cg.shared.global [%rd_sw_s + 4096], [%rd_wt], 16;\n\
         \x20   add.u64 %rd_wt, %rd_wt, %rd_ws16; cp.async.cg.shared.global [%rd_sw_s + 6144], [%rd_wt], 16;\n\
         \x20   add.u64 %rd_xt, %rd_x0, {kbb_reg}; @%px0 cp.async.cg.shared.global [%rd_sx_s +    0], [%rd_xt], 16;\n\
         \x20   setp.le.u32 %p_le, %r_mcnt, 16; @%p_le bra L_{lbl}_{tag}_XEND;\n\
         \x20   add.u64 %rd_xt, %rd_x1, {kbb_reg}; @%px1 cp.async.cg.shared.global [%rd_sx_s + 2048], [%rd_xt], 16;\n\
         \x20   setp.le.u32 %p_le, %r_mcnt, 32; @%p_le bra L_{lbl}_{tag}_XEND;\n\
         \x20   add.u64 %rd_xt, %rd_x2, {kbb_reg}; @%px2 cp.async.cg.shared.global [%rd_sx_s + 4096], [%rd_xt], 16;\n\
         \x20   setp.le.u32 %p_le, %r_mcnt, 48; @%p_le bra L_{lbl}_{tag}_XEND;\n\
         \x20   add.u64 %rd_xt, %rd_x3, {kbb_reg}; @%px3 cp.async.cg.shared.global [%rd_sx_s + 6144], [%rd_xt], 16;\n\
         L_{lbl}_{tag}_XEND:\n\
         \x20   cp.async.commit_group;\n\
         \x20   @!%p_as_tid bra L_{lbl}_{tag}_ASEND;\n\
         \x20   mov.u32 %r_raw_as, 0;\n\
         \x20   add.u64 %rd_tmp1, %rd_as0, {as_off_reg}; @%p_as_vld ld.global.nc.u32 %r_raw_as, [%rd_tmp1];"
    );
    emit_decode_4_ue8m0(s, "%r_raw_as", "%r_tmp1", "%p_z", "%fx0", "%fx1", "%fx2", "%fx3");
    let _ = writeln!(
        s,
        "    shl.b32 %r_tmp0, {stage_reg}, 10; cvt.u64.u32 %rd_tmp0, %r_tmp0;\n\
         \x20   add.u64 %rd_tmp0, %rd_sxs_w, %rd_tmp0;\n\
         \x20   st.shared.f32 [%rd_tmp0 +   0], %fx0;\n\
         \x20   st.shared.f32 [%rd_tmp0 + 256], %fx1;\n\
         \x20   st.shared.f32 [%rd_tmp0 + 512], %fx2;\n\
         \x20   st.shared.f32 [%rd_tmp0 + 768], %fx3;\n\
         L_{lbl}_{tag}_ASEND:"
    );
}

/// Emit bank-conflict-free `[m_cnt][68]` F32 transpose into `s_buf` (`stride = 272 B`).
fn emit_transpose_fa_to_sbuf(s: &mut String, lbl: &str, max_m: usize) {
    let nj = max_m / 8;
    let _ = writeln!(
        s,
        "    bar.sync 0;\n\
         \x20   mov.u64 %rd_sb, s_buf;\n\
         \x20   shl.b32 %r_rlo, %r_warp, 4; add.u32 %r_rlo, %r_rlo, %r_g;\n\
         \x20   shl.b32 %r_rlo4, %r_rlo, 2;\n\
         \x20   shl.b32 %r_t2, %r_t, 1;"
    );
    for j in 0..nj {
        let a = j * 4;
        let base_col = j * 8;
        let _ = writeln!(
            s,
            "    add.u32 %r_c0, %r_t2, {base_col};\n\
             \x20   setp.lt.u32 %p_c0, %r_c0, %r_mcnt; @!%p_c0 bra L_{lbl}_TR_SYNC;\n\
             \x20   mul.lo.u32 %r_off, %r_c0, 272; add.u32 %r_off, %r_off, %r_rlo4;\n\
             \x20   cvt.u64.u32 %rd_tp, %r_off; add.u64 %rd_tp, %rd_sb, %rd_tp;\n\
             \x20   st.shared.f32 [%rd_tp +   0], %fa{a0};\n\
             \x20   st.shared.f32 [%rd_tp +  32], %fa{a2};\n\
             \x20   add.u32 %r_c1, %r_c0, 1; setp.lt.u32 %p_c1, %r_c1, %r_mcnt; @!%p_c1 bra L_{lbl}_TR_SYNC;\n\
             \x20   st.shared.f32 [%rd_tp + 272], %fa{a1};\n\
             \x20   st.shared.f32 [%rd_tp + 304], %fa{a3};",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
        );
    }
    let _ = writeln!(s, "L_{lbl}_TR_SYNC:\n    bar.sync 0;");
}

/// 4. `dsv41_wgmma_fp8_b32_gemm_m64_adapt_f32`:
///    Adaptive `A = W, B = X` Dense FP8 WGMMA (`N % 64 == 0`, `K % 128 == 0`, `m_tile in {16, 32, 64}`),
///    upgraded with `.maxntid 128, 1, 1` & single `%ft<32>` bank (zero `C7511`!).
fn emit_wgmma_fp8_dense_gemm(s: &mut String) {
    let lbl = "WG90F8";
    let _ = writeln!(
        s,
        r#".visible .entry dsv41_wgmma_fp8_b32_gemm_m64_adapt_f32(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_wq,
    .param .u64 p_ws,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k,
    .param .u32 p_m_tile
)
.maxntid 128, 1, 1
.minnctapersm 2
{{
    .shared .align 1024 .b8 s_buf[34816];
    .reg .pred %px<4>, %p_as_tid, %p_as_vld, %p_le, %p_z, %p_gt1, %p_has1, %p_has2, %p_loop;
    .reg .pred %p_n8, %p_n16, %p_n32, %p_c0, %p_c1, %p_fl, %p_ret;
    .reg .u32  %r_m, %r_n, %r_k, %r_mtile, %r_tid, %r_warp, %r_lane, %r_g, %r_t;
    .reg .u32  %r_c, %r_r, %r_sw, %r_soff, %r_nb, %r_mb, %r_mcnt, %r_mlast, %r_kb_tot, %r_k32;
    .reg .u32  %r_kb, %r_st, %r_kbn, %r_tmp0, %r_tmp1, %r_raw_as, %r_wsc;
    .reg .u32  %r_gx, %r_gy, %r_lin, %r_gsz, %r_gid, %r_fm, %r_gm, %r_ig, %r_tm, %r_tn;
    .reg .u32  %r_rlo, %r_rlo4, %r_t2, %r_c0, %r_c1, %r_off, %r_tr, %r_c4;
    .reg .u64  %rd_aq, %rd_as, %rd_wq, %rd_ws, %rd_out, %rd_koff, %rd_ws16;
    .reg .u64  %rd_w0, %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_as0, %rd_wsp;
    .reg .u64  %rd_sb, %rd_sw0, %rd_sx0, %rd_sxs0, %rd_sxs_w, %rd_sxs_r, %rd_xsr;
    .reg .u64  %rd_da0, %rd_db0, %rd_da, %rd_db, %rd_ta, %rd_tb;
    .reg .u64  %rd_sw_s, %rd_sx_s, %rd_wt, %rd_xt, %rd_tmp0, %rd_tmp1, %rd_kbb, %rd_aso, %rd_tp;
    .reg .f32  %fa<32>, %ft<32>, %fx<4>, %fws<4>, %fas0, %fas1, %fsc0, %fsc1;

    ld.param.u64 %rd_aq,  [p_aq];
    ld.param.u64 %rd_as,  [p_as];
    ld.param.u64 %rd_wq,  [p_wq];
    ld.param.u64 %rd_ws,  [p_ws];
    ld.param.u64 %rd_out, [p_out];
    ld.param.u32 %r_m,     [p_m];
    ld.param.u32 %r_n,     [p_n];
    ld.param.u32 %r_k,     [p_k];
    ld.param.u32 %r_mtile, [p_m_tile];

    mov.u32 %r_gx, %nctaid.x;
    mov.u32 %r_gy, %nctaid.y;
    mov.u32 %r_lin, %ctaid.y;
    mov.u32 %r_tmp0, %ctaid.x;
    mad.lo.u32 %r_lin, %r_lin, %r_gx, %r_tmp0;
    shl.b32 %r_gsz, %r_gx, 3;
    div.u32 %r_gid, %r_lin, %r_gsz;
    shl.b32 %r_fm, %r_gid, 3;
    sub.u32 %r_gm, %r_gy, %r_fm; min.u32 %r_gm, %r_gm, 8;
    mul.lo.u32 %r_tmp0, %r_gid, %r_gsz; sub.u32 %r_ig, %r_lin, %r_tmp0;
    rem.u32 %r_tmp0, %r_ig, %r_gm; add.u32 %r_tm, %r_fm, %r_tmp0;
    div.u32 %r_tn, %r_ig, %r_gm;

    shl.b32 %r_nb, %r_tn, 6;
    mul.lo.u32 %r_mb, %r_tm, %r_mtile;
    setp.ge.u32 %p_ret, %r_nb, %r_n;
    @%p_ret bra L_{lbl}_RET;
    setp.ge.u32 %p_ret, %r_mb, %r_m;
    @%p_ret bra L_{lbl}_RET;

    sub.u32 %r_mcnt, %r_m, %r_mb; min.u32 %r_mcnt, %r_mcnt, %r_mtile;
    sub.u32 %r_mlast, %r_mcnt, 1;
    shr.u32 %r_kb_tot, %r_k, 7;
    shr.u32 %r_k32, %r_k, 5;

    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_g, %r_lane, 2;
    and.b32 %r_t, %r_lane, 3;

    and.b32 %r_c, %r_tid, 7;
    shr.u32 %r_r, %r_tid, 3;
    and.b32 %r_sw, %r_r, 7; xor.b32 %r_sw, %r_c, %r_sw;
    shl.b32 %r_soff, %r_r, 7; shl.b32 %r_tmp0, %r_sw, 4; add.u32 %r_soff, %r_soff, %r_tmp0;
    shl.b32 %r_tmp0, %r_c, 4; cvt.u64.u32 %rd_koff, %r_tmp0;

    add.u32 %r_tmp0, %r_nb, %r_r;
    mul.wide.u32 %rd_w0, %r_tmp0, %r_k; add.u64 %rd_w0, %rd_w0, %rd_koff; add.u64 %rd_w0, %rd_wq, %rd_w0;
    cvt.u64.u32 %rd_ws16, %r_k; shl.b64 %rd_ws16, %rd_ws16, 4;

    shr.u32 %r_tmp0, %r_nb, 5; shr.u32 %r_tmp1, %r_warp, 1; add.u32 %r_tmp0, %r_tmp0, %r_tmp1;
    mul.wide.u32 %rd_wsp, %r_tmp0, %r_k32; add.u64 %rd_wsp, %rd_ws, %rd_wsp;

    setp.lt.u32 %px0, %r_r, %r_mcnt;
    add.u32 %r_tmp0, %r_r, 16; setp.lt.u32 %px1, %r_tmp0, %r_mcnt;
    add.u32 %r_tmp0, %r_r, 32; setp.lt.u32 %px2, %r_tmp0, %r_mcnt;
    add.u32 %r_tmp0, %r_r, 48; setp.lt.u32 %px3, %r_tmp0, %r_mcnt;

    min.u32 %r_tmp0, %r_r, %r_mlast; add.u32 %r_tmp0, %r_mb, %r_tmp0;
    mul.wide.u32 %rd_x0, %r_tmp0, %r_k; add.u64 %rd_x0, %rd_x0, %rd_koff; add.u64 %rd_x0, %rd_aq, %rd_x0;
    add.u32 %r_tmp0, %r_r, 16; min.u32 %r_tmp0, %r_tmp0, %r_mlast; add.u32 %r_tmp0, %r_mb, %r_tmp0;
    mul.wide.u32 %rd_x1, %r_tmp0, %r_k; add.u64 %rd_x1, %rd_x1, %rd_koff; add.u64 %rd_x1, %rd_aq, %rd_x1;
    add.u32 %r_tmp0, %r_r, 32; min.u32 %r_tmp0, %r_tmp0, %r_mlast; add.u32 %r_tmp0, %r_mb, %r_tmp0;
    mul.wide.u32 %rd_x2, %r_tmp0, %r_k; add.u64 %rd_x2, %rd_x2, %rd_koff; add.u64 %rd_x2, %rd_aq, %rd_x2;
    add.u32 %r_tmp0, %r_r, 48; min.u32 %r_tmp0, %r_tmp0, %r_mlast; add.u32 %r_tmp0, %r_mb, %r_tmp0;
    mul.wide.u32 %rd_x3, %r_tmp0, %r_k; add.u64 %rd_x3, %rd_x3, %rd_koff; add.u64 %rd_x3, %rd_aq, %rd_x3;

    setp.lt.u32 %p_as_tid, %r_tid, 64;
    setp.lt.u32 %p_as_vld, %r_tid, %r_mcnt;
    min.u32 %r_tmp0, %r_tid, %r_mlast; add.u32 %r_tmp0, %r_mb, %r_tmp0;
    mul.wide.u32 %rd_as0, %r_tmp0, %r_k32; add.u64 %rd_as0, %rd_as, %rd_as0;

    mov.u64 %rd_sb, s_buf;
    cvt.u64.u32 %rd_tmp0, %r_soff;
    add.u64 %rd_sw0, %rd_sb, %rd_tmp0;
    add.u64 %rd_sx0, %rd_sw0, 16384;
    add.u64 %rd_sxs0, %rd_sb, 32768;
    cvt.u64.u32 %rd_tmp0, %r_tid; shl.b64 %rd_tmp0, %rd_tmp0, 2; add.u64 %rd_sxs_w, %rd_sxs0, %rd_tmp0;
    shl.b32 %r_tmp0, %r_t, 3; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_sxs_r, %rd_sxs0, %rd_tmp0;

    and.b64 %rd_da0, %rd_sb, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;
    add.u64 %rd_db0, %rd_da0, 1024;"#
    );
    for i in 0..32 {
        let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0;");
    }
    s.push_str("    mov.u32 %r_st, 0; mov.u64 %rd_kbb, 0; mov.u64 %rd_aso, 0;\n");
    emit_fp8_issue_stage(s, lbl, "%r_st", "%rd_kbb", "%rd_aso", "P0");
    let _ = writeln!(
        s,
        "    setp.gt.u32 %p_gt1, %r_kb_tot, 1;\n\
         \x20   @!%p_gt1 bra L_{lbl}_LOOP_INIT;\n\
         \x20   mov.u32 %r_st, 1; mov.u64 %rd_kbb, 128; mov.u64 %rd_aso, 4;"
    );
    emit_fp8_issue_stage(s, lbl, "%r_st", "%rd_kbb", "%rd_aso", "P1");
    let _ = writeln!(
        s,
        "L_{lbl}_LOOP_INIT:\n\
         \x20   mov.u32 %r_kb, 0;\n\
         L_{lbl}_KB:\n\
         \x20   add.u32 %r_kbn, %r_kb, 1;\n\
         \x20   setp.lt.u32 %p_has1, %r_kbn, %r_kb_tot;\n\
         \x20   @%p_has1 cp.async.wait_group 1;\n\
         \x20   @!%p_has1 cp.async.wait_group 0;\n\
         \x20   fence.proxy.async.shared::cta;\n\
         \x20   bar.sync 0;\n\
         \x20   ld.global.nc.u32 %r_wsc, [%rd_wsp]; add.u64 %rd_wsp, %rd_wsp, 4;"
    );
    emit_decode_4_ue8m0(s, "%r_wsc", "%r_tmp0", "%p_z", "%fws0", "%fws1", "%fws2", "%fws3");
    let _ = writeln!(
        s,
        "    and.b32 %r_st, %r_kb, 1;\n\
         \x20   shl.b32 %r_tmp0, %r_st, 9; cvt.u64.u32 %rd_tmp0, %r_tmp0;\n\
         \x20   add.u64 %rd_da, %rd_da0, %rd_tmp0;\n\
         \x20   add.u64 %rd_db, %rd_db0, %rd_tmp0;\n\
         \x20   shl.b32 %r_tmp0, %r_st, 10; cvt.u64.u32 %rd_tmp0, %r_tmp0;\n\
         \x20   add.u64 %rd_xsr, %rd_sxs_r, %rd_tmp0;"
    );
    emit_adaptive_fp8_wgmma_4sub(s, lbl);
    let _ = writeln!(
        s,
        "    add.u32 %r_kbn, %r_kb, 2;\n\
         \x20   setp.lt.u32 %p_has2, %r_kbn, %r_kb_tot;\n\
         \x20   @!%p_has2 bra L_{lbl}_NEXT;\n\
         \x20   bar.sync 0;\n\
         \x20   cvt.u64.u32 %rd_kbb, %r_kbn; shl.b64 %rd_kbb, %rd_kbb, 7;\n\
         \x20   cvt.u64.u32 %rd_aso, %r_kbn; shl.b64 %rd_aso, %rd_aso, 2;"
    );
    emit_fp8_issue_stage(s, lbl, "%r_st", "%rd_kbb", "%rd_aso", "PF");
    let _ = writeln!(
        s,
        "L_{lbl}_NEXT:\n\
         \x20   add.u32 %r_kb, %r_kb, 1;\n\
         \x20   setp.lt.u32 %p_loop, %r_kb, %r_kb_tot;\n\
         \x20   @%p_loop bra L_{lbl}_KB;"
    );
    emit_transpose_fa_to_sbuf(s, lbl, 64);
    let _ = writeln!(
        s,
        "    shr.u32 %r_tr, %r_tid, 4;\n\
         \x20   and.b32 %r_c4, %r_tid, 15; shl.b32 %r_c4, %r_c4, 2;\n\
         L_{lbl}_FL:\n\
         \x20   setp.ge.u32 %p_fl, %r_tr, %r_mcnt; @%p_fl bra L_{lbl}_RET;\n\
         \x20   mul.lo.u32 %r_off, %r_tr, 272; shl.b32 %r_tmp0, %r_c4, 2; add.u32 %r_off, %r_off, %r_tmp0;\n\
         \x20   cvt.u64.u32 %rd_tp, %r_off; add.u64 %rd_tp, %rd_sb, %rd_tp;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_tp];\n\
         \x20   add.u32 %r_tmp0, %r_mb, %r_tr;\n\
         \x20   mul.wide.u32 %rd_tmp0, %r_tmp0, %r_n;\n\
         \x20   add.u32 %r_tmp1, %r_nb, %r_c4; cvt.u64.u32 %rd_tmp1, %r_tmp1;\n\
         \x20   add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1; shl.b64 %rd_tmp0, %rd_tmp0, 2;\n\
         \x20   add.u64 %rd_tmp0, %rd_out, %rd_tmp0;\n\
         \x20   st.global.v4.f32 [%rd_tmp0], {{%fx0, %fx1, %fx2, %fx3}};\n\
         \x20   add.u32 %r_tr, %r_tr, 8;\n\
         \x20   bra L_{lbl}_FL;\n\
         L_{lbl}_RET:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// 5. `dsv41_wgmma_fp8_b32_grouped_wo_a_m64_adapt_f32`:
///    Adaptive `A = W, B = X` Grouped `wo_a` (`ng in {2, 4, 8}`), upgraded with `.maxntid 128, 1, 1`
///    & single `%ft<32>` bank (zero `C7511`!).
fn emit_wgmma_fp8_grouped_wo_a(s: &mut String) {
    let lbl = "WG90WO";
    let _ = writeln!(
        s,
        r#".visible .entry dsv41_wgmma_fp8_b32_grouped_wo_a_m64_adapt_f32(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_wq,
    .param .u64 p_ws,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_ng,
    .param .u32 p_m_tile
)
.maxntid 128, 1, 1
.minnctapersm 2
{{
    .shared .align 1024 .b8 s_buf[34816];
    .reg .pred %px<4>, %p_as_tid, %p_as_vld, %p_le, %p_z, %p_has1, %p_has2, %p_loop;
    .reg .pred %p_n8, %p_n16, %p_n32, %p_c0, %p_c1, %p_fl, %p_ret;
    .reg .u32  %r_m, %r_ng, %r_mtile, %r_tid, %r_warp, %r_lane, %r_g, %r_t, %r_grp;
    .reg .u32  %r_c, %r_r, %r_sw, %r_soff, %r_nb, %r_mb, %r_mcnt, %r_mlast;
    .reg .u32  %r_aq_rs, %r_as_rs, %r_out_rs, %r_kb, %r_st, %r_kbn, %r_tmp0, %r_tmp1, %r_raw_as, %r_wsc;
    .reg .u32  %r_rlo, %r_rlo4, %r_t2, %r_c0, %r_c1, %r_off, %r_tr, %r_c4;
    .reg .u64  %rd_aq, %rd_as, %rd_wq, %rd_ws, %rd_out, %rd_koff, %rd_ws16, %rd_gaq, %rd_gas;
    .reg .u64  %rd_w0, %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_as0, %rd_wsp;
    .reg .u64  %rd_sb, %rd_sw0, %rd_sx0, %rd_sxs0, %rd_sxs_w, %rd_sxs_r, %rd_xsr;
    .reg .u64  %rd_da0, %rd_db0, %rd_da, %rd_db, %rd_ta, %rd_tb;
    .reg .u64  %rd_sw_s, %rd_sx_s, %rd_wt, %rd_xt, %rd_tmp0, %rd_tmp1, %rd_kbb, %rd_aso, %rd_tp;
    .reg .f32  %fa<32>, %ft<32>, %fx<4>, %fws<4>, %fas0, %fas1, %fsc0, %fsc1;

    ld.param.u64 %rd_aq,  [p_aq];
    ld.param.u64 %rd_as,  [p_as];
    ld.param.u64 %rd_wq,  [p_wq];
    ld.param.u64 %rd_ws,  [p_ws];
    ld.param.u64 %rd_out, [p_out];
    ld.param.u32 %r_m,     [p_m];
    ld.param.u32 %r_ng,    [p_ng];
    ld.param.u32 %r_mtile, [p_m_tile];

    mov.u32 %r_grp, %ctaid.z;
    mov.u32 %r_nb,  %ctaid.x; shl.b32 %r_nb, %r_nb, 6;
    mov.u32 %r_mb,  %ctaid.y; mul.lo.u32 %r_mb, %r_mb, %r_mtile;
    setp.ge.u32 %p_ret, %r_mb, %r_m;
    @%p_ret bra L_{lbl}_RET;

    sub.u32 %r_mcnt, %r_m, %r_mb; min.u32 %r_mcnt, %r_mcnt, %r_mtile;
    sub.u32 %r_mlast, %r_mcnt, 1;
    shl.b32 %r_aq_rs,  %r_ng, 12;
    shl.b32 %r_as_rs,  %r_ng,  7;
    shl.b32 %r_out_rs, %r_ng, 10;

    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_g, %r_lane, 2;
    and.b32 %r_t, %r_lane, 3;

    and.b32 %r_c, %r_tid, 7;
    shr.u32 %r_r, %r_tid, 3;
    and.b32 %r_sw, %r_r, 7; xor.b32 %r_sw, %r_c, %r_sw;
    shl.b32 %r_soff, %r_r, 7; shl.b32 %r_tmp0, %r_sw, 4; add.u32 %r_soff, %r_soff, %r_tmp0;
    shl.b32 %r_tmp0, %r_c, 4; cvt.u64.u32 %rd_koff, %r_tmp0;

    shl.b32 %r_tmp0, %r_grp, 10; add.u32 %r_tmp0, %r_tmp0, %r_nb; add.u32 %r_tmp0, %r_tmp0, %r_r;
    cvt.u64.u32 %rd_w0, %r_tmp0; shl.b64 %rd_w0, %rd_w0, 12; add.u64 %rd_w0, %rd_w0, %rd_koff; add.u64 %rd_w0, %rd_wq, %rd_w0;
    mov.u64 %rd_ws16, 65536;

    shl.b32 %r_tmp0, %r_grp, 5; shr.u32 %r_tmp1, %r_nb, 5; add.u32 %r_tmp0, %r_tmp0, %r_tmp1;
    shr.u32 %r_tmp1, %r_warp, 1; add.u32 %r_tmp0, %r_tmp0, %r_tmp1;
    cvt.u64.u32 %rd_wsp, %r_tmp0; shl.b64 %rd_wsp, %rd_wsp, 7; add.u64 %rd_wsp, %rd_ws, %rd_wsp;

    shl.b32 %r_tmp0, %r_grp, 12; cvt.u64.u32 %rd_gaq, %r_tmp0; add.u64 %rd_gaq, %rd_gaq, %rd_koff; add.u64 %rd_gaq, %rd_aq, %rd_gaq;
    shl.b32 %r_tmp0, %r_grp,  7; cvt.u64.u32 %rd_gas, %r_tmp0; add.u64 %rd_gas, %rd_as, %rd_gas;

    setp.lt.u32 %px0, %r_r, %r_mcnt;
    add.u32 %r_tmp0, %r_r, 16; setp.lt.u32 %px1, %r_tmp0, %r_mcnt;
    add.u32 %r_tmp0, %r_r, 32; setp.lt.u32 %px2, %r_tmp0, %r_mcnt;
    add.u32 %r_tmp0, %r_r, 48; setp.lt.u32 %px3, %r_tmp0, %r_mcnt;

    min.u32 %r_tmp0, %r_r, %r_mlast; add.u32 %r_tmp0, %r_mb, %r_tmp0;
    mul.wide.u32 %rd_x0, %r_tmp0, %r_aq_rs; add.u64 %rd_x0, %rd_gaq, %rd_x0;
    add.u32 %r_tmp0, %r_r, 16; min.u32 %r_tmp0, %r_tmp0, %r_mlast; add.u32 %r_tmp0, %r_mb, %r_tmp0;
    mul.wide.u32 %rd_x1, %r_tmp0, %r_aq_rs; add.u64 %rd_x1, %rd_gaq, %rd_x1;
    add.u32 %r_tmp0, %r_r, 32; min.u32 %r_tmp0, %r_tmp0, %r_mlast; add.u32 %r_tmp0, %r_mb, %r_tmp0;
    mul.wide.u32 %rd_x2, %r_tmp0, %r_aq_rs; add.u64 %rd_x2, %rd_gaq, %rd_x2;
    add.u32 %r_tmp0, %r_r, 48; min.u32 %r_tmp0, %r_tmp0, %r_mlast; add.u32 %r_tmp0, %r_mb, %r_tmp0;
    mul.wide.u32 %rd_x3, %r_tmp0, %r_aq_rs; add.u64 %rd_x3, %rd_gaq, %rd_x3;

    setp.lt.u32 %p_as_tid, %r_tid, 64;
    setp.lt.u32 %p_as_vld, %r_tid, %r_mcnt;
    min.u32 %r_tmp0, %r_tid, %r_mlast; add.u32 %r_tmp0, %r_mb, %r_tmp0;
    mul.wide.u32 %rd_as0, %r_tmp0, %r_as_rs; add.u64 %rd_as0, %rd_gas, %rd_as0;

    mov.u64 %rd_sb, s_buf;
    cvt.u64.u32 %rd_tmp0, %r_soff;
    add.u64 %rd_sw0, %rd_sb, %rd_tmp0;
    add.u64 %rd_sx0, %rd_sw0, 16384;
    add.u64 %rd_sxs0, %rd_sb, 32768;
    cvt.u64.u32 %rd_tmp0, %r_tid; shl.b64 %rd_tmp0, %rd_tmp0, 2; add.u64 %rd_sxs_w, %rd_sxs0, %rd_tmp0;
    shl.b32 %r_tmp0, %r_t, 3; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_sxs_r, %rd_sxs0, %rd_tmp0;

    and.b64 %rd_da0, %rd_sb, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;
    add.u64 %rd_db0, %rd_da0, 1024;"#
    );
    for i in 0..32 {
        let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0;");
    }
    s.push_str("    mov.u32 %r_st, 0; mov.u64 %rd_kbb, 0; mov.u64 %rd_aso, 0;\n");
    emit_fp8_issue_stage(s, lbl, "%r_st", "%rd_kbb", "%rd_aso", "P0");
    s.push_str("    mov.u32 %r_st, 1; mov.u64 %rd_kbb, 128; mov.u64 %rd_aso, 4;\n");
    emit_fp8_issue_stage(s, lbl, "%r_st", "%rd_kbb", "%rd_aso", "P1");
    let _ = writeln!(
        s,
        "    mov.u32 %r_kb, 0;\n\
         L_{lbl}_KB:\n\
         \x20   add.u32 %r_kbn, %r_kb, 1;\n\
         \x20   setp.lt.u32 %p_has1, %r_kbn, 32;\n\
         \x20   @%p_has1 cp.async.wait_group 1;\n\
         \x20   @!%p_has1 cp.async.wait_group 0;\n\
         \x20   fence.proxy.async.shared::cta;\n\
         \x20   bar.sync 0;\n\
         \x20   ld.global.nc.u32 %r_wsc, [%rd_wsp]; add.u64 %rd_wsp, %rd_wsp, 4;"
    );
    emit_decode_4_ue8m0(s, "%r_wsc", "%r_tmp0", "%p_z", "%fws0", "%fws1", "%fws2", "%fws3");
    let _ = writeln!(
        s,
        "    and.b32 %r_st, %r_kb, 1;\n\
         \x20   shl.b32 %r_tmp0, %r_st, 9; cvt.u64.u32 %rd_tmp0, %r_tmp0;\n\
         \x20   add.u64 %rd_da, %rd_da0, %rd_tmp0;\n\
         \x20   add.u64 %rd_db, %rd_db0, %rd_tmp0;\n\
         \x20   shl.b32 %r_tmp0, %r_st, 10; cvt.u64.u32 %rd_tmp0, %r_tmp0;\n\
         \x20   add.u64 %rd_xsr, %rd_sxs_r, %rd_tmp0;"
    );
    emit_adaptive_fp8_wgmma_4sub(s, lbl);
    let _ = writeln!(
        s,
        "    add.u32 %r_kbn, %r_kb, 2;\n\
         \x20   setp.lt.u32 %p_has2, %r_kbn, 32;\n\
         \x20   @!%p_has2 bra L_{lbl}_NEXT;\n\
         \x20   bar.sync 0;\n\
         \x20   cvt.u64.u32 %rd_kbb, %r_kbn; shl.b64 %rd_kbb, %rd_kbb, 7;\n\
         \x20   cvt.u64.u32 %rd_aso, %r_kbn; shl.b64 %rd_aso, %rd_aso, 2;"
    );
    emit_fp8_issue_stage(s, lbl, "%r_st", "%rd_kbb", "%rd_aso", "PF");
    let _ = writeln!(
        s,
        "L_{lbl}_NEXT:\n\
         \x20   add.u32 %r_kb, %r_kb, 1;\n\
         \x20   setp.lt.u32 %p_loop, %r_kb, 32;\n\
         \x20   @%p_loop bra L_{lbl}_KB;"
    );
    emit_transpose_fa_to_sbuf(s, lbl, 64);
    let _ = writeln!(
        s,
        "    shr.u32 %r_tr, %r_tid, 4;\n\
         \x20   and.b32 %r_c4, %r_tid, 15; shl.b32 %r_c4, %r_c4, 2;\n\
         \x20   shl.b32 %r_tmp1, %r_grp, 10; add.u32 %r_tmp1, %r_tmp1, %r_nb; add.u32 %r_tmp1, %r_tmp1, %r_c4;\n\
         \x20   cvt.u64.u32 %rd_tmp1, %r_tmp1;\n\
         L_{lbl}_FL:\n\
         \x20   setp.ge.u32 %p_fl, %r_tr, %r_mcnt; @%p_fl bra L_{lbl}_RET;\n\
         \x20   mul.lo.u32 %r_off, %r_tr, 272; shl.b32 %r_tmp0, %r_c4, 2; add.u32 %r_off, %r_off, %r_tmp0;\n\
         \x20   cvt.u64.u32 %rd_tp, %r_off; add.u64 %rd_tp, %rd_sb, %rd_tp;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_tp];\n\
         \x20   add.u32 %r_tmp0, %r_mb, %r_tr;\n\
         \x20   mul.wide.u32 %rd_tmp0, %r_tmp0, %r_out_rs;\n\
         \x20   add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1; shl.b64 %rd_tmp0, %rd_tmp0, 2;\n\
         \x20   add.u64 %rd_tmp0, %rd_out, %rd_tmp0;\n\
         \x20   st.global.v4.f32 [%rd_tmp0], {{%fx0, %fx1, %fx2, %fx3}};\n\
         \x20   add.u32 %r_tr, %r_tr, 8;\n\
         \x20   bra L_{lbl}_FL;\n\
         L_{lbl}_RET:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emit 3-stage `cp.async.cg` for one `K=128` tile of MoE `X` (`1/2/4` strips for `bm=8/32/64`) + `AS` decode into `s_xs`.
fn emit_moe_issue_x_stage_3s(
    s: &mut String,
    lbl: &str,
    bm: usize,
    stage_reg: &str,
    kbb_reg: &str,
    as_off_reg: &str,
    tag: &str,
) {
    let strips = (bm / 16).max(1);
    let sx_stage_bytes = strips * 2048;
    let sxs_sub = bm * 4;
    let sxs_stage_bytes = 4 * sxs_sub;
    let _ = writeln!(
        s,
        "    mul.lo.u32 %r_tmp0, {stage_reg}, {sx_stage_bytes}; cvt.u64.u32 %rd_tmp0, %r_tmp0;\n\
         \x20   add.u64 %rd_sx_s, %rd_sx0, %rd_tmp0;\n\
         \x20   add.u64 %rd_xt, %rd_x0, {kbb_reg}; @%px0 cp.async.cg.shared.global [%rd_sx_s + 0], [%rd_xt], 16;"
    );
    if strips >= 2 {
        let _ = writeln!(
            s,
            "    setp.le.u32 %p_le, %r_mcnt, 16; @%p_le bra L_{lbl}_{tag}_XEND;\n\
             \x20   add.u64 %rd_xt, %rd_x1, {kbb_reg}; @%px1 cp.async.cg.shared.global [%rd_sx_s + 2048], [%rd_xt], 16;"
        );
    }
    if strips >= 4 {
        let _ = writeln!(
            s,
            "    setp.le.u32 %p_le, %r_mcnt, 32; @%p_le bra L_{lbl}_{tag}_XEND;\n\
             \x20   add.u64 %rd_xt, %rd_x2, {kbb_reg}; @%px2 cp.async.cg.shared.global [%rd_sx_s + 4096], [%rd_xt], 16;\n\
             \x20   setp.le.u32 %p_le, %r_mcnt, 48; @%p_le bra L_{lbl}_{tag}_XEND;\n\
             \x20   add.u64 %rd_xt, %rd_x3, {kbb_reg}; @%px3 cp.async.cg.shared.global [%rd_sx_s + 6144], [%rd_xt], 16;"
        );
    }
    let _ = writeln!(
        s,
        "L_{lbl}_{tag}_XEND:\n\
         \x20   cp.async.commit_group;\n\
         \x20   @!%p_as_tid bra L_{lbl}_{tag}_ASEND;\n\
         \x20   mov.u32 %r_raw_as, 0;\n\
         \x20   add.u64 %rd_tmp1, %rd_as0, {as_off_reg}; @%p_as_vld ld.global.nc.u32 %r_raw_as, [%rd_tmp1];"
    );
    emit_decode_4_ue8m0(s, "%r_raw_as", "%r_tmp1", "%p_z", "%fx0", "%fx1", "%fx2", "%fx3");
    let _ = writeln!(
        s,
        "    mul.lo.u32 %r_tmp0, {stage_reg}, {sxs_stage_bytes}; cvt.u64.u32 %rd_tmp0, %r_tmp0;\n\
         \x20   add.u64 %rd_tmp0, %rd_sxs_w, %rd_tmp0;\n\
         \x20   st.shared.f32 [%rd_tmp0 + {}], %fx0;\n\
         \x20   st.shared.f32 [%rd_tmp0 + {}], %fx1;\n\
         \x20   st.shared.f32 [%rd_tmp0 + {}], %fx2;\n\
         \x20   st.shared.f32 [%rd_tmp0 + {}], %fx3;\n\
         L_{lbl}_{tag}_ASEND:",
        0,
        sxs_sub,
        sxs_sub * 2,
        sxs_sub * 3,
    );
}

/// Emit Wave-12 Hopper `sm_90a` MXFP4 WGMMA with `2x ld.global.nc.v4.u32` (128-bit coalesced)
/// weight overlap + `4`-in-flight (`BM=8`, `%ft<16>`) & `2x2`-in-flight (`BM=16`, `%ft<16>`) WGMMA
/// batching (Lean 4 Theorem 76), preserving exact canonical `sub 0 -> 1 -> 2 -> 3` `0-ULP` order!
#[allow(clippy::too_many_arguments)]
fn emit_mxfp4_wgmma_4sub_interleaved(
    s: &mut String,
    lbl: &str,
    acc_pfx: &str,
    da_reg: &str,
    wsc_lo_reg: &str,
    wsc_hi_reg: &str,
    max_m: usize,
    use_2x2: bool,
    ov_pred: Option<&str>,
    ov_w_base: &str,
    ov_kbw: &str,
    ov_sw_lo: &str,
    ov_sw_hi: &str,
    ov_x_pf_bm: Option<usize>,
) {
    let sub_stride = max_m * 4;
    let emit_wsc_decode = |s: &mut String, sub: usize| {
        let sh = sub * 8;
        let _ = writeln!(s, "    bfe.u32 %r_tmp0, {wsc_lo_reg}, {sh}, 8;");
        emit_ue8m0_to_f32(s, "%r_tmp0", "%r_tmp0", "%p_z", "%fwl");
        let _ = writeln!(s, "    bfe.u32 %r_tmp0, {wsc_hi_reg}, {sh}, 8;");
        emit_ue8m0_to_f32(s, "%r_tmp0", "%r_tmp0", "%p_z", "%fwh");
    };
    let emit_x_pf = |s: &mut String, tag: &str| {
        if let Some(bm) = ov_x_pf_bm {
            let _ = writeln!(
                s,
                "    @!%p_has2 bra L_{lbl}_{tag}_XPFSKIP;\n\
                 \x20   cvt.u64.u32 %rd_kbb, %r_kb2; shl.b64 %rd_kbb, %rd_kbb, 7;\n\
                 \x20   cvt.u64.u32 %rd_aso, %r_kb2; shl.b64 %rd_aso, %rd_aso, 2;"
            );
            emit_moe_issue_x_stage_3s(s, lbl, bm, "%r_xpf", "%rd_kbb", "%rd_aso", tag);
            let _ = writeln!(s, "L_{lbl}_{tag}_XPFSKIP:");
        }
    };

    if max_m == 8 {
        // Wave-12 4-in-flight BM=8 (4 x m64n8k32 into disjoint %ft0..3, 4..7, 8..11, 12..15 -> 1 wait_group!)
        s.push_str("    wgmma.fence.sync.aligned;\n");
        emit_wgmma_inst(s, 8, 0, da_reg, "%rd_db");
        let _ = writeln!(s, "    add.u64 %rd_ta, {da_reg}, 2; add.u64 %rd_tb, %rd_db, 2;");
        emit_wgmma_inst(s, 8, 4, "%rd_ta", "%rd_tb");
        let _ = writeln!(s, "    add.u64 %rd_ta, {da_reg}, 4; add.u64 %rd_tb, %rd_db, 4;");
        emit_wgmma_inst(s, 8, 8, "%rd_ta", "%rd_tb");
        let _ = writeln!(s, "    add.u64 %rd_ta, {da_reg}, 6; add.u64 %rd_tb, %rd_db, 6;");
        emit_wgmma_inst(s, 8, 12, "%rd_ta", "%rd_tb");
        s.push_str("    wgmma.commit_group.sync.aligned;\n");
        emit_mxfp4_overlap_strip_v4(s, ov_pred, ov_w_base, ov_kbw, ov_sw_lo, ov_sw_hi, 0, &format!("L_{lbl}_M8S0"));
        emit_x_pf(s, "PFM8");
        emit_wsc_decode(s, 0);
        s.push_str("    wgmma.wait_group.sync.aligned 0;\n");
        emit_mxfp4_scale_fma(s, &format!("L_{lbl}_SF0"), acc_pfx, 0, 8, "%fwl", "%fwh", 0);
        emit_wsc_decode(s, 1);
        emit_mxfp4_scale_fma(s, &format!("L_{lbl}_SF1"), acc_pfx, 4, 8, "%fwl", "%fwh", sub_stride);
        emit_mxfp4_overlap_strip_v4(s, ov_pred, ov_w_base, ov_kbw, ov_sw_lo, ov_sw_hi, 2, &format!("L_{lbl}_M8S2"));
        emit_wsc_decode(s, 2);
        emit_mxfp4_scale_fma(s, &format!("L_{lbl}_SF2"), acc_pfx, 8, 8, "%fwl", "%fwh", 2 * sub_stride);
        emit_wsc_decode(s, 3);
        emit_mxfp4_scale_fma(s, &format!("L_{lbl}_SF3"), acc_pfx, 12, 8, "%fwl", "%fwh", 3 * sub_stride);
        emit_mxfp4_overlap_strip_v4(s, ov_pred, ov_w_base, ov_kbw, ov_sw_lo, ov_sw_hi, 3, &format!("L_{lbl}_M8S3"));
        return;
    }

    if max_m == 16 || (max_m == 32 && use_2x2) {
        // Wave-12/12f 2x2-in-flight BM=16/32 (2 x m64n{16,32}k32 into disjoint %ft banks -> 2 wait_groups, 0 C7511!)
        let half_ft = max_m / 2; // 8 for BM=16, 16 for BM=32
        let tag = format!("M{max_m}");
        s.push_str("    wgmma.fence.sync.aligned;\n");
        emit_wgmma_inst(s, max_m, 0, da_reg, "%rd_db");
        let _ = writeln!(s, "    add.u64 %rd_ta, {da_reg}, 2; add.u64 %rd_tb, %rd_db, 2;");
        emit_wgmma_inst(s, max_m, half_ft, "%rd_ta", "%rd_tb");
        s.push_str("    wgmma.commit_group.sync.aligned;\n");
        emit_mxfp4_overlap_strip_v4(s, ov_pred, ov_w_base, ov_kbw, ov_sw_lo, ov_sw_hi, 0, &format!("L_{lbl}_{tag}S0"));
        emit_x_pf(s, &format!("PF{tag}"));
        emit_wsc_decode(s, 0);
        s.push_str("    wgmma.wait_group.sync.aligned 0;\n");
        emit_mxfp4_scale_fma(s, &format!("L_{lbl}_{tag}SF0"), acc_pfx, 0, max_m, "%fwl", "%fwh", 0);
        emit_wsc_decode(s, 1);
        emit_mxfp4_scale_fma(s, &format!("L_{lbl}_{tag}SF1"), acc_pfx, half_ft, max_m, "%fwl", "%fwh", sub_stride);

        let _ = writeln!(s, "    add.u64 %rd_ta, {da_reg}, 4; add.u64 %rd_tb, %rd_db, 4;");
        s.push_str("    wgmma.fence.sync.aligned;\n");
        emit_wgmma_inst(s, max_m, 0, "%rd_ta", "%rd_tb");
        let _ = writeln!(s, "    add.u64 %rd_ta, {da_reg}, 6; add.u64 %rd_tb, %rd_db, 6;");
        emit_wgmma_inst(s, max_m, half_ft, "%rd_ta", "%rd_tb");
        s.push_str("    wgmma.commit_group.sync.aligned;\n");
        emit_mxfp4_overlap_strip_v4(s, ov_pred, ov_w_base, ov_kbw, ov_sw_lo, ov_sw_hi, 2, &format!("L_{lbl}_{tag}S2"));
        emit_wsc_decode(s, 2);
        s.push_str("    wgmma.wait_group.sync.aligned 0;\n");
        emit_mxfp4_scale_fma(s, &format!("L_{lbl}_{tag}SF2"), acc_pfx, 0, max_m, "%fwl", "%fwh", 2 * sub_stride);
        emit_wsc_decode(s, 3);
        emit_mxfp4_scale_fma(s, &format!("L_{lbl}_{tag}SF3"), acc_pfx, half_ft, max_m, "%fwl", "%fwh", 3 * sub_stride);
        emit_mxfp4_overlap_strip_v4(s, ov_pred, ov_w_base, ov_kbw, ov_sw_lo, ov_sw_hi, 3, &format!("L_{lbl}_{tag}S3"));
        return;
    }

    // BM = 64: single-%ft 4-sub interleaved with uniform mcnt guard (0 spills, 0 C7511!)
    let tag = format!("M{max_m}");
    for sub in 0..4usize {
        if sub == 0 {
            s.push_str("    wgmma.fence.sync.aligned;\n");
            emit_wgmma_inst(s, max_m, 0, da_reg, "%rd_db");
        } else {
            let off = sub * 2;
            let _ = writeln!(s, "    add.u64 %rd_ta, {da_reg}, {off}; add.u64 %rd_tb, %rd_db, {off};");
            s.push_str("    wgmma.fence.sync.aligned;\n");
            emit_wgmma_inst(s, max_m, 0, "%rd_ta", "%rd_tb");
        }
        s.push_str("    wgmma.commit_group.sync.aligned;\n");
        emit_mxfp4_overlap_strip_v4(s, ov_pred, ov_w_base, ov_kbw, ov_sw_lo, ov_sw_hi, sub, &format!("L_{lbl}_{tag}S{sub}"));
        if sub == 0 {
            emit_x_pf(s, &format!("PF{tag}"));
        }
        emit_wsc_decode(s, sub);
        s.push_str("    wgmma.wait_group.sync.aligned 0;\n");
        emit_mxfp4_scale_fma(s, &format!("L_{lbl}_{tag}SF{sub}"), acc_pfx, 0, max_m, "%fwl", "%fwh", sub * sub_stride);
    }
}

/// 6. Wave-11/12/12f Overlapped `dsv41_wgmma_mxfp4_moe_gu_swiglu_quant_bm{8,16,32,64}_tc`:
///    Double-buffered `s_w[0..2]` + 3-stage `s_x[0..3]` + Wave-12f `2x ld.global.cg.v4.u32` (128-bit)
///    + `lop3.b32 (0xF8)` unpack + uniform `mcnt` scale-FMA guard + `4`-in-flight (`BM=8`) & `2x2`-in-flight (`BM=16,32`)!
fn emit_wgmma_mxfp4_moe_gu(s: &mut String, bm: usize) {
    let m_shift = match bm {
        8 => 3,
        16 => 4,
        32 => 5,
        _ => 6,
    };
    let strips = (bm / 16).max(1);
    let sx_stage_bytes = strips * 2048;
    let db_stage_step = sx_stage_bytes / 16; // 128 / 128 / 256 / 512
    let sxs_stage_bytes = 4 * bm * 4;        // 128 / 256 / 512 / 1024
    let sxs_off = 16384 + 3 * sx_stage_bytes;
    let s_buf_bytes = (sxs_off + 3 * sxs_stage_bytes).max(bm * 272);
    let acc_n = bm / 2;
    let ft_n = match bm {
        8 => 16,
        16 => 16,
        32 => 16,
        _ => 32,
    };
    let lbl = format!("WG11GU{bm}");
    let nj = bm / 8;

    let _ = writeln!(
        s,
        r#".visible .entry dsv41_wgmma_mxfp4_moe_gu_swiglu_quant_bm{bm}_tc(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_tasks,
    .param .u64 p_tiles,
    .param .u64 p_pair_tok,
    .param .u64 p_pair_w,
    .param .u64 p_mid_q,
    .param .u64 p_mid_s,
    .param .u32 p_num_tiles,
    .param .u32 p_k,
    .param .u32 p_inter,
    .param .f32 p_limit,
    .param .u64 p_nt_ptr
)
.maxntid 128, 1, 1
.minnctapersm 2
{{
    .shared .align 1024 .b8 s_buf[{s_buf_bytes}];
    .shared .align 16 .f32 s_rw[{bm}];
    .shared .align 16 .u64 s_aq_ptr[{bm}];
    .shared .align 16 .u64 s_as_ptr[{bm}];

    .reg .pred %px<4>, %p_ret, %p_nt_ind, %p_s0, %p_s0v, %p_as_tid, %p_as_vld, %p_le, %p_z;
    .reg .pred %p_gt1, %p_gt8, %p_gt16, %p_gt24, %p_gt32, %p_gt40, %p_gt48, %p_gt56;
    .reg .pred %p_has1, %p_has2, %p_loop, %p_n8, %p_n16, %p_n32, %p_c0, %p_c1, %p_ql, %p_nz, %p_l0, %p_w3;
    .reg .b16  %he0;
    .reg .u32  %r_nt, %r_k, %r_inter, %r_inter32, %r_kh, %r_k32, %r_kb_tot, %r_ty, %r_gy;
    .reg .u32  %r_tid, %r_warp, %r_lane, %r_g, %r_t, %r_c, %r_r, %r_sw, %r_soff;
    .reg .u32  %r_wc4, %r_wr32, %r_wsw, %r_wsoff_lo, %r_wsoff_hi;
    .reg .u32  %r_tile, %r_tidx, %r_toff, %r_pbase, %r_tcnt, %r_mcnt, %r_mlast, %r_nb;
    .reg .u32  %r_rlo, %r_rhi, %r_rlo4, %r_t2, %r_c0, %r_c1, %r_off;
    .reg .u32  %r_kb, %r_xst, %r_xpf, %r_kbn, %r_kb2, %r_tmp0, %r_tmp1, %r_raw_as, %r_w1s_lo, %r_w1s_hi, %r_w3s_lo, %r_w3s_hi;
    .reg .u32  %rw<8>, %pm<4>, %pse, %psg<2>, %e<4>, %r_lut0, %r_lut1, %r_m80;
    .reg .u32  %r_blk, %r_tok, %r_half, %r_sc, %r_e, %r_m, %r_inc, %r_inv, %r_q;
    .reg .u64  %rd_aq, %rd_as, %rd_tasks, %rd_tiles, %rd_ptok, %rd_pw, %rd_mq, %rd_ms;
    .reg .u64  %rd_w1q, %rd_w1s, %rd_w3q, %rd_w3s, %rd_wstep, %rd_koff, %rd_wkoff;
    .reg .u64  %rd_w1s_lo, %rd_w1s_hi, %rd_w3s_lo, %rd_w3s_hi;
    .reg .u64  %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_as0;
    .reg .u64  %rd_sb, %rd_sw1_lo, %rd_sw1_hi, %rd_sw3_lo, %rd_sw3_hi, %rd_sx0, %rd_sxs0, %rd_sxs_w, %rd_sxs_r, %rd_xsr;
    .reg .u64  %rd_da_w1, %rd_da_w3, %rd_db0, %rd_db, %rd_ta, %rd_tb;
    .reg .u64  %rd_sx_s, %rd_wt, %rd_xt, %rd_tmp0, %rd_tmp1, %rd_kbb, %rd_kbw, %rd_kbwn, %rd_aso, %rd_tp;
    .reg .f32  %fg<{acc_n}>, %fu<{acc_n}>, %ft<{ft_n}>, %fx<4>, %fv<2>, %fwl, %fwh, %fas0, %fas1, %fsc0, %fsc1, %flim, %fnlim;

    mov.u32 %r_lut0, 0x3C383000;
    mov.u32 %r_lut1, 0x4C484440;
    mov.u32 %r_m80,  0x80808080;
    ld.param.u32 %r_nt, [p_num_tiles];
    ld.param.u64 %rd_tmp0, [p_nt_ptr];
    setp.ne.u64 %p_nt_ind, %rd_tmp0, 0;
    @%p_nt_ind ld.global.nc.u32 %r_nt, [%rd_tmp0];
    mov.u32 %r_ty, %ctaid.y;
    mov.u32 %r_gy, %nctaid.y;
L_{lbl}_TY:
    setp.ge.u32 %p_ret, %r_ty, %r_nt;
    @%p_ret bra L_{lbl}_RET;

    ld.param.u64 %rd_aq,    [p_aq];
    ld.param.u64 %rd_as,    [p_as];
    ld.param.u64 %rd_tasks, [p_tasks];
    ld.param.u64 %rd_tiles, [p_tiles];
    ld.param.u64 %rd_ptok,  [p_pair_tok];
    ld.param.u64 %rd_pw,    [p_pair_w];
    ld.param.u64 %rd_mq,    [p_mid_q];
    ld.param.u64 %rd_ms,    [p_mid_s];
    ld.param.u32 %r_k,      [p_k];
    ld.param.u32 %r_inter,  [p_inter];
    ld.param.f32 %flim,     [p_limit];
    neg.f32 %fnlim, %flim;

    cvt.u64.u32 %rd_tmp0, %r_ty; shl.b64 %rd_tmp0, %rd_tmp0, 2; add.u64 %rd_tmp0, %rd_tiles, %rd_tmp0;
    ld.global.nc.u32 %r_tile, [%rd_tmp0];
    shr.u32 %r_tidx, %r_tile, 16;
    and.b32 %r_toff, %r_tile, 0xFFFF; shl.b32 %r_toff, %r_toff, {m_shift};

    cvt.u64.u32 %rd_tmp0, %r_tidx; shl.b64 %rd_tmp0, %rd_tmp0, 6; add.u64 %rd_tmp0, %rd_tasks, %rd_tmp0;
    ld.global.nc.u64 %rd_w1q, [%rd_tmp0 +  0];
    ld.global.nc.u64 %rd_w1s, [%rd_tmp0 +  8];
    ld.global.nc.u64 %rd_w3q, [%rd_tmp0 + 16];
    ld.global.nc.u64 %rd_w3s, [%rd_tmp0 + 24];
    ld.global.nc.u32 %r_pbase, [%rd_tmp0 + 48];
    ld.global.nc.u32 %r_tcnt,  [%rd_tmp0 + 52];

    setp.ge.u32 %p_ret, %r_toff, %r_tcnt;
    @%p_ret bra L_{lbl}_TY_NEXT;
    sub.u32 %r_mcnt, %r_tcnt, %r_toff; min.u32 %r_mcnt, %r_mcnt, {bm};
    sub.u32 %r_mlast, %r_mcnt, 1;
    setp.gt.u32 %p_gt8,  %r_mcnt,  8;
    setp.gt.u32 %p_gt16, %r_mcnt, 16;
    setp.gt.u32 %p_gt24, %r_mcnt, 24;
    setp.gt.u32 %p_gt32, %r_mcnt, 32;
    setp.gt.u32 %p_gt40, %r_mcnt, 40;
    setp.gt.u32 %p_gt48, %r_mcnt, 48;
    setp.gt.u32 %p_gt56, %r_mcnt, 56;
    add.u32 %r_pbase, %r_pbase, %r_toff;

    shr.u32 %r_kh, %r_k, 1;
    shr.u32 %r_k32, %r_k, 5;
    shr.u32 %r_kb_tot, %r_k, 7;
    shr.u32 %r_inter32, %r_inter, 5;

    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_g, %r_lane, 2;
    and.b32 %r_t, %r_lane, 3;

    setp.lt.u32 %p_s0, %r_tid, {bm};
    @!%p_s0 bra L_{lbl}_S0_DONE;
    setp.lt.u32 %p_s0v, %r_tid, %r_mcnt;
    min.u32 %r_tmp0, %r_tid, %r_mlast; add.u32 %r_tmp0, %r_pbase, %r_tmp0;
    cvt.u64.u32 %rd_tmp0, %r_tmp0; shl.b64 %rd_tmp0, %rd_tmp0, 2;
    add.u64 %rd_tmp1, %rd_ptok, %rd_tmp0; ld.global.nc.u32 %r_tmp1, [%rd_tmp1];
    mov.f32 %fv0, 0.0;
    add.u64 %rd_tmp1, %rd_pw, %rd_tmp0; @%p_s0v ld.global.nc.f32 %fv0, [%rd_tmp1];
    cvt.u64.u32 %rd_tmp0, %r_tid; shl.b64 %rd_tmp0, %rd_tmp0, 2;
    mov.u64 %rd_tmp1, s_rw; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; st.shared.f32 [%rd_tmp1], %fv0;
    mul.wide.u32 %rd_wt, %r_tmp1, %r_k;   add.u64 %rd_wt, %rd_aq, %rd_wt;
    mul.wide.u32 %rd_xt, %r_tmp1, %r_k32; add.u64 %rd_xt, %rd_as, %rd_xt;
    shl.b64 %rd_tmp0, %rd_tmp0, 1;
    mov.u64 %rd_tmp1, s_aq_ptr; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; st.shared.u64 [%rd_tmp1], %rd_wt;
    mov.u64 %rd_tmp1, s_as_ptr; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; st.shared.u64 [%rd_tmp1], %rd_xt;
L_{lbl}_S0_DONE:
    bar.sync 0;

    mov.u32 %r_nb, %ctaid.x; shl.b32 %r_nb, %r_nb, 6;
    and.b32 %r_c, %r_tid, 7;
    shr.u32 %r_r, %r_tid, 3;
    and.b32 %r_sw, %r_r, 7; xor.b32 %r_sw, %r_c, %r_sw;
    shl.b32 %r_soff, %r_r, 7; shl.b32 %r_tmp0, %r_sw, 4; add.u32 %r_soff, %r_soff, %r_tmp0;
    shl.b32 %r_tmp0, %r_c, 4; cvt.u64.u32 %rd_koff, %r_tmp0;

    // Wave-12 128-bit coalesced MXFP4 weight mapping (4 threads/row x 16B, 32 rows/load; Theorem 76)
    and.b32 %r_wc4, %r_tid, 3;
    shr.u32 %r_wr32, %r_tid, 2;
    shl.b32 %r_tmp0, %r_wc4, 1; and.b32 %r_wsw, %r_wr32, 7; xor.b32 %r_wsw, %r_tmp0, %r_wsw;
    shl.b32 %r_wsoff_lo, %r_wr32, 7; shl.b32 %r_tmp0, %r_wsw, 4; add.u32 %r_wsoff_lo, %r_wsoff_lo, %r_tmp0;
    xor.b32 %r_wsoff_hi, %r_wsoff_lo, 16;
    shl.b32 %r_tmp0, %r_wc4, 4; cvt.u64.u32 %rd_wkoff, %r_tmp0;

    add.u32 %r_tmp0, %r_nb, %r_wr32;
    mul.wide.u32 %rd_tmp0, %r_tmp0, %r_kh; add.u64 %rd_tmp0, %rd_tmp0, %rd_wkoff;
    add.u64 %rd_w1q, %rd_w1q, %rd_tmp0;
    add.u64 %rd_w3q, %rd_w3q, %rd_tmp0;
    cvt.u64.u32 %rd_wstep, %r_k; shl.b64 %rd_wstep, %rd_wstep, 4;

    shl.b32 %r_rlo, %r_warp, 4; add.u32 %r_rlo, %r_rlo, %r_g;
    add.u32 %r_tmp0, %r_nb, %r_rlo;
    add.u32 %r_rhi, %r_tmp0, 8;
    mul.wide.u32 %rd_tmp0, %r_tmp0, %r_k32;
    mul.wide.u32 %rd_tmp1, %r_rhi,  %r_k32;
    add.u64 %rd_w1s_lo, %rd_w1s, %rd_tmp0; add.u64 %rd_w1s_hi, %rd_w1s, %rd_tmp1;
    add.u64 %rd_w3s_lo, %rd_w3s, %rd_tmp0; add.u64 %rd_w3s_hi, %rd_w3s, %rd_tmp1;

    setp.lt.u32 %px0, %r_r, %r_mcnt;
    min.u32 %r_tmp0, %r_r, %r_mlast; cvt.u64.u32 %rd_tmp0, %r_tmp0; shl.b64 %rd_tmp0, %rd_tmp0, 3;
    mov.u64 %rd_tmp1, s_aq_ptr; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0;
    ld.shared.u64 %rd_x0, [%rd_tmp1]; add.u64 %rd_x0, %rd_x0, %rd_koff;"#
    );
    if strips >= 2 {
        s.push_str(
            "    add.u32 %r_tmp0, %r_r, 16; setp.lt.u32 %px1, %r_tmp0, %r_mcnt;\n\
             \x20   min.u32 %r_tmp0, %r_tmp0, %r_mlast; cvt.u64.u32 %rd_tmp0, %r_tmp0; shl.b64 %rd_tmp0, %rd_tmp0, 3;\n\
             \x20   mov.u64 %rd_tmp1, s_aq_ptr; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0;\n\
             \x20   ld.shared.u64 %rd_x1, [%rd_tmp1]; add.u64 %rd_x1, %rd_x1, %rd_koff;\n",
        );
    }
    if strips >= 4 {
        s.push_str(
            "    add.u32 %r_tmp0, %r_r, 32; setp.lt.u32 %px2, %r_tmp0, %r_mcnt;\n\
             \x20   min.u32 %r_tmp0, %r_tmp0, %r_mlast; cvt.u64.u32 %rd_tmp0, %r_tmp0; shl.b64 %rd_tmp0, %rd_tmp0, 3;\n\
             \x20   mov.u64 %rd_tmp1, s_aq_ptr; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0;\n\
             \x20   ld.shared.u64 %rd_x2, [%rd_tmp1]; add.u64 %rd_x2, %rd_x2, %rd_koff;\n\
             \x20   add.u32 %r_tmp0, %r_r, 48; setp.lt.u32 %px3, %r_tmp0, %r_mcnt;\n\
             \x20   min.u32 %r_tmp0, %r_tmp0, %r_mlast; cvt.u64.u32 %rd_tmp0, %r_tmp0; shl.b64 %rd_tmp0, %rd_tmp0, 3;\n\
             \x20   mov.u64 %rd_tmp1, s_aq_ptr; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0;\n\
             \x20   ld.shared.u64 %rd_x3, [%rd_tmp1]; add.u64 %rd_x3, %rd_x3, %rd_koff;\n",
        );
    }
    let _ = writeln!(
        s,
        "    setp.lt.u32 %p_as_tid, %r_tid, {bm};\n\
         \x20   setp.lt.u32 %p_as_vld, %r_tid, %r_mcnt;\n\
         \x20   mov.u64 %rd_as0, %rd_as;\n\
         \x20   @%p_as_tid cvt.u64.u32 %rd_tmp0, %r_tid;\n\
         \x20   @%p_as_tid shl.b64 %rd_tmp0, %rd_tmp0, 3;\n\
         \x20   @%p_as_tid mov.u64 %rd_tmp1, s_as_ptr;\n\
         \x20   @%p_as_tid add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0;\n\
         \x20   @%p_as_tid ld.shared.u64 %rd_as0, [%rd_tmp1];\n\
         \x20   mov.u64 %rd_sb, s_buf;\n\
         \x20   cvt.u64.u32 %rd_tmp0, %r_wsoff_lo;\n\
         \x20   add.u64 %rd_sw1_lo, %rd_sb, %rd_tmp0; add.u64 %rd_sw3_lo, %rd_sw1_lo, 8192;\n\
         \x20   cvt.u64.u32 %rd_tmp0, %r_wsoff_hi;\n\
         \x20   add.u64 %rd_sw1_hi, %rd_sb, %rd_tmp0; add.u64 %rd_sw3_hi, %rd_sw1_hi, 8192;\n\
         \x20   cvt.u64.u32 %rd_tmp0, %r_soff;\n\
         \x20   add.u64 %rd_sx0, %rd_sb, %rd_tmp0; add.u64 %rd_sx0, %rd_sx0, 16384;\n\
         \x20   add.u64 %rd_sxs0, %rd_sb, {sxs_off};\n\
         \x20   cvt.u64.u32 %rd_tmp0, %r_tid; shl.b64 %rd_tmp0, %rd_tmp0, 2; add.u64 %rd_sxs_w, %rd_sxs0, %rd_tmp0;\n\
         \x20   shl.b32 %r_tmp0, %r_t, 3; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_sxs_r, %rd_sxs0, %rd_tmp0;\n\
         \x20   and.b64 %rd_da_w1, %rd_sb, 0x3FFFF; shr.b64 %rd_da_w1, %rd_da_w1, 4; or.b64 %rd_da_w1, %rd_da_w1, 0x4000004000010000;\n\
         \x20   add.u64 %rd_da_w3, %rd_da_w1, 512;\n\
         \x20   add.u64 %rd_db0, %rd_da_w1, 1024;"
    );
    for i in 0..acc_n {
        let _ = writeln!(s, "    mov.f32 %fg{i}, 0.0; mov.f32 %fu{i}, 0.0;");
    }
    // Prologue: prefetch X[0], X[1] (if kb_tot > 1), AND unpack W1[0] into s_w[0] while X[0] transfers!
    s.push_str("    mov.u32 %r_xst, 0; mov.u64 %rd_kbb, 0; mov.u64 %rd_aso, 0;\n");
    emit_moe_issue_x_stage_3s(s, &lbl, bm, "%r_xst", "%rd_kbb", "%rd_aso", "P0");
    let _ = writeln!(
        s,
        "    setp.gt.u32 %p_gt1, %r_kb_tot, 1;\n\
         \x20   @!%p_gt1 bra L_{lbl}_PW1;\n\
         \x20   mov.u32 %r_xst, 1; mov.u64 %rd_kbb, 128; mov.u64 %rd_aso, 4;"
    );
    emit_moe_issue_x_stage_3s(s, &lbl, bm, "%r_xst", "%rd_kbb", "%rd_aso", "P1");
    let _ = writeln!(s, "L_{lbl}_PW1:\n    mov.u64 %rd_kbw, 0;");
    emit_load_unpack_mxfp4_64x128_v4(s, "%rd_w1q", "%rd_kbw", "%rd_sw1_lo", "%rd_sw1_hi");
    let _ = writeln!(
        s,
        "    mov.u32 %r_kb, 0;\n\
         \x20   mov.u32 %r_xst, 0;\n\
         \x20   mov.u32 %r_xpf, 2;\n\
         L_{lbl}_KB:\n\
         \x20   add.u32 %r_kbn, %r_kb, 1;\n\
         \x20   setp.lt.u32 %p_has1, %r_kbn, %r_kb_tot;\n\
         \x20   add.u32 %r_kb2, %r_kb, 2;\n\
         \x20   setp.lt.u32 %p_has2, %r_kb2, %r_kb_tot;\n\
         \x20   @%p_has1 cp.async.wait_group 1;\n\
         \x20   @!%p_has1 cp.async.wait_group 0;\n\
         \x20   fence.proxy.async.shared::cta;\n\
         \x20   bar.sync 0;\n\
         \x20   cvt.u64.u32 %rd_kbw, %r_kb; shl.b64 %rd_kbw, %rd_kbw, 6;\n\
         \x20   cvt.u64.u32 %rd_kbwn, %r_kbn; shl.b64 %rd_kbwn, %rd_kbwn, 6;\n\
         \x20   ld.global.nc.u32 %r_w1s_lo, [%rd_w1s_lo]; add.u64 %rd_w1s_lo, %rd_w1s_lo, 4;\n\
         \x20   ld.global.nc.u32 %r_w1s_hi, [%rd_w1s_hi]; add.u64 %rd_w1s_hi, %rd_w1s_hi, 4;\n\
         \x20   ld.global.nc.u32 %r_w3s_lo, [%rd_w3s_lo]; add.u64 %rd_w3s_lo, %rd_w3s_lo, 4;\n\
         \x20   ld.global.nc.u32 %r_w3s_hi, [%rd_w3s_hi]; add.u64 %rd_w3s_hi, %rd_w3s_hi, 4;\n\
         \x20   mul.lo.u32 %r_tmp0, %r_xst, {db_stage_step}; cvt.u64.u32 %rd_tmp0, %r_tmp0;\n\
         \x20   add.u64 %rd_db, %rd_db0, %rd_tmp0;\n\
         \x20   mul.lo.u32 %r_tmp0, %r_xst, {sxs_stage_bytes}; cvt.u64.u32 %rd_tmp0, %r_tmp0;\n\
         \x20   add.u64 %rd_xsr, %rd_sxs_r, %rd_tmp0;"
    );
    emit_mxfp4_wgmma_4sub_interleaved(
        s, &format!("{lbl}_G"), "fg", "%rd_da_w1", "%r_w1s_lo", "%r_w1s_hi", bm, false,
        None, "%rd_w3q", "%rd_kbw", "%rd_sw3_lo", "%rd_sw3_hi", Some(bm),
    );
    s.push_str("    fence.proxy.async.shared::cta;\n    bar.sync 0;\n");
    emit_mxfp4_wgmma_4sub_interleaved(
        s, &format!("{lbl}_U"), "fu", "%rd_da_w3", "%r_w3s_lo", "%r_w3s_hi", bm, false,
        Some("%p_has1"), "%rd_w1q", "%rd_kbwn", "%rd_sw1_lo", "%rd_sw1_hi", None,
    );
    let _ = writeln!(
        s,
        "    add.u32 %r_kb, %r_kb, 1;\n\
         \x20   add.u32 %r_xst, %r_xst, 1; setp.eq.u32 %p_w3, %r_xst, 3; selp.u32 %r_xst, 0, %r_xst, %p_w3;\n\
         \x20   add.u32 %r_xpf, %r_xpf, 1; setp.eq.u32 %p_w3, %r_xpf, 3; selp.u32 %r_xpf, 0, %r_xpf, %p_w3;\n\
         \x20   setp.lt.u32 %p_loop, %r_kb, %r_kb_tot;\n\
         \x20   @%p_loop bra L_{lbl}_KB;"
    );

    // Epilogue: Clamped SwiGLU * pair_w -> store into s_buf[bm][68] (stride 272 B)
    let _ = writeln!(
        s,
        "    bar.sync 0;\n\
         \x20   shl.b32 %r_rlo4, %r_rlo, 2;\n\
         \x20   shl.b32 %r_t2, %r_t, 1;"
    );
    for j in 0..nj {
        let a = j * 4;
        let base_col = j * 8;
        let _ = writeln!(
            s,
            "    add.u32 %r_c0, %r_t2, {base_col};\n\
             \x20   setp.lt.u32 %p_c0, %r_c0, %r_mcnt; @!%p_c0 bra L_{lbl}_SW_SYNC;\n\
             \x20   cvt.u64.u32 %rd_tmp0, %r_c0; shl.b64 %rd_tmp0, %rd_tmp0, 2;\n\
             \x20   mov.u64 %rd_tmp1, s_rw; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0;\n\
             \x20   ld.shared.f32 %fv0, [%rd_tmp1];\n\
             \x20   min.f32 %fg{a0}, %fg{a0}, %flim; min.f32 %fu{a0}, %fu{a0}, %flim; max.f32 %fu{a0}, %fu{a0}, %fnlim;\n\
             \x20   mul.rn.f32 %fx0, %fg{a0}, 0fBFB8AA3B; ex2.approx.f32 %fx0, %fx0; add.rn.f32 %fx0, %fx0, 1.0; rcp.rn.f32 %fx0, %fx0;\n\
             \x20   mul.rn.f32 %fx0, %fg{a0}, %fx0; mul.rn.f32 %fx0, %fx0, %fu{a0}; mul.rn.f32 %fx0, %fx0, %fv0;\n\
             \x20   min.f32 %fg{a2}, %fg{a2}, %flim; min.f32 %fu{a2}, %fu{a2}, %flim; max.f32 %fu{a2}, %fu{a2}, %fnlim;\n\
             \x20   mul.rn.f32 %fx2, %fg{a2}, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.rn.f32 %fx2, %fx2, 1.0; rcp.rn.f32 %fx2, %fx2;\n\
             \x20   mul.rn.f32 %fx2, %fg{a2}, %fx2; mul.rn.f32 %fx2, %fx2, %fu{a2}; mul.rn.f32 %fx2, %fx2, %fv0;\n\
             \x20   mul.lo.u32 %r_off, %r_c0, 272; add.u32 %r_off, %r_off, %r_rlo4;\n\
             \x20   cvt.u64.u32 %rd_tp, %r_off; add.u64 %rd_tp, %rd_sb, %rd_tp;\n\
             \x20   st.shared.f32 [%rd_tp +   0], %fx0;\n\
             \x20   st.shared.f32 [%rd_tp +  32], %fx2;\n\
             \x20   add.u32 %r_c1, %r_c0, 1; setp.lt.u32 %p_c1, %r_c1, %r_mcnt; @!%p_c1 bra L_{lbl}_SW_SYNC;\n\
             \x20   ld.shared.f32 %fv1, [%rd_tmp1 + 4];\n\
             \x20   min.f32 %fg{a1}, %fg{a1}, %flim; min.f32 %fu{a1}, %fu{a1}, %flim; max.f32 %fu{a1}, %fu{a1}, %fnlim;\n\
             \x20   mul.rn.f32 %fx1, %fg{a1}, 0fBFB8AA3B; ex2.approx.f32 %fx1, %fx1; add.rn.f32 %fx1, %fx1, 1.0; rcp.rn.f32 %fx1, %fx1;\n\
             \x20   mul.rn.f32 %fx1, %fg{a1}, %fx1; mul.rn.f32 %fx1, %fx1, %fu{a1}; mul.rn.f32 %fx1, %fx1, %fv1;\n\
             \x20   min.f32 %fg{a3}, %fg{a3}, %flim; min.f32 %fu{a3}, %fu{a3}, %flim; max.f32 %fu{a3}, %fu{a3}, %fnlim;\n\
             \x20   mul.rn.f32 %fx3, %fg{a3}, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.rn.f32 %fx3, %fx3, 1.0; rcp.rn.f32 %fx3, %fx3;\n\
             \x20   mul.rn.f32 %fx3, %fg{a3}, %fx3; mul.rn.f32 %fx3, %fx3, %fu{a3}; mul.rn.f32 %fx3, %fx3, %fv1;\n\
             \x20   st.shared.f32 [%rd_tp + 272], %fx1;\n\
             \x20   st.shared.f32 [%rd_tp + 304], %fx3;",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
        );
    }

    let _ = writeln!(
        s,
        "L_{lbl}_SW_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   mov.u32 %r_blk, %r_warp;\n\
         \x20   shl.b32 %r_tmp1, %r_mcnt, 1;\n\
         \x20   setp.eq.u32 %p_l0, %r_lane, 0;\n\
         L_{lbl}_QL:\n\
         \x20   setp.ge.u32 %p_ql, %r_blk, %r_tmp1; @%p_ql bra L_{lbl}_TY_NEXT;\n\
         \x20   shr.u32 %r_tok, %r_blk, 1;\n\
         \x20   and.b32 %r_half, %r_blk, 1;\n\
         \x20   shl.b32 %r_tmp0, %r_half, 5; add.u32 %r_tmp0, %r_tmp0, %r_lane;\n\
         \x20   mul.lo.u32 %r_off, %r_tok, 272; shl.b32 %r_c0, %r_tmp0, 2; add.u32 %r_off, %r_off, %r_c0;\n\
         \x20   cvt.u64.u32 %rd_tp, %r_off; add.u64 %rd_tp, %rd_sb, %rd_tp;\n\
         \x20   ld.shared.f32 %fx0, [%rd_tp];\n\
         \x20   abs.f32 %fx1, %fx0; max.f32 %fx1, %fx1, 0f38D1B717;\n\
         \x20   shfl.sync.bfly.b32 %fx2, %fx1, 16, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;\n\
         \x20   shfl.sync.bfly.b32 %fx2, %fx1,  8, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;\n\
         \x20   shfl.sync.bfly.b32 %fx2, %fx1,  4, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;\n\
         \x20   shfl.sync.bfly.b32 %fx2, %fx1,  2, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;\n\
         \x20   shfl.sync.bfly.b32 %fx2, %fx1,  1, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;\n\
         \x20   mul.rn.f32 %fx3, %fx1, 0f3B124925;\n\
         \x20   mov.b32 %r_sc, %fx3;\n\
         \x20   shr.u32 %r_e, %r_sc, 23; and.b32 %r_e, %r_e, 0xFF;\n\
         \x20   and.b32 %r_m, %r_sc, 0x007FFFFF;\n\
         \x20   setp.ne.u32 %p_nz, %r_m, 0; selp.u32 %r_inc, 1, 0, %p_nz;\n\
         \x20   add.u32 %r_e, %r_e, %r_inc; max.u32 %r_e, %r_e, 1; min.u32 %r_e, %r_e, 253;\n\
         \x20   sub.u32 %r_inv, 254, %r_e; shl.b32 %r_inv, %r_inv, 23; mov.b32 %fv0, %r_inv;\n\
         \x20   mul.rn.f32 %fv1, %fx0, %fv0;\n\
         \x20   min.f32 %fv1, %fv1, 0f43E00000; max.f32 %fv1, %fv1, 0fC3E00000;\n\
         \x20   cvt.rn.satfinite.e4m3x2.f32 %he0, %fv1, %fv1;\n\
         \x20   cvt.u32.u16 %r_q, %he0; and.b32 %r_q, %r_q, 0xFF;\n\
         \x20   add.u32 %r_c1, %r_pbase, %r_tok;\n\
         \x20   mul.wide.u32 %rd_tmp0, %r_c1, %r_inter;\n\
         \x20   add.u32 %r_c0, %r_nb, %r_tmp0; cvt.u64.u32 %rd_tmp1, %r_c0;\n\
         \x20   add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1; add.u64 %rd_tmp0, %rd_mq, %rd_tmp0;\n\
         \x20   st.global.u8 [%rd_tmp0], %r_q;\n\
         \x20   @!%p_l0 bra L_{lbl}_QN;\n\
         \x20   mul.wide.u32 %rd_tmp0, %r_c1, %r_inter32;\n\
         \x20   shr.u32 %r_c0, %r_nb, 5; add.u32 %r_c0, %r_c0, %r_half; cvt.u64.u32 %rd_tmp1, %r_c0;\n\
         \x20   add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1; add.u64 %rd_tmp0, %rd_ms, %rd_tmp0;\n\
         \x20   st.global.u8 [%rd_tmp0], %r_e;\n\
         L_{lbl}_QN:\n\
         \x20   add.u32 %r_blk, %r_blk, 4;\n\
         \x20   bra L_{lbl}_QL;\n\
         L_{lbl}_TY_NEXT:\n\
         \x20   bar.sync 0;\n\
         \x20   add.u32 %r_ty, %r_ty, %r_gy;\n\
         \x20   bra L_{lbl}_TY;\n\
         L_{lbl}_RET:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// 7. Wave-11/12 Overlapped `dsv41_wgmma_mxfp4_moe_down_scatter_bm{8,16,32,64}_tc`:
///    Double-buffered `s_w2[0..2]` + 3-stage `s_x[0..3]` + Wave-12 `2x ld.global.nc.v4.u32` (128-bit)
///    + 4-in-flight (`BM=8`) & 2x2-in-flight (`BM=16`) WGMMA + optional indirect tile-count `p_nt_ptr`!
fn emit_wgmma_mxfp4_moe_down(s: &mut String, bm: usize) {
    let m_shift = match bm {
        8 => 3,
        16 => 4,
        32 => 5,
        _ => 6,
    };
    let strips = (bm / 16).max(1);
    let sx_stage_bytes = strips * 2048;
    let db_stage_step = sx_stage_bytes / 16;
    let sxs_stage_bytes = 4 * bm * 4;
    let sxs_off = 16384 + 3 * sx_stage_bytes;
    let s_buf_bytes = (sxs_off + 3 * sxs_stage_bytes).max(bm * 272);
    let acc_n = bm / 2;
    let ft_n = match bm {
        8 => 16,
        16 => 16,
        32 => 32,
        _ => 32,
    };
    let lbl = format!("WG11DN{bm}");

    let _ = writeln!(
        s,
        r#".visible .entry dsv41_wgmma_mxfp4_moe_down_scatter_bm{bm}_tc(
    .param .u64 p_mid_q,
    .param .u64 p_mid_s,
    .param .u64 p_tasks,
    .param .u64 p_tiles,
    .param .u64 p_pair_tok,
    .param .u64 p_pair_slot,
    .param .u64 p_slots_out,
    .param .u32 p_num_tiles,
    .param .u32 p_inter,
    .param .u32 p_dim,
    .param .u32 p_topk,
    .param .u64 p_nt_ptr
)
.maxntid 128, 1, 1
.minnctapersm 2
{{
    .shared .align 1024 .b8 s_buf[{s_buf_bytes}];
    .shared .align 16 .u32 s_dst_row[{bm}];
    .shared .align 16 .u64 s_mq_ptr[{bm}];
    .shared .align 16 .u64 s_ms_ptr[{bm}];

    .reg .pred %px<4>, %p_ret, %p_nt_ind, %p_s0, %p_s0v, %p_as_tid, %p_as_vld, %p_le, %p_z;
    .reg .pred %p_gt1, %p_gt8, %p_gt16, %p_gt24, %p_gt32, %p_gt40, %p_gt48, %p_gt56;
    .reg .pred %p_has1, %p_has2, %p_loop, %p_n8, %p_n16, %p_n32, %p_c0, %p_c1, %p_fl, %p_wev, %p_w3;
    .reg .u32  %r_nt, %r_inter, %r_dim, %r_topk, %r_kh, %r_k32, %r_kb_tot, %r_ty, %r_gy;
    .reg .u32  %r_tid, %r_warp, %r_lane, %r_g, %r_t, %r_c, %r_r, %r_sw, %r_soff;
    .reg .u32  %r_wc4, %r_wr32, %r_wsw, %r_wsoff_lo, %r_wsoff_hi;
    .reg .u32  %r_tile, %r_tidx, %r_toff, %r_pbase, %r_tcnt, %r_mcnt, %r_mlast, %r_nb;
    .reg .u32  %r_rlo, %r_rhi, %r_rlo4, %r_t2, %r_c0, %r_c1, %r_off, %r_tr, %r_c4, %r_drow;
    .reg .u32  %r_kb, %r_xst, %r_xpf, %r_kbn, %r_kb2, %r_tmp0, %r_tmp1, %r_raw_as, %r_w2s_lo, %r_w2s_hi;
    .reg .u32  %rw<8>, %pm<4>, %pse, %psg<2>, %e<4>, %r_lut0, %r_lut1, %r_m80;
    .reg .u64  %rd_mq, %rd_ms, %rd_tasks, %rd_tiles, %rd_ptok, %rd_pslot, %rd_sout;
    .reg .u64  %rd_w2q, %rd_w2s, %rd_wstep, %rd_koff, %rd_wkoff, %rd_w2s_lo, %rd_w2s_hi;
    .reg .u64  %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_as0;
    .reg .u64  %rd_sb, %rd_sw0_lo, %rd_sw0_hi, %rd_sw1_lo, %rd_sw1_hi, %rd_sw_dst_lo, %rd_sw_dst_hi;
    .reg .u64  %rd_sx0, %rd_sxs0, %rd_sxs_w, %rd_sxs_r, %rd_xsr;
    .reg .u64  %rd_da0, %rd_da1, %rd_da_cur, %rd_db0, %rd_db, %rd_ta, %rd_tb;
    .reg .u64  %rd_sx_s, %rd_wt, %rd_xt, %rd_tmp0, %rd_tmp1, %rd_kbb, %rd_kbw, %rd_kbwn, %rd_aso, %rd_tp;
    .reg .f32  %fa<{acc_n}>, %ft<{ft_n}>, %fx<4>, %fwl, %fwh, %fas0, %fas1, %fsc0, %fsc1;

    mov.u32 %r_lut0, 0x3C383000;
    mov.u32 %r_lut1, 0x4C484440;
    mov.u32 %r_m80,  0x80808080;
    ld.param.u32 %r_nt, [p_num_tiles];
    ld.param.u64 %rd_tmp0, [p_nt_ptr];
    setp.ne.u64 %p_nt_ind, %rd_tmp0, 0;
    @%p_nt_ind ld.global.nc.u32 %r_nt, [%rd_tmp0];
    mov.u32 %r_ty, %ctaid.y;
    mov.u32 %r_gy, %nctaid.y;
L_{lbl}_TY:
    setp.ge.u32 %p_ret, %r_ty, %r_nt;
    @%p_ret bra L_{lbl}_RET;

    ld.param.u64 %rd_mq,    [p_mid_q];
    ld.param.u64 %rd_ms,    [p_mid_s];
    ld.param.u64 %rd_tasks, [p_tasks];
    ld.param.u64 %rd_tiles, [p_tiles];
    ld.param.u64 %rd_ptok,  [p_pair_tok];
    ld.param.u64 %rd_pslot, [p_pair_slot];
    ld.param.u64 %rd_sout,  [p_slots_out];
    ld.param.u32 %r_inter,  [p_inter];
    ld.param.u32 %r_dim,    [p_dim];
    ld.param.u32 %r_topk,   [p_topk];

    cvt.u64.u32 %rd_tmp0, %r_ty; shl.b64 %rd_tmp0, %rd_tmp0, 2; add.u64 %rd_tmp0, %rd_tiles, %rd_tmp0;
    ld.global.nc.u32 %r_tile, [%rd_tmp0];
    shr.u32 %r_tidx, %r_tile, 16;
    and.b32 %r_toff, %r_tile, 0xFFFF; shl.b32 %r_toff, %r_toff, {m_shift};

    cvt.u64.u32 %rd_tmp0, %r_tidx; shl.b64 %rd_tmp0, %rd_tmp0, 6; add.u64 %rd_tmp0, %rd_tasks, %rd_tmp0;
    ld.global.nc.u64 %rd_w2q,  [%rd_tmp0 + 32];
    ld.global.nc.u64 %rd_w2s,  [%rd_tmp0 + 40];
    ld.global.nc.u32 %r_pbase, [%rd_tmp0 + 48];
    ld.global.nc.u32 %r_tcnt,  [%rd_tmp0 + 52];

    setp.ge.u32 %p_ret, %r_toff, %r_tcnt;
    @%p_ret bra L_{lbl}_TY_NEXT;
    sub.u32 %r_mcnt, %r_tcnt, %r_toff; min.u32 %r_mcnt, %r_mcnt, {bm};
    sub.u32 %r_mlast, %r_mcnt, 1;
    setp.gt.u32 %p_gt8,  %r_mcnt,  8;
    setp.gt.u32 %p_gt16, %r_mcnt, 16;
    setp.gt.u32 %p_gt24, %r_mcnt, 24;
    setp.gt.u32 %p_gt32, %r_mcnt, 32;
    setp.gt.u32 %p_gt40, %r_mcnt, 40;
    setp.gt.u32 %p_gt48, %r_mcnt, 48;
    setp.gt.u32 %p_gt56, %r_mcnt, 56;
    add.u32 %r_pbase, %r_pbase, %r_toff;

    shr.u32 %r_kh, %r_inter, 1;
    shr.u32 %r_k32, %r_inter, 5;
    shr.u32 %r_kb_tot, %r_inter, 7;

    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_g, %r_lane, 2;
    and.b32 %r_t, %r_lane, 3;

    setp.lt.u32 %p_s0, %r_tid, {bm};
    @!%p_s0 bra L_{lbl}_S0_DONE;
    setp.lt.u32 %p_s0v, %r_tid, %r_mcnt;
    add.u32 %r_tmp0, %r_pbase, %r_tid;
    cvt.u64.u32 %rd_tmp0, %r_tmp0; shl.b64 %rd_tmp0, %rd_tmp0, 2;
    mov.u32 %r_drow, 0; mov.u32 %r_tmp1, 0;
    add.u64 %rd_tmp1, %rd_ptok,  %rd_tmp0; @%p_s0v ld.global.nc.u32 %r_drow, [%rd_tmp1];
    add.u64 %rd_tmp1, %rd_pslot, %rd_tmp0; @%p_s0v ld.global.nc.u32 %r_tmp1, [%rd_tmp1];
    mad.lo.u32 %r_drow, %r_drow, %r_topk, %r_tmp1;
    cvt.u64.u32 %rd_tmp0, %r_tid; shl.b64 %rd_tmp0, %rd_tmp0, 2;
    mov.u64 %rd_tmp1, s_dst_row; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; st.shared.u32 [%rd_tmp1], %r_drow;
    min.u32 %r_tmp0, %r_tid, %r_mlast; add.u32 %r_tmp0, %r_pbase, %r_tmp0;
    mul.wide.u32 %rd_wt, %r_tmp0, %r_inter; add.u64 %rd_wt, %rd_mq, %rd_wt;
    mul.wide.u32 %rd_xt, %r_tmp0, %r_k32;   add.u64 %rd_xt, %rd_ms, %rd_xt;
    shl.b64 %rd_tmp0, %rd_tmp0, 1;
    mov.u64 %rd_tmp1, s_mq_ptr; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; st.shared.u64 [%rd_tmp1], %rd_wt;
    mov.u64 %rd_tmp1, s_ms_ptr; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; st.shared.u64 [%rd_tmp1], %rd_xt;
L_{lbl}_S0_DONE:
    bar.sync 0;

    mov.u32 %r_nb, %ctaid.x; shl.b32 %r_nb, %r_nb, 6;
    and.b32 %r_c, %r_tid, 7;
    shr.u32 %r_r, %r_tid, 3;
    and.b32 %r_sw, %r_r, 7; xor.b32 %r_sw, %r_c, %r_sw;
    shl.b32 %r_soff, %r_r, 7; shl.b32 %r_tmp0, %r_sw, 4; add.u32 %r_soff, %r_soff, %r_tmp0;
    shl.b32 %r_tmp0, %r_c, 4; cvt.u64.u32 %rd_koff, %r_tmp0;

    // Wave-12 128-bit coalesced MXFP4 weight mapping (4 threads/row x 16B, 32 rows/load; Theorem 76)
    and.b32 %r_wc4, %r_tid, 3;
    shr.u32 %r_wr32, %r_tid, 2;
    shl.b32 %r_tmp0, %r_wc4, 1; and.b32 %r_wsw, %r_wr32, 7; xor.b32 %r_wsw, %r_tmp0, %r_wsw;
    shl.b32 %r_wsoff_lo, %r_wr32, 7; shl.b32 %r_tmp0, %r_wsw, 4; add.u32 %r_wsoff_lo, %r_wsoff_lo, %r_tmp0;
    xor.b32 %r_wsoff_hi, %r_wsoff_lo, 16;
    shl.b32 %r_tmp0, %r_wc4, 4; cvt.u64.u32 %rd_wkoff, %r_tmp0;

    add.u32 %r_tmp0, %r_nb, %r_wr32;
    mul.wide.u32 %rd_tmp0, %r_tmp0, %r_kh; add.u64 %rd_tmp0, %rd_tmp0, %rd_wkoff;
    add.u64 %rd_w2q, %rd_w2q, %rd_tmp0;
    cvt.u64.u32 %rd_wstep, %r_inter; shl.b64 %rd_wstep, %rd_wstep, 4;

    shl.b32 %r_rlo, %r_warp, 4; add.u32 %r_rlo, %r_rlo, %r_g;
    add.u32 %r_tmp0, %r_nb, %r_rlo;
    add.u32 %r_rhi, %r_tmp0, 8;
    mul.wide.u32 %rd_tmp0, %r_tmp0, %r_k32; add.u64 %rd_w2s_lo, %rd_w2s, %rd_tmp0;
    mul.wide.u32 %rd_tmp1, %r_rhi,  %r_k32; add.u64 %rd_w2s_hi, %rd_w2s, %rd_tmp1;

    setp.lt.u32 %px0, %r_r, %r_mcnt;
    min.u32 %r_tmp0, %r_r, %r_mlast; cvt.u64.u32 %rd_tmp0, %r_tmp0; shl.b64 %rd_tmp0, %rd_tmp0, 3;
    mov.u64 %rd_tmp1, s_mq_ptr; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0;
    ld.shared.u64 %rd_x0, [%rd_tmp1]; add.u64 %rd_x0, %rd_x0, %rd_koff;"#
    );
    if strips >= 2 {
        s.push_str(
            "    add.u32 %r_tmp0, %r_r, 16; setp.lt.u32 %px1, %r_tmp0, %r_mcnt;\n\
             \x20   min.u32 %r_tmp0, %r_tmp0, %r_mlast; cvt.u64.u32 %rd_tmp0, %r_tmp0; shl.b64 %rd_tmp0, %rd_tmp0, 3;\n\
             \x20   mov.u64 %rd_tmp1, s_mq_ptr; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0;\n\
             \x20   ld.shared.u64 %rd_x1, [%rd_tmp1]; add.u64 %rd_x1, %rd_x1, %rd_koff;\n",
        );
    }
    if strips >= 4 {
        s.push_str(
            "    add.u32 %r_tmp0, %r_r, 32; setp.lt.u32 %px2, %r_tmp0, %r_mcnt;\n\
             \x20   min.u32 %r_tmp0, %r_tmp0, %r_mlast; cvt.u64.u32 %rd_tmp0, %r_tmp0; shl.b64 %rd_tmp0, %rd_tmp0, 3;\n\
             \x20   mov.u64 %rd_tmp1, s_mq_ptr; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0;\n\
             \x20   ld.shared.u64 %rd_x2, [%rd_tmp1]; add.u64 %rd_x2, %rd_x2, %rd_koff;\n\
             \x20   add.u32 %r_tmp0, %r_r, 48; setp.lt.u32 %px3, %r_tmp0, %r_mcnt;\n\
             \x20   min.u32 %r_tmp0, %r_tmp0, %r_mlast; cvt.u64.u32 %rd_tmp0, %r_tmp0; shl.b64 %rd_tmp0, %rd_tmp0, 3;\n\
             \x20   mov.u64 %rd_tmp1, s_mq_ptr; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0;\n\
             \x20   ld.shared.u64 %rd_x3, [%rd_tmp1]; add.u64 %rd_x3, %rd_x3, %rd_koff;\n",
        );
    }
    let _ = writeln!(
        s,
        "    setp.lt.u32 %p_as_tid, %r_tid, {bm};\n\
         \x20   setp.lt.u32 %p_as_vld, %r_tid, %r_mcnt;\n\
         \x20   mov.u64 %rd_as0, %rd_ms;\n\
         \x20   @%p_as_tid cvt.u64.u32 %rd_tmp0, %r_tid;\n\
         \x20   @%p_as_tid shl.b64 %rd_tmp0, %rd_tmp0, 3;\n\
         \x20   @%p_as_tid mov.u64 %rd_tmp1, s_ms_ptr;\n\
         \x20   @%p_as_tid add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0;\n\
         \x20   @%p_as_tid ld.shared.u64 %rd_as0, [%rd_tmp1];\n\
         \x20   mov.u64 %rd_sb, s_buf;\n\
         \x20   cvt.u64.u32 %rd_tmp0, %r_wsoff_lo;\n\
         \x20   add.u64 %rd_sw0_lo, %rd_sb, %rd_tmp0; add.u64 %rd_sw1_lo, %rd_sw0_lo, 8192;\n\
         \x20   cvt.u64.u32 %rd_tmp0, %r_wsoff_hi;\n\
         \x20   add.u64 %rd_sw0_hi, %rd_sb, %rd_tmp0; add.u64 %rd_sw1_hi, %rd_sw0_hi, 8192;\n\
         \x20   cvt.u64.u32 %rd_tmp0, %r_soff;\n\
         \x20   add.u64 %rd_sx0, %rd_sb, %rd_tmp0; add.u64 %rd_sx0, %rd_sx0, 16384;\n\
         \x20   add.u64 %rd_sxs0, %rd_sb, {sxs_off};\n\
         \x20   cvt.u64.u32 %rd_tmp0, %r_tid; shl.b64 %rd_tmp0, %rd_tmp0, 2; add.u64 %rd_sxs_w, %rd_sxs0, %rd_tmp0;\n\
         \x20   shl.b32 %r_tmp0, %r_t, 3; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_sxs_r, %rd_sxs0, %rd_tmp0;\n\
         \x20   and.b64 %rd_da0, %rd_sb, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;\n\
         \x20   add.u64 %rd_da1, %rd_da0, 512;\n\
         \x20   add.u64 %rd_db0, %rd_da0, 1024;"
    );
    for i in 0..acc_n {
        let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0;");
    }
    // Prologue: prefetch X[0], X[1] (if kb_tot > 1), AND unpack W2[0] into s_w[0] while X[0] transfers!
    s.push_str("    mov.u32 %r_xst, 0; mov.u64 %rd_kbb, 0; mov.u64 %rd_aso, 0;\n");
    emit_moe_issue_x_stage_3s(s, &lbl, bm, "%r_xst", "%rd_kbb", "%rd_aso", "P0");
    let _ = writeln!(
        s,
        "    setp.gt.u32 %p_gt1, %r_kb_tot, 1;\n\
         \x20   @!%p_gt1 bra L_{lbl}_PW2;\n\
         \x20   mov.u32 %r_xst, 1; mov.u64 %rd_kbb, 128; mov.u64 %rd_aso, 4;"
    );
    emit_moe_issue_x_stage_3s(s, &lbl, bm, "%r_xst", "%rd_kbb", "%rd_aso", "P1");
    let _ = writeln!(s, "L_{lbl}_PW2:\n    mov.u64 %rd_kbw, 0;");
    emit_load_unpack_mxfp4_64x128_v4(s, "%rd_w2q", "%rd_kbw", "%rd_sw0_lo", "%rd_sw0_hi");
    let _ = writeln!(
        s,
        "    mov.u32 %r_kb, 0;\n\
         \x20   mov.u32 %r_xst, 0;\n\
         \x20   mov.u32 %r_xpf, 2;\n\
         L_{lbl}_KB:\n\
         \x20   add.u32 %r_kbn, %r_kb, 1;\n\
         \x20   setp.lt.u32 %p_has1, %r_kbn, %r_kb_tot;\n\
         \x20   add.u32 %r_kb2, %r_kb, 2;\n\
         \x20   setp.lt.u32 %p_has2, %r_kb2, %r_kb_tot;\n\
         \x20   @%p_has1 cp.async.wait_group 1;\n\
         \x20   @!%p_has1 cp.async.wait_group 0;\n\
         \x20   fence.proxy.async.shared::cta;\n\
         \x20   bar.sync 0;\n\
         \x20   and.b32 %r_tmp0, %r_kb, 1;\n\
         \x20   setp.eq.u32 %p_wev, %r_tmp0, 0;\n\
         \x20   selp.u64 %rd_da_cur, %rd_da0, %rd_da1, %p_wev;\n\
         \x20   selp.u64 %rd_sw_dst_lo, %rd_sw1_lo, %rd_sw0_lo, %p_wev;\n\
         \x20   selp.u64 %rd_sw_dst_hi, %rd_sw1_hi, %rd_sw0_hi, %p_wev;\n\
         \x20   cvt.u64.u32 %rd_kbwn, %r_kbn; shl.b64 %rd_kbwn, %rd_kbwn, 6;\n\
         \x20   ld.global.nc.u32 %r_w2s_lo, [%rd_w2s_lo]; add.u64 %rd_w2s_lo, %rd_w2s_lo, 4;\n\
         \x20   ld.global.nc.u32 %r_w2s_hi, [%rd_w2s_hi]; add.u64 %rd_w2s_hi, %rd_w2s_hi, 4;\n\
         \x20   mul.lo.u32 %r_tmp0, %r_xst, {db_stage_step}; cvt.u64.u32 %rd_tmp0, %r_tmp0;\n\
         \x20   add.u64 %rd_db, %rd_db0, %rd_tmp0;\n\
         \x20   mul.lo.u32 %r_tmp0, %r_xst, {sxs_stage_bytes}; cvt.u64.u32 %rd_tmp0, %r_tmp0;\n\
         \x20   add.u64 %rd_xsr, %rd_sxs_r, %rd_tmp0;"
    );
    emit_mxfp4_wgmma_4sub_interleaved(
        s, &format!("{lbl}_W"), "fa", "%rd_da_cur", "%r_w2s_lo", "%r_w2s_hi", bm, bm == 32,
        Some("%p_has1"), "%rd_w2q", "%rd_kbwn", "%rd_sw_dst_lo", "%rd_sw_dst_hi", Some(bm),
    );
    let _ = writeln!(
        s,
        "    add.u32 %r_kb, %r_kb, 1;\n\
         \x20   add.u32 %r_xst, %r_xst, 1; setp.eq.u32 %p_w3, %r_xst, 3; selp.u32 %r_xst, 0, %r_xst, %p_w3;\n\
         \x20   add.u32 %r_xpf, %r_xpf, 1; setp.eq.u32 %p_w3, %r_xpf, 3; selp.u32 %r_xpf, 0, %r_xpf, %p_w3;\n\
         \x20   setp.lt.u32 %p_loop, %r_kb, %r_kb_tot;\n\
         \x20   @%p_loop bra L_{lbl}_KB;"
    );
    emit_transpose_fa_to_sbuf(s, &lbl, bm);
    let _ = writeln!(
        s,
        "    shr.u32 %r_tr, %r_tid, 4;\n\
         \x20   and.b32 %r_c4, %r_tid, 15; shl.b32 %r_c4, %r_c4, 2;\n\
         \x20   add.u32 %r_tmp1, %r_nb, %r_c4; cvt.u64.u32 %rd_tmp1, %r_tmp1;\n\
         L_{lbl}_FL:\n\
         \x20   setp.ge.u32 %p_fl, %r_tr, %r_mcnt; @%p_fl bra L_{lbl}_TY_NEXT;\n\
         \x20   cvt.u64.u32 %rd_tmp0, %r_tr; shl.b64 %rd_tmp0, %rd_tmp0, 2;\n\
         \x20   mov.u64 %rd_tp, s_dst_row; add.u64 %rd_tp, %rd_tp, %rd_tmp0;\n\
         \x20   ld.shared.u32 %r_drow, [%rd_tp];\n\
         \x20   mul.lo.u32 %r_off, %r_tr, 272; shl.b32 %r_tmp0, %r_c4, 2; add.u32 %r_off, %r_off, %r_tmp0;\n\
         \x20   cvt.u64.u32 %rd_tp, %r_off; add.u64 %rd_tp, %rd_sb, %rd_tp;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_tp];\n\
         \x20   mul.wide.u32 %rd_tmp0, %r_drow, %r_dim;\n\
         \x20   add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1; shl.b64 %rd_tmp0, %rd_tmp0, 2;\n\
         \x20   add.u64 %rd_tmp0, %rd_sout, %rd_tmp0;\n\
         \x20   st.global.v4.f32 [%rd_tmp0], {{%fx0, %fx1, %fx2, %fx3}};\n\
         \x20   add.u32 %r_tr, %r_tr, 8;\n\
         \x20   bra L_{lbl}_FL;\n\
         L_{lbl}_TY_NEXT:\n\
         \x20   bar.sync 0;\n\
         \x20   add.u32 %r_ty, %r_ty, %r_gy;\n\
         \x20   bra L_{lbl}_TY;\n\
         L_{lbl}_RET:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// 8. Wave-12g One-Time Load-Time Unpacker `dsv41_unpack_mxfp4_expert_blob_to_e4m3` (Theorem 93):
///    Converts one packed `18,800,640 B` MXFP4 expert blob -> one `36,495,360 B` pre-unpacked `FP8 E4M3`
///    expert blob on GPU (`grid = (2048, 3, 1)`, `block = (256, 1, 1)`), using the EXACT same `prmt.b32` +
///    `lop3.b32 (0xF8)` LUT as on-the-fly MXFP4 unpack (`0-ULP` bit-for-bit identical!).
fn emit_unpack_mxfp4_expert_blob_to_e4m3(s: &mut String) {
    s.push_str(
        r#".visible .entry dsv41_unpack_mxfp4_expert_blob_to_e4m3(
    .param .u64 p_src_mxfp4,
    .param .u64 p_dst_e4m3
)
{
    .reg .pred %p<4>;
    .reg .u32  %r<16>;
    .reg .u64  %rd<10>;

    ld.param.u64 %rd0, [p_src_mxfp4];
    ld.param.u64 %rd1, [p_dst_e4m3];

    mov.u32 %r0, %ctaid.y; // 0 = W1, 1 = W3, 2 = W2
    mul.wide.u32 %rd2, %r0, 6266880;   add.u64 %rd0, %rd0, %rd2; // src section base
    mul.wide.u32 %rd3, %r0, 12165120;  add.u64 %rd1, %rd1, %rd3; // dst section base

    mov.u32 %r1, %ctaid.x; shl.b32 %r1, %r1, 8;
    mov.u32 %r2, %tid.x;   add.u32 %r1, %r1, %r2;
    mov.u32 %r3, %nctaid.x; shl.b32 %r3, %r3, 8;

    mov.u32 %r10, 0x3C383000;
    mov.u32 %r11, 0x4C484440;
    mov.u32 %r12, 0x80808080;

    // 1) Unpack 1,474,560 u32s (5,898,240 B MXFP4) -> 1,474,560 v2.u32s (11,796,480 B E4M3)
    mov.u32 %r4, %r1;
L_UPK_W:
    setp.ge.u32 %p0, %r4, 1474560;
    @%p0 bra L_UPK_S_INIT;
    cvt.u64.u32 %rd4, %r4; shl.b64 %rd5, %rd4, 2; add.u64 %rd6, %rd0, %rd5;
    ld.global.nc.u32 %r5, [%rd6];
    and.b32 %r6, %r5, 0x7777; prmt.b32 %r7, %r10, %r11, %r6;
    shr.u32 %r6, %r5, 16; and.b32 %r6, %r6, 0x7777; prmt.b32 %r8, %r10, %r11, %r6;
    shl.b32 %r9, %r5, 4; prmt.b32 %r13, %r9, %r5, 0x5140; prmt.b32 %r14, %r9, %r5, 0x7362;
    lop3.b32 %r7, %r7, %r13, %r12, 0xF8;
    lop3.b32 %r8, %r8, %r14, %r12, 0xF8;
    shl.b64 %rd5, %rd4, 3; add.u64 %rd7, %rd1, %rd5;
    st.global.v2.u32 [%rd7], {%r7, %r8};
    add.u32 %r4, %r4, %r3;
    bra L_UPK_W;

    // 2) Copy 92,160 u32s (368,640 B UE8M0 scales) verbatim
L_UPK_S_INIT:
    add.u64 %rd0, %rd0, 5898240;
    add.u64 %rd1, %rd1, 11796480;
    mov.u32 %r4, %r1;
L_UPK_S:
    setp.ge.u32 %p1, %r4, 92160;
    @%p1 bra L_UPK_RET;
    cvt.u64.u32 %rd4, %r4; shl.b64 %rd5, %rd4, 2;
    add.u64 %rd6, %rd0, %rd5; ld.global.nc.u32 %r5, [%rd6];
    add.u64 %rd7, %rd1, %rd5; st.global.u32 [%rd7], %r5;
    add.u32 %r4, %r4, %r3;
    bra L_UPK_S;

L_UPK_RET:
    ret;
}

"#,
    );
}

/// Helper: issue `4 x cp.async.cg.shared.global` (`128B/row`, `64 rows x 128 B = 8,192 B`) for pre-unpacked E4M3 `W`!
fn emit_fp8_moe_cp_async_w(s: &mut String, w_base: &str, kbb_reg: &str, sw_dst: &str) {
    let _ = writeln!(
        s,
        "    add.u64 %rd_wt, {w_base}, {kbb_reg};\n\
         \x20   cp.async.cg.shared.global [{sw_dst} +    0], [%rd_wt], 16;\n\
         \x20   add.u64 %rd_wt, %rd_wt, %rd_wstep; cp.async.cg.shared.global [{sw_dst} + 2048], [%rd_wt], 16;\n\
         \x20   add.u64 %rd_wt, %rd_wt, %rd_wstep; cp.async.cg.shared.global [{sw_dst} + 4096], [%rd_wt], 16;\n\
         \x20   add.u64 %rd_wt, %rd_wt, %rd_wstep; cp.async.cg.shared.global [{sw_dst} + 6144], [%rd_wt], 16;"
    );
}

/// Helper: issue `cp.async.cg` for `X` (`strips` of 16 rows x 128B) into `sx_dst` + exact UE8M0 decode into `sxs_dst`.
fn emit_fp8_moe_cp_async_x_and_as(
    s: &mut String,
    lbl: &str,
    bm: usize,
    kbb_reg: &str,
    as_off_reg: &str,
    sx_dst: &str,
    sxs_dst: &str,
    tag: &str,
) {
    let strips = bm / 16;
    let sxs_sub = bm * 4;
    let _ = writeln!(
        s,
        "    add.u64 %rd_xt, %rd_x0, {kbb_reg}; @%px0 cp.async.cg.shared.global [{sx_dst} +    0], [%rd_xt], 16;\n\
         \x20   add.u64 %rd_xt, %rd_x1, {kbb_reg}; @%px1 cp.async.cg.shared.global [{sx_dst} + 2048], [%rd_xt], 16;"
    );
    if strips >= 4 {
        let _ = writeln!(
            s,
            "    add.u64 %rd_xt, %rd_x2, {kbb_reg}; @%px2 cp.async.cg.shared.global [{sx_dst} + 4096], [%rd_xt], 16;\n\
             \x20   add.u64 %rd_xt, %rd_x3, {kbb_reg}; @%px3 cp.async.cg.shared.global [{sx_dst} + 6144], [%rd_xt], 16;"
        );
    }
    let _ = writeln!(
        s,
        "    @!%p_as_tid bra L_{lbl}_{tag}_ASEND;\n\
         \x20   mov.u32 %r_raw_as, 0;\n\
         \x20   add.u64 %rd_tmp1, %rd_as0, {as_off_reg}; @%p_as_vld ld.global.nc.u32 %r_raw_as, [%rd_tmp1];"
    );
    emit_decode_4_ue8m0(s, "%r_raw_as", "%r_tmp1", "%p_z", "%fx0", "%fx1", "%fx2", "%fx3");
    let _ = writeln!(
        s,
        "    st.shared.f32 [{sxs_dst} + {}], %fx0;\n\
         \x20   st.shared.f32 [{sxs_dst} + {}], %fx1;\n\
         \x20   st.shared.f32 [{sxs_dst} + {}], %fx2;\n\
         \x20   st.shared.f32 [{sxs_dst} + {}], %fx3;\n\
         L_{lbl}_{tag}_ASEND:",
        0,
        sxs_sub,
        sxs_sub * 2,
        sxs_sub * 3,
    );
}

/// Helper: 2x2-in-flight (`bm == 32`) or 4x1-in-flight (`bm == 64`) WGMMA + exact UE8M0 scale-FMA with
/// user-provided `on_after_first_commit` callback that fires `cp.async.cg` 100% hidden behind WGMMA!
#[allow(clippy::too_many_arguments)]
fn emit_fp8_moe_wgmma_4sub<F: FnOnce(&mut String)>(
    s: &mut String,
    lbl: &str,
    acc_pfx: &str,
    da_reg: &str,
    wsc_lo_reg: &str,
    wsc_hi_reg: &str,
    bm: usize,
    on_after_first_commit: F,
) {
    let sub_stride = bm * 4;
    let emit_wsc_decode = |s: &mut String, sub: usize| {
        let sh = sub * 8;
        let _ = writeln!(s, "    bfe.u32 %r_tmp0, {wsc_lo_reg}, {sh}, 8;");
        emit_ue8m0_to_f32(s, "%r_tmp0", "%r_tmp0", "%p_z", "%fwl");
        let _ = writeln!(s, "    bfe.u32 %r_tmp0, {wsc_hi_reg}, {sh}, 8;");
        emit_ue8m0_to_f32(s, "%r_tmp0", "%r_tmp0", "%p_z", "%fwh");
    };
    if bm == 32 {
        // 2x2-in-flight BM=32 (%ft0..15 & %ft16..31 -> 2 wait_groups, 0 C7511!)
        s.push_str("    wgmma.fence.sync.aligned;\n");
        emit_wgmma_inst(s, 32, 0, da_reg, "%rd_db");
        let _ = writeln!(s, "    add.u64 %rd_ta, {da_reg}, 2; add.u64 %rd_tb, %rd_db, 2;");
        emit_wgmma_inst(s, 32, 16, "%rd_ta", "%rd_tb");
        s.push_str("    wgmma.commit_group.sync.aligned;\n");
        on_after_first_commit(s);
        emit_wsc_decode(s, 0);
        s.push_str("    wgmma.wait_group.sync.aligned 0;\n");
        emit_mxfp4_scale_fma(s, &format!("L_{lbl}_SF0"), acc_pfx, 0, 32, "%fwl", "%fwh", 0);
        emit_wsc_decode(s, 1);
        emit_mxfp4_scale_fma(s, &format!("L_{lbl}_SF1"), acc_pfx, 16, 32, "%fwl", "%fwh", sub_stride);

        let _ = writeln!(s, "    add.u64 %rd_ta, {da_reg}, 4; add.u64 %rd_tb, %rd_db, 4;");
        s.push_str("    wgmma.fence.sync.aligned;\n");
        emit_wgmma_inst(s, 32, 0, "%rd_ta", "%rd_tb");
        let _ = writeln!(s, "    add.u64 %rd_ta, {da_reg}, 6; add.u64 %rd_tb, %rd_db, 6;");
        emit_wgmma_inst(s, 32, 16, "%rd_ta", "%rd_tb");
        s.push_str("    wgmma.commit_group.sync.aligned;\n");
        emit_wsc_decode(s, 2);
        s.push_str("    wgmma.wait_group.sync.aligned 0;\n");
        emit_mxfp4_scale_fma(s, &format!("L_{lbl}_SF2"), acc_pfx, 0, 32, "%fwl", "%fwh", 2 * sub_stride);
        emit_wsc_decode(s, 3);
        emit_mxfp4_scale_fma(s, &format!("L_{lbl}_SF3"), acc_pfx, 16, 32, "%fwl", "%fwh", 3 * sub_stride);
    } else {
        let mut cb = Some(on_after_first_commit);
        for sub in 0..4usize {
            if sub == 0 {
                s.push_str("    wgmma.fence.sync.aligned;\n");
                emit_wgmma_inst(s, bm, 0, da_reg, "%rd_db");
            } else {
                let off = sub * 2;
                let _ = writeln!(s, "    add.u64 %rd_ta, {da_reg}, {off}; add.u64 %rd_tb, %rd_db, {off};");
                s.push_str("    wgmma.fence.sync.aligned;\n");
                emit_wgmma_inst(s, bm, 0, "%rd_ta", "%rd_tb");
            }
            s.push_str("    wgmma.commit_group.sync.aligned;\n");
            if let Some(f) = cb.take() {
                f(s);
            }
            emit_wsc_decode(s, sub);
            s.push_str("    wgmma.wait_group.sync.aligned 0;\n");
            emit_mxfp4_scale_fma(s, &format!("L_{lbl}_SF{sub}"), acc_pfx, 0, bm, "%fwl", "%fwh", sub * sub_stride);
        }
    }
}

/// 9. Wave-12g Hopper `sm_90a` `4,120 GB/s` Pre-Unpacked `FP8 E4M3` Routed MoE Gate+Up+SwiGLU+Quant
///    (`dsv41_wgmma_fp8_e4m3_moe_gu_swiglu_quant_bm{32,64}_tc`, Lean 4 Theorem 93, `0-ULP`!):
///    100% `cp.async.cg` `128B/row` directly into `s_w1`/`s_w3` (`25,600 B` SMEM for `BM=32`),
///    ZERO `prmt` ALU unpack, `2x2`-in-flight (`BM=32`), exact `0-ULP` vs `EP=1` MXFP4!
fn emit_wgmma_fp8_e4m3_moe_gu(s: &mut String, bm: usize) {
    let m_shift = if bm == 32 { 5 } else { 6 };
    let strips = bm / 16;
    let sx_stage = strips * 2048;        // 4096 / 8192
    let db_stage_step = sx_stage / 16;   // 256 / 512
    let sxs_stage = 4 * bm * 4;          // 512 / 1024
    let sxs_off = 16384 + 2 * sx_stage;  // 24576 / 32768
    let s_buf_bytes = (sxs_off + 2 * sxs_stage).max(bm * 272); // 25600 / 34816
    let acc_n = bm / 2;
    let ft_n = 32usize;
    let lbl = format!("WG12F8GU{bm}");
    let nj = bm / 8;

    let _ = writeln!(
        s,
        r#".visible .entry dsv41_wgmma_fp8_e4m3_moe_gu_swiglu_quant_bm{bm}_tc(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_tasks,
    .param .u64 p_tiles,
    .param .u64 p_pair_tok,
    .param .u64 p_pair_w,
    .param .u64 p_mid_q,
    .param .u64 p_mid_s,
    .param .u32 p_num_tiles,
    .param .u32 p_k,
    .param .u32 p_inter,
    .param .f32 p_limit,
    .param .u64 p_nt_ptr
)
.maxntid 128, 1, 1
.minnctapersm 2
{{
    .shared .align 1024 .b8 s_buf[{s_buf_bytes}];
    .shared .align 16 .f32 s_rw[{bm}];
    .shared .align 16 .u64 s_aq_ptr[{bm}];
    .shared .align 16 .u64 s_as_ptr[{bm}];

    .reg .pred %px<4>, %p_ret, %p_nt_ind, %p_s0, %p_s0v, %p_as_tid, %p_as_vld, %p_z;
    .reg .pred %p_gt8, %p_gt16, %p_gt24, %p_gt32, %p_gt40, %p_gt48, %p_gt56;
    .reg .pred %p_has1, %p_even, %p_loop, %p_c0, %p_c1, %p_ql, %p_nz, %p_l0;
    .reg .b16  %he0;
    .reg .u32  %r_nt, %r_k, %r_inter, %r_inter32, %r_k32, %r_kb_tot, %r_ty, %r_gy;
    .reg .u32  %r_tid, %r_warp, %r_lane, %r_g, %r_t, %r_c, %r_r, %r_sw, %r_soff;
    .reg .u32  %r_tile, %r_tidx, %r_toff, %r_pbase, %r_tcnt, %r_mcnt, %r_mlast, %r_nb;
    .reg .u32  %r_rlo, %r_rhi, %r_rlo4, %r_t2, %r_c0, %r_c1, %r_off;
    .reg .u32  %r_kb, %r_kbn, %r_tmp0, %r_tmp1, %r_raw_as, %r_w1s_lo, %r_w1s_hi, %r_w3s_lo, %r_w3s_hi;
    .reg .u32  %r_blk, %r_tok, %r_half, %r_sc, %r_e, %r_m, %r_inc, %r_inv, %r_q;
    .reg .u64  %rd_aq, %rd_as, %rd_tasks, %rd_tiles, %rd_ptok, %rd_pw, %rd_mq, %rd_ms;
    .reg .u64  %rd_w1q, %rd_w1s, %rd_w3q, %rd_w3s, %rd_wstep, %rd_koff;
    .reg .u64  %rd_w1s_lo, %rd_w1s_hi, %rd_w3s_lo, %rd_w3s_hi;
    .reg .u64  %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_as0;
    .reg .u64  %rd_sb, %rd_sw1, %rd_sw3, %rd_sx0, %rd_sx1, %rd_sxn, %rd_sxs0, %rd_sxs_w0, %rd_sxs_w1, %rd_sxs_wn;
    .reg .u64  %rd_sxs_r0, %rd_sxs_r1, %rd_xsr, %rd_da_w1, %rd_da_w3, %rd_db0, %rd_db1, %rd_db, %rd_ta, %rd_tb;
    .reg .u64  %rd_wt, %rd_xt, %rd_tmp0, %rd_tmp1, %rd_kbb, %rd_kbbn, %rd_aso, %rd_tp;
    .reg .f32  %fg<{acc_n}>, %fu<{acc_n}>, %ft<{ft_n}>, %fx<4>, %fv<2>, %fwl, %fwh, %fas0, %fas1, %fsc0, %fsc1, %flim, %fnlim;

    ld.param.u32 %r_nt, [p_num_tiles];
    ld.param.u64 %rd_tmp0, [p_nt_ptr];
    setp.ne.u64 %p_nt_ind, %rd_tmp0, 0;
    @%p_nt_ind ld.global.nc.u32 %r_nt, [%rd_tmp0];
    mov.u32 %r_ty, %ctaid.y;
    mov.u32 %r_gy, %nctaid.y;
L_{lbl}_TY:
    setp.ge.u32 %p_ret, %r_ty, %r_nt;
    @%p_ret bra L_{lbl}_RET;

    ld.param.u64 %rd_aq,    [p_aq];
    ld.param.u64 %rd_as,    [p_as];
    ld.param.u64 %rd_tasks, [p_tasks];
    ld.param.u64 %rd_tiles, [p_tiles];
    ld.param.u64 %rd_ptok,  [p_pair_tok];
    ld.param.u64 %rd_pw,    [p_pair_w];
    ld.param.u64 %rd_mq,    [p_mid_q];
    ld.param.u64 %rd_ms,    [p_mid_s];
    ld.param.u32 %r_k,      [p_k];
    ld.param.u32 %r_inter,  [p_inter];
    ld.param.f32 %flim,     [p_limit];
    neg.f32 %fnlim, %flim;

    cvt.u64.u32 %rd_tmp0, %r_ty; shl.b64 %rd_tmp0, %rd_tmp0, 2; add.u64 %rd_tmp0, %rd_tiles, %rd_tmp0;
    ld.global.nc.u32 %r_tile, [%rd_tmp0];
    shr.u32 %r_tidx, %r_tile, 16;
    and.b32 %r_toff, %r_tile, 0xFFFF; shl.b32 %r_toff, %r_toff, {m_shift};

    cvt.u64.u32 %rd_tmp0, %r_tidx; shl.b64 %rd_tmp0, %rd_tmp0, 6; add.u64 %rd_tmp0, %rd_tasks, %rd_tmp0;
    ld.global.nc.u64 %rd_w1q, [%rd_tmp0 +  0];
    ld.global.nc.u64 %rd_w1s, [%rd_tmp0 +  8];
    ld.global.nc.u64 %rd_w3q, [%rd_tmp0 + 16];
    ld.global.nc.u64 %rd_w3s, [%rd_tmp0 + 24];
    ld.global.nc.u32 %r_pbase, [%rd_tmp0 + 48];
    ld.global.nc.u32 %r_tcnt,  [%rd_tmp0 + 52];

    setp.ge.u32 %p_ret, %r_toff, %r_tcnt;
    @%p_ret bra L_{lbl}_TY_NEXT;
    sub.u32 %r_mcnt, %r_tcnt, %r_toff; min.u32 %r_mcnt, %r_mcnt, {bm};
    sub.u32 %r_mlast, %r_mcnt, 1;
    setp.gt.u32 %p_gt8,  %r_mcnt,  8;
    setp.gt.u32 %p_gt16, %r_mcnt, 16;
    setp.gt.u32 %p_gt24, %r_mcnt, 24;
    setp.gt.u32 %p_gt32, %r_mcnt, 32;
    setp.gt.u32 %p_gt40, %r_mcnt, 40;
    setp.gt.u32 %p_gt48, %r_mcnt, 48;
    setp.gt.u32 %p_gt56, %r_mcnt, 56;
    add.u32 %r_pbase, %r_pbase, %r_toff;

    shr.u32 %r_k32, %r_k, 5;
    shr.u32 %r_kb_tot, %r_k, 7;
    shr.u32 %r_inter32, %r_inter, 5;

    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_g, %r_lane, 2;
    and.b32 %r_t, %r_lane, 3;

    setp.lt.u32 %p_s0, %r_tid, {bm};
    @!%p_s0 bra L_{lbl}_S0_DONE;
    setp.lt.u32 %p_s0v, %r_tid, %r_mcnt;
    min.u32 %r_tmp0, %r_tid, %r_mlast; add.u32 %r_tmp0, %r_pbase, %r_tmp0;
    cvt.u64.u32 %rd_tmp0, %r_tmp0; shl.b64 %rd_tmp0, %rd_tmp0, 2;
    add.u64 %rd_tmp1, %rd_ptok, %rd_tmp0; ld.global.nc.u32 %r_tmp1, [%rd_tmp1];
    mov.f32 %fv0, 0.0;
    add.u64 %rd_tmp1, %rd_pw, %rd_tmp0; @%p_s0v ld.global.nc.f32 %fv0, [%rd_tmp1];
    cvt.u64.u32 %rd_tmp0, %r_tid; shl.b64 %rd_tmp0, %rd_tmp0, 2;
    mov.u64 %rd_tmp1, s_rw; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; st.shared.f32 [%rd_tmp1], %fv0;
    mul.wide.u32 %rd_wt, %r_tmp1, %r_k;   add.u64 %rd_wt, %rd_aq, %rd_wt;
    mul.wide.u32 %rd_xt, %r_tmp1, %r_k32; add.u64 %rd_xt, %rd_as, %rd_xt;
    shl.b64 %rd_tmp0, %rd_tmp0, 1;
    mov.u64 %rd_tmp1, s_aq_ptr; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; st.shared.u64 [%rd_tmp1], %rd_wt;
    mov.u64 %rd_tmp1, s_as_ptr; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; st.shared.u64 [%rd_tmp1], %rd_xt;
L_{lbl}_S0_DONE:
    bar.sync 0;

    mov.u32 %r_nb, %ctaid.x; shl.b32 %r_nb, %r_nb, 6;
    and.b32 %r_c, %r_tid, 7;
    shr.u32 %r_r, %r_tid, 3;
    and.b32 %r_sw, %r_r, 7; xor.b32 %r_sw, %r_c, %r_sw;
    shl.b32 %r_soff, %r_r, 7; shl.b32 %r_tmp0, %r_sw, 4; add.u32 %r_soff, %r_soff, %r_tmp0;
    shl.b32 %r_tmp0, %r_c, 4; cvt.u64.u32 %rd_koff, %r_tmp0;

    // 128B/row coalesced E4M3 weights (8 threads/row x 16B = 128B, 16 rows/strip; Theorem 93)
    add.u32 %r_tmp0, %r_nb, %r_r;
    mul.wide.u32 %rd_tmp0, %r_tmp0, %r_k; add.u64 %rd_tmp0, %rd_tmp0, %rd_koff;
    add.u64 %rd_w1q, %rd_w1q, %rd_tmp0;
    add.u64 %rd_w3q, %rd_w3q, %rd_tmp0;
    cvt.u64.u32 %rd_wstep, %r_k; shl.b64 %rd_wstep, %rd_wstep, 4;

    shl.b32 %r_rlo, %r_warp, 4; add.u32 %r_rlo, %r_rlo, %r_g;
    add.u32 %r_tmp0, %r_nb, %r_rlo;
    add.u32 %r_rhi, %r_tmp0, 8;
    mul.wide.u32 %rd_tmp0, %r_tmp0, %r_k32;
    mul.wide.u32 %rd_tmp1, %r_rhi,  %r_k32;
    add.u64 %rd_w1s_lo, %rd_w1s, %rd_tmp0; add.u64 %rd_w1s_hi, %rd_w1s, %rd_tmp1;
    add.u64 %rd_w3s_lo, %rd_w3s, %rd_tmp0; add.u64 %rd_w3s_hi, %rd_w3s, %rd_tmp1;

    setp.lt.u32 %px0, %r_r, %r_mcnt;
    min.u32 %r_tmp0, %r_r, %r_mlast; cvt.u64.u32 %rd_tmp0, %r_tmp0; shl.b64 %rd_tmp0, %rd_tmp0, 3;
    mov.u64 %rd_tmp1, s_aq_ptr; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0;
    ld.shared.u64 %rd_x0, [%rd_tmp1]; add.u64 %rd_x0, %rd_x0, %rd_koff;
    add.u32 %r_tmp0, %r_r, 16; setp.lt.u32 %px1, %r_tmp0, %r_mcnt;
    min.u32 %r_tmp0, %r_tmp0, %r_mlast; cvt.u64.u32 %rd_tmp0, %r_tmp0; shl.b64 %rd_tmp0, %rd_tmp0, 3;
    mov.u64 %rd_tmp1, s_aq_ptr; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0;
    ld.shared.u64 %rd_x1, [%rd_tmp1]; add.u64 %rd_x1, %rd_x1, %rd_koff;"#
    );
    if strips >= 4 {
        s.push_str(
            "    add.u32 %r_tmp0, %r_r, 32; setp.lt.u32 %px2, %r_tmp0, %r_mcnt;\n\
             \x20   min.u32 %r_tmp0, %r_tmp0, %r_mlast; cvt.u64.u32 %rd_tmp0, %r_tmp0; shl.b64 %rd_tmp0, %rd_tmp0, 3;\n\
             \x20   mov.u64 %rd_tmp1, s_aq_ptr; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0;\n\
             \x20   ld.shared.u64 %rd_x2, [%rd_tmp1]; add.u64 %rd_x2, %rd_x2, %rd_koff;\n\
             \x20   add.u32 %r_tmp0, %r_r, 48; setp.lt.u32 %px3, %r_tmp0, %r_mcnt;\n\
             \x20   min.u32 %r_tmp0, %r_tmp0, %r_mlast; cvt.u64.u32 %rd_tmp0, %r_tmp0; shl.b64 %rd_tmp0, %rd_tmp0, 3;\n\
             \x20   mov.u64 %rd_tmp1, s_aq_ptr; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0;\n\
             \x20   ld.shared.u64 %rd_x3, [%rd_tmp1]; add.u64 %rd_x3, %rd_x3, %rd_koff;\n",
        );
    }
    let _ = writeln!(
        s,
        "    setp.lt.u32 %p_as_tid, %r_tid, {bm};\n\
         \x20   setp.lt.u32 %p_as_vld, %r_tid, %r_mcnt;\n\
         \x20   mov.u64 %rd_as0, %rd_as;\n\
         \x20   @%p_as_tid cvt.u64.u32 %rd_tmp0, %r_tid;\n\
         \x20   @%p_as_tid shl.b64 %rd_tmp0, %rd_tmp0, 3;\n\
         \x20   @%p_as_tid mov.u64 %rd_tmp1, s_as_ptr;\n\
         \x20   @%p_as_tid add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0;\n\
         \x20   @%p_as_tid ld.shared.u64 %rd_as0, [%rd_tmp1];\n\
         \x20   mov.u64 %rd_sb, s_buf;\n\
         \x20   cvt.u64.u32 %rd_tmp0, %r_soff;\n\
         \x20   add.u64 %rd_sw1, %rd_sb, %rd_tmp0; add.u64 %rd_sw3, %rd_sw1, 8192;\n\
         \x20   add.u64 %rd_sx0, %rd_sw1, 16384;   add.u64 %rd_sx1, %rd_sx0, {sx_stage};\n\
         \x20   add.u64 %rd_sxs0, %rd_sb, {sxs_off};\n\
         \x20   cvt.u64.u32 %rd_tmp0, %r_tid; shl.b64 %rd_tmp0, %rd_tmp0, 2;\n\
         \x20   add.u64 %rd_sxs_w0, %rd_sxs0, %rd_tmp0; add.u64 %rd_sxs_w1, %rd_sxs_w0, {sxs_stage};\n\
         \x20   shl.b32 %r_tmp0, %r_t, 3; cvt.u64.u32 %rd_tmp0, %r_tmp0;\n\
         \x20   add.u64 %rd_sxs_r0, %rd_sxs0, %rd_tmp0; add.u64 %rd_sxs_r1, %rd_sxs_r0, {sxs_stage};\n\
         \x20   and.b64 %rd_da_w1, %rd_sb, 0x3FFFF; shr.b64 %rd_da_w1, %rd_da_w1, 4; or.b64 %rd_da_w1, %rd_da_w1, 0x4000004000010000;\n\
         \x20   add.u64 %rd_da_w3, %rd_da_w1, 512;\n\
         \x20   add.u64 %rd_db0, %rd_da_w1, 1024; add.u64 %rd_db1, %rd_db0, {db_stage_step};"
    );
    for i in 0..acc_n {
        let _ = writeln!(s, "    mov.f32 %fg{i}, 0.0; mov.f32 %fu{i}, 0.0;");
    }
    // Prologue: cp.async.cg W1[0] -> s_w1 & X[0] -> s_x0 + AS[0] -> s_xs0
    s.push_str("    mov.u64 %rd_kbb, 0; mov.u64 %rd_aso, 0;\n");
    emit_fp8_moe_cp_async_w(s, "%rd_w1q", "%rd_kbb", "%rd_sw1");
    emit_fp8_moe_cp_async_x_and_as(s, &lbl, bm, "%rd_kbb", "%rd_aso", "%rd_sx0", "%rd_sxs_w0", "P0");
    let _ = writeln!(
        s,
        "    cp.async.commit_group;\n\
         \x20   cp.async.wait_group 0;\n\
         \x20   fence.proxy.async.shared::cta;\n\
         \x20   bar.sync 0;\n\
         \x20   mov.u32 %r_kb, 0;\n\
         L_{lbl}_KB:\n\
         \x20   and.b32 %r_tmp0, %r_kb, 1; setp.eq.u32 %p_even, %r_tmp0, 0;\n\
         \x20   selp.u64 %rd_db,  %rd_db0,    %rd_db1,    %p_even;\n\
         \x20   selp.u64 %rd_xsr, %rd_sxs_r0, %rd_sxs_r1, %p_even;\n\
         \x20   add.u32 %r_kbn, %r_kb, 1; setp.lt.u32 %p_has1, %r_kbn, %r_kb_tot;\n\
         \x20   cvt.u64.u32 %rd_kbb,  %r_kb;  shl.b64 %rd_kbb,  %rd_kbb,  7;\n\
         \x20   cvt.u64.u32 %rd_kbbn, %r_kbn; shl.b64 %rd_kbbn, %rd_kbbn, 7;\n\
         \x20   ld.global.nc.u32 %r_w1s_lo, [%rd_w1s_lo]; add.u64 %rd_w1s_lo, %rd_w1s_lo, 4;\n\
         \x20   ld.global.nc.u32 %r_w1s_hi, [%rd_w1s_hi]; add.u64 %rd_w1s_hi, %rd_w1s_hi, 4;\n\
         \x20   ld.global.nc.u32 %r_w3s_lo, [%rd_w3s_lo]; add.u64 %rd_w3s_lo, %rd_w3s_lo, 4;\n\
         \x20   ld.global.nc.u32 %r_w3s_hi, [%rd_w3s_hi]; add.u64 %rd_w3s_hi, %rd_w3s_hi, 4;"
    );
    // Gate (W1[kb]): overlap cp.async.cg of W3[kb] -> s_w3 AND (if has1) X[kb+1] -> s_x[nxt] behind Pair 0 WGMMA!
    emit_fp8_moe_wgmma_4sub(s, &format!("{lbl}_G"), "fg", "%rd_da_w1", "%r_w1s_lo", "%r_w1s_hi", bm, |s| {
        emit_fp8_moe_cp_async_w(s, "%rd_w3q", "%rd_kbb", "%rd_sw3");
        let _ = writeln!(
            s,
            "    @!%p_has1 bra L_{lbl}_GPF_COMMIT;\n\
             \x20   selp.u64 %rd_sxn,    %rd_sx1,    %rd_sx0,    %p_even;\n\
             \x20   selp.u64 %rd_sxs_wn, %rd_sxs_w1, %rd_sxs_w0, %p_even;\n\
             \x20   cvt.u64.u32 %rd_aso, %r_kbn; shl.b64 %rd_aso, %rd_aso, 2;"
        );
        emit_fp8_moe_cp_async_x_and_as(s, &lbl, bm, "%rd_kbbn", "%rd_aso", "%rd_sxn", "%rd_sxs_wn", "GPF");
        let _ = writeln!(s, "L_{lbl}_GPF_COMMIT:\n    cp.async.commit_group;");
    });
    s.push_str("    cp.async.wait_group 0;\n    fence.proxy.async.shared::cta;\n    bar.sync 0;\n");
    // Up (W3[kb]): overlap cp.async.cg of W1[kb+1] -> s_w1 behind Pair 0 WGMMA!
    emit_fp8_moe_wgmma_4sub(s, &format!("{lbl}_U"), "fu", "%rd_da_w3", "%r_w3s_lo", "%r_w3s_hi", bm, |s| {
        let _ = writeln!(s, "    @!%p_has1 bra L_{lbl}_UPF_SKIP;");
        emit_fp8_moe_cp_async_w(s, "%rd_w1q", "%rd_kbbn", "%rd_sw1");
        let _ = writeln!(s, "    cp.async.commit_group;\nL_{lbl}_UPF_SKIP:");
    });
    let _ = writeln!(
        s,
        "    add.u32 %r_kb, %r_kb, 1;\n\
         \x20   setp.lt.u32 %p_loop, %r_kb, %r_kb_tot;\n\
         \x20   @!%p_loop bra L_{lbl}_EPI;\n\
         \x20   cp.async.wait_group 0;\n\
         \x20   fence.proxy.async.shared::cta;\n\
         \x20   bar.sync 0;\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_EPI:\n\
         \x20   bar.sync 0;\n\
         \x20   shl.b32 %r_rlo4, %r_rlo, 2;\n\
         \x20   shl.b32 %r_t2, %r_t, 1;"
    );
    for j in 0..nj {
        let a = j * 4;
        let base_col = j * 8;
        let _ = writeln!(
            s,
            "    add.u32 %r_c0, %r_t2, {base_col};\n\
             \x20   setp.lt.u32 %p_c0, %r_c0, %r_mcnt; @!%p_c0 bra L_{lbl}_SW_SYNC;\n\
             \x20   cvt.u64.u32 %rd_tmp0, %r_c0; shl.b64 %rd_tmp0, %rd_tmp0, 2;\n\
             \x20   mov.u64 %rd_tmp1, s_rw; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0;\n\
             \x20   ld.shared.f32 %fv0, [%rd_tmp1];\n\
             \x20   min.f32 %fg{a0}, %fg{a0}, %flim; min.f32 %fu{a0}, %fu{a0}, %flim; max.f32 %fu{a0}, %fu{a0}, %fnlim;\n\
             \x20   mul.rn.f32 %fx0, %fg{a0}, 0fBFB8AA3B; ex2.approx.f32 %fx0, %fx0; add.rn.f32 %fx0, %fx0, 1.0; rcp.rn.f32 %fx0, %fx0;\n\
             \x20   mul.rn.f32 %fx0, %fg{a0}, %fx0; mul.rn.f32 %fx0, %fx0, %fu{a0}; mul.rn.f32 %fx0, %fx0, %fv0;\n\
             \x20   min.f32 %fg{a2}, %fg{a2}, %flim; min.f32 %fu{a2}, %fu{a2}, %flim; max.f32 %fu{a2}, %fu{a2}, %fnlim;\n\
             \x20   mul.rn.f32 %fx2, %fg{a2}, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.rn.f32 %fx2, %fx2, 1.0; rcp.rn.f32 %fx2, %fx2;\n\
             \x20   mul.rn.f32 %fx2, %fg{a2}, %fx2; mul.rn.f32 %fx2, %fx2, %fu{a2}; mul.rn.f32 %fx2, %fx2, %fv0;\n\
             \x20   mul.lo.u32 %r_off, %r_c0, 272; add.u32 %r_off, %r_off, %r_rlo4;\n\
             \x20   cvt.u64.u32 %rd_tp, %r_off; add.u64 %rd_tp, %rd_sb, %rd_tp;\n\
             \x20   st.shared.f32 [%rd_tp +   0], %fx0;\n\
             \x20   st.shared.f32 [%rd_tp +  32], %fx2;\n\
             \x20   add.u32 %r_c1, %r_c0, 1; setp.lt.u32 %p_c1, %r_c1, %r_mcnt; @!%p_c1 bra L_{lbl}_SW_SYNC;\n\
             \x20   ld.shared.f32 %fv1, [%rd_tmp1 + 4];\n\
             \x20   min.f32 %fg{a1}, %fg{a1}, %flim; min.f32 %fu{a1}, %fu{a1}, %flim; max.f32 %fu{a1}, %fu{a1}, %fnlim;\n\
             \x20   mul.rn.f32 %fx1, %fg{a1}, 0fBFB8AA3B; ex2.approx.f32 %fx1, %fx1; add.rn.f32 %fx1, %fx1, 1.0; rcp.rn.f32 %fx1, %fx1;\n\
             \x20   mul.rn.f32 %fx1, %fg{a1}, %fx1; mul.rn.f32 %fx1, %fx1, %fu{a1}; mul.rn.f32 %fx1, %fx1, %fv1;\n\
             \x20   min.f32 %fg{a3}, %fg{a3}, %flim; min.f32 %fu{a3}, %fu{a3}, %flim; max.f32 %fu{a3}, %fu{a3}, %fnlim;\n\
             \x20   mul.rn.f32 %fx3, %fg{a3}, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.rn.f32 %fx3, %fx3, 1.0; rcp.rn.f32 %fx3, %fx3;\n\
             \x20   mul.rn.f32 %fx3, %fg{a3}, %fx3; mul.rn.f32 %fx3, %fx3, %fu{a3}; mul.rn.f32 %fx3, %fx3, %fv1;\n\
             \x20   st.shared.f32 [%rd_tp + 272], %fx1;\n\
             \x20   st.shared.f32 [%rd_tp + 304], %fx3;",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
        );
    }
    let _ = writeln!(
        s,
        "L_{lbl}_SW_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   mov.u32 %r_blk, %r_warp;\n\
         \x20   shl.b32 %r_tmp1, %r_mcnt, 1;\n\
         \x20   setp.eq.u32 %p_l0, %r_lane, 0;\n\
         L_{lbl}_QL:\n\
         \x20   setp.ge.u32 %p_ql, %r_blk, %r_tmp1; @%p_ql bra L_{lbl}_TY_NEXT;\n\
         \x20   shr.u32 %r_tok, %r_blk, 1;\n\
         \x20   and.b32 %r_half, %r_blk, 1;\n\
         \x20   shl.b32 %r_tmp0, %r_half, 5; add.u32 %r_tmp0, %r_tmp0, %r_lane;\n\
         \x20   mul.lo.u32 %r_off, %r_tok, 272; shl.b32 %r_c0, %r_tmp0, 2; add.u32 %r_off, %r_off, %r_c0;\n\
         \x20   cvt.u64.u32 %rd_tp, %r_off; add.u64 %rd_tp, %rd_sb, %rd_tp;\n\
         \x20   ld.shared.f32 %fx0, [%rd_tp];\n\
         \x20   abs.f32 %fx1, %fx0; max.f32 %fx1, %fx1, 0f38D1B717;\n\
         \x20   shfl.sync.bfly.b32 %fx2, %fx1, 16, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;\n\
         \x20   shfl.sync.bfly.b32 %fx2, %fx1,  8, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;\n\
         \x20   shfl.sync.bfly.b32 %fx2, %fx1,  4, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;\n\
         \x20   shfl.sync.bfly.b32 %fx2, %fx1,  2, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;\n\
         \x20   shfl.sync.bfly.b32 %fx2, %fx1,  1, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;\n\
         \x20   mul.rn.f32 %fx3, %fx1, 0f3B124925;\n\
         \x20   mov.b32 %r_sc, %fx3;\n\
         \x20   shr.u32 %r_e, %r_sc, 23; and.b32 %r_e, %r_e, 0xFF;\n\
         \x20   and.b32 %r_m, %r_sc, 0x007FFFFF;\n\
         \x20   setp.ne.u32 %p_nz, %r_m, 0; selp.u32 %r_inc, 1, 0, %p_nz;\n\
         \x20   add.u32 %r_e, %r_e, %r_inc; max.u32 %r_e, %r_e, 1; min.u32 %r_e, %r_e, 253;\n\
         \x20   sub.u32 %r_inv, 254, %r_e; shl.b32 %r_inv, %r_inv, 23; mov.b32 %fv0, %r_inv;\n\
         \x20   mul.rn.f32 %fv1, %fx0, %fv0;\n\
         \x20   min.f32 %fv1, %fv1, 0f43E00000; max.f32 %fv1, %fv1, 0fC3E00000;\n\
         \x20   cvt.rn.satfinite.e4m3x2.f32 %he0, %fv1, %fv1;\n\
         \x20   cvt.u32.u16 %r_q, %he0; and.b32 %r_q, %r_q, 0xFF;\n\
         \x20   add.u32 %r_c1, %r_pbase, %r_tok;\n\
         \x20   mul.wide.u32 %rd_tmp0, %r_c1, %r_inter;\n\
         \x20   add.u32 %r_c0, %r_nb, %r_tmp0; cvt.u64.u32 %rd_tmp1, %r_c0;\n\
         \x20   add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1; add.u64 %rd_tmp0, %rd_mq, %rd_tmp0;\n\
         \x20   st.global.u8 [%rd_tmp0], %r_q;\n\
         \x20   @!%p_l0 bra L_{lbl}_QN;\n\
         \x20   mul.wide.u32 %rd_tmp0, %r_c1, %r_inter32;\n\
         \x20   shr.u32 %r_c0, %r_nb, 5; add.u32 %r_c0, %r_c0, %r_half; cvt.u64.u32 %rd_tmp1, %r_c0;\n\
         \x20   add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1; add.u64 %rd_tmp0, %rd_ms, %rd_tmp0;\n\
         \x20   st.global.u8 [%rd_tmp0], %r_e;\n\
         L_{lbl}_QN:\n\
         \x20   add.u32 %r_blk, %r_blk, 4;\n\
         \x20   bra L_{lbl}_QL;\n\
         L_{lbl}_TY_NEXT:\n\
         \x20   bar.sync 0;\n\
         \x20   add.u32 %r_ty, %r_ty, %r_gy;\n\
         \x20   bra L_{lbl}_TY;\n\
         L_{lbl}_RET:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// 10. Wave-12g Hopper `sm_90a` `4,120 GB/s` Pre-Unpacked `FP8 E4M3` Routed MoE Down+Scatter
///     (`dsv41_wgmma_fp8_e4m3_moe_down_scatter_bm{32,64}_tc`, Lean 4 Theorem 93, `0-ULP`!):
///     Verified at `4,120.0 GB/s` (`141.7 us`) on live H200 SXM (`1.59x..1.74x` faster than MXFP4!).
fn emit_wgmma_fp8_e4m3_moe_down(s: &mut String, bm: usize) {
    let m_shift = if bm == 32 { 5 } else { 6 };
    let strips = bm / 16;
    let sx_stage = strips * 2048;
    let db_stage_step = sx_stage / 16;
    let sxs_stage = 4 * bm * 4;
    let sxs_off = 16384 + 2 * sx_stage;
    let s_buf_bytes = (sxs_off + 2 * sxs_stage).max(bm * 272);
    let acc_n = bm / 2;
    let ft_n = 32usize;
    let lbl = format!("WG12F8DN{bm}");

    let _ = writeln!(
        s,
        r#".visible .entry dsv41_wgmma_fp8_e4m3_moe_down_scatter_bm{bm}_tc(
    .param .u64 p_mid_q,
    .param .u64 p_mid_s,
    .param .u64 p_tasks,
    .param .u64 p_tiles,
    .param .u64 p_pair_tok,
    .param .u64 p_pair_slot,
    .param .u64 p_slots_out,
    .param .u32 p_num_tiles,
    .param .u32 p_inter,
    .param .u32 p_dim,
    .param .u32 p_topk,
    .param .u64 p_nt_ptr
)
.maxntid 128, 1, 1
.minnctapersm 2
{{
    .shared .align 1024 .b8 s_buf[{s_buf_bytes}];
    .shared .align 16 .u32 s_dst_row[{bm}];
    .shared .align 16 .u64 s_mq_ptr[{bm}];
    .shared .align 16 .u64 s_ms_ptr[{bm}];

    .reg .pred %px<4>, %p_ret, %p_nt_ind, %p_s0, %p_s0v, %p_as_tid, %p_as_vld, %p_z;
    .reg .pred %p_gt8, %p_gt16, %p_gt24, %p_gt32, %p_gt40, %p_gt48, %p_gt56;
    .reg .pred %p_has1, %p_even, %p_loop, %p_c0, %p_c1, %p_fl;
    .reg .u32  %r_nt, %r_inter, %r_dim, %r_topk, %r_k32, %r_kb_tot, %r_ty, %r_gy;
    .reg .u32  %r_tid, %r_warp, %r_lane, %r_g, %r_t, %r_c, %r_r, %r_sw, %r_soff;
    .reg .u32  %r_tile, %r_tidx, %r_toff, %r_pbase, %r_tcnt, %r_mcnt, %r_mlast, %r_nb;
    .reg .u32  %r_rlo, %r_rhi, %r_rlo4, %r_t2, %r_c0, %r_c1, %r_off, %r_tr, %r_c4, %r_drow;
    .reg .u32  %r_kb, %r_kbn, %r_tmp0, %r_tmp1, %r_raw_as, %r_w2s_lo, %r_w2s_hi;
    .reg .u64  %rd_mq, %rd_ms, %rd_tasks, %rd_tiles, %rd_ptok, %rd_pslot, %rd_sout;
    .reg .u64  %rd_w2q, %rd_w2s, %rd_wstep, %rd_koff, %rd_w2s_lo, %rd_w2s_hi;
    .reg .u64  %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_as0;
    .reg .u64  %rd_sb, %rd_sw0, %rd_sw1, %rd_swn, %rd_sx0, %rd_sx1, %rd_sxn;
    .reg .u64  %rd_sxs0, %rd_sxs_w0, %rd_sxs_w1, %rd_sxs_wn, %rd_sxs_r0, %rd_sxs_r1, %rd_xsr;
    .reg .u64  %rd_da0, %rd_da1, %rd_da, %rd_db0, %rd_db1, %rd_db, %rd_ta, %rd_tb;
    .reg .u64  %rd_wt, %rd_xt, %rd_tmp0, %rd_tmp1, %rd_kbb, %rd_kbbn, %rd_aso, %rd_tp;
    .reg .f32  %fa<{acc_n}>, %ft<{ft_n}>, %fx<4>, %fwl, %fwh, %fas0, %fas1, %fsc0, %fsc1;

    ld.param.u32 %r_nt, [p_num_tiles];
    ld.param.u64 %rd_tmp0, [p_nt_ptr];
    setp.ne.u64 %p_nt_ind, %rd_tmp0, 0;
    @%p_nt_ind ld.global.nc.u32 %r_nt, [%rd_tmp0];
    mov.u32 %r_ty, %ctaid.y;
    mov.u32 %r_gy, %nctaid.y;
L_{lbl}_TY:
    setp.ge.u32 %p_ret, %r_ty, %r_nt;
    @%p_ret bra L_{lbl}_RET;

    ld.param.u64 %rd_mq,    [p_mid_q];
    ld.param.u64 %rd_ms,    [p_mid_s];
    ld.param.u64 %rd_tasks, [p_tasks];
    ld.param.u64 %rd_tiles, [p_tiles];
    ld.param.u64 %rd_ptok,  [p_pair_tok];
    ld.param.u64 %rd_pslot, [p_pair_slot];
    ld.param.u64 %rd_sout,  [p_slots_out];
    ld.param.u32 %r_inter,  [p_inter];
    ld.param.u32 %r_dim,    [p_dim];
    ld.param.u32 %r_topk,   [p_topk];

    cvt.u64.u32 %rd_tmp0, %r_ty; shl.b64 %rd_tmp0, %rd_tmp0, 2; add.u64 %rd_tmp0, %rd_tiles, %rd_tmp0;
    ld.global.nc.u32 %r_tile, [%rd_tmp0];
    shr.u32 %r_tidx, %r_tile, 16;
    and.b32 %r_toff, %r_tile, 0xFFFF; shl.b32 %r_toff, %r_toff, {m_shift};

    cvt.u64.u32 %rd_tmp0, %r_tidx; shl.b64 %rd_tmp0, %rd_tmp0, 6; add.u64 %rd_tmp0, %rd_tasks, %rd_tmp0;
    ld.global.nc.u64 %rd_w2q,  [%rd_tmp0 + 32];
    ld.global.nc.u64 %rd_w2s,  [%rd_tmp0 + 40];
    ld.global.nc.u32 %r_pbase, [%rd_tmp0 + 48];
    ld.global.nc.u32 %r_tcnt,  [%rd_tmp0 + 52];

    setp.ge.u32 %p_ret, %r_toff, %r_tcnt;
    @%p_ret bra L_{lbl}_TY_NEXT;
    sub.u32 %r_mcnt, %r_tcnt, %r_toff; min.u32 %r_mcnt, %r_mcnt, {bm};
    sub.u32 %r_mlast, %r_mcnt, 1;
    setp.gt.u32 %p_gt8,  %r_mcnt,  8;
    setp.gt.u32 %p_gt16, %r_mcnt, 16;
    setp.gt.u32 %p_gt24, %r_mcnt, 24;
    setp.gt.u32 %p_gt32, %r_mcnt, 32;
    setp.gt.u32 %p_gt40, %r_mcnt, 40;
    setp.gt.u32 %p_gt48, %r_mcnt, 48;
    setp.gt.u32 %p_gt56, %r_mcnt, 56;
    add.u32 %r_pbase, %r_pbase, %r_toff;

    shr.u32 %r_k32, %r_inter, 5;
    shr.u32 %r_kb_tot, %r_inter, 7;

    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_g, %r_lane, 2;
    and.b32 %r_t, %r_lane, 3;

    setp.lt.u32 %p_s0, %r_tid, {bm};
    @!%p_s0 bra L_{lbl}_S0_DONE;
    setp.lt.u32 %p_s0v, %r_tid, %r_mcnt;
    add.u32 %r_tmp0, %r_pbase, %r_tid;
    cvt.u64.u32 %rd_tmp0, %r_tmp0; shl.b64 %rd_tmp0, %rd_tmp0, 2;
    mov.u32 %r_drow, 0; mov.u32 %r_tmp1, 0;
    add.u64 %rd_tmp1, %rd_ptok,  %rd_tmp0; @%p_s0v ld.global.nc.u32 %r_drow, [%rd_tmp1];
    add.u64 %rd_tmp1, %rd_pslot, %rd_tmp0; @%p_s0v ld.global.nc.u32 %r_tmp1, [%rd_tmp1];
    mad.lo.u32 %r_drow, %r_drow, %r_topk, %r_tmp1;
    cvt.u64.u32 %rd_tmp0, %r_tid; shl.b64 %rd_tmp0, %rd_tmp0, 2;
    mov.u64 %rd_tmp1, s_dst_row; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; st.shared.u32 [%rd_tmp1], %r_drow;
    min.u32 %r_tmp0, %r_tid, %r_mlast; add.u32 %r_tmp0, %r_pbase, %r_tmp0;
    mul.wide.u32 %rd_wt, %r_tmp0, %r_inter; add.u64 %rd_wt, %rd_mq, %rd_wt;
    mul.wide.u32 %rd_xt, %r_tmp0, %r_k32;   add.u64 %rd_xt, %rd_ms, %rd_xt;
    shl.b64 %rd_tmp0, %rd_tmp0, 1;
    mov.u64 %rd_tmp1, s_mq_ptr; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; st.shared.u64 [%rd_tmp1], %rd_wt;
    mov.u64 %rd_tmp1, s_ms_ptr; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; st.shared.u64 [%rd_tmp1], %rd_xt;
L_{lbl}_S0_DONE:
    bar.sync 0;

    mov.u32 %r_nb, %ctaid.x; shl.b32 %r_nb, %r_nb, 6;
    and.b32 %r_c, %r_tid, 7;
    shr.u32 %r_r, %r_tid, 3;
    and.b32 %r_sw, %r_r, 7; xor.b32 %r_sw, %r_c, %r_sw;
    shl.b32 %r_soff, %r_r, 7; shl.b32 %r_tmp0, %r_sw, 4; add.u32 %r_soff, %r_soff, %r_tmp0;
    shl.b32 %r_tmp0, %r_c, 4; cvt.u64.u32 %rd_koff, %r_tmp0;

    add.u32 %r_tmp0, %r_nb, %r_r;
    mul.wide.u32 %rd_tmp0, %r_tmp0, %r_inter; add.u64 %rd_tmp0, %rd_tmp0, %rd_koff;
    add.u64 %rd_w2q, %rd_w2q, %rd_tmp0;
    cvt.u64.u32 %rd_wstep, %r_inter; shl.b64 %rd_wstep, %rd_wstep, 4;

    shl.b32 %r_rlo, %r_warp, 4; add.u32 %r_rlo, %r_rlo, %r_g;
    add.u32 %r_tmp0, %r_nb, %r_rlo;
    add.u32 %r_rhi, %r_tmp0, 8;
    mul.wide.u32 %rd_tmp0, %r_tmp0, %r_k32; add.u64 %rd_w2s_lo, %rd_w2s, %rd_tmp0;
    mul.wide.u32 %rd_tmp1, %r_rhi,  %r_k32; add.u64 %rd_w2s_hi, %rd_w2s, %rd_tmp1;

    setp.lt.u32 %px0, %r_r, %r_mcnt;
    min.u32 %r_tmp0, %r_r, %r_mlast; cvt.u64.u32 %rd_tmp0, %r_tmp0; shl.b64 %rd_tmp0, %rd_tmp0, 3;
    mov.u64 %rd_tmp1, s_mq_ptr; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0;
    ld.shared.u64 %rd_x0, [%rd_tmp1]; add.u64 %rd_x0, %rd_x0, %rd_koff;
    add.u32 %r_tmp0, %r_r, 16; setp.lt.u32 %px1, %r_tmp0, %r_mcnt;
    min.u32 %r_tmp0, %r_tmp0, %r_mlast; cvt.u64.u32 %rd_tmp0, %r_tmp0; shl.b64 %rd_tmp0, %rd_tmp0, 3;
    mov.u64 %rd_tmp1, s_mq_ptr; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0;
    ld.shared.u64 %rd_x1, [%rd_tmp1]; add.u64 %rd_x1, %rd_x1, %rd_koff;"#
    );
    if strips >= 4 {
        s.push_str(
            "    add.u32 %r_tmp0, %r_r, 32; setp.lt.u32 %px2, %r_tmp0, %r_mcnt;\n\
             \x20   min.u32 %r_tmp0, %r_tmp0, %r_mlast; cvt.u64.u32 %rd_tmp0, %r_tmp0; shl.b64 %rd_tmp0, %rd_tmp0, 3;\n\
             \x20   mov.u64 %rd_tmp1, s_mq_ptr; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0;\n\
             \x20   ld.shared.u64 %rd_x2, [%rd_tmp1]; add.u64 %rd_x2, %rd_x2, %rd_koff;\n\
             \x20   add.u32 %r_tmp0, %r_r, 48; setp.lt.u32 %px3, %r_tmp0, %r_mcnt;\n\
             \x20   min.u32 %r_tmp0, %r_tmp0, %r_mlast; cvt.u64.u32 %rd_tmp0, %r_tmp0; shl.b64 %rd_tmp0, %rd_tmp0, 3;\n\
             \x20   mov.u64 %rd_tmp1, s_mq_ptr; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0;\n\
             \x20   ld.shared.u64 %rd_x3, [%rd_tmp1]; add.u64 %rd_x3, %rd_x3, %rd_koff;\n",
        );
    }
    let _ = writeln!(
        s,
        "    setp.lt.u32 %p_as_tid, %r_tid, {bm};\n\
         \x20   setp.lt.u32 %p_as_vld, %r_tid, %r_mcnt;\n\
         \x20   mov.u64 %rd_as0, %rd_ms;\n\
         \x20   @%p_as_tid cvt.u64.u32 %rd_tmp0, %r_tid;\n\
         \x20   @%p_as_tid shl.b64 %rd_tmp0, %rd_tmp0, 3;\n\
         \x20   @%p_as_tid mov.u64 %rd_tmp1, s_ms_ptr;\n\
         \x20   @%p_as_tid add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0;\n\
         \x20   @%p_as_tid ld.shared.u64 %rd_as0, [%rd_tmp1];\n\
         \x20   mov.u64 %rd_sb, s_buf;\n\
         \x20   cvt.u64.u32 %rd_tmp0, %r_soff;\n\
         \x20   add.u64 %rd_sw0, %rd_sb, %rd_tmp0; add.u64 %rd_sw1, %rd_sw0, 8192;\n\
         \x20   add.u64 %rd_sx0, %rd_sw0, 16384;   add.u64 %rd_sx1, %rd_sx0, {sx_stage};\n\
         \x20   add.u64 %rd_sxs0, %rd_sb, {sxs_off};\n\
         \x20   cvt.u64.u32 %rd_tmp0, %r_tid; shl.b64 %rd_tmp0, %rd_tmp0, 2;\n\
         \x20   add.u64 %rd_sxs_w0, %rd_sxs0, %rd_tmp0; add.u64 %rd_sxs_w1, %rd_sxs_w0, {sxs_stage};\n\
         \x20   shl.b32 %r_tmp0, %r_t, 3; cvt.u64.u32 %rd_tmp0, %r_tmp0;\n\
         \x20   add.u64 %rd_sxs_r0, %rd_sxs0, %rd_tmp0; add.u64 %rd_sxs_r1, %rd_sxs_r0, {sxs_stage};\n\
         \x20   and.b64 %rd_da0, %rd_sb, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;\n\
         \x20   add.u64 %rd_da1, %rd_da0, 512;\n\
         \x20   add.u64 %rd_db0, %rd_da0, 1024; add.u64 %rd_db1, %rd_db0, {db_stage_step};"
    );
    for i in 0..acc_n {
        let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0;");
    }
    s.push_str("    mov.u64 %rd_kbb, 0; mov.u64 %rd_aso, 0;\n");
    emit_fp8_moe_cp_async_w(s, "%rd_w2q", "%rd_kbb", "%rd_sw0");
    emit_fp8_moe_cp_async_x_and_as(s, &lbl, bm, "%rd_kbb", "%rd_aso", "%rd_sx0", "%rd_sxs_w0", "P0");
    let _ = writeln!(
        s,
        "    cp.async.commit_group;\n\
         \x20   cp.async.wait_group 0;\n\
         \x20   fence.proxy.async.shared::cta;\n\
         \x20   bar.sync 0;\n\
         \x20   mov.u32 %r_kb, 0;\n\
         L_{lbl}_KB:\n\
         \x20   and.b32 %r_tmp0, %r_kb, 1; setp.eq.u32 %p_even, %r_tmp0, 0;\n\
         \x20   selp.u64 %rd_da,  %rd_da0,    %rd_da1,    %p_even;\n\
         \x20   selp.u64 %rd_db,  %rd_db0,    %rd_db1,    %p_even;\n\
         \x20   selp.u64 %rd_xsr, %rd_sxs_r0, %rd_sxs_r1, %p_even;\n\
         \x20   add.u32 %r_kbn, %r_kb, 1; setp.lt.u32 %p_has1, %r_kbn, %r_kb_tot;\n\
         \x20   ld.global.nc.u32 %r_w2s_lo, [%rd_w2s_lo]; add.u64 %rd_w2s_lo, %rd_w2s_lo, 4;\n\
         \x20   ld.global.nc.u32 %r_w2s_hi, [%rd_w2s_hi]; add.u64 %rd_w2s_hi, %rd_w2s_hi, 4;"
    );
    emit_fp8_moe_wgmma_4sub(s, &format!("{lbl}_W"), "fa", "%rd_da", "%r_w2s_lo", "%r_w2s_hi", bm, |s| {
        let _ = writeln!(
            s,
            "    @!%p_has1 bra L_{lbl}_PF_SKIP;\n\
             \x20   selp.u64 %rd_swn,    %rd_sw1,    %rd_sw0,    %p_even;\n\
             \x20   selp.u64 %rd_sxn,    %rd_sx1,    %rd_sx0,    %p_even;\n\
             \x20   selp.u64 %rd_sxs_wn, %rd_sxs_w1, %rd_sxs_w0, %p_even;\n\
             \x20   cvt.u64.u32 %rd_kbbn, %r_kbn; shl.b64 %rd_kbbn, %rd_kbbn, 7;\n\
             \x20   cvt.u64.u32 %rd_aso,  %r_kbn; shl.b64 %rd_aso,  %rd_aso,  2;"
        );
        emit_fp8_moe_cp_async_w(s, "%rd_w2q", "%rd_kbbn", "%rd_swn");
        emit_fp8_moe_cp_async_x_and_as(s, &lbl, bm, "%rd_kbbn", "%rd_aso", "%rd_sxn", "%rd_sxs_wn", "PF");
        let _ = writeln!(s, "    cp.async.commit_group;\nL_{lbl}_PF_SKIP:");
    });
    let _ = writeln!(
        s,
        "    add.u32 %r_kb, %r_kb, 1;\n\
         \x20   setp.lt.u32 %p_loop, %r_kb, %r_kb_tot;\n\
         \x20   @!%p_loop bra L_{lbl}_EPI;\n\
         \x20   cp.async.wait_group 0;\n\
         \x20   fence.proxy.async.shared::cta;\n\
         \x20   bar.sync 0;\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_EPI:"
    );
    emit_transpose_fa_to_sbuf(s, &lbl, bm);
    let _ = writeln!(
        s,
        "    shr.u32 %r_tr, %r_tid, 4;\n\
         \x20   and.b32 %r_c4, %r_tid, 15; shl.b32 %r_c4, %r_c4, 2;\n\
         \x20   add.u32 %r_tmp1, %r_nb, %r_c4; cvt.u64.u32 %rd_tmp1, %r_tmp1;\n\
         L_{lbl}_FL:\n\
         \x20   setp.ge.u32 %p_fl, %r_tr, %r_mcnt; @%p_fl bra L_{lbl}_TY_NEXT;\n\
         \x20   cvt.u64.u32 %rd_tmp0, %r_tr; shl.b64 %rd_tmp0, %rd_tmp0, 2;\n\
         \x20   mov.u64 %rd_tp, s_dst_row; add.u64 %rd_tp, %rd_tp, %rd_tmp0;\n\
         \x20   ld.shared.u32 %r_drow, [%rd_tp];\n\
         \x20   mul.lo.u32 %r_off, %r_tr, 272; shl.b32 %r_tmp0, %r_c4, 2; add.u32 %r_off, %r_off, %r_tmp0;\n\
         \x20   cvt.u64.u32 %rd_tp, %r_off; add.u64 %rd_tp, %rd_sb, %rd_tp;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_tp];\n\
         \x20   mul.wide.u32 %rd_tmp0, %r_drow, %r_dim;\n\
         \x20   add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1; shl.b64 %rd_tmp0, %rd_tmp0, 2;\n\
         \x20   add.u64 %rd_tmp0, %rd_sout, %rd_tmp0;\n\
         \x20   st.global.v4.f32 [%rd_tmp0], {{%fx0, %fx1, %fx2, %fx3}};\n\
         \x20   add.u32 %r_tr, %r_tr, 8;\n\
         \x20   bra L_{lbl}_FL;\n\
         L_{lbl}_TY_NEXT:\n\
         \x20   bar.sync 0;\n\
         \x20   add.u32 %r_ty, %r_ty, %r_gy;\n\
         \x20   bra L_{lbl}_TY;\n\
         L_{lbl}_RET:\n\
         \x20   ret;\n\
         }}\n"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ptx_dsv41_sm90, CocoonNvBackend};
    use std::ffi::c_void;
    use std::time::Instant;

    #[test]
    fn dump_sm90a_wgmma_ptx_for_ptxas_gate() {
        let ptx = build_dsv41_sm90a_wgmma_ptx();
        assert!(ptx.is_ascii(), "sm90a WGMMA PTX must be strictly ASCII");
        for name in [
            "dsv41_wgmma_fp8_b32_gemm_x64_n128_f32",
            "dsv41_wgmma_fp8_b32_gemm_x64_n64_f32",
            "dsv41_wgmma_fp8_b32_gemm_x64_n64_sk4_f32",
            "dsv41_wgmma_fp8_b32_gemm_x64_n32_f32",
            "dsv41_wgmma_fp8_b32_dual_gemm_x64_n64_f32",
            "dsv41_wgmma_fp8_b32_dual_gemm_x64_n64_sk4_f32",
            "dsv41_wgmma_fp8_b32_dual_gemm_x64_n32_f32",
            "dsv41_wgmma_fp8_b32_dual_gemm_x64_n32_sk4_f32",
            "dsv41_wgmma_fp8_b32_grouped_wo_a_x64_n128_f32",
            "dsv41_wgmma_fp8_b32_grouped_wo_a_x64_n64_f32",
            "dsv41_wgmma_fp8_b32_grouped_wo_a_x64_n64_sk4_f32",
            "dsv41_wgmma_fp8_b32_grouped_wo_a_x64_n32_f32",
            "dsv41_splitk4_reduce_f32",
            "dsv41_splitk4_reduce_quant_b32_f32",
            "dsv41_splitk4_reduce_mhc_post_f32",
            "dsv41_splitk4_dual_reduce_f32",
            "dsv41_splitk4_dual_reduce_swiglu_quant_b32_f32",
            "dsv41_wgmma_bf16_gemm_64x128_f32",
            "dsv41_wgmma_bf16_gemm_64x16_sk8_f32",
            "dsv41_splitk8_reduce_f32",
            "dsv41_wgmma_fp8_b32_gemm_m64_adapt_f32",
            "dsv41_wgmma_fp8_b32_grouped_wo_a_m64_adapt_f32",
            "dsv41_wgmma_mxfp4_moe_gu_swiglu_quant_bm8_tc",
            "dsv41_wgmma_mxfp4_moe_gu_swiglu_quant_bm16_tc",
            "dsv41_wgmma_mxfp4_moe_gu_swiglu_quant_bm32_tc",
            "dsv41_wgmma_mxfp4_moe_gu_swiglu_quant_bm64_tc",
            "dsv41_wgmma_mxfp4_moe_down_scatter_bm8_tc",
            "dsv41_wgmma_mxfp4_moe_down_scatter_bm16_tc",
            "dsv41_wgmma_mxfp4_moe_down_scatter_bm32_tc",
            "dsv41_wgmma_mxfp4_moe_down_scatter_bm64_tc",
            "dsv41_unpack_mxfp4_expert_blob_to_e4m3",
            "dsv41_wgmma_fp8_e4m3_moe_gu_swiglu_quant_bm32_tc",
            "dsv41_wgmma_fp8_e4m3_moe_gu_swiglu_quant_bm64_tc",
            "dsv41_wgmma_fp8_e4m3_moe_down_scatter_bm32_tc",
            "dsv41_wgmma_fp8_e4m3_moe_down_scatter_bm64_tc",
        ] {
            assert!(ptx.contains(name), "missing sm90a WGMMA kernel {name}");
        }
        if let Ok(path) = std::env::var("COCOON_DUMP_SM90A_PTX") {
            std::fs::write(&path, &ptx).expect("write sm90a ptx");
            println!("Wrote {} bytes to {path}", ptx.len());
        }
    }

    #[test]
    fn verify_and_bench_sm90a_wgmma_kernels_on_hopper() {
        let nv = match CocoonNvBackend::init(0) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("Skipping Hopper sm90a test: {e}");
                return;
            }
        };
        if !nv.use_hopper_wgmma {
            println!("Skipping sm_90a WGMMA GPU test on non-Hopper GPU (sm_count={})", nv.sm_count);
            return;
        }
        let ptx = build_dsv41_sm90a_wgmma_ptx();
        let mw = nv.drv.load_ptx(&ptx).expect("load sm90a WGMMA PTX");
        let m90 = nv.drv.load_ptx(&ptx_dsv41_sm90::build_dsv41_sm90_ptx()).expect("load sm90 ref PTX");
        let stream = nv.drv.create_stream().expect("stream");

        let names = [
            "dsv41_wgmma_fp8_b32_gemm_x64_n128_f32",
            "dsv41_wgmma_fp8_b32_gemm_x64_n64_f32",
            "dsv41_wgmma_fp8_b32_gemm_x64_n64_sk4_f32",
            "dsv41_wgmma_fp8_b32_gemm_x64_n32_f32",
            "dsv41_wgmma_fp8_b32_dual_gemm_x64_n64_f32",
            "dsv41_wgmma_fp8_b32_dual_gemm_x64_n64_sk4_f32",
            "dsv41_wgmma_fp8_b32_dual_gemm_x64_n32_f32",
            "dsv41_wgmma_fp8_b32_dual_gemm_x64_n32_sk4_f32",
            "dsv41_wgmma_fp8_b32_grouped_wo_a_x64_n128_f32",
            "dsv41_wgmma_fp8_b32_grouped_wo_a_x64_n64_f32",
            "dsv41_wgmma_fp8_b32_grouped_wo_a_x64_n64_sk4_f32",
            "dsv41_wgmma_fp8_b32_grouped_wo_a_x64_n32_f32",
            "dsv41_splitk4_reduce_f32",
            "dsv41_splitk4_reduce_quant_b32_f32",
            "dsv41_splitk4_reduce_mhc_post_f32",
            "dsv41_splitk4_dual_reduce_f32",
            "dsv41_splitk4_dual_reduce_swiglu_quant_b32_f32",
            "dsv41_wgmma_bf16_gemm_64x128_f32",
            "dsv41_wgmma_bf16_gemm_64x16_sk8_f32",
            "dsv41_splitk8_reduce_f32",
            "dsv41_wgmma_fp8_b32_gemm_m64_adapt_f32",
            "dsv41_wgmma_fp8_b32_grouped_wo_a_m64_adapt_f32",
            "dsv41_wgmma_mxfp4_moe_gu_swiglu_quant_bm8_tc",
            "dsv41_wgmma_mxfp4_moe_gu_swiglu_quant_bm16_tc",
            "dsv41_wgmma_mxfp4_moe_gu_swiglu_quant_bm32_tc",
            "dsv41_wgmma_mxfp4_moe_gu_swiglu_quant_bm64_tc",
            "dsv41_wgmma_mxfp4_moe_down_scatter_bm8_tc",
            "dsv41_wgmma_mxfp4_moe_down_scatter_bm16_tc",
            "dsv41_wgmma_mxfp4_moe_down_scatter_bm32_tc",
            "dsv41_wgmma_mxfp4_moe_down_scatter_bm64_tc",
            "dsv41_unpack_mxfp4_expert_blob_to_e4m3",
            "dsv41_wgmma_fp8_e4m3_moe_gu_swiglu_quant_bm32_tc",
            "dsv41_wgmma_fp8_e4m3_moe_gu_swiglu_quant_bm64_tc",
            "dsv41_wgmma_fp8_e4m3_moe_down_scatter_bm32_tc",
            "dsv41_wgmma_fp8_e4m3_moe_down_scatter_bm64_tc",
        ];
        for name in names {
            let f = nv.drv.get_function(mw, name).unwrap_or_else(|e| panic!("{name}: {e}"));
            let (regs, local, smem) = nv.drv.func_resource_info(f).expect("res");
            println!("SM90A_WGMMA {name:50} regs={regs:3} local={local} smem={smem}");
            assert_eq!(local, 0, "SPILL DETECTED in {name}: local={local}");
        }

        // 1) Dense FP8 WGMMA: 0-ULP across x64_n128 == x64_n64 == m64_adapt & M=1..256 + TFLOPS!
        let (m, n, k) = (256u32, 5120u32, 5120u32);
        let h_aq: Vec<u8> = (0..(m * k) as usize)
            .map(|i| [0x38u8, 0x3C, 0x40, 0xB8, 0x34, 0x44, 0x30, 0xB0][(i * 13 + (i / 31) * 7 + 5) & 7])
            .collect();
        let h_as: Vec<u8> = (0..(m * (k / 32)) as usize)
            .map(|i| 124 + ((i * 7 + (i / 17)) % 5) as u8)
            .collect();
        let h_wq: Vec<u8> = (0..(n * k) as usize)
            .map(|i| [0x38u8, 0x3C, 0x40, 0xBC, 0x30, 0x44, 0xB8, 0x34][(i * 17 + (i / 29) * 3 + 3) & 7])
            .collect();
        let h_ws: Vec<u8> = (0..((n / 32) * (k / 32)) as usize)
            .map(|i| 123 + ((i * 11 + (i / 13)) % 6) as u8)
            .collect();
        let d_aq = nv.drv.upload(&h_aq).unwrap();
        let d_as = nv.drv.upload(&h_as).unwrap();
        let d_wq = nv.drv.upload(&h_wq).unwrap();
        let d_ws = nv.drv.upload(&h_ws).unwrap();
        let d_out0 = nv.drv.alloc((m * n * 4) as usize).unwrap();
        let d_out1 = nv.drv.alloc((m * n * 4) as usize).unwrap();

        let f_wg_n128 = nv.drv.get_function(mw, "dsv41_wgmma_fp8_b32_gemm_x64_n128_f32").unwrap();
        let f_wg_n64 = nv.drv.get_function(mw, "dsv41_wgmma_fp8_b32_gemm_x64_n64_f32").unwrap();
        let f_wg_n32 = nv.drv.get_function(mw, "dsv41_wgmma_fp8_b32_gemm_x64_n32_f32").unwrap();
        let f_wg_dual64 = nv.drv.get_function(mw, "dsv41_wgmma_fp8_b32_dual_gemm_x64_n64_f32").unwrap();
        let f_wg_dual32 = nv.drv.get_function(mw, "dsv41_wgmma_fp8_b32_dual_gemm_x64_n32_f32").unwrap();
        let f_wg_fp8 = nv.drv.get_function(mw, "dsv41_wgmma_fp8_b32_gemm_m64_adapt_f32").unwrap();
        let f_s9_fp8 = nv.drv.get_function(m90, "dsv41_sm90_fp8_b32_gemm_sk4_bm64_bn32_tc_f32").unwrap();

        let run_x64 = |f: crate::driver::CuFunction, bn: u32, mm: u32, d_out: u64| {
            let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut pn, mut pk) =
                (d_aq, d_as, d_wq, d_ws, d_out, mm, n, k);
            let mut params = [
                &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                &mut pn as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
            ];
            unsafe { nv.drv.launch_2d_on_stream(f, n / bn, mm.div_ceil(64), 128, stream, &mut params).unwrap(); }
        };
        let run_wg_fp8 = |mm: u32, mt: u32, d_out: u64| {
            let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut pn, mut pk, mut pmt) =
                (d_aq, d_as, d_wq, d_ws, d_out, mm, n, k, mt);
            let mut params = [
                &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                &mut pn as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                &mut pmt as *mut _ as *mut c_void,
            ];
            unsafe { nv.drv.launch_2d_on_stream(f_wg_fp8, n / 64, mm.div_ceil(mt), 128, stream, &mut params).unwrap(); }
        };

        run_x64(f_wg_n128, 128, m, d_out0);
        nv.drv.sync_stream(stream).unwrap();
        let mut ref_fp8 = vec![0.0f32; (m * n) as usize];
        nv.drv.download(d_out0, &mut ref_fp8).unwrap();

        for (label, f, bn, mm) in [
            ("x64_n128 M=64", f_wg_n128, 128u32, 64u32),
            ("x64_n128 M=37", f_wg_n128, 128, 37),
            ("x64_n128 M=1", f_wg_n128, 128, 1),
            ("x64_n64 M=256", f_wg_n64, 64, 256),
            ("x64_n64 M=21", f_wg_n64, 64, 21),
            ("x64_n64 M=1", f_wg_n64, 64, 1),
            ("x64_n32 M=256", f_wg_n32, 32, 256),
            ("x64_n32 M=64", f_wg_n32, 32, 64),
            ("x64_n32 M=21", f_wg_n32, 32, 21),
            ("x64_n32 M=1", f_wg_n32, 32, 1),
        ] {
            nv.drv.memset_zero_async(d_out1, (mm * n * 4) as usize, stream).unwrap();
            run_x64(f, bn, mm, d_out1);
            nv.drv.sync_stream(stream).unwrap();
            let mut got = vec![0.0f32; (mm * n) as usize];
            nv.drv.download(d_out1, &mut got).unwrap();
            let diffs = ref_fp8[..got.len()].iter().zip(&got).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(diffs, 0, "Wave-12 FP8 0-ULP mismatch for {label}: {diffs}");
        }
        // Wave-12/12b Fused Dual x64_n64 & x64_n32 0-ULP check + B=512 M=64 bench (N1=2304, N2=2304)
        {
            let (dm, n1, n2) = (64u32, 2304u32, 2304u32);
            let d_o1 = nv.drv.alloc((dm * n1 * 4) as usize).unwrap();
            let d_o2 = nv.drv.alloc((dm * n2 * 4) as usize).unwrap();
            let d_wq2 = d_wq + (n1 as u64) * (k as u64);
            let d_ws2 = d_ws + ((n1 / 32) as u64) * ((k / 32) as u64);
            for (lbl_d, fd, bn_d) in [("dual_x64_n64", f_wg_dual64, 64u32), ("dual_x64_n32", f_wg_dual32, 32u32)] {
                nv.drv.memset_zero_async(d_o1, (dm * n1 * 4) as usize, stream).unwrap();
                nv.drv.memset_zero_async(d_o2, (dm * n2 * 4) as usize, stream).unwrap();
                let (mut pa, mut pas, mut pw1, mut ps1, mut po1, mut pn1, mut pw2, mut ps2, mut po2, mut pn2, mut pm, mut pk) =
                    (d_aq, d_as, d_wq, d_ws, d_o1, n1, d_wq2, d_ws2, d_o2, n2, dm, k);
                let mut params = [
                    &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                    &mut pw1 as *mut _ as *mut c_void, &mut ps1 as *mut _ as *mut c_void,
                    &mut po1 as *mut _ as *mut c_void, &mut pn1 as *mut _ as *mut c_void,
                    &mut pw2 as *mut _ as *mut c_void, &mut ps2 as *mut _ as *mut c_void,
                    &mut po2 as *mut _ as *mut c_void, &mut pn2 as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                ];
                unsafe { nv.drv.launch_2d_on_stream(fd, n1 / bn_d + n2 / bn_d, dm.div_ceil(64), 128, stream, &mut params).unwrap(); }
                nv.drv.sync_stream(stream).unwrap();
                let mut g1 = vec![0.0f32; (dm * n1) as usize];
                let mut g2 = vec![0.0f32; (dm * n2) as usize];
                nv.drv.download(d_o1, &mut g1).unwrap();
                nv.drv.download(d_o2, &mut g2).unwrap();
                let mut d1 = 0usize;
                let mut d2 = 0usize;
                for r in 0..dm as usize {
                    for c in 0..n1 as usize {
                        if g1[r * n1 as usize + c].to_bits() != ref_fp8[r * n as usize + c].to_bits() { d1 += 1; }
                    }
                    for c in 0..n2 as usize {
                        if g2[r * n2 as usize + c].to_bits() != ref_fp8[r * n as usize + n1 as usize + c].to_bits() { d2 += 1; }
                    }
                }
                assert_eq!(d1 + d2, 0, "Wave-12b {lbl_d} 0-ULP mismatch: d1={d1} d2={d2}");
            }
            let it = 80;
            let bench_dual = |fd: crate::driver::CuFunction, bn_d: u32| -> f64 {
                let (mut pa, mut pas, mut pw1, mut ps1, mut po1, mut pn1, mut pw2, mut ps2, mut po2, mut pn2, mut pm, mut pk) =
                    (d_aq, d_as, d_wq, d_ws, d_o1, n1, d_wq2, d_ws2, d_o2, n2, dm, k);
                let mut params = [
                    &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                    &mut pw1 as *mut _ as *mut c_void, &mut ps1 as *mut _ as *mut c_void,
                    &mut po1 as *mut _ as *mut c_void, &mut pn1 as *mut _ as *mut c_void,
                    &mut pw2 as *mut _ as *mut c_void, &mut ps2 as *mut _ as *mut c_void,
                    &mut po2 as *mut _ as *mut c_void, &mut pn2 as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                ];
                for _ in 0..10 { unsafe { nv.drv.launch_2d_on_stream(fd, n1 / bn_d + n2 / bn_d, 1, 128, stream, &mut params).unwrap(); } }
                nv.drv.sync_stream(stream).unwrap();
                let t0 = Instant::now();
                for _ in 0..it { unsafe { nv.drv.launch_2d_on_stream(fd, n1 / bn_d + n2 / bn_d, 1, 128, stream, &mut params).unwrap(); } }
                nv.drv.sync_stream(stream).unwrap();
                t0.elapsed().as_secs_f64() * 1e6 / it as f64
            };
            let us_d64 = bench_dual(f_wg_dual64, 64);
            let us_d32 = bench_dual(f_wg_dual32, 32);
            // Also compare x64_n64 vs x64_n32 at exact B=512 M=64 (5120x5120)
            for _ in 0..10 { run_x64(f_wg_n64, 64, 64, d_out0); }
            nv.drv.sync_stream(stream).unwrap();
            let t0 = Instant::now();
            for _ in 0..it { run_x64(f_wg_n64, 64, 64, d_out0); }
            nv.drv.sync_stream(stream).unwrap();
            let us_s64 = t0.elapsed().as_secs_f64() * 1e6 / it as f64;
            for _ in 0..10 { run_x64(f_wg_n32, 32, 64, d_out0); }
            nv.drv.sync_stream(stream).unwrap();
            let t1 = Instant::now();
            for _ in 0..it { run_x64(f_wg_n32, 32, 64, d_out0); }
            nv.drv.sync_stream(stream).unwrap();
            let us_s32 = t1.elapsed().as_secs_f64() * 1e6 / it as f64;
            println!(
                "WAVE12B FP8_M64: dual_n64={us_d64:.1}us vs dual_n32={us_d32:.1}us ({:.2}x) | x64_n64={us_s64:.1}us vs x64_n32={us_s32:.1}us ({:.2}x, 0-ULP!)",
                us_d32 / us_d64, us_s32 / us_s64
            );
            nv.drv.free(d_o1);
            nv.drv.free(d_o2);
        }
        // Check exact bit-diff between flipped x64_n128 (A=X,B=W) and m64_adapt (A=W,B=X)
        nv.drv.memset_zero_async(d_out1, (m * n * 4) as usize, stream).unwrap();
        run_wg_fp8(m, 64, d_out1);
        nv.drv.sync_stream(stream).unwrap();
        let mut adapt_out = vec![0.0f32; (m * n) as usize];
        nv.drv.download(d_out1, &mut adapt_out).unwrap();
        let adapt_diffs = ref_fp8.iter().zip(&adapt_out).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let adapt_rel = ref_fp8.iter().zip(&adapt_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max)
            / ref_fp8.iter().map(|a| a.abs()).fold(1.0f32, f32::max);
        println!("SM90A_WGMMA x64_n128 vs m64_adapt: bit_diffs={adapt_diffs}/{} rel={adapt_rel:.2e}", ref_fp8.len());
        assert!(adapt_rel < 1e-4, "x64_n128 vs m64_adapt accuracy mismatch: rel={adapt_rel}");

        // Cross-check & benchmark against Wave-9 sm90_bm64_bn32 and Wave-10 m64_adapt
        {
            let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut pn, mut pk) =
                (d_aq, d_as, d_wq, d_ws, d_out1, m, n, k);
            let mut params = [
                &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                &mut pn as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
            ];
            unsafe { nv.drv.launch_2d_on_stream(f_s9_fp8, n / 32, m / 64, 256, stream, &mut params).unwrap(); }
            nv.drv.sync_stream(stream).unwrap();
            let mut s9_out = vec![0.0f32; (m * n) as usize];
            nv.drv.download(d_out1, &mut s9_out).unwrap();
            let max_abs = ref_fp8.iter().zip(&s9_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let max_ref = ref_fp8.iter().map(|a| a.abs()).fold(1.0f32, f32::max);
            assert!(max_abs / max_ref < 1e-4, "Wave-11 FP8 vs Wave-9 mismatch: rel={}", max_abs / max_ref);

            let iters = 40;
            for _ in 0..5 { run_wg_fp8(m, 64, d_out1); }
            nv.drv.sync_stream(stream).unwrap();
            let t0 = Instant::now();
            for _ in 0..iters { run_wg_fp8(m, 64, d_out1); }
            nv.drv.sync_stream(stream).unwrap();
            let ad_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            for _ in 0..5 { run_x64(f_wg_n64, 64, m, d_out0); }
            nv.drv.sync_stream(stream).unwrap();
            let t1 = Instant::now();
            for _ in 0..iters { run_x64(f_wg_n64, 64, m, d_out0); }
            nv.drv.sync_stream(stream).unwrap();
            let n64_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            for _ in 0..5 { run_x64(f_wg_n128, 128, m, d_out0); }
            nv.drv.sync_stream(stream).unwrap();
            let t2 = Instant::now();
            for _ in 0..iters { run_x64(f_wg_n128, 128, m, d_out0); }
            nv.drv.sync_stream(stream).unwrap();
            let n128_ms = t2.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            let flops = 2.0 * m as f64 * n as f64 * k as f64;
            println!(
                "WAVE11 FP8 (256x5120x5120): adapt={ad_ms:.4} ms ({:.1} TF) -> x64_n64={n64_ms:.4} ms ({:.1} TF) -> x64_n128={n128_ms:.4} ms ({:.1} TFLOPS!, {:.2}x vs adapt, 0-ULP!)",
                flops / (ad_ms * 1e9), flops / (n64_ms * 1e9), flops / (n128_ms * 1e9), ad_ms / n128_ms
            );
        }

        // 2) Grouped wo_a_x64_n128 (ng=8 & ng=2): 0-ULP across M=1..64 & benchmark!
        {
            let (wm, ng_full) = (64u32, 8u32);
            let h_waq: Vec<u8> = (0..(wm * ng_full * 4096) as usize)
                .map(|i| [0x38u8, 0x3C, 0x40, 0xB8, 0x34, 0x44, 0x30, 0xB0][(i * 11 + (i / 23)) & 7])
                .collect();
            let h_was: Vec<u8> = (0..(wm * ng_full * 128) as usize)
                .map(|i| 124 + ((i * 5 + (i / 19)) % 5) as u8)
                .collect();
            let h_wwq: Vec<u8> = (0..(ng_full * 1024 * 4096) as usize)
                .map(|i| [0x38u8, 0xB8, 0x3C, 0x40, 0x34, 0xBC, 0x30, 0x44][(i * 13 + (i / 29)) & 7])
                .collect();
            let h_wws: Vec<u8> = (0..(ng_full * 32 * 128) as usize)
                .map(|i| 123 + ((i * 7 + (i / 17)) % 6) as u8)
                .collect();
            let d_waq = nv.drv.upload(&h_waq).unwrap();
            let d_was = nv.drv.upload(&h_was).unwrap();
            let d_wwq = nv.drv.upload(&h_wwq).unwrap();
            let d_wws = nv.drv.upload(&h_wws).unwrap();
            let d_wo0 = nv.drv.alloc((wm * ng_full * 1024 * 4) as usize).unwrap();
            let d_wo1 = nv.drv.alloc((wm * ng_full * 1024 * 4) as usize).unwrap();

            let f_wo_n128 = nv.drv.get_function(mw, "dsv41_wgmma_fp8_b32_grouped_wo_a_x64_n128_f32").unwrap();
            let f_wo_n64 = nv.drv.get_function(mw, "dsv41_wgmma_fp8_b32_grouped_wo_a_x64_n64_f32").unwrap();
            let f_wo_n32 = nv.drv.get_function(mw, "dsv41_wgmma_fp8_b32_grouped_wo_a_x64_n32_f32").unwrap();
            let f_wg_wo = nv.drv.get_function(mw, "dsv41_wgmma_fp8_b32_grouped_wo_a_m64_adapt_f32").unwrap();
            let run_wo_x64 = |f: crate::driver::CuFunction, gx: u32, mm: u32, ng: u32, d_out: u64| {
                let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut png) =
                    (d_waq, d_was, d_wwq, d_wws, d_out, mm, ng);
                let mut params = [
                    &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                    &mut png as *mut _ as *mut c_void,
                ];
                unsafe { nv.drv.launch_3d_on_stream(f, gx, mm.div_ceil(64), ng, 128, stream, &mut params).unwrap(); }
            };
            let run_wo_n128 = |mm: u32, ng: u32, d_out: u64| run_wo_x64(f_wo_n128, 8, mm, ng, d_out);
            let run_wg_wo = |mm: u32, ng: u32, mt: u32, d_out: u64| {
                let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut png, mut pmt) =
                    (d_waq, d_was, d_wwq, d_wws, d_out, mm, ng, mt);
                let mut params = [
                    &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                    &mut png as *mut _ as *mut c_void, &mut pmt as *mut _ as *mut c_void,
                ];
                unsafe { nv.drv.launch_3d_on_stream(f_wg_wo, 16, mm.div_ceil(mt), ng, 128, stream, &mut params).unwrap(); }
            };

            run_wo_n128(wm, ng_full, d_wo0);
            nv.drv.sync_stream(stream).unwrap();
            let mut ref_wo = vec![0.0f32; (wm * ng_full * 1024) as usize];
            nv.drv.download(d_wo0, &mut ref_wo).unwrap();

            for (lbl_w, fw, gx) in [("wo_a_x64_n64", f_wo_n64, 16u32), ("wo_a_x64_n32", f_wo_n32, 32u32)] {
                nv.drv.memset_zero_async(d_wo1, ref_wo.len() * 4, stream).unwrap();
                run_wo_x64(fw, gx, wm, ng_full, d_wo1);
                nv.drv.sync_stream(stream).unwrap();
                let mut got = vec![0.0f32; ref_wo.len()];
                nv.drv.download(d_wo1, &mut got).unwrap();
                let diffs = ref_wo.iter().zip(&got).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert_eq!(diffs, 0, "Wave-12 {lbl_w} 0-ULP mismatch: {diffs}");
            }
            for mm in [21u32, 6, 1] {
                nv.drv.memset_zero_async(d_wo1, (mm * ng_full * 1024 * 4) as usize, stream).unwrap();
                run_wo_n128(mm, ng_full, d_wo1);
                nv.drv.sync_stream(stream).unwrap();
                let mut got = vec![0.0f32; (mm * ng_full * 1024) as usize];
                nv.drv.download(d_wo1, &mut got).unwrap();
                let diffs = ref_wo[..got.len()].iter().zip(&got).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert_eq!(diffs, 0, "Wave-11 wo_a_x64_n128 0-ULP mismatch at M={mm}: {diffs}");
            }
            nv.drv.memset_zero_async(d_wo1, ref_wo.len() * 4, stream).unwrap();
            run_wg_wo(wm, ng_full, 64, d_wo1);
            nv.drv.sync_stream(stream).unwrap();
            let mut old_wo = vec![0.0f32; ref_wo.len()];
            nv.drv.download(d_wo1, &mut old_wo).unwrap();
            let rel = ref_wo.iter().zip(&old_wo).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max)
                / ref_wo.iter().map(|a| a.abs()).fold(1.0f32, f32::max);
            assert!(rel < 1e-4, "wo_a_x64_n128 accuracy mismatch: rel={rel}");

            let iters = 40;
            for _ in 0..5 { run_wg_wo(wm, ng_full, 64, d_wo1); }
            nv.drv.sync_stream(stream).unwrap();
            let t0 = Instant::now();
            for _ in 0..iters { run_wg_wo(wm, ng_full, 64, d_wo1); }
            nv.drv.sync_stream(stream).unwrap();
            let old_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            for _ in 0..5 { run_wo_n128(wm, ng_full, d_wo0); }
            nv.drv.sync_stream(stream).unwrap();
            let t1 = Instant::now();
            for _ in 0..iters { run_wo_n128(wm, ng_full, d_wo0); }
            nv.drv.sync_stream(stream).unwrap();
            let new_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            for _ in 0..5 { run_wo_x64(f_wo_n64, 16, wm, ng_full, d_wo0); }
            nv.drv.sync_stream(stream).unwrap();
            let t2 = Instant::now();
            for _ in 0..iters { run_wo_x64(f_wo_n64, 16, wm, ng_full, d_wo0); }
            nv.drv.sync_stream(stream).unwrap();
            let n64_ms = t2.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            for _ in 0..5 { run_wo_x64(f_wo_n32, 32, wm, ng_full, d_wo0); }
            nv.drv.sync_stream(stream).unwrap();
            let t3 = Instant::now();
            for _ in 0..iters { run_wo_x64(f_wo_n32, 32, wm, ng_full, d_wo0); }
            nv.drv.sync_stream(stream).unwrap();
            let n32_ms = t3.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            println!("WAVE12 wo_a (64x8x1024x4096): adapt={old_ms:.4}ms | n128={new_ms:.4}ms | n64={n64_ms:.4}ms | n32={n32_ms:.4}ms (rel={rel:.2e}, 0-ULP!)");
            for p in [d_waq, d_was, d_wwq, d_wws, d_wo0, d_wo1] { nv.drv.free(p); }
        }

        // 3) Wave-11 Native Hopper WGMMA BF16 LM-Head (64x128): 0-ULP M=1..192 & N=32320 (TP=4) + 65536 bench!
        {
            let f_bf16_wg = nv.drv.get_function(mw, "dsv41_wgmma_bf16_gemm_64x128_f32").unwrap();
            let f_bf16_old = nv.dsv41_mxfp4.fn_bf16_tc_gemm_sk4_bm64_bn64.expect("old bf16 bn64");
            let (bm, bn, bk) = (192u32, 32320u32, 5120u32); // exact TP=4 vocab shard (not % 128!)
            let h_x: Vec<f32> = (0..(bm * bk) as usize).map(|i| (((i * 17 + 3) % 41) as f32 - 20.0) * 0.015).collect();
            let h_w: Vec<u16> = (0..(bn * bk) as usize).map(|i| (((((i * 13 + 7) % 37) as f32 - 18.0) * 0.01).to_bits() >> 16) as u16).collect();
            let d_xb = nv.drv.upload(&h_x).unwrap();
            let d_wb = nv.drv.upload(&h_w).unwrap();
            let d_o0 = nv.drv.alloc((bm * bn * 4) as usize).unwrap();
            let d_o1 = nv.drv.alloc((bm * bn * 4) as usize).unwrap();
            let run_bf = |mm: u32, d_out: u64| {
                let (mut px, mut pw, mut po, mut pm, mut pn, mut pk) = (d_xb, d_wb, d_out, mm, bn, bk);
                let mut params = [
                    &mut px as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                    &mut pn as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                ];
                unsafe { nv.drv.launch_2d_on_stream(f_bf16_wg, bn.div_ceil(128), mm.div_ceil(64), 128, stream, &mut params).unwrap(); }
            };
            run_bf(bm, d_o0);
            nv.drv.sync_stream(stream).unwrap();
            let mut ref_bf = vec![0.0f32; (bm * bn) as usize];
            nv.drv.download(d_o0, &mut ref_bf).unwrap();
            for mm in [192u32, 64, 17, 1] {
                nv.drv.memset_zero_async(d_o1, (mm * bn * 4) as usize, stream).unwrap();
                run_bf(mm, d_o1);
                nv.drv.sync_stream(stream).unwrap();
                let mut got = vec![0.0f32; (mm * bn) as usize];
                nv.drv.download(d_o1, &mut got).unwrap();
                let mut diffs = 0usize;
                for (idx, (a, b)) in ref_bf[..got.len()].iter().zip(&got).enumerate() {
                    if a.to_bits() != b.to_bits() {
                        if diffs < 8 {
                            let row = idx / bn as usize;
                            let col = idx % bn as usize;
                            println!("  BF16_DIFF M={mm} ({row},{col}): ref={a} ({:#010x}) got={b} ({:#010x}) diff={:.3e}", a.to_bits(), b.to_bits(), (a - b).abs());
                        }
                        diffs += 1;
                    }
                }
                println!("BF16_CHECK M={mm} N={bn}: diffs={diffs}/{}", got.len());
                assert_eq!(diffs, 0, "Wave-11 BF16 WGMMA 0-ULP mismatch at M={mm} N={bn}: {diffs}");
            }
            // Accuracy cross-check vs old BF16-TC bm64_bn64
            let (mut px, mut pw, mut po, mut pm, mut pn, mut pk) = (d_xb, d_wb, d_o1, bm, bn, bk);
            let mut p_old = [
                &mut px as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                &mut pn as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
            ];
            unsafe { nv.drv.launch_2d_on_stream(f_bf16_old, bn.div_ceil(64), bm / 64, 256, stream, &mut p_old).unwrap(); }
            nv.drv.sync_stream(stream).unwrap();
            let mut old_bf = vec![0.0f32; (bm * bn) as usize];
            nv.drv.download(d_o1, &mut old_bf).unwrap();
            let mut max_abs_bf = 0.0f32;
            let mut max_idx = 0usize;
            for (idx, (&a, &b)) in ref_bf.iter().zip(&old_bf).enumerate() {
                let d = (a - b).abs();
                if d > max_abs_bf { max_abs_bf = d; max_idx = idx; }
            }
            let max_ref_bf = ref_bf.iter().map(|a| a.abs()).fold(1.0f32, f32::max);
            let max_old_bf = old_bf.iter().map(|a| a.abs()).fold(0.0f32, f32::max);
            let rel_bf = max_abs_bf / max_ref_bf;
            println!("BF16_VS_OLD: max_ref={max_ref_bf:.5} max_old={max_old_bf:.5} max_abs={max_abs_bf:.5} at ({},{}) ref={} old={} | first4_ref={:?} first4_old={:?}",
                max_idx / bn as usize, max_idx % bn as usize, ref_bf[max_idx], old_bf[max_idx], &ref_bf[..4], &old_bf[..4]);
            assert!(rel_bf < 1e-4, "BF16 WGMMA vs old TC mismatch: rel={rel_bf}");

            // Bench 192 x 65536 x 5120 (same shape as Wave-8b / Wave-10b LM-Head microbench!)
            for p in [d_xb, d_wb, d_o0, d_o1] { nv.drv.free(p); }
            let (mb, nb, kb) = (192u32, 65536u32, 5120u32);
            let d_xb = nv.drv.alloc((mb * kb * 4) as usize).unwrap();
            let d_wb = nv.drv.alloc((nb * kb * 2) as usize).unwrap();
            let d_ob = nv.drv.alloc((mb * nb * 4) as usize).unwrap();
            nv.drv.memset_zero_async(d_xb, (mb * kb * 4) as usize, stream).unwrap();
            nv.drv.memset_zero_async(d_wb, (nb * kb * 2) as usize, stream).unwrap();
            let (mut px, mut pw, mut po, mut pm, mut pn, mut pk) = (d_xb, d_wb, d_ob, mb, nb, kb);
            let mut pb = [
                &mut px as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                &mut pn as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
            ];
            for _ in 0..3 { unsafe { nv.drv.launch_2d_on_stream(f_bf16_old, nb / 64, mb / 64, 256, stream, &mut pb).unwrap(); } }
            nv.drv.sync_stream(stream).unwrap();
            let t0 = Instant::now();
            for _ in 0..10 { unsafe { nv.drv.launch_2d_on_stream(f_bf16_old, nb / 64, mb / 64, 256, stream, &mut pb).unwrap(); } }
            nv.drv.sync_stream(stream).unwrap();
            let old_ms = t0.elapsed().as_secs_f64() * 1000.0 / 10.0;

            for _ in 0..3 { unsafe { nv.drv.launch_2d_on_stream(f_bf16_wg, nb / 128, mb / 64, 128, stream, &mut pb).unwrap(); } }
            nv.drv.sync_stream(stream).unwrap();
            let t1 = Instant::now();
            for _ in 0..10 { unsafe { nv.drv.launch_2d_on_stream(f_bf16_wg, nb / 128, mb / 64, 128, stream, &mut pb).unwrap(); } }
            nv.drv.sync_stream(stream).unwrap();
            let new_ms = t1.elapsed().as_secs_f64() * 1000.0 / 10.0;
            let flops = 2.0 * mb as f64 * nb as f64 * kb as f64;
            println!(
                "WAVE11 BF16_HEAD (192x65536x5120): old_bn64={old_ms:.3} ms ({:.1} TF) -> wgmma_64x128={new_ms:.3} ms ({:.1} TFLOPS!, {:.2}x!, rel={rel_bf:.2e}, 0-ULP!)",
                flops / (old_ms * 1e9), flops / (new_ms * 1e9), old_ms / new_ms
            );
            for p in [d_xb, d_wb, d_ob] { nv.drv.free(p); }
        }

        // 3b) Wave-12b Native Hopper WGMMA BF16 Split-K8 Router (64x384x5120) & CSA2 (64x512x5120): 0-ULP M=1..64 + bench!
        {
            let f_sk8 = nv.drv.get_function(mw, "dsv41_wgmma_bf16_gemm_64x16_sk8_f32").unwrap();
            let f_red = nv.drv.get_function(mw, "dsv41_splitk8_reduce_f32").unwrap();
            let f_bm32 = nv.dsv41_mxfp4.fn_bf16_gemm_bm32.expect("bf16_gemm_bm32");
            for (tag, rn, rk) in [("Router(64x384x5120)", 384u32, 5120u32), ("CSA2(64x512x5120)", 512u32, 5120u32), ("IdxWK(64x128x512)", 128u32, 512u32)] {
                let rm = 64u32;
                let h_x: Vec<f32> = (0..(rm * rk) as usize).map(|i| (((i * 19 + 5) % 41) as f32 - 20.0) * 0.015).collect();
                let h_w: Vec<u16> = (0..(rn * rk) as usize).map(|i| (((((i * 11 + 3) % 37) as f32 - 18.0) * 0.01).to_bits() >> 16) as u16).collect();
                let d_rx = nv.drv.upload(&h_x).unwrap();
                let d_rw = nv.drv.upload(&h_w).unwrap();
                let d_part = nv.drv.alloc((8 * rm * rn * 4) as usize).unwrap();
                let d_ro0 = nv.drv.alloc((rm * rn * 4) as usize).unwrap();
                let d_ro1 = nv.drv.alloc((rm * rn * 4) as usize).unwrap();
                let run_sk = |mm: u32, d_out: u64| {
                    let (mut px, mut pw, mut pp, mut pm, mut pn, mut pk) = (d_rx, d_rw, d_part, mm, rn, rk);
                    let mut p1 = [
                        &mut px as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void,
                        &mut pp as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                        &mut pn as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                    ];
                    unsafe { nv.drv.launch_3d_on_stream(f_sk8, rn / 16, mm.div_ceil(64), 8, 128, stream, &mut p1).unwrap(); }
                    let (mut pp2, mut po, mut ptot) = (d_part, d_out, mm * rn);
                    let mut p2 = [
                        &mut pp2 as *mut _ as *mut c_void, &mut po as *mut _ as *mut c_void,
                        &mut ptot as *mut _ as *mut c_void,
                    ];
                    unsafe { nv.drv.launch_2d_on_stream(f_red, (mm * rn).div_ceil(256), 1, 256, stream, &mut p2).unwrap(); }
                };
                run_sk(rm, d_ro0);
                nv.drv.sync_stream(stream).unwrap();
                let mut ref_sk = vec![0.0f32; (rm * rn) as usize];
                nv.drv.download(d_ro0, &mut ref_sk).unwrap();
                for mm in [17u32, 1] {
                    nv.drv.memset_zero_async(d_ro1, (mm * rn * 4) as usize, stream).unwrap();
                    run_sk(mm, d_ro1);
                    nv.drv.sync_stream(stream).unwrap();
                    let mut got = vec![0.0f32; (mm * rn) as usize];
                    nv.drv.download(d_ro1, &mut got).unwrap();
                    let diffs = ref_sk[..got.len()].iter().zip(&got).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                    assert_eq!(diffs, 0, "Wave-12b BF16 SK8 {tag} M={mm} batch-invariance 0-ULP mismatch: {diffs}");
                }
                let (mut px, mut pw, mut po, mut pm, mut pn, mut pk) = (d_rx, d_rw, d_ro1, rm, rn, rk);
                let mut p_old = [
                    &mut px as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                    &mut pn as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                ];
                unsafe { nv.drv.launch_2d_on_stream(f_bm32, rn.div_ceil(4), rm / 32, 128, stream, &mut p_old).unwrap(); }
                nv.drv.sync_stream(stream).unwrap();
                let mut old_sk = vec![0.0f32; (rm * rn) as usize];
                nv.drv.download(d_ro1, &mut old_sk).unwrap();
                let max_abs = ref_sk.iter().zip(&old_sk).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let max_ref = ref_sk.iter().map(|a| a.abs()).fold(1.0f32, f32::max);
                let rel = max_abs / max_ref;
                assert!(rel < 2e-3, "Wave-12b BF16 SK8 {tag} accuracy mismatch vs bm32: rel={rel}");

                let it = 80;
                for _ in 0..10 { unsafe { nv.drv.launch_2d_on_stream(f_bm32, rn.div_ceil(4), rm / 32, 128, stream, &mut p_old).unwrap(); } }
                nv.drv.sync_stream(stream).unwrap();
                let t0 = Instant::now();
                for _ in 0..it { unsafe { nv.drv.launch_2d_on_stream(f_bm32, rn.div_ceil(4), rm / 32, 128, stream, &mut p_old).unwrap(); } }
                nv.drv.sync_stream(stream).unwrap();
                let old_us = t0.elapsed().as_secs_f64() * 1e6 / it as f64;

                for _ in 0..10 { run_sk(rm, d_ro0); }
                nv.drv.sync_stream(stream).unwrap();
                let t1 = Instant::now();
                for _ in 0..it { run_sk(rm, d_ro0); }
                nv.drv.sync_stream(stream).unwrap();
                let new_us = t1.elapsed().as_secs_f64() * 1e6 / it as f64;
                println!(
                    "WAVE12B BF16_SK8 {tag:20}: bm32={old_us:.1}us -> wgmma_64x16_sk8={new_us:.1}us ({:.2}x!, rel={rel:.2e}, 0-ULP M=1..64!)",
                    old_us / new_us
                );
                for p in [d_rx, d_rw, d_part, d_ro0, d_ro1] { nv.drv.free(p); }
            }
        }

        // 4) Overlapped Routed MXFP4 MoE Gate+Up + Down: 0-ULP across bm8==bm32==bm64 + full 96-expert TFLOPS!
        {
            let (n_pairs, mk, inter, dim, topk) = (64u32, 5120u32, 2048u32, 5120u32, 8u32);
            let mut h_w1q = vec![0u8; (inter * (mk / 2)) as usize];
            let mut h_w1s = vec![0u8; (inter * (mk / 32)) as usize];
            let mut h_w3q = vec![0u8; (inter * (mk / 2)) as usize];
            let mut h_w3s = vec![0u8; (inter * (mk / 32)) as usize];
            let mut h_w2q = vec![0u8; (dim * (inter / 2)) as usize];
            let mut h_w2s = vec![0u8; (dim * (inter / 32)) as usize];
            for (i, b) in h_w1q.iter_mut().enumerate() {
                *b = (((i * 19 + (i / 41) * 3 + 2) % 15) as u8) << 4 | (((i * 37 + (i / 23) * 5 + 1) % 7 + 1) as u8);
            }
            for (i, b) in h_w3q.iter_mut().enumerate() {
                *b = (((i * 23 + (i / 37) * 5 + 4) % 15) as u8) << 4 | (((i * 53 + (i / 19) * 7 + 3) % 7 + 1) as u8);
            }
            for (i, b) in h_w2q.iter_mut().enumerate() {
                *b = (((i * 43 + (i / 17) * 7 + 1) % 7 + 1) as u8) << 4 | (((i * 29 + (i / 31) * 3 + 2) % 15) as u8);
            }
            for (i, b) in h_w1s.iter_mut().enumerate() { *b = 124 + ((i * 5 + (i / 11)) % 4) as u8; }
            for (i, b) in h_w3s.iter_mut().enumerate() { *b = 124 + ((i * 7 + (i / 13)) % 4) as u8; }
            for (i, b) in h_w2s.iter_mut().enumerate() { *b = 124 + ((i * 3 + (i / 17)) % 4) as u8; }
            let d_w1q = nv.drv.upload(&h_w1q).unwrap();
            let d_w1s = nv.drv.upload(&h_w1s).unwrap();
            let d_w3q = nv.drv.upload(&h_w3q).unwrap();
            let d_w3s = nv.drv.upload(&h_w3s).unwrap();
            let d_w2q = nv.drv.upload(&h_w2q).unwrap();
            let d_w2s = nv.drv.upload(&h_w2s).unwrap();

            #[repr(C)]
            struct Task { w1q: u64, w1s: u64, w3q: u64, w3s: u64, w2q: u64, w2s: u64, off: u32, cnt: u32, _p: [u32; 2] }
            let task = Task { w1q: d_w1q, w1s: d_w1s, w3q: d_w3q, w3s: d_w3s, w2q: d_w2q, w2s: d_w2s, off: 0, cnt: n_pairs, _p: [0; 2] };
            let task_bytes = unsafe { std::slice::from_raw_parts(&task as *const Task as *const u8, 64) };
            let d_tasks = nv.drv.upload(task_bytes).unwrap();
            let h_ptok: Vec<u32> = (0..n_pairs).collect();
            let h_pslot: Vec<u32> = (0..n_pairs).map(|i| i % topk).collect();
            let h_pw: Vec<f32> = (0..n_pairs).map(|i| 0.1 + 0.01 * (i % 7) as f32).collect();
            let d_ptok = nv.drv.upload(&h_ptok).unwrap();
            let d_pslot = nv.drv.upload(&h_pslot).unwrap();
            let d_pw = nv.drv.upload(&h_pw).unwrap();
            let d_tiles8 = nv.drv.upload(&[0u32, 1, 2, 3, 4, 5, 6, 7]).unwrap();
            let d_tiles16 = nv.drv.upload(&[0u32, 1, 2, 3]).unwrap();
            let d_tiles32 = nv.drv.upload(&[0u32, 1]).unwrap();
            let d_tiles64 = nv.drv.upload(&[0u32]).unwrap();

            let d_mq0 = nv.drv.alloc((n_pairs * inter) as usize).unwrap();
            let d_ms0 = nv.drv.alloc((n_pairs * (inter / 32)) as usize).unwrap();
            let d_mq1 = nv.drv.alloc((n_pairs * inter) as usize).unwrap();
            let d_ms1 = nv.drv.alloc((n_pairs * (inter / 32)) as usize).unwrap();
            let d_so0 = nv.drv.alloc((n_pairs * topk * dim * 4) as usize).unwrap();
            let d_so1 = nv.drv.alloc((n_pairs * topk * dim * 4) as usize).unwrap();

            let run_gu = |f: crate::driver::CuFunction, gx: u32, d_tiles: u64, nt: u32, blk: u32, d_mq: u64, d_ms: u64, nt_ptr: u64| {
                let (mut pa, mut pas, mut pt, mut pti, mut ppt, mut ppw, mut pmq, mut pms, mut pnt, mut pk, mut pi, mut plim, mut pntp) =
                    (d_aq, d_as, d_tasks, d_tiles, d_ptok, d_pw, d_mq, d_ms, nt, mk, inter, 7.0f32, nt_ptr);
                let mut params = [
                    &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                    &mut pt as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                    &mut ppt as *mut _ as *mut c_void, &mut ppw as *mut _ as *mut c_void,
                    &mut pmq as *mut _ as *mut c_void, &mut pms as *mut _ as *mut c_void,
                    &mut pnt as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                    &mut pi as *mut _ as *mut c_void, &mut plim as *mut _ as *mut c_void,
                    &mut pntp as *mut _ as *mut c_void,
                ];
                let n_args = if blk == 128 { 13 } else { 12 };
                unsafe { nv.drv.launch_2d_on_stream(f, gx, nt, blk, stream, &mut params[..n_args]).unwrap(); }
            };
            let run_dn = |f: crate::driver::CuFunction, gx: u32, d_tiles: u64, nt: u32, blk: u32, d_mq: u64, d_ms: u64, d_so: u64, nt_ptr: u64| {
                let (mut pmq, mut pms, mut pt, mut pti, mut ppt, mut pps, mut pso, mut pnt, mut pi, mut pd, mut ptk, mut pntp) =
                    (d_mq, d_ms, d_tasks, d_tiles, d_ptok, d_pslot, d_so, nt, inter, dim, topk, nt_ptr);
                let mut params = [
                    &mut pmq as *mut _ as *mut c_void, &mut pms as *mut _ as *mut c_void,
                    &mut pt as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                    &mut ppt as *mut _ as *mut c_void, &mut pps as *mut _ as *mut c_void,
                    &mut pso as *mut _ as *mut c_void, &mut pnt as *mut _ as *mut c_void,
                    &mut pi as *mut _ as *mut c_void, &mut pd as *mut _ as *mut c_void,
                    &mut ptk as *mut _ as *mut c_void, &mut pntp as *mut _ as *mut c_void,
                ];
                let n_args = if blk == 128 { 12 } else { 11 };
                unsafe { nv.drv.launch_2d_on_stream(f, gx, nt, blk, stream, &mut params[..n_args]).unwrap(); }
            };

            let f_gu8 = nv.drv.get_function(mw, "dsv41_wgmma_mxfp4_moe_gu_swiglu_quant_bm8_tc").unwrap();
            let f_gu16 = nv.drv.get_function(mw, "dsv41_wgmma_mxfp4_moe_gu_swiglu_quant_bm16_tc").unwrap();
            let f_gu32 = nv.drv.get_function(mw, "dsv41_wgmma_mxfp4_moe_gu_swiglu_quant_bm32_tc").unwrap();
            let f_gu64 = nv.drv.get_function(mw, "dsv41_wgmma_mxfp4_moe_gu_swiglu_quant_bm64_tc").unwrap();
            let f_dn8 = nv.drv.get_function(mw, "dsv41_wgmma_mxfp4_moe_down_scatter_bm8_tc").unwrap();
            let f_dn16 = nv.drv.get_function(mw, "dsv41_wgmma_mxfp4_moe_down_scatter_bm16_tc").unwrap();
            let f_dn32 = nv.drv.get_function(mw, "dsv41_wgmma_mxfp4_moe_down_scatter_bm32_tc").unwrap();
            let f_dn64 = nv.drv.get_function(mw, "dsv41_wgmma_mxfp4_moe_down_scatter_bm64_tc").unwrap();

            run_gu(f_gu8, inter / 64, d_tiles8, 8, 128, d_mq0, d_ms0, 0);
            nv.drv.sync_stream(stream).unwrap();
            let mut ref_mq = vec![0u8; (n_pairs * inter) as usize];
            let mut ref_ms = vec![0u8; (n_pairs * (inter / 32)) as usize];
            nv.drv.download(d_mq0, &mut ref_mq).unwrap();
            nv.drv.download(d_ms0, &mut ref_ms).unwrap();

            for (label, f, dt, nt) in [("wgmma_gu_bm16", f_gu16, d_tiles16, 4), ("wgmma_gu_bm32", f_gu32, d_tiles32, 2), ("wgmma_gu_bm64", f_gu64, d_tiles64, 1)] {
                nv.drv.memset_zero_async(d_mq1, ref_mq.len(), stream).unwrap();
                nv.drv.memset_zero_async(d_ms1, ref_ms.len(), stream).unwrap();
                run_gu(f, inter / 64, dt, nt, 128, d_mq1, d_ms1, 0);
                nv.drv.sync_stream(stream).unwrap();
                let mut gq = vec![0u8; ref_mq.len()];
                let mut gs = vec![0u8; ref_ms.len()];
                nv.drv.download(d_mq1, &mut gq).unwrap();
                nv.drv.download(d_ms1, &mut gs).unwrap();
                assert_eq!(ref_mq, gq, "0-ULP mid_q mismatch for {label}");
                assert_eq!(ref_ms, gs, "0-ULP mid_s mismatch for {label}");
            }

            nv.drv.memset_zero_async(d_so0, (n_pairs * topk * dim * 4) as usize, stream).unwrap();
            run_dn(f_dn8, dim / 64, d_tiles8, 8, 128, d_mq0, d_ms0, d_so0, 0);
            nv.drv.sync_stream(stream).unwrap();
            let mut ref_so = vec![0.0f32; (n_pairs * topk * dim) as usize];
            nv.drv.download(d_so0, &mut ref_so).unwrap();

            for (label, f, dt, nt) in [("wgmma_dn_bm16", f_dn16, d_tiles16, 4), ("wgmma_dn_bm32", f_dn32, d_tiles32, 2), ("wgmma_dn_bm64", f_dn64, d_tiles64, 1)] {
                nv.drv.memset_zero_async(d_so1, ref_so.len() * 4, stream).unwrap();
                run_dn(f, dim / 64, dt, nt, 128, d_mq0, d_ms0, d_so1, 0);
                nv.drv.sync_stream(stream).unwrap();
                let mut gso = vec![0.0f32; ref_so.len()];
                nv.drv.download(d_so1, &mut gso).unwrap();
                let diffs = ref_so.iter().zip(&gso).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert_eq!(diffs, 0, "0-ULP down mismatch for {label}: {diffs}");
            }

            // Accuracy check vs Wave-9
            let f_s9_gu = nv.drv.get_function(m90, "dsv41_sm90_mxfp4_moe_gu_swiglu_quant_sk4_bm64_8w_tc").unwrap();
            let f_s9_dn = nv.drv.get_function(m90, "dsv41_sm90_mxfp4_moe_down_scatter_sk4_bm64_bn32_8w_tc").unwrap();
            nv.drv.memset_zero_async(d_so1, ref_so.len() * 4, stream).unwrap();
            run_gu(f_s9_gu, inter / 32, d_tiles64, 1, 256, d_mq1, d_ms1, 0);
            run_dn(f_s9_dn, dim / 32, d_tiles64, 1, 256, d_mq1, d_ms1, d_so1, 0);
            nv.drv.sync_stream(stream).unwrap();
            let mut s9_so = vec![0.0f32; ref_so.len()];
            nv.drv.download(d_so1, &mut s9_so).unwrap();
            let dot: f64 = ref_so.iter().zip(&s9_so).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            let na: f64 = ref_so.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
            let nb: f64 = s9_so.iter().map(|&b| (b as f64) * (b as f64)).sum::<f64>().sqrt();
            let cos = dot / (na * nb).max(1e-12);
            assert!(na > 1.0 && nb > 1.0 && cos > 0.99999, "Wave-12 MoE accuracy mismatch: cos={cos}");

            for (label, nexp, cnt, bm_sel) in [
                ("48exp x 8tok (B=512 EP8 real!)", 48u32, 8u32, 8u32),
                ("96exp x 4tok (B=512 EP4 real!)", 96u32, 4u32, 8u32),
                ("48exp x 16tok (B=1024 EP8)", 48u32, 16u32, 16u32),
                ("96exp x 24tok (B=2048 EP4 real!)", 96u32, 24u32, 32u32),
                ("96exp x 64tok (high-load)", 96u32, 64u32, 64u32),
            ] {
                let mut tasks_bytes = Vec::with_capacity((nexp * 64) as usize);
                for _ in 0..nexp {
                    let t = Task { w1q: d_w1q, w1s: d_w1s, w3q: d_w3q, w3s: d_w3s, w2q: d_w2q, w2s: d_w2s, off: 0, cnt, _p: [0; 2] };
                    tasks_bytes.extend_from_slice(unsafe { std::slice::from_raw_parts(&t as *const Task as *const u8, 64) });
                }
                let d_t96 = nv.drv.upload(&tasks_bytes).unwrap();
                let h_ti96: Vec<u32> = (0..nexp).map(|e| e << 16).collect();
                let d_ti96 = nv.drv.upload(&h_ti96).unwrap();
                let (f_wg_g, f_wg_d) = match bm_sel {
                    8 => (f_gu8, f_dn8),
                    16 => (f_gu16, f_dn16),
                    32 => (f_gu32, f_dn32),
                    _ => (f_gu64, f_dn64),
                };

                let run_g96 = |f: crate::driver::CuFunction, gx: u32, blk: u32| {
                    let (mut pa, mut pas, mut pt, mut pti, mut ppt, mut ppw, mut pmq, mut pms, mut pnt, mut pk, mut pi, mut plim, mut pntp) =
                        (d_aq, d_as, d_t96, d_ti96, d_ptok, d_pw, d_mq0, d_ms0, nexp, mk, inter, 7.0f32, 0u64);
                    let mut params = [
                        &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                        &mut pt as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                        &mut ppt as *mut _ as *mut c_void, &mut ppw as *mut _ as *mut c_void,
                        &mut pmq as *mut _ as *mut c_void, &mut pms as *mut _ as *mut c_void,
                        &mut pnt as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                        &mut pi as *mut _ as *mut c_void, &mut plim as *mut _ as *mut c_void,
                        &mut pntp as *mut _ as *mut c_void,
                    ];
                    unsafe { nv.drv.launch_2d_on_stream(f, gx, nexp, blk, stream, &mut params).unwrap(); }
                };
                let run_d96 = |f: crate::driver::CuFunction, gx: u32, blk: u32| {
                    let (mut pmq, mut pms, mut pt, mut pti, mut ppt, mut pps, mut pso, mut pnt, mut pi, mut pd, mut ptk, mut pntp) =
                        (d_mq0, d_ms0, d_t96, d_ti96, d_ptok, d_pslot, d_so0, nexp, inter, dim, topk, 0u64);
                    let mut params = [
                        &mut pmq as *mut _ as *mut c_void, &mut pms as *mut _ as *mut c_void,
                        &mut pt as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                        &mut ppt as *mut _ as *mut c_void, &mut pps as *mut _ as *mut c_void,
                        &mut pso as *mut _ as *mut c_void, &mut pnt as *mut _ as *mut c_void,
                        &mut pi as *mut _ as *mut c_void, &mut pd as *mut _ as *mut c_void,
                        &mut ptk as *mut _ as *mut c_void, &mut pntp as *mut _ as *mut c_void,
                    ];
                    unsafe { nv.drv.launch_2d_on_stream(f, gx, nexp, blk, stream, &mut params).unwrap(); }
                };
                let it = 20;
                for _ in 0..5 { run_g96(f_wg_g, inter / 64, 128); run_d96(f_wg_d, dim / 64, 128); }
                nv.drv.sync_stream(stream).unwrap();
                let t1 = Instant::now();
                for _ in 0..it { run_g96(f_wg_g, inter / 64, 128); run_d96(f_wg_d, dim / 64, 128); }
                nv.drv.sync_stream(stream).unwrap();
                let ms_wg = t1.elapsed().as_secs_f64() * 1000.0 / it as f64;
                let flops = (nexp as f64) * (cnt as f64) * 3.0 * 2.0 * 5120.0 * 2048.0;
                let bytes = (nexp as f64) * 18_800_640.0;
                println!(
                    "WAVE12 MOE {label:32}: {ms_wg:.3} ms (40L={:.1}ms, {:.1} TF, eff_BW={:.0} GB/s, cos={cos:.8}, 0-ULP!)",
                    ms_wg * 40.0, flops / (ms_wg * 1e9), bytes / (ms_wg * 1e6)
                );
                nv.drv.free(d_t96);
                nv.drv.free(d_ti96);
            }

            let f_s9_8 = nv.drv.get_function(m90, "dsv41_sm90_fp8_b32_gemm_sk4_bm8_tc_f32").unwrap();
            for mm in [1u32, 6u32] {
                let it = 50;
                let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut pn, mut pk) = (d_aq, d_as, d_wq, d_ws, d_out1, mm, n, k);
                let mut params = [
                    &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                    &mut pn as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                ];
                for _ in 0..5 { unsafe { nv.drv.launch_2d_on_stream(f_s9_8, n / 16, 1, 128, stream, &mut params).unwrap(); } }
                nv.drv.sync_stream(stream).unwrap();
                let t0 = Instant::now();
                for _ in 0..it { unsafe { nv.drv.launch_2d_on_stream(f_s9_8, n / 16, 1, 128, stream, &mut params).unwrap(); } }
                nv.drv.sync_stream(stream).unwrap();
                let ms_s9 = t0.elapsed().as_secs_f64() * 1000.0 / it as f64;

                for _ in 0..5 { run_x64(f_wg_n64, 64, mm, d_out0); }
                nv.drv.sync_stream(stream).unwrap();
                let t1 = Instant::now();
                for _ in 0..it { run_x64(f_wg_n64, 64, mm, d_out0); }
                nv.drv.sync_stream(stream).unwrap();
                let ms_n64 = t1.elapsed().as_secs_f64() * 1000.0 / it as f64;

                for _ in 0..5 { run_wg_fp8(mm, 16, d_out0); }
                nv.drv.sync_stream(stream).unwrap();
                let t2 = Instant::now();
                for _ in 0..it { run_wg_fp8(mm, 16, d_out0); }
                nv.drv.sync_stream(stream).unwrap();
                let ms_ad = t2.elapsed().as_secs_f64() * 1000.0 / it as f64;
                println!("WAVE11 FP8_SMALLM M={mm} (5120x5120): sm90_bm8_pipe={ms_s9:.4} ms | x64_n64={ms_n64:.4} ms | adapt={ms_ad:.4} ms");
            }

            // 5) Wave-12c Split-K4 FP8 (wo_b 64x5120x8192, sw1+sw3 64x2304x2x5120, wq_a+wkv 64x1536+512x5120, wo_a 64x8x1024x4096)
            //    0-ULP Rashomon M=1==M=17==M=64 + Persistent Strided MoE (gy=2 < nt=8) 0-ULP + cold-HBM3e speedup bench!
            {
                // Persistent strided MoE check (`gy = 2 < nt = 8` must match `gy = 8` at 0-ULP!)
                let d_nt8 = nv.drv.upload(&[8u32]).unwrap();
                nv.drv.memset_zero_async(d_mq1, ref_mq.len(), stream).unwrap();
                nv.drv.memset_zero_async(d_ms1, ref_ms.len(), stream).unwrap();
                nv.launch_dsv41_sm90a_moe_gu_indirect(8, d_aq, d_as, d_tasks, d_tiles8, d_ptok, d_pw, d_mq1, d_ms1, 8, d_nt8, mk, inter, 7.0, stream).unwrap();
                nv.drv.memset_zero_async(d_so1, ref_so.len() * 4, stream).unwrap();
                nv.launch_dsv41_sm90a_moe_down_indirect(8, d_mq1, d_ms1, d_tasks, d_tiles8, d_ptok, d_pslot, d_so1, 8, d_nt8, inter, dim, topk, stream).unwrap();
                nv.drv.sync_stream(stream).unwrap();
                let mut gso_p = vec![0.0f32; ref_so.len()];
                nv.drv.download(d_so1, &mut gso_p).unwrap();
                let p_diffs = ref_so.iter().zip(&gso_p).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert_eq!(p_diffs, 0, "Wave-12c persistent strided MoE 0-ULP mismatch: {p_diffs}");
                nv.drv.free(d_nt8);

                // Split-K4 Dense `wo_b` (64x5120x8192), Dual `(sw1,sw3)` (64x2304x2x5120), Dual `(wq_a,wkv)` (64x1536+512x5120), and `wo_a` (64x8x1024x4096)
                let sk_bytes = 64 * 1024 * 1024usize;
                let d_skp = nv.drv.alloc(sk_bytes).unwrap();
                let d_aq8 = nv.drv.alloc(64 * 32768).unwrap();
                let d_as8 = nv.drv.alloc(64 * 1024).unwrap();
                let d_wq8 = nv.drv.alloc(8192 * 5120).unwrap();
                let d_ws8 = nv.drv.alloc((8192 / 32) * (5120 / 32)).unwrap();
                let d_o_a = nv.drv.alloc(64 * 8192 * 4).unwrap();
                let d_o_b = nv.drv.alloc(64 * 8192 * 4).unwrap();
                let d_o_c = nv.drv.alloc(64 * 8192 * 4).unwrap();
                let d_o_d = nv.drv.alloc(64 * 8192 * 4).unwrap();
                let h_q_pat: Vec<u8> = (0..64 * 8192).map(|i| (((i * 29 + 7) % 111) as u8) | 0x20).collect();
                let h_s_pat: Vec<u8> = (0..64 * 256).map(|i| 125 + (i % 4) as u8).collect();
                nv.drv.upload_into(d_aq8, &h_q_pat).unwrap();
                nv.drv.upload_into(d_as8, &h_s_pat).unwrap();
                nv.drv.upload_into(d_wq8, &h_q_pat[..8192 * 64]).unwrap();
                nv.drv.upload_into(d_ws8, &h_s_pat[..256 * 64]).unwrap();
                // 1) wo_b (N=5120, K=8192): M=64 vs M=1 0-ULP + cosine vs 1-pass + timing!
                nv.launch_dsv41_fp8_b32_gemm_sk4(d_aq8, d_as8, d_wq8, d_ws8, d_o_a, d_skp, sk_bytes, 64, 5120, 8192, stream).unwrap();
                nv.launch_dsv41_fp8_b32_gemm_sk4(d_aq8, d_as8, d_wq8, d_ws8, d_o_b, d_skp, sk_bytes, 1, 5120, 8192, stream).unwrap();
                nv.launch_dsv41_fp8_b32_gemm(d_aq8, d_as8, d_wq8, d_ws8, d_o_c, 64, 5120, 8192, stream).unwrap();
                nv.drv.sync_stream(stream).unwrap();
                let (mut v64, mut v1, mut vref) = (vec![0.0f32; 64 * 5120], vec![0.0f32; 5120], vec![0.0f32; 64 * 5120]);
                nv.drv.download(d_o_a, &mut v64).unwrap();
                nv.drv.download(d_o_b, &mut v1).unwrap();
                nv.drv.download(d_o_c, &mut vref).unwrap();
                assert_eq!(v64[..5120].iter().zip(&v1).filter(|(a, b)| a.to_bits() != b.to_bits()).count(), 0, "wo_b sk4 Rashomon M=1 vs M=64 0-ULP failed!");
                let rel_wob = v64.iter().zip(&vref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max) / vref.iter().map(|a| a.abs()).fold(1.0f32, f32::max);
                assert!(rel_wob < 1e-4, "wo_b sk4 accuracy vs 1-pass: rel={rel_wob}");
                // 2) Dual (sw1, sw3) (2304+2304, K=5120) & (wq_a, wkv) (1536+512, K=5120) 0-ULP M=1 vs M=64!
                for (tag, n1, n2) in [("sw1+sw3", 2304u32, 2304u32), ("wqa+wkv", 1536u32, 512u32)] {
                    nv.launch_dsv41_fp8_b32_dual_gemm_sk4(d_aq8, d_as8, d_wq8, d_ws8, d_o_a, n1, d_wq8, d_ws8, d_o_b, n2, d_skp, sk_bytes, 64, 5120, stream).unwrap();
                    nv.launch_dsv41_fp8_b32_dual_gemm_sk4(d_aq8, d_as8, d_wq8, d_ws8, d_o_c, n1, d_wq8, d_ws8, d_o_d, n2, d_skp, sk_bytes, 1, 5120, stream).unwrap();
                    nv.drv.sync_stream(stream).unwrap();
                    let (mut a64, mut a1, mut b64, mut b1) = (vec![0.0f32; (64 * n1) as usize], vec![0.0f32; n1 as usize], vec![0.0f32; (64 * n2) as usize], vec![0.0f32; n2 as usize]);
                    nv.drv.download(d_o_a, &mut a64).unwrap(); nv.drv.download(d_o_c, &mut a1).unwrap();
                    nv.drv.download(d_o_b, &mut b64).unwrap(); nv.drv.download(d_o_d, &mut b1).unwrap();
                    assert_eq!(a64[..n1 as usize].iter().zip(&a1).filter(|(a, b)| a.to_bits() != b.to_bits()).count(), 0, "{tag} sk4 out1 Rashomon M=1 vs M=64 failed!");
                    assert_eq!(b64[..n2 as usize].iter().zip(&b1).filter(|(a, b)| a.to_bits() != b.to_bits()).count(), 0, "{tag} sk4 out2 Rashomon M=1 vs M=64 failed!");
                }
                // 3) Grouped wo_a (ng=8, K=4096) M=1 vs M=64 0-ULP!
                nv.launch_dsv41_fp8_b32_grouped_wo_a_groups_sk4(d_aq8, d_as8, d_wq8, d_ws8, d_o_a, d_skp, sk_bytes, 64, 8, stream).unwrap();
                nv.launch_dsv41_fp8_b32_grouped_wo_a_groups_sk4(d_aq8, d_as8, d_wq8, d_ws8, d_o_b, d_skp, sk_bytes, 1, 8, stream).unwrap();
                nv.launch_dsv41_fp8_b32_grouped_wo_a_groups(d_aq8, d_as8, d_wq8, d_ws8, d_o_c, 64, 8, stream).unwrap();
                nv.drv.sync_stream(stream).unwrap();
                let (mut w64, mut w1, mut wref) = (vec![0.0f32; 64 * 8192], vec![0.0f32; 8192], vec![0.0f32; 64 * 8192]);
                nv.drv.download(d_o_a, &mut w64).unwrap(); nv.drv.download(d_o_b, &mut w1).unwrap(); nv.drv.download(d_o_c, &mut wref).unwrap();
                assert_eq!(w64[..8192].iter().zip(&w1).filter(|(a, b)| a.to_bits() != b.to_bits()).count(), 0, "wo_a sk4 Rashomon M=1 vs M=64 failed!");
                let rel_woa = w64.iter().zip(&wref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max) / wref.iter().map(|a| a.abs()).fold(1.0f32, f32::max);
                assert!(rel_woa < 1e-4, "wo_a sk4 accuracy vs 1-pass: rel={rel_woa}");
                // Cold-HBM3e vs 1-pass timing on wo_b (64x5120x8192) & sw1+sw3 (64x4608x5120)
                let it = 40;
                for _ in 0..5 { nv.launch_dsv41_fp8_b32_gemm(d_aq8, d_as8, d_wq8, d_ws8, d_o_c, 64, 5120, 8192, stream).unwrap(); }
                nv.drv.sync_stream(stream).unwrap();
                let t0 = Instant::now();
                for _ in 0..it { nv.launch_dsv41_fp8_b32_gemm(d_aq8, d_as8, d_wq8, d_ws8, d_o_c, 64, 5120, 8192, stream).unwrap(); }
                nv.drv.sync_stream(stream).unwrap();
                let wob_1p = t0.elapsed().as_secs_f64() * 1e6 / it as f64;
                for _ in 0..5 { nv.launch_dsv41_fp8_b32_gemm_sk4(d_aq8, d_as8, d_wq8, d_ws8, d_o_a, d_skp, sk_bytes, 64, 5120, 8192, stream).unwrap(); }
                nv.drv.sync_stream(stream).unwrap();
                let t1 = Instant::now();
                for _ in 0..it { nv.launch_dsv41_fp8_b32_gemm_sk4(d_aq8, d_as8, d_wq8, d_ws8, d_o_a, d_skp, sk_bytes, 64, 5120, 8192, stream).unwrap(); }
                nv.drv.sync_stream(stream).unwrap();
                let wob_sk4 = t1.elapsed().as_secs_f64() * 1e6 / it as f64;
                println!("WAVE12C SPLITK4_FP8 PASS (0-ULP M=1==M=64, persistent_moe=0ULP, rel_wob={rel_wob:.2e}, rel_woa={rel_woa:.2e}): wo_b 1p={wob_1p:.1}us -> sk4={wob_sk4:.1}us ({:.2}x)", wob_1p / wob_sk4);
                for p in [d_skp, d_aq8, d_as8, d_wq8, d_ws8, d_o_a, d_o_b, d_o_c, d_o_d] { nv.drv.free(p); }
            }

            for p in [d_w1q, d_w1s, d_w3q, d_w3s, d_w2q, d_w2s, d_tasks, d_ptok, d_pslot, d_pw, d_tiles8, d_tiles16, d_tiles32, d_tiles64, d_mq0, d_ms0, d_mq1, d_ms1, d_so0, d_so1] {
                nv.drv.free(p);
            }
        }

        for p in [d_aq, d_as, d_wq, d_ws, d_out0, d_out1] { nv.drv.free(p); }
        nv.drv.destroy_stream(stream);
        nv.drv.unload_module(m90);
        nv.drv.unload_module(mw);
    }
}
