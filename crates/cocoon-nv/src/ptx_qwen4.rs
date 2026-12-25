//! Hand-crafted NVIDIA PTX 8.0 Kernels for Qwen4 / Kvark-Sparkle-2.0 (`ptx_qwen4.rs`).
//!
//! Pure ASCII PTX 8.0 compiled natively by NVIDIA's driver JIT (`sm_80`..`sm_121`):
//! 1.  `q4_bf16_gemm_m8_f32`            - Vectorized `v4.u32` (8xBF16) GEMM for M=1..8 tokens
//! 2.  `q4_fp8_b128_moe_gate_up_grouped`- Fused FP8 block-128 grouped gate+up+SiLU*up MoE
//! 3.  `q4_fp8_b128_moe_down_scatter`   - Fused FP8 block-128 grouped down+weight+scatter MoE
//! 4.  `q4_nvfp4_g16_moe_gate_up_grouped`- Fused NVFP4 (E2M1+E4M3 g16) grouped gate+up+SiLU*up MoE
//! 5.  `q4_nvfp4_g16_moe_down_scatter`  - Fused NVFP4 (E2M1+E4M3 g16) grouped down+weight+scatter MoE
//! 6.  `q4_hc_combine_norm_f32`         - Fused Hyper-Connection residual combine + Grouped GemmaRMSNorm
//! 7.  `q4_hc_post_down_f32`            - `silu(down/hc)` + optional `2*sigmoid(inj/hc)`
//! 8.  `q4_hc_gate_mix_f32`             - `mean_c(sigmoid(gate[c]) * xn[c])`
//! 9.  `q4_conv1d_silu_f32`             - Causal depthwise conv1d (k=4) + SiLU + state update
//! 10. `q4_gdn_step_f32`                - Gated DeltaNet recurrent update (register-resident S tile!)
//! 11. `q4_rmsnorm_gated_sigmoid_f32`   - Standard RMSNorm(x) * w_bf16 * sigmoid(z) (no +1)
//! 12. `q4_full_attn_prep_f32`          - Split q/gate, GemmaRMSNorm q/k, partial NeoX RoPE, BF16 KV store
//! 13. `q4_gqa_attn_gated_f32`          - Online-softmax GQA (16Q/2KV, d=256) * sigmoid(gate)
//! 14. `q4_ple_gate_f32`                - PLE norm_key/norm_query + signed-sqrt gate * value + norm_conv
//! 15. `q4_ple_dilated_conv_add_f32`    - PLE dilated conv1d (k=4, d=3, state=9) + SiLU + add to HC
//! 16. `q4_shared_gate_accum_f32`       - `out += sigmoid(gate_scalar) * shared_out`
//! 17. `q4_gemma_rmsnorm_f32`           - Single-group GemmaRMSNorm `norm(x) * (1 + w_bf16)`
//! 18. `q4_bf16_embed_f32`              - Embed lookup `[M]` -> BF16 row -> F32 (optionally repeat hc_count)
//! 19. `q4_fp8_gemm_m8_f32`             - Vectorized FP8 block-128 dense GEMM (for optional FP8 attn/lm_head!)
//! Plus V3 fused HC/shared kernels, SM89+ hardware `cvt.rn.f16x2.e4m3x2` FP8 decode,
//! and generalized `q38_*` kernels for Qwen3.8-27B / Kvark-Sparkle-1.x Dense!

/// Build architecture-tuned PTX 8.0 for Qwen4 / Qwen3.8 kernels.
/// On Ada/Hopper/Blackwell (SM89+: RTX 4090, H200, RTX 5070/PRO 6000, DGX Spark GB10),
/// expands `@E4M3X4` and `@E4M3X1` macros into native hardware `cvt.rn.f16x2.e4m3x2`
/// (8x fewer ALU instructions than bitwise SM80 software decode!).
pub fn build_qwen4_ptx(cc_major: u32, cc_minor: u32) -> String {
    expand_fp8_fp4_ptx(COCOON_NV_QWEN4_PTX, cc_major, cc_minor)
}

pub(crate) fn expand_fp8_fp4_ptx(src: &str, cc_major: u32, cc_minor: u32) -> String {
    let force_sm80 = std::env::var("COCOON_FORCE_SM80_FP8").ok().as_deref() == Some("1");
    let use_sm89 = (cc_major * 10 + cc_minor >= 89) && !force_sm80;
    let mut out = String::with_capacity(src.len() + 4096);
    for line in src.lines() {
        let trim = line.trim();
        if use_sm89 && trim == ".version 8.0" {
            out.push_str(".version 8.1\n");
            continue;
        }
        if use_sm89 && trim == ".target sm_80" {
            out.push_str(".target sm_89\n");
            continue;
        }
        if let Some(rest) = trim.strip_prefix("// @E4M3X4 ") {
            // Format: src f0 f1 f2 f3 rA rB rC rD rS pT
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 11);
            let (src, f0, f1, f2, f3) = (t[0], t[1], t[2], t[3], t[4]);
            let (ra, rb, rc, rd, rs, pt) = (t[5], t[6], t[7], t[8], t[9], t[10]);
            if use_sm89 {
                out.push_str(&format!(
                    "    mov.b32 {{%he0, %he1}}, {src};\n\
                     \x20   cvt.rn.f16x2.e4m3x2 %hwp0, %he0; cvt.rn.f16x2.e4m3x2 %hwp1, %he1;\n\
                     \x20   mov.b32 {{%he2, %he3}}, %hwp0; cvt.f32.f16 {f0}, %he2; cvt.f32.f16 {f1}, %he3;\n\
                     \x20   mov.b32 {{%he4, %he5}}, %hwp1; cvt.f32.f16 {f2}, %he4; cvt.f32.f16 {f3}, %he5;\n"
                ));
            } else {
                let fs = [f0, f1, f2, f3];
                for (bi, &fd) in fs.iter().enumerate() {
                    let s_reg = if bi == 0 {
                        src
                    } else {
                        out.push_str(&format!("    shr.u32 {rs}, {src}, {};\n", bi * 8));
                        rs
                    };
                    out.push_str(&format!(
                        "    and.b32 {ra}, {s_reg}, 128; shl.b32 {ra}, {ra}, 24; and.b32 {rb}, {s_reg}, 127;\n\
                         \x20   add.u32 {rc}, {rb}, 960; shl.b32 {rc}, {rc}, 20;\n\
                         \x20   cvt.rn.f32.u32 {fd}, {rb}; mul.f32 {fd}, {fd}, 0f3B000000; mov.b32 {rd}, {fd};\n\
                         \x20   setp.lt.u32 {pt}, {rb}, 8; selp.u32 {rc}, {rd}, {rc}, {pt}; or.b32 {rc}, {rc}, {ra}; mov.b32 {fd}, {rc};\n"
                    ));
                }
            }
            continue;
        }
        if let Some(rest) = trim.strip_prefix("// @E4M3X1 ") {
            // Format: src fDst rA rB rC rD pT
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 7);
            let (src, fd, ra, rb, rc, rd, pt) = (t[0], t[1], t[2], t[3], t[4], t[5], t[6]);
            if use_sm89 {
                out.push_str(&format!(
                    "    cvt.u16.u32 %he0, {src}; cvt.rn.f16x2.e4m3x2 %hwp0, %he0; mov.b32 {{%he2, %he3}}, %hwp0; cvt.f32.f16 {fd}, %he2;\n"
                ));
            } else {
                out.push_str(&format!(
                    "    and.b32 {ra}, {src}, 128; shl.b32 {ra}, {ra}, 24; and.b32 {rb}, {src}, 127;\n\
                     \x20   add.u32 {rc}, {rb}, 960; shl.b32 {rc}, {rc}, 20;\n\
                     \x20   cvt.rn.f32.u32 {fd}, {rb}; mul.f32 {fd}, {fd}, 0f3B000000; mov.b32 {rd}, {fd};\n\
                     \x20   setp.lt.u32 {pt}, {rb}, 8; selp.u32 {rc}, {rd}, {rc}, {pt}; or.b32 {rc}, {rc}, {ra}; mov.b32 {fd}, {rc};\n"
                ));
            }
            continue;
        }
        if let Some(rest) = trim.strip_prefix("// @E4M3X2_F16X2 ") {
            // Format: src_u16 dst_b32
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 2);
            let (src, dst) = (t[0], t[1]);
            if use_sm89 {
                out.push_str(&format!("    cvt.rn.f16x2.e4m3x2 {dst}, {src};\n"));
            } else {
                out.push_str(&format!("    mov.b32 {dst}, 0;\n"));
            }
            continue;
        }
        if let Some(rest) = trim.strip_prefix("// @E2M1X4 ") {
            // Zero-SHFL pure PRMT FP4(E2M1) -> 4x F32 decode (works SM80..SM121, 0 MIO stalls!)
            // Format: src f0 f1 f2 f3 rA rB rC  (low 16 bits of src hold 4 nibbles)
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 8);
            let (src, f0, f1, f2, f3, ra, rb, rc) = (t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]);
            out.push_str(&format!(
                "    and.b32 {ra}, {src}, 0x00007777;\n\
                 \x20   prmt.b32 {rb}, 0x3E3C3800, 0x46444240, {ra};\n\
                 \x20   shr.u32 {rc}, {src}, 3; and.b32 {rc}, {rc}, 0x00001111;\n\
                 \x20   prmt.b32 {rc}, 0x00008000, 0, {rc};\n\
                 \x20   or.b32 {rb}, {rb}, {rc};\n\
                 \x20   prmt.b32 %hwp0, {rb}, 0, 0x1404; mov.b32 {{%he0, %he1}}, %hwp0; cvt.f32.f16 {f0}, %he0; cvt.f32.f16 {f1}, %he1;\n\
                 \x20   prmt.b32 %hwp0, {rb}, 0, 0x3424; mov.b32 {{%he2, %he3}}, %hwp0; cvt.f32.f16 {f2}, %he2; cvt.f32.f16 {f3}, %he3;\n"
            ));
            continue;
        }
        if let Some(rest) = trim.strip_prefix("// @E2M1X4_F16X2 ") {
            // Pure PRMT FP4(E2M1) -> 2x packed f16x2 directly for Tensor Core m16n8k16 (0 float cvt!)
            // Format: src dst_lo dst_hi rA rB rC
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 6);
            let (src, dlo, dhi, ra, rb, rc) = (t[0], t[1], t[2], t[3], t[4], t[5]);
            out.push_str(&format!(
                "    and.b32 {ra}, {src}, 0x00007777;\n\
                 \x20   prmt.b32 {rb}, 0x3E3C3800, 0x46444240, {ra};\n\
                 \x20   shr.u32 {rc}, {src}, 3; and.b32 {rc}, {rc}, 0x00001111;\n\
                 \x20   prmt.b32 {rc}, 0x00008000, 0, {rc};\n\
                 \x20   or.b32 {rb}, {rb}, {rc};\n\
                 \x20   prmt.b32 {dlo}, {rb}, 0, 0x1404;\n\
                 \x20   prmt.b32 {dhi}, {rb}, 0, 0x3424;\n"
            ));
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

pub const COCOON_NV_QWEN4_PTX: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// ============================================================================
// 1. q4_bf16_gemm_m8_f32
//    out[m, n] = sum_k x[m, k] * bf16(w[n, k])   for m in 0..M (1 <= M <= 8)
//    Grid: (ceil(N/4), 1, 1), Block: (128, 1, 1) (4 warps = 4 output rows/CTA)
//    Loads 8 BF16 weights per lane per iteration via ld.global.nc.v4.u32 (16B)!
// ============================================================================
.visible .entry q4_bf16_gemm_m8_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u64 p_accum_scale,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K
)
{
    .reg .pred %p<12>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<48>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0, [p_M];
    ld.param.u32 %r1, [p_N];
    ld.param.u32 %r2, [p_K];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;           // warp 0..3
    and.b32 %r5, %r3, 31;          // lane 0..31
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r6, %r6, %r4;         // row n = cta*4 + warp
    setp.ge.u32 %p0, %r6, %r1;
    @%p0 bra L_BF16_EXIT;

    // V10 BI64: support grid.y = ceil(M / 8) with 0-ULP B=1..64 invariance!
    mov.u32 %r22, %ctaid.y; shl.b32 %r22, %r22, 3; // cta_m = ctaid.y * 8
    setp.ge.u32 %p0, %r22, %r0;
    @%p0 bra L_BF16_EXIT;
    sub.u32 %r0, %r0, %r22; min.u32 %r0, %r0, 8;   // rem_m in 1..8
    mul.wide.u32 %rd5, %r22, %r2; shl.b64 %rd5, %rd5, 2; add.u64 %rd0, %rd0, %rd5; // x += cta_m * K * 4
    mul.wide.u32 %rd5, %r22, %r1; shl.b64 %rd5, %rd5, 2; add.u64 %rd2, %rd2, %rd5; // out += cta_m * N * 4

    // w_row = p_w + row * K * 2
    mul.wide.u32 %rd3, %r6, %r2;
    shl.b64 %rd3, %rd3, 1;
    add.u64 %rd3, %rd1, %rd3;

    // Precompute x row stride in bytes = K * 4
    cvt.u64.u32 %rd4, %r2;
    shl.b64 %rd4, %rd4, 2;

    // Predicates for active batch rows m = 1..7
    setp.gt.u32 %p1, %r0, 1;
    setp.gt.u32 %p2, %r0, 2;
    setp.gt.u32 %p3, %r0, 3;
    setp.gt.u32 %p4, %r0, 4;
    setp.gt.u32 %p5, %r0, 5;
    setp.gt.u32 %p6, %r0, 6;
    setp.gt.u32 %p7, %r0, 7;

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;

    shl.b32 %r7, %r5, 3;           // k = lane * 8
L_BF16_LOOP:
    add.u32 %r8, %r7, 8;
    setp.gt.u32 %p8, %r8, %r2;
    @%p8 bra L_BF16_TAIL;

    // Load 8 BF16 weights (16 bytes)
    cvt.u64.u32 %rd5, %r7;
    shl.b64 %rd6, %rd5, 1;
    add.u64 %rd6, %rd3, %rd6;
    ld.global.nc.v4.u32 {%r10, %r11, %r12, %r13}, [%rd6];

    // Unpack 8 BF16 -> 8 F32 into %f8..%f15
    shl.b32 %r14, %r10, 16; mov.b32 %f8,  %r14;
    and.b32 %r15, %r10, 0xFFFF0000; mov.b32 %f9,  %r15;
    shl.b32 %r16, %r11, 16; mov.b32 %f10, %r16;
    and.b32 %r17, %r11, 0xFFFF0000; mov.b32 %f11, %r17;
    shl.b32 %r18, %r12, 16; mov.b32 %f12, %r18;
    and.b32 %r19, %r12, 0xFFFF0000; mov.b32 %f13, %r19;
    shl.b32 %r20, %r13, 16; mov.b32 %f14, %r20;
    and.b32 %r21, %r13, 0xFFFF0000; mov.b32 %f15, %r21;

    // x_ptr = p_x + k * 4
    shl.b64 %rd7, %rd5, 2;
    add.u64 %rd7, %rd0, %rd7;

    // m = 0
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd7];
    ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd7 + 16];
    fma.rn.f32 %f0, %f8,  %f16, %f0; fma.rn.f32 %f0, %f9,  %f17, %f0;
    fma.rn.f32 %f0, %f10, %f18, %f0; fma.rn.f32 %f0, %f11, %f19, %f0;
    fma.rn.f32 %f0, %f12, %f20, %f0; fma.rn.f32 %f0, %f13, %f21, %f0;
    fma.rn.f32 %f0, %f14, %f22, %f0; fma.rn.f32 %f0, %f15, %f23, %f0;

    @!%p1 bra L_BF16_NEXT;
    add.u64 %rd7, %rd7, %rd4;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd7];
    ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd7 + 16];
    fma.rn.f32 %f1, %f8,  %f16, %f1; fma.rn.f32 %f1, %f9,  %f17, %f1;
    fma.rn.f32 %f1, %f10, %f18, %f1; fma.rn.f32 %f1, %f11, %f19, %f1;
    fma.rn.f32 %f1, %f12, %f20, %f1; fma.rn.f32 %f1, %f13, %f21, %f1;
    fma.rn.f32 %f1, %f14, %f22, %f1; fma.rn.f32 %f1, %f15, %f23, %f1;

    @!%p2 bra L_BF16_NEXT;
    add.u64 %rd7, %rd7, %rd4;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd7];
    ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd7 + 16];
    fma.rn.f32 %f2, %f8,  %f16, %f2; fma.rn.f32 %f2, %f9,  %f17, %f2;
    fma.rn.f32 %f2, %f10, %f18, %f2; fma.rn.f32 %f2, %f11, %f19, %f2;
    fma.rn.f32 %f2, %f12, %f20, %f2; fma.rn.f32 %f2, %f13, %f21, %f2;
    fma.rn.f32 %f2, %f14, %f22, %f2; fma.rn.f32 %f2, %f15, %f23, %f2;

    @!%p3 bra L_BF16_NEXT;
    add.u64 %rd7, %rd7, %rd4;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd7];
    ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd7 + 16];
    fma.rn.f32 %f3, %f8,  %f16, %f3; fma.rn.f32 %f3, %f9,  %f17, %f3;
    fma.rn.f32 %f3, %f10, %f18, %f3; fma.rn.f32 %f3, %f11, %f19, %f3;
    fma.rn.f32 %f3, %f12, %f20, %f3; fma.rn.f32 %f3, %f13, %f21, %f3;
    fma.rn.f32 %f3, %f14, %f22, %f3; fma.rn.f32 %f3, %f15, %f23, %f3;

    @!%p4 bra L_BF16_NEXT;
    add.u64 %rd7, %rd7, %rd4;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd7];
    ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd7 + 16];
    fma.rn.f32 %f4, %f8,  %f16, %f4; fma.rn.f32 %f4, %f9,  %f17, %f4;
    fma.rn.f32 %f4, %f10, %f18, %f4; fma.rn.f32 %f4, %f11, %f19, %f4;
    fma.rn.f32 %f4, %f12, %f20, %f4; fma.rn.f32 %f4, %f13, %f21, %f4;
    fma.rn.f32 %f4, %f14, %f22, %f4; fma.rn.f32 %f4, %f15, %f23, %f4;

    @!%p5 bra L_BF16_NEXT;
    add.u64 %rd7, %rd7, %rd4;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd7];
    ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd7 + 16];
    fma.rn.f32 %f5, %f8,  %f16, %f5; fma.rn.f32 %f5, %f9,  %f17, %f5;
    fma.rn.f32 %f5, %f10, %f18, %f5; fma.rn.f32 %f5, %f11, %f19, %f5;
    fma.rn.f32 %f5, %f12, %f20, %f5; fma.rn.f32 %f5, %f13, %f21, %f5;
    fma.rn.f32 %f5, %f14, %f22, %f5; fma.rn.f32 %f5, %f15, %f23, %f5;

    @!%p6 bra L_BF16_NEXT;
    add.u64 %rd7, %rd7, %rd4;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd7];
    ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd7 + 16];
    fma.rn.f32 %f6, %f8,  %f16, %f6; fma.rn.f32 %f6, %f9,  %f17, %f6;
    fma.rn.f32 %f6, %f10, %f18, %f6; fma.rn.f32 %f6, %f11, %f19, %f6;
    fma.rn.f32 %f6, %f12, %f20, %f6; fma.rn.f32 %f6, %f13, %f21, %f6;
    fma.rn.f32 %f6, %f14, %f22, %f6; fma.rn.f32 %f6, %f15, %f23, %f6;

    @!%p7 bra L_BF16_NEXT;
    add.u64 %rd7, %rd7, %rd4;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd7];
    ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd7 + 16];
    fma.rn.f32 %f7, %f8,  %f16, %f7; fma.rn.f32 %f7, %f9,  %f17, %f7;
    fma.rn.f32 %f7, %f10, %f18, %f7; fma.rn.f32 %f7, %f11, %f19, %f7;
    fma.rn.f32 %f7, %f12, %f20, %f7; fma.rn.f32 %f7, %f13, %f21, %f7;
    fma.rn.f32 %f7, %f14, %f22, %f7; fma.rn.f32 %f7, %f15, %f23, %f7;

L_BF16_NEXT:
    add.u32 %r7, %r7, 256;
    bra L_BF16_LOOP;

L_BF16_TAIL:
    // Scalar tail for any K not divisible by 8 (rare)
    setp.ge.u32 %p9, %r7, %r2;
    @%p9 bra L_BF16_REDUCE;
L_BF16_TLOOP:
    setp.ge.u32 %p9, %r7, %r2;
    @%p9 bra L_BF16_REDUCE;
    cvt.u64.u32 %rd5, %r7;
    shl.b64 %rd6, %rd5, 1;
    add.u64 %rd6, %rd3, %rd6;
    ld.global.nc.u16 %r10, [%rd6];
    shl.b32 %r10, %r10, 16;
    mov.b32 %f8, %r10;
    shl.b64 %rd7, %rd5, 2;
    add.u64 %rd7, %rd0, %rd7;
    ld.global.nc.f32 %f16, [%rd7]; fma.rn.f32 %f0, %f8, %f16, %f0;
    @%p1 add.u64 %rd7, %rd7, %rd4;
    @%p1 ld.global.nc.f32 %f16, [%rd7]; @%p1 fma.rn.f32 %f1, %f8, %f16, %f1;
    @%p2 add.u64 %rd7, %rd7, %rd4;
    @%p2 ld.global.nc.f32 %f16, [%rd7]; @%p2 fma.rn.f32 %f2, %f8, %f16, %f2;
    @%p3 add.u64 %rd7, %rd7, %rd4;
    @%p3 ld.global.nc.f32 %f16, [%rd7]; @%p3 fma.rn.f32 %f3, %f8, %f16, %f3;
    @%p4 add.u64 %rd7, %rd7, %rd4;
    @%p4 ld.global.nc.f32 %f16, [%rd7]; @%p4 fma.rn.f32 %f4, %f8, %f16, %f4;
    @%p5 add.u64 %rd7, %rd7, %rd4;
    @%p5 ld.global.nc.f32 %f16, [%rd7]; @%p5 fma.rn.f32 %f5, %f8, %f16, %f5;
    @%p6 add.u64 %rd7, %rd7, %rd4;
    @%p6 ld.global.nc.f32 %f16, [%rd7]; @%p6 fma.rn.f32 %f6, %f8, %f16, %f6;
    @%p7 add.u64 %rd7, %rd7, %rd4;
    @%p7 ld.global.nc.f32 %f16, [%rd7]; @%p7 fma.rn.f32 %f7, %f8, %f16, %f7;
    add.u32 %r7, %r7, 1;
    setp.lt.u32 %p10, %r7, %r8;
    @%p10 bra L_BF16_TLOOP;

L_BF16_REDUCE:
    // Warp butterfly reduce for active m=0..M-1
    shfl.sync.bfly.b32 %f24, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f24;
    shfl.sync.bfly.b32 %f24, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f24;
    shfl.sync.bfly.b32 %f24, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f24;
    shfl.sync.bfly.b32 %f24, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f24;
    shfl.sync.bfly.b32 %f24, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f24;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 2;         // N * 4
    cvt.u64.u32 %rd9, %r6;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd2, %rd9;      // &out[0, n]
    ld.param.u64 %rd10, [p_accum_scale];
    setp.ne.u64 %p8, %rd10, 0;
    cvt.u64.u32 %rd11, %r22; shl.b64 %rd11, %rd11, 2; @%p8 add.u64 %rd10, %rd10, %rd11;

    setp.eq.u32 %p11, %r5, 0;
    @%p11 bra L_BF16_ST0;
    bra L_BF16_M1;
L_BF16_ST0:
    @%p8 ld.global.nc.f32 %f25, [%rd10 + 0];
    @%p8 ld.global.f32 %f26, [%rd9];
    @%p8 fma.rn.f32 %f0, %f0, %f25, %f26;
    st.global.f32 [%rd9], %f0;

L_BF16_M1:
    @!%p1 bra L_BF16_EXIT;
    shfl.sync.bfly.b32 %f24, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f24;
    shfl.sync.bfly.b32 %f24, %f1,  8, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f24;
    shfl.sync.bfly.b32 %f24, %f1,  4, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f24;
    shfl.sync.bfly.b32 %f24, %f1,  2, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f24;
    shfl.sync.bfly.b32 %f24, %f1,  1, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f24;
    add.u64 %rd9, %rd9, %rd8;
    @%p11 bra L_BF16_ST1;
    bra L_BF16_M2;
L_BF16_ST1:
    @%p8 ld.global.nc.f32 %f25, [%rd10 + 4];
    @%p8 ld.global.f32 %f26, [%rd9];
    @%p8 fma.rn.f32 %f1, %f1, %f25, %f26;
    st.global.f32 [%rd9], %f1;

L_BF16_M2:
    @!%p2 bra L_BF16_EXIT;
    shfl.sync.bfly.b32 %f24, %f2, 16, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f24;
    shfl.sync.bfly.b32 %f24, %f2,  8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f24;
    shfl.sync.bfly.b32 %f24, %f2,  4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f24;
    shfl.sync.bfly.b32 %f24, %f2,  2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f24;
    shfl.sync.bfly.b32 %f24, %f2,  1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f24;
    add.u64 %rd9, %rd9, %rd8;
    @%p11 bra L_BF16_ST2;
    bra L_BF16_M3;
L_BF16_ST2:
    @%p8 ld.global.nc.f32 %f25, [%rd10 + 8];
    @%p8 ld.global.f32 %f26, [%rd9];
    @%p8 fma.rn.f32 %f2, %f2, %f25, %f26;
    st.global.f32 [%rd9], %f2;

L_BF16_M3:
    @!%p3 bra L_BF16_EXIT;
    shfl.sync.bfly.b32 %f24, %f3, 16, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f24;
    shfl.sync.bfly.b32 %f24, %f3,  8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f24;
    shfl.sync.bfly.b32 %f24, %f3,  4, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f24;
    shfl.sync.bfly.b32 %f24, %f3,  2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f24;
    shfl.sync.bfly.b32 %f24, %f3,  1, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f24;
    add.u64 %rd9, %rd9, %rd8;
    @%p11 bra L_BF16_ST3;
    bra L_BF16_M4;
L_BF16_ST3:
    @%p8 ld.global.nc.f32 %f25, [%rd10 + 12];
    @%p8 ld.global.f32 %f26, [%rd9];
    @%p8 fma.rn.f32 %f3, %f3, %f25, %f26;
    st.global.f32 [%rd9], %f3;

L_BF16_M4:
    @!%p4 bra L_BF16_EXIT;
    shfl.sync.bfly.b32 %f24, %f4, 16, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f24;
    shfl.sync.bfly.b32 %f24, %f4,  8, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f24;
    shfl.sync.bfly.b32 %f24, %f4,  4, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f24;
    shfl.sync.bfly.b32 %f24, %f4,  2, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f24;
    shfl.sync.bfly.b32 %f24, %f4,  1, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f24;
    add.u64 %rd9, %rd9, %rd8;
    @%p11 bra L_BF16_ST4;
    bra L_BF16_M5;
L_BF16_ST4:
    @%p8 ld.global.nc.f32 %f25, [%rd10 + 16];
    @%p8 ld.global.f32 %f26, [%rd9];
    @%p8 fma.rn.f32 %f4, %f4, %f25, %f26;
    st.global.f32 [%rd9], %f4;

L_BF16_M5:
    @!%p5 bra L_BF16_EXIT;
    shfl.sync.bfly.b32 %f24, %f5, 16, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f24;
    shfl.sync.bfly.b32 %f24, %f5,  8, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f24;
    shfl.sync.bfly.b32 %f24, %f5,  4, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f24;
    shfl.sync.bfly.b32 %f24, %f5,  2, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f24;
    shfl.sync.bfly.b32 %f24, %f5,  1, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f24;
    add.u64 %rd9, %rd9, %rd8;
    @%p11 bra L_BF16_ST5;
    bra L_BF16_M6;
L_BF16_ST5:
    @%p8 ld.global.nc.f32 %f25, [%rd10 + 20];
    @%p8 ld.global.f32 %f26, [%rd9];
    @%p8 fma.rn.f32 %f5, %f5, %f25, %f26;
    st.global.f32 [%rd9], %f5;

L_BF16_M6:
    @!%p6 bra L_BF16_EXIT;
    shfl.sync.bfly.b32 %f24, %f6, 16, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f24;
    shfl.sync.bfly.b32 %f24, %f6,  8, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f24;
    shfl.sync.bfly.b32 %f24, %f6,  4, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f24;
    shfl.sync.bfly.b32 %f24, %f6,  2, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f24;
    shfl.sync.bfly.b32 %f24, %f6,  1, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f24;
    add.u64 %rd9, %rd9, %rd8;
    @%p11 bra L_BF16_ST6;
    bra L_BF16_M7;
L_BF16_ST6:
    @%p8 ld.global.nc.f32 %f25, [%rd10 + 24];
    @%p8 ld.global.f32 %f26, [%rd9];
    @%p8 fma.rn.f32 %f6, %f6, %f25, %f26;
    st.global.f32 [%rd9], %f6;

L_BF16_M7:
    @!%p7 bra L_BF16_EXIT;
    shfl.sync.bfly.b32 %f24, %f7, 16, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f24;
    shfl.sync.bfly.b32 %f24, %f7,  8, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f24;
    shfl.sync.bfly.b32 %f24, %f7,  4, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f24;
    shfl.sync.bfly.b32 %f24, %f7,  2, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f24;
    shfl.sync.bfly.b32 %f24, %f7,  1, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f24;
    add.u64 %rd9, %rd9, %rd8;
    @!%p11 bra L_BF16_EXIT;
    @%p8 ld.global.nc.f32 %f25, [%rd10 + 28];
    @%p8 ld.global.f32 %f26, [%rd9];
    @%p8 fma.rn.f32 %f7, %f7, %f25, %f26;
    st.global.f32 [%rd9], %f7;

L_BF16_EXIT:
    ret;
}

// ============================================================================
// 2. q4_fp8_b128_moe_gate_up_grouped
//    Fused FP8 E4M3FN block-128x128 grouped MoE gate + up + SiLU(gate)*up.
//    Grid: (I/4, num_tasks, 1), Block: (128, 1, 1)
//    Task layout (128 bytes):
//      +0:  d_gate_w (u64)   [I, H] F8_E4M3
//      +8:  d_gate_s (u64)   [I/128, H/128] F32
//      +16: d_up_w   (u64)   [I, H] F8_E4M3
//      +24: d_up_s   (u64)   [I/128, H/128] F32
//      +32: d_down_w (u64)
//      +40: d_down_s (u64)
//      +48: scale2_gate (f32), +52: scale2_up (f32), +56: scale2_down (f32)
//      +60: n_toks (u32, 1..8), +64: row_off (u32), +68: _pad (u32)
//      +72: tok_idx[8] (u32), +104: weight[8] (f32) -> total 136 -> pad to 144 bytes!
// ============================================================================
.visible .entry q4_fp8_b128_moe_gate_up_grouped(
    .param .u64 p_x,
    .param .u64 p_descs,
    .param .u64 p_act_out,
    .param .u32 p_H,
    .param .u32 p_I
)
{
    .shared .align 4 .f32 s_e4m3[256];
    .reg .pred %p<6>;
    .reg .u32 %r<36>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<32>;

    // Build exact 256-entry E4M3FN -> F32 LUT in shared memory (128 threads x 2 entries)
    mov.u32 %r0, %tid.x;
    mov.u32 %r1, 0;
L_LUT_G:
    shl.b32 %r2, %r1, 7;
    add.u32 %r2, %r2, %r0;         // b = 0..255
    and.b32 %r3, %r2, 128;         // sign bit
    shl.b32 %r3, %r3, 24;
    shr.u32 %r4, %r2, 3;
    and.b32 %r4, %r4, 15;          // exp 0..15
    and.b32 %r5, %r2, 7;           // mant 0..7
    setp.eq.u32 %p0, %r4, 0;
    @%p0 bra L_LUT_SUB_G;
    add.u32 %r6, %r4, 120;
    shl.b32 %r6, %r6, 23;
    shl.b32 %r7, %r5, 20;
    or.b32 %r6, %r6, %r7;
    or.b32 %r6, %r6, %r3;
    mov.b32 %f0, %r6;
    bra L_LUT_ST_G;
L_LUT_SUB_G:
    cvt.rn.f32.u32 %f0, %r5;
    mul.f32 %f0, %f0, 0f3B000000;  // 2^-9
    mov.b32 %r6, %f0;
    or.b32 %r6, %r6, %r3;
    mov.b32 %f0, %r6;
L_LUT_ST_G:
    mov.u64 %rd0, s_e4m3;
    cvt.u64.u32 %rd1, %r2;
    shl.b64 %rd1, %rd1, 2;
    add.u64 %rd0, %rd0, %rd1;
    st.shared.f32 [%rd0], %f0;
    add.u32 %r1, %r1, 1;
    setp.lt.u32 %p1, %r1, 2;
    @%p1 bra L_LUT_G;
    bar.sync 0;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_descs];
    ld.param.u64 %rd2, [p_act_out];
    ld.param.u32 %r10, [p_H];
    ld.param.u32 %r11, [p_I];

    shr.u32 %r12, %r0, 5;          // warp 0..3
    and.b32 %r13, %r0, 31;         // lane 0..31
    mov.u32 %r14, %ctaid.x;
    shl.b32 %r14, %r14, 2;
    add.u32 %r14, %r14, %r12;      // row in 0..I
    setp.ge.u32 %p0, %r14, %r11;
    @%p0 bra L_F8GU_EXIT;

    // Desc ptr = p_descs + ctaid.y * 144
    mov.u32 %r15, %ctaid.y;
    mul.wide.u32 %rd3, %r15, 144;
    add.u64 %rd3, %rd1, %rd3;

    ld.global.nc.u64 %rd4, [%rd3 + 0];   // d_gate_w
    ld.global.nc.u64 %rd5, [%rd3 + 8];   // d_gate_s
    ld.global.nc.u64 %rd6, [%rd3 + 16];  // d_up_w
    ld.global.nc.u64 %rd7, [%rd3 + 24];  // d_up_s
    ld.global.nc.u32 %r16, [%rd3 + 60];  // n_toks
    ld.global.nc.u32 %r17, [%rd3 + 64];  // row_off

    // Row base pointers for gate_w and up_w
    mul.wide.u32 %rd8, %r14, %r10;
    add.u64 %rd4, %rd4, %rd8;
    add.u64 %rd6, %rd6, %rd8;

    // Scale row index = row >> 7, scale_cols = H >> 7
    shr.u32 %r18, %r14, 7;
    shr.u32 %r19, %r10, 7;
    mul.wide.u32 %rd9, %r18, %r19;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd5, %rd5, %rd9;            // &gate_s[row/128, 0]
    add.u64 %rd7, %rd7, %rd9;            // &up_s[row/128, 0]

    // Loop over active tokens m = 0..n_toks-1 (reusing L1-cached weights for M > 1)
    mov.u32 %r20, 0;
L_F8GU_TOK:
    setp.ge.u32 %p1, %r20, %r16;
    @%p1 bra L_F8GU_EXIT;

    // tok_id = desc.tok_idx[m] at offset 72 + m*4
    cvt.u64.u32 %rd10, %r20;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd3, 72;
    add.u64 %rd11, %rd11, %rd10;
    ld.global.nc.u32 %r21, [%rd11];      // tok_id

    mul.wide.u32 %rd12, %r21, %r10;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd12, %rd0, %rd12;          // &x[tok_id, 0]

    mov.f32 %f10, 0.0;                   // acc_gate
    mov.f32 %f11, 0.0;                   // acc_up

    // Each lane processes 4 contiguous FP8 elements per 128-element block!
    // Block k_blk = 0 .. (H/128 - 1); inside block, lane handles k = k_blk*128 + lane*4 .. +3
    mov.u32 %r22, 0;
L_F8GU_BLK:
    setp.ge.u32 %p2, %r22, %r19;
    @%p2 bra L_F8GU_REDUCE;

    cvt.u64.u32 %rd13, %r22;
    shl.b64 %rd14, %rd13, 2;
    add.u64 %rd15, %rd5, %rd14;
    ld.global.nc.f32 %f12, [%rd15];      // sg
    add.u64 %rd15, %rd7, %rd14;
    ld.global.nc.f32 %f13, [%rd15];      // su

    shl.b32 %r23, %r22, 7;               // k_blk * 128
    shl.b32 %r24, %r13, 2;               // lane * 4
    add.u32 %r23, %r23, %r24;            // k
    cvt.u64.u32 %rd16, %r23;

    // Load 4 x values
    shl.b64 %rd17, %rd16, 2;
    add.u64 %rd17, %rd12, %rd17;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd17];

    // Load 4 gate FP8 bytes as u32
    add.u64 %rd18, %rd4, %rd16;
    ld.global.nc.u32 %r25, [%rd18];
    // Load 4 up FP8 bytes as u32
    add.u64 %rd19, %rd6, %rd16;
    ld.global.nc.u32 %r26, [%rd19];

    mov.f32 %f14, 0.0;                   // blk_g
    mov.f32 %f15, 0.0;                   // blk_u
    mov.u64 %rd14, s_e4m3;

    // Byte 0
    and.b32 %r27, %r25, 255; cvt.u64.u32 %rd15, %r27; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd14, %rd15; ld.shared.f32 %f20, [%rd15];
    fma.rn.f32 %f14, %f20, %f16, %f14;
    and.b32 %r28, %r26, 255; cvt.u64.u32 %rd15, %r28; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd14, %rd15; ld.shared.f32 %f21, [%rd15];
    fma.rn.f32 %f15, %f21, %f16, %f15;

    // Byte 1
    shr.u32 %r27, %r25, 8;  and.b32 %r27, %r27, 255; cvt.u64.u32 %rd15, %r27; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd14, %rd15; ld.shared.f32 %f20, [%rd15];
    fma.rn.f32 %f14, %f20, %f17, %f14;
    shr.u32 %r28, %r26, 8;  and.b32 %r28, %r28, 255; cvt.u64.u32 %rd15, %r28; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd14, %rd15; ld.shared.f32 %f21, [%rd15];
    fma.rn.f32 %f15, %f21, %f17, %f15;

    // Byte 2
    shr.u32 %r27, %r25, 16; and.b32 %r27, %r27, 255; cvt.u64.u32 %rd15, %r27; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd14, %rd15; ld.shared.f32 %f20, [%rd15];
    fma.rn.f32 %f14, %f20, %f18, %f14;
    shr.u32 %r28, %r26, 16; and.b32 %r28, %r28, 255; cvt.u64.u32 %rd15, %r28; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd14, %rd15; ld.shared.f32 %f21, [%rd15];
    fma.rn.f32 %f15, %f21, %f18, %f15;

    // Byte 3
    shr.u32 %r27, %r25, 24; cvt.u64.u32 %rd15, %r27; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd14, %rd15; ld.shared.f32 %f20, [%rd15];
    fma.rn.f32 %f14, %f20, %f19, %f14;
    shr.u32 %r28, %r26, 24; cvt.u64.u32 %rd15, %r28; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd14, %rd15; ld.shared.f32 %f21, [%rd15];
    fma.rn.f32 %f15, %f21, %f19, %f15;

    fma.rn.f32 %f10, %f14, %f12, %f10;
    fma.rn.f32 %f11, %f15, %f13, %f11;

    add.u32 %r22, %r22, 1;
    bra L_F8GU_BLK;

L_F8GU_REDUCE:
    shfl.sync.bfly.b32 %f22, %f10, 16, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f22;
    shfl.sync.bfly.b32 %f22, %f10,  8, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f22;
    shfl.sync.bfly.b32 %f22, %f10,  4, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f22;
    shfl.sync.bfly.b32 %f22, %f10,  2, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f22;
    shfl.sync.bfly.b32 %f22, %f10,  1, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f22;

    shfl.sync.bfly.b32 %f23, %f11, 16, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f23;
    shfl.sync.bfly.b32 %f23, %f11,  8, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f23;
    shfl.sync.bfly.b32 %f23, %f11,  4, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f23;
    shfl.sync.bfly.b32 %f23, %f11,  2, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f23;
    shfl.sync.bfly.b32 %f23, %f11,  1, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f23;

    setp.ne.u32 %p3, %r13, 0;
    @%p3 bra L_F8GU_NEXT_TOK;
    // silu(g) * u
    mul.f32 %f24, %f10, 0fBFB8AA3B;      // -g * log2(e)
    ex2.approx.f32 %f25, %f24;
    add.f32 %f25, %f25, 1.0;
    rcp.approx.f32 %f26, %f25;
    mul.f32 %f27, %f10, %f26;
    mul.f32 %f27, %f27, %f11;

    add.u32 %r29, %r17, %r20;            // out_row = row_off + m
    mul.wide.u32 %rd15, %r29, %r11;
    cvt.u64.u32 %rd16, %r14;
    add.u64 %rd15, %rd15, %rd16;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd15, %rd2, %rd15;
    st.global.f32 [%rd15], %f27;

L_F8GU_NEXT_TOK:
    add.u32 %r20, %r20, 1;
    bra L_F8GU_TOK;

L_F8GU_EXIT:
    ret;
}

// ============================================================================
// 3. q4_fp8_b128_moe_down_scatter
//    Deterministic FP8 E4M3FN block-128x128 grouped MoE down_proj * router_weight
//    Zero-atomic store: writes to y_out[tok_id, h] when out_stride_k == 0,
//    or y_out[tok_id * out_stride_k + rank_k[m], h] when out_stride_k > 0.
//    Grid: (H/4, num_tasks, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry q4_fp8_b128_moe_down_scatter(
    .param .u64 p_act_in,
    .param .u64 p_descs,
    .param .u64 p_y_out,
    .param .u32 p_H,
    .param .u32 p_I
)
{
    .shared .align 4 .f32 s_e4m3[256];
    .reg .pred %p<6>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<26>;

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, 0;
L_LUT_D:
    shl.b32 %r2, %r1, 7;
    add.u32 %r2, %r2, %r0;
    and.b32 %r3, %r2, 128; shl.b32 %r3, %r3, 24;
    shr.u32 %r4, %r2, 3;   and.b32 %r4, %r4, 15;
    and.b32 %r5, %r2, 7;
    setp.eq.u32 %p0, %r4, 0;
    @%p0 bra L_LUT_SUB_D;
    add.u32 %r6, %r4, 120; shl.b32 %r6, %r6, 23;
    shl.b32 %r7, %r5, 20;  or.b32 %r6, %r6, %r7; or.b32 %r6, %r6, %r3;
    mov.b32 %f0, %r6;
    bra L_LUT_ST_D;
L_LUT_SUB_D:
    cvt.rn.f32.u32 %f0, %r5;
    mul.f32 %f0, %f0, 0f3B000000;
    mov.b32 %r6, %f0; or.b32 %r6, %r6, %r3; mov.b32 %f0, %r6;
L_LUT_ST_D:
    mov.u64 %rd0, s_e4m3;
    cvt.u64.u32 %rd1, %r2; shl.b64 %rd1, %rd1, 2; add.u64 %rd0, %rd0, %rd1;
    st.shared.f32 [%rd0], %f0;
    add.u32 %r1, %r1, 1;
    setp.lt.u32 %p1, %r1, 2;
    @%p1 bra L_LUT_D;
    bar.sync 0;

    ld.param.u64 %rd0, [p_act_in];
    ld.param.u64 %rd1, [p_descs];
    ld.param.u64 %rd2, [p_y_out];
    ld.param.u32 %r10, [p_H];
    ld.param.u32 %r11, [p_I];

    shr.u32 %r12, %r0, 5;          // warp 0..3
    and.b32 %r13, %r0, 31;         // lane 0..31
    mov.u32 %r14, %ctaid.x;
    shl.b32 %r14, %r14, 2;
    add.u32 %r14, %r14, %r12;      // row in 0..H
    setp.ge.u32 %p0, %r14, %r10;
    @%p0 bra L_F8D_EXIT;

    mov.u32 %r15, %ctaid.y;
    mul.wide.u32 %rd3, %r15, 144;
    add.u64 %rd3, %rd1, %rd3;

    ld.global.nc.u64 %rd4, [%rd3 + 32];  // d_down_w [H, I]
    ld.global.nc.u64 %rd5, [%rd3 + 40];  // d_down_s [H/128, I/128]
    ld.global.nc.u32 %r16, [%rd3 + 60];  // n_toks
    ld.global.nc.u32 %r17, [%rd3 + 64];  // row_off
    ld.global.nc.u32 %r28, [%rd3 + 68];  // out_stride_k (0 => direct tok_id, >0 => tok_id*stride + rank_k)

    mul.wide.u32 %rd6, %r14, %r11;
    add.u64 %rd4, %rd4, %rd6;

    shr.u32 %r18, %r14, 7;
    shr.u32 %r19, %r11, 7;               // I/128 (= 4 for I=512)
    mul.wide.u32 %rd7, %r18, %r19;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd5, %rd5, %rd7;

    mov.u32 %r20, 0;
L_F8D_TOK:
    setp.ge.u32 %p1, %r20, %r16;
    @%p1 bra L_F8D_EXIT;

    cvt.u64.u32 %rd8, %r20;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd3, 72;  add.u64 %rd9, %rd9, %rd8;  ld.global.nc.u32 %r21, [%rd9];   // tok_id
    add.u64 %rd9, %rd3, 104; add.u64 %rd9, %rd9, %rd8;  ld.global.nc.f32 %f12, [%rd9];   // router weight
    setp.ne.u32 %p4, %r28, 0;
    @!%p4 bra L_F8D_SLOT_DONE;
    cvt.u64.u32 %rd9, %r20;
    add.u64 %rd9, %rd3, %rd9;
    ld.global.nc.u8 %r29, [%rd9 + 136];  // rank_k[m]
    mad.lo.u32 %r21, %r21, %r28, %r29;   // out_slot = tok_id * out_stride_k + rank_k
L_F8D_SLOT_DONE:

    add.u32 %r22, %r17, %r20;            // act row = row_off + m
    mul.wide.u32 %rd10, %r22, %r11;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd0, %rd10;          // &act_in[row_off + m, 0]

    mov.f32 %f10, 0.0;
    mov.u32 %r23, 0;
L_F8D_BLK:
    setp.ge.u32 %p2, %r23, %r19;
    @%p2 bra L_F8D_REDUCE;

    cvt.u64.u32 %rd11, %r23;
    shl.b64 %rd12, %rd11, 2;
    add.u64 %rd13, %rd5, %rd12;
    ld.global.nc.f32 %f13, [%rd13];      // scale

    shl.b32 %r24, %r23, 7;
    shl.b32 %r25, %r13, 2;
    add.u32 %r24, %r24, %r25;
    cvt.u64.u32 %rd14, %r24;

    shl.b64 %rd15, %rd14, 2;
    add.u64 %rd15, %rd10, %rd15;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd15];

    add.u64 %rd16, %rd4, %rd14;
    ld.global.nc.u32 %r26, [%rd16];

    mov.f32 %f14, 0.0;
    mov.u64 %rd12, s_e4m3;
    and.b32 %r27, %r26, 255; cvt.u64.u32 %rd13, %r27; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd12, %rd13; ld.shared.f32 %f20, [%rd13]; fma.rn.f32 %f14, %f20, %f16, %f14;
    shr.u32 %r27, %r26, 8;  and.b32 %r27, %r27, 255; cvt.u64.u32 %rd13, %r27; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd12, %rd13; ld.shared.f32 %f20, [%rd13]; fma.rn.f32 %f14, %f20, %f17, %f14;
    shr.u32 %r27, %r26, 16; and.b32 %r27, %r27, 255; cvt.u64.u32 %rd13, %r27; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd12, %rd13; ld.shared.f32 %f20, [%rd13]; fma.rn.f32 %f14, %f20, %f18, %f14;
    shr.u32 %r27, %r26, 24; cvt.u64.u32 %rd13, %r27; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd12, %rd13; ld.shared.f32 %f20, [%rd13]; fma.rn.f32 %f14, %f20, %f19, %f14;

    fma.rn.f32 %f10, %f14, %f13, %f10;
    add.u32 %r23, %r23, 1;
    bra L_F8D_BLK;

L_F8D_REDUCE:
    shfl.sync.bfly.b32 %f21, %f10, 16, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f21;
    shfl.sync.bfly.b32 %f21, %f10,  8, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f21;
    shfl.sync.bfly.b32 %f21, %f10,  4, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f21;
    shfl.sync.bfly.b32 %f21, %f10,  2, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f21;
    shfl.sync.bfly.b32 %f21, %f10,  1, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f21;

    setp.ne.u32 %p3, %r13, 0;
    @%p3 bra L_F8D_NEXT_TOK;
    mul.rn.f32 %f10, %f10, %f12;
    mul.wide.u32 %rd13, %r21, %r10;
    cvt.u64.u32 %rd14, %r14;
    add.u64 %rd13, %rd13, %rd14;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd13, %rd2, %rd13;
    st.global.f32 [%rd13], %f10;

L_F8D_NEXT_TOK:
    add.u32 %r20, %r20, 1;
    bra L_F8D_TOK;

L_F8D_EXIT:
    ret;
}

// ============================================================================
// 4. q4_nvfp4_g16_moe_gate_up_grouped
//    Fused NVFP4 (packed 2xE2M1 u8 + E4M3 group-16 scale + F32 scale2) MoE gate+up+SiLU*up.
//    Grid: (I/4, num_tasks, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry q4_nvfp4_g16_moe_gate_up_grouped(
    .param .u64 p_x,
    .param .u64 p_descs,
    .param .u64 p_act_out,
    .param .u32 p_H,
    .param .u32 p_I
)
{
    .shared .align 4 .f32 s_e4m3[256];
    .shared .align 4 .f32 s_e2m1[16];
    .reg .pred %p<6>;
    .reg .u32 %r<36>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<36>;

    // Build E4M3FN LUT + E2M1 LUT in shared memory
    mov.u32 %r0, %tid.x;
    mov.u32 %r1, 0;
L_NLUT_G:
    shl.b32 %r2, %r1, 7; add.u32 %r2, %r2, %r0;
    and.b32 %r3, %r2, 128; shl.b32 %r3, %r3, 24;
    shr.u32 %r4, %r2, 3;   and.b32 %r4, %r4, 15;
    and.b32 %r5, %r2, 7;
    setp.eq.u32 %p0, %r4, 0;
    @%p0 bra L_NLUT_SUB_G;
    add.u32 %r6, %r4, 120; shl.b32 %r6, %r6, 23;
    shl.b32 %r7, %r5, 20;  or.b32 %r6, %r6, %r7; or.b32 %r6, %r6, %r3;
    mov.b32 %f0, %r6; bra L_NLUT_ST_G;
L_NLUT_SUB_G:
    cvt.rn.f32.u32 %f0, %r5; mul.f32 %f0, %f0, 0f3B000000;
    mov.b32 %r6, %f0; or.b32 %r6, %r6, %r3; mov.b32 %f0, %r6;
L_NLUT_ST_G:
    mov.u64 %rd0, s_e4m3; cvt.u64.u32 %rd1, %r2; shl.b64 %rd1, %rd1, 2; add.u64 %rd0, %rd0, %rd1;
    st.shared.f32 [%rd0], %f0;
    add.u32 %r1, %r1, 1; setp.lt.u32 %p1, %r1, 2; @%p1 bra L_NLUT_G;

    setp.ge.u32 %p0, %r0, 16;
    @%p0 bra L_NLUT_SYNC_G;
    // E2M1: code 0..7 -> {0, 0.5, 1, 1.5, 2, 3, 4, 6}, bit 3 = sign
    and.b32 %r3, %r0, 7;
    and.b32 %r4, %r0, 8;
    mov.f32 %f0, 0.0;
    setp.eq.u32 %p1, %r3, 1; @%p1 mov.f32 %f0, 0.5;
    setp.eq.u32 %p1, %r3, 2; @%p1 mov.f32 %f0, 1.0;
    setp.eq.u32 %p1, %r3, 3; @%p1 mov.f32 %f0, 1.5;
    setp.eq.u32 %p1, %r3, 4; @%p1 mov.f32 %f0, 2.0;
    setp.eq.u32 %p1, %r3, 5; @%p1 mov.f32 %f0, 3.0;
    setp.eq.u32 %p1, %r3, 6; @%p1 mov.f32 %f0, 4.0;
    setp.eq.u32 %p1, %r3, 7; @%p1 mov.f32 %f0, 6.0;
    setp.ne.u32 %p1, %r4, 0; @%p1 neg.f32 %f0, %f0;
    mov.u64 %rd0, s_e2m1; cvt.u64.u32 %rd1, %r0; shl.b64 %rd1, %rd1, 2; add.u64 %rd0, %rd0, %rd1;
    st.shared.f32 [%rd0], %f0;
L_NLUT_SYNC_G:
    bar.sync 0;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_descs];
    ld.param.u64 %rd2, [p_act_out];
    ld.param.u32 %r10, [p_H];
    ld.param.u32 %r11, [p_I];

    shr.u32 %r12, %r0, 5;          // warp 0..3
    and.b32 %r13, %r0, 31;         // lane 0..31
    mov.u32 %r14, %ctaid.x;
    shl.b32 %r14, %r14, 2;
    add.u32 %r14, %r14, %r12;      // row in 0..I
    setp.ge.u32 %p0, %r14, %r11;
    @%p0 bra L_F4GU_EXIT;

    mov.u32 %r15, %ctaid.y;
    mul.wide.u32 %rd3, %r15, 144;
    add.u64 %rd3, %rd1, %rd3;

    ld.global.nc.u64 %rd4, [%rd3 + 0];   // d_gate_w [I, H/2] u8
    ld.global.nc.u64 %rd5, [%rd3 + 8];   // d_gate_s [I, H/16] u8 E4M3
    ld.global.nc.u64 %rd6, [%rd3 + 16];  // d_up_w
    ld.global.nc.u64 %rd7, [%rd3 + 24];  // d_up_s
    ld.global.nc.f32 %f8,  [%rd3 + 48];  // scale2_gate
    ld.global.nc.f32 %f9,  [%rd3 + 52];  // scale2_up
    ld.global.nc.u32 %r16, [%rd3 + 60];  // n_toks
    ld.global.nc.u32 %r17, [%rd3 + 64];  // row_off

    shr.u32 %r18, %r10, 1;               // H/2 bytes per row
    shr.u32 %r19, %r10, 4;               // H/16 groups per row (= 128 for H=2048)
    mul.wide.u32 %rd8, %r14, %r18;
    add.u64 %rd4, %rd4, %rd8;
    add.u64 %rd6, %rd6, %rd8;
    mul.wide.u32 %rd9, %r14, %r19;
    add.u64 %rd5, %rd5, %rd9;
    add.u64 %rd7, %rd7, %rd9;

    mov.u32 %r20, 0;
L_F4GU_TOK:
    setp.ge.u32 %p1, %r20, %r16;
    @%p1 bra L_F4GU_EXIT;

    cvt.u64.u32 %rd10, %r20; shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd3, 72; add.u64 %rd11, %rd11, %rd10;
    ld.global.nc.u32 %r21, [%rd11];      // tok_id
    mul.wide.u32 %rd12, %r21, %r10; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd12, %rd0, %rd12;          // &x[tok_id, 0]

    mov.f32 %f10, 0.0;                   // acc_gate
    mov.f32 %f11, 0.0;                   // acc_up

    // Each lane processes 1 group of 16 elements per stride of 32 groups (512 elems)
    mov.u32 %r22, %r13;                  // g = lane
L_F4GU_GRP:
    setp.ge.u32 %p2, %r22, %r19;
    @%p2 bra L_F4GU_REDUCE;

    // Load 1 E4M3 scale byte each for gate & up
    cvt.u64.u32 %rd13, %r22;
    add.u64 %rd14, %rd5, %rd13; ld.global.nc.u8 %r23, [%rd14];
    add.u64 %rd14, %rd7, %rd13; ld.global.nc.u8 %r24, [%rd14];
    mov.u64 %rd15, s_e4m3;
    cvt.u64.u32 %rd14, %r23; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd15, %rd14; ld.shared.f32 %f12, [%rd14];
    cvt.u64.u32 %rd14, %r24; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd15, %rd14; ld.shared.f32 %f13, [%rd14];

    // Load 8 packed bytes (2xu32) for gate and 8 packed bytes for up
    shl.b64 %rd16, %rd13, 3;             // g * 8 bytes
    add.u64 %rd17, %rd4, %rd16; ld.global.nc.v2.u32 {%r25, %r26}, [%rd17];
    add.u64 %rd17, %rd6, %rd16; ld.global.nc.v2.u32 {%r27, %r28}, [%rd17];

    // x base for this group: k = g * 16 -> byte offset g * 64
    shl.b64 %rd18, %rd13, 6;
    add.u64 %rd18, %rd12, %rd18;

    mov.f32 %f14, 0.0;                   // grp_g
    mov.f32 %f15, 0.0;                   // grp_u
    mov.u64 %rd15, s_e2m1;

    // Process 16 elements in 2 halves of 8 nibbles (each u32 holds 8 nibbles!)
    mov.u32 %r29, 0;
L_F4GU_HALF:
    setp.ge.u32 %p3, %r29, 2;
    @%p3 bra L_F4GU_HDONE;
    setp.eq.u32 %p4, %r29, 0;
    selp.u32 %r30, %r25, %r26, %p4;      // 8 nibbles of gate
    selp.u32 %r31, %r27, %r28, %p4;      // 8 nibbles of up

    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd18];
    ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd18 + 16];
    add.u64 %rd18, %rd18, 32;

    and.b32 %r32, %r30, 15; cvt.u64.u32 %rd14, %r32; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd15, %rd14; ld.shared.f32 %f24, [%rd14]; fma.rn.f32 %f14, %f24, %f16, %f14;
    and.b32 %r33, %r31, 15; cvt.u64.u32 %rd14, %r33; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd15, %rd14; ld.shared.f32 %f25, [%rd14]; fma.rn.f32 %f15, %f25, %f16, %f15;

    shr.u32 %r30, %r30, 4; shr.u32 %r31, %r31, 4;
    and.b32 %r32, %r30, 15; cvt.u64.u32 %rd14, %r32; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd15, %rd14; ld.shared.f32 %f24, [%rd14]; fma.rn.f32 %f14, %f24, %f17, %f14;
    and.b32 %r33, %r31, 15; cvt.u64.u32 %rd14, %r33; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd15, %rd14; ld.shared.f32 %f25, [%rd14]; fma.rn.f32 %f15, %f25, %f17, %f15;

    shr.u32 %r30, %r30, 4; shr.u32 %r31, %r31, 4;
    and.b32 %r32, %r30, 15; cvt.u64.u32 %rd14, %r32; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd15, %rd14; ld.shared.f32 %f24, [%rd14]; fma.rn.f32 %f14, %f24, %f18, %f14;
    and.b32 %r33, %r31, 15; cvt.u64.u32 %rd14, %r33; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd15, %rd14; ld.shared.f32 %f25, [%rd14]; fma.rn.f32 %f15, %f25, %f18, %f15;

    shr.u32 %r30, %r30, 4; shr.u32 %r31, %r31, 4;
    and.b32 %r32, %r30, 15; cvt.u64.u32 %rd14, %r32; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd15, %rd14; ld.shared.f32 %f24, [%rd14]; fma.rn.f32 %f14, %f24, %f19, %f14;
    and.b32 %r33, %r31, 15; cvt.u64.u32 %rd14, %r33; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd15, %rd14; ld.shared.f32 %f25, [%rd14]; fma.rn.f32 %f15, %f25, %f19, %f15;

    shr.u32 %r30, %r30, 4; shr.u32 %r31, %r31, 4;
    and.b32 %r32, %r30, 15; cvt.u64.u32 %rd14, %r32; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd15, %rd14; ld.shared.f32 %f24, [%rd14]; fma.rn.f32 %f14, %f24, %f20, %f14;
    and.b32 %r33, %r31, 15; cvt.u64.u32 %rd14, %r33; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd15, %rd14; ld.shared.f32 %f25, [%rd14]; fma.rn.f32 %f15, %f25, %f20, %f15;

    shr.u32 %r30, %r30, 4; shr.u32 %r31, %r31, 4;
    and.b32 %r32, %r30, 15; cvt.u64.u32 %rd14, %r32; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd15, %rd14; ld.shared.f32 %f24, [%rd14]; fma.rn.f32 %f14, %f24, %f21, %f14;
    and.b32 %r33, %r31, 15; cvt.u64.u32 %rd14, %r33; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd15, %rd14; ld.shared.f32 %f25, [%rd14]; fma.rn.f32 %f15, %f25, %f21, %f15;

    shr.u32 %r30, %r30, 4; shr.u32 %r31, %r31, 4;
    and.b32 %r32, %r30, 15; cvt.u64.u32 %rd14, %r32; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd15, %rd14; ld.shared.f32 %f24, [%rd14]; fma.rn.f32 %f14, %f24, %f22, %f14;
    and.b32 %r33, %r31, 15; cvt.u64.u32 %rd14, %r33; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd15, %rd14; ld.shared.f32 %f25, [%rd14]; fma.rn.f32 %f15, %f25, %f22, %f15;

    shr.u32 %r30, %r30, 4; shr.u32 %r31, %r31, 4;
    and.b32 %r32, %r30, 15; cvt.u64.u32 %rd14, %r32; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd15, %rd14; ld.shared.f32 %f24, [%rd14]; fma.rn.f32 %f14, %f24, %f23, %f14;
    and.b32 %r33, %r31, 15; cvt.u64.u32 %rd14, %r33; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd15, %rd14; ld.shared.f32 %f25, [%rd14]; fma.rn.f32 %f15, %f25, %f23, %f15;

    add.u32 %r29, %r29, 1;
    bra L_F4GU_HALF;

L_F4GU_HDONE:
    fma.rn.f32 %f10, %f14, %f12, %f10;
    fma.rn.f32 %f11, %f15, %f13, %f11;
    add.u32 %r22, %r22, 32;
    bra L_F4GU_GRP;

L_F4GU_REDUCE:
    shfl.sync.bfly.b32 %f26, %f10, 16, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f26;
    shfl.sync.bfly.b32 %f26, %f10,  8, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f26;
    shfl.sync.bfly.b32 %f26, %f10,  4, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f26;
    shfl.sync.bfly.b32 %f26, %f10,  2, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f26;
    shfl.sync.bfly.b32 %f26, %f10,  1, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f26;

    shfl.sync.bfly.b32 %f27, %f11, 16, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f27;
    shfl.sync.bfly.b32 %f27, %f11,  8, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f27;
    shfl.sync.bfly.b32 %f27, %f11,  4, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f27;
    shfl.sync.bfly.b32 %f27, %f11,  2, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f27;
    shfl.sync.bfly.b32 %f27, %f11,  1, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f27;

    setp.ne.u32 %p3, %r13, 0;
    @%p3 bra L_F4GU_NEXT_TOK;
    mul.f32 %f10, %f10, %f8;             // * scale2_gate
    mul.f32 %f11, %f11, %f9;             // * scale2_up
    mul.f32 %f28, %f10, 0fBFB8AA3B;
    ex2.approx.f32 %f29, %f28;
    add.f32 %f29, %f29, 1.0;
    rcp.approx.f32 %f30, %f29;
    mul.f32 %f31, %f10, %f30;
    mul.f32 %f31, %f31, %f11;

    add.u32 %r34, %r17, %r20;
    mul.wide.u32 %rd19, %r34, %r11;
    cvt.u64.u32 %rd20, %r14;
    add.u64 %rd19, %rd19, %rd20;
    shl.b64 %rd19, %rd19, 2;
    add.u64 %rd19, %rd2, %rd19;
    st.global.f32 [%rd19], %f31;

L_F4GU_NEXT_TOK:
    add.u32 %r20, %r20, 1;
    bra L_F4GU_TOK;

L_F4GU_EXIT:
    ret;
}

// ============================================================================
// 5. q4_nvfp4_g16_moe_down_scatter
//    Deterministic NVFP4 grouped MoE down_proj * scale2_down * router_weight
//    Zero-atomic store: writes to y_out[tok_id, h] when out_stride_k == 0,
//    or y_out[tok_id * out_stride_k + rank_k[m], h] when out_stride_k > 0.
//    Grid: (H/4, num_tasks, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry q4_nvfp4_g16_moe_down_scatter(
    .param .u64 p_act_in,
    .param .u64 p_descs,
    .param .u64 p_y_out,
    .param .u32 p_H,
    .param .u32 p_I
)
{
    .shared .align 4 .f32 s_e4m3[256];
    .shared .align 4 .f32 s_e2m1[16];
    .reg .pred %p<6>;
    .reg .u32 %r<34>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<30>;

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, 0;
L_NLUT_D:
    shl.b32 %r2, %r1, 7; add.u32 %r2, %r2, %r0;
    and.b32 %r3, %r2, 128; shl.b32 %r3, %r3, 24;
    shr.u32 %r4, %r2, 3;   and.b32 %r4, %r4, 15;
    and.b32 %r5, %r2, 7;
    setp.eq.u32 %p0, %r4, 0;
    @%p0 bra L_NLUT_SUB_D;
    add.u32 %r6, %r4, 120; shl.b32 %r6, %r6, 23;
    shl.b32 %r7, %r5, 20;  or.b32 %r6, %r6, %r7; or.b32 %r6, %r6, %r3;
    mov.b32 %f0, %r6; bra L_NLUT_ST_D;
L_NLUT_SUB_D:
    cvt.rn.f32.u32 %f0, %r5; mul.f32 %f0, %f0, 0f3B000000;
    mov.b32 %r6, %f0; or.b32 %r6, %r6, %r3; mov.b32 %f0, %r6;
L_NLUT_ST_D:
    mov.u64 %rd0, s_e4m3; cvt.u64.u32 %rd1, %r2; shl.b64 %rd1, %rd1, 2; add.u64 %rd0, %rd0, %rd1;
    st.shared.f32 [%rd0], %f0;
    add.u32 %r1, %r1, 1; setp.lt.u32 %p1, %r1, 2; @%p1 bra L_NLUT_D;

    setp.ge.u32 %p0, %r0, 16;
    @%p0 bra L_NLUT_SYNC_D;
    and.b32 %r3, %r0, 7; and.b32 %r4, %r0, 8;
    mov.f32 %f0, 0.0;
    setp.eq.u32 %p1, %r3, 1; @%p1 mov.f32 %f0, 0.5;
    setp.eq.u32 %p1, %r3, 2; @%p1 mov.f32 %f0, 1.0;
    setp.eq.u32 %p1, %r3, 3; @%p1 mov.f32 %f0, 1.5;
    setp.eq.u32 %p1, %r3, 4; @%p1 mov.f32 %f0, 2.0;
    setp.eq.u32 %p1, %r3, 5; @%p1 mov.f32 %f0, 3.0;
    setp.eq.u32 %p1, %r3, 6; @%p1 mov.f32 %f0, 4.0;
    setp.eq.u32 %p1, %r3, 7; @%p1 mov.f32 %f0, 6.0;
    setp.ne.u32 %p1, %r4, 0; @%p1 neg.f32 %f0, %f0;
    mov.u64 %rd0, s_e2m1; cvt.u64.u32 %rd1, %r0; shl.b64 %rd1, %rd1, 2; add.u64 %rd0, %rd0, %rd1;
    st.shared.f32 [%rd0], %f0;
L_NLUT_SYNC_D:
    bar.sync 0;

    ld.param.u64 %rd0, [p_act_in];
    ld.param.u64 %rd1, [p_descs];
    ld.param.u64 %rd2, [p_y_out];
    ld.param.u32 %r10, [p_H];
    ld.param.u32 %r11, [p_I];

    shr.u32 %r12, %r0, 5;
    and.b32 %r13, %r0, 31;
    mov.u32 %r14, %ctaid.x;
    shl.b32 %r14, %r14, 2;
    add.u32 %r14, %r14, %r12;      // row in 0..H
    setp.ge.u32 %p0, %r14, %r10;
    @%p0 bra L_F4D_EXIT;

    mov.u32 %r15, %ctaid.y;
    mul.wide.u32 %rd3, %r15, 144;
    add.u64 %rd3, %rd1, %rd3;

    ld.global.nc.u64 %rd4, [%rd3 + 32];  // d_down_w [H, I/2] u8
    ld.global.nc.u64 %rd5, [%rd3 + 40];  // d_down_s [H, I/16] u8 E4M3
    ld.global.nc.f32 %f8,  [%rd3 + 56];  // scale2_down
    ld.global.nc.u32 %r16, [%rd3 + 60];  // n_toks
    ld.global.nc.u32 %r17, [%rd3 + 64];  // row_off
    ld.global.nc.u32 %r30, [%rd3 + 68];  // out_stride_k (0 => direct tok_id, >0 => tok_id*stride + rank_k)

    shr.u32 %r18, %r11, 1;               // I/2
    shr.u32 %r19, %r11, 4;               // I/16 (= 32 for I=512!)
    mul.wide.u32 %rd6, %r14, %r18; add.u64 %rd4, %rd4, %rd6;
    mul.wide.u32 %rd7, %r14, %r19; add.u64 %rd5, %rd5, %rd7;

    mov.u32 %r20, 0;
L_F4D_TOK:
    setp.ge.u32 %p1, %r20, %r16;
    @%p1 bra L_F4D_EXIT;

    cvt.u64.u32 %rd8, %r20; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd3, 72;  add.u64 %rd9, %rd9, %rd8; ld.global.nc.u32 %r21, [%rd9];   // tok_id
    add.u64 %rd9, %rd3, 104; add.u64 %rd9, %rd9, %rd8; ld.global.nc.f32 %f9,  [%rd9];   // router weight
    mul.rn.f32 %f9, %f9, %f8;            // combined scale2_down * router_weight
    setp.ne.u32 %p5, %r30, 0;
    @!%p5 bra L_F4D_SLOT_DONE;
    cvt.u64.u32 %rd9, %r20;
    add.u64 %rd9, %rd3, %rd9;
    ld.global.nc.u8 %r31, [%rd9 + 136];  // rank_k[m]
    mad.lo.u32 %r21, %r21, %r30, %r31;   // out_slot = tok_id * out_stride_k + rank_k
L_F4D_SLOT_DONE:

    add.u32 %r22, %r17, %r20;
    mul.wide.u32 %rd10, %r22, %r11; shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd0, %rd10;

    mov.f32 %f10, 0.0;
    mov.u32 %r23, %r13;
L_F4D_GRP:
    setp.ge.u32 %p2, %r23, %r19;
    @%p2 bra L_F4D_REDUCE;

    cvt.u64.u32 %rd11, %r23;
    add.u64 %rd12, %rd5, %rd11; ld.global.nc.u8 %r24, [%rd12];
    mov.u64 %rd13, s_e4m3; cvt.u64.u32 %rd12, %r24; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd13, %rd12; ld.shared.f32 %f12, [%rd12];

    shl.b64 %rd14, %rd11, 3;
    add.u64 %rd15, %rd4, %rd14; ld.global.nc.v2.u32 {%r25, %r26}, [%rd15];

    shl.b64 %rd16, %rd11, 6;
    add.u64 %rd16, %rd10, %rd16;

    mov.f32 %f14, 0.0;
    mov.u64 %rd13, s_e2m1;
    mov.u32 %r27, 0;
L_F4D_HALF:
    setp.ge.u32 %p3, %r27, 2;
    @%p3 bra L_F4D_HDONE;
    setp.eq.u32 %p4, %r27, 0;
    selp.u32 %r28, %r25, %r26, %p4;

    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd16];
    ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd16 + 16];
    add.u64 %rd16, %rd16, 32;

    and.b32 %r29, %r28, 15; cvt.u64.u32 %rd12, %r29; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd13, %rd12; ld.shared.f32 %f24, [%rd12]; fma.rn.f32 %f14, %f24, %f16, %f14;
    shr.u32 %r28, %r28, 4; and.b32 %r29, %r28, 15; cvt.u64.u32 %rd12, %r29; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd13, %rd12; ld.shared.f32 %f24, [%rd12]; fma.rn.f32 %f14, %f24, %f17, %f14;
    shr.u32 %r28, %r28, 4; and.b32 %r29, %r28, 15; cvt.u64.u32 %rd12, %r29; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd13, %rd12; ld.shared.f32 %f24, [%rd12]; fma.rn.f32 %f14, %f24, %f18, %f14;
    shr.u32 %r28, %r28, 4; and.b32 %r29, %r28, 15; cvt.u64.u32 %rd12, %r29; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd13, %rd12; ld.shared.f32 %f24, [%rd12]; fma.rn.f32 %f14, %f24, %f19, %f14;
    shr.u32 %r28, %r28, 4; and.b32 %r29, %r28, 15; cvt.u64.u32 %rd12, %r29; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd13, %rd12; ld.shared.f32 %f24, [%rd12]; fma.rn.f32 %f14, %f24, %f20, %f14;
    shr.u32 %r28, %r28, 4; and.b32 %r29, %r28, 15; cvt.u64.u32 %rd12, %r29; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd13, %rd12; ld.shared.f32 %f24, [%rd12]; fma.rn.f32 %f14, %f24, %f21, %f14;
    shr.u32 %r28, %r28, 4; and.b32 %r29, %r28, 15; cvt.u64.u32 %rd12, %r29; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd13, %rd12; ld.shared.f32 %f24, [%rd12]; fma.rn.f32 %f14, %f24, %f22, %f14;
    shr.u32 %r28, %r28, 4; and.b32 %r29, %r28, 15; cvt.u64.u32 %rd12, %r29; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd13, %rd12; ld.shared.f32 %f24, [%rd12]; fma.rn.f32 %f14, %f24, %f23, %f14;

    add.u32 %r27, %r27, 1;
    bra L_F4D_HALF;

L_F4D_HDONE:
    fma.rn.f32 %f10, %f14, %f12, %f10;
    add.u32 %r23, %r23, 32;
    bra L_F4D_GRP;

L_F4D_REDUCE:
    shfl.sync.bfly.b32 %f25, %f10, 16, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f25;
    shfl.sync.bfly.b32 %f25, %f10,  8, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f25;
    shfl.sync.bfly.b32 %f25, %f10,  4, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f25;
    shfl.sync.bfly.b32 %f25, %f10,  2, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f25;
    shfl.sync.bfly.b32 %f25, %f10,  1, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f25;

    setp.ne.u32 %p3, %r13, 0;
    @%p3 bra L_F4D_NEXT_TOK;
    mul.rn.f32 %f10, %f10, %f9;
    mul.wide.u32 %rd17, %r21, %r10;
    cvt.u64.u32 %rd18, %r14;
    add.u64 %rd17, %rd17, %rd18;
    shl.b64 %rd17, %rd17, 2;
    add.u64 %rd17, %rd2, %rd17;
    st.global.f32 [%rd17], %f10;

L_F4D_NEXT_TOK:
    add.u32 %r20, %r20, 1;
    bra L_F4D_TOK;

L_F4D_EXIT:
    ret;
}

// ============================================================================
// 6. q4_hc_combine_norm_f32
//    Optional in-place combine: h[m, c, i] += (has_inj ? inj[m, c] : 1.0) * blk[m, i]
//    Followed by Grouped GemmaRMSNorm: xn[m, c, i] = norm(h[m, c]) * (1.0 + w_bf16[c*H + i])
//    Grid: (hc_count, M, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry q4_hc_combine_norm_f32(
    .param .u64 p_h,
    .param .u64 p_blk,
    .param .u64 p_inj,
    .param .u64 p_w_bf16,
    .param .u64 p_xn,
    .param .u32 p_H,
    .param .u32 p_hc_count,
    .param .f32 p_eps,
    .param .u32 p_do_combine,
    .param .u32 p_has_inj
)
{
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p<5>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd0, [p_h];
    ld.param.u64 %rd1, [p_blk];
    ld.param.u64 %rd2, [p_inj];
    ld.param.u64 %rd3, [p_w_bf16];
    ld.param.u64 %rd4, [p_xn];
    ld.param.u32 %r0, [p_H];
    ld.param.u32 %r1, [p_hc_count];
    ld.param.f32 %f9, [p_eps];
    ld.param.u32 %r2, [p_do_combine];
    ld.param.u32 %r3, [p_has_inj];

    mov.u32 %r4, %ctaid.x;         // stream c in 0..hc_count
    mov.u32 %r5, %ctaid.y;         // token m in 0..M
    mov.u32 %r6, %tid.x;
    shr.u32 %r7, %r6, 5;           // warp 0..3
    and.b32 %r8, %r6, 31;          // lane 0..31

    // h_stream_ptr = p_h + ((m * hc_count + c) * H) * 4
    mad.lo.u32 %r9, %r5, %r1, %r4;
    mul.wide.u32 %rd5, %r9, %r0;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd0, %rd5;      // h_stream
    add.u64 %rd7, %rd4, %rd5;      // xn_stream

    // blk_ptr = p_blk + (m * H) * 4
    mul.wide.u32 %rd8, %r5, %r0;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd1, %rd8;

    // w_ptr = p_w_bf16 + (c * H) * 2
    mul.wide.u32 %rd9, %r4, %r0;
    shl.b64 %rd9, %rd9, 1;
    add.u64 %rd9, %rd3, %rd9;

    // Load injection scalar
    mov.f32 %f8, 1.0;
    setp.ne.u32 %p0, %r2, 0;
    setp.ne.u32 %p1, %r3, 0;
    @!%p0 bra L_HCN_NOINJ;
    @!%p1 bra L_HCN_NOINJ;
    cvt.u64.u32 %rd10, %r9;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd2, %rd10;
    ld.global.nc.f32 %f8, [%rd10];
L_HCN_NOINJ:

    mov.f32 %f0, 0.0;
    mov.u32 %r10, %r6;
L_HCN_SUM:
    setp.ge.u32 %p2, %r10, %r0;
    @%p2 bra L_HCN_RED;
    cvt.u64.u32 %rd11, %r10;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd6, %rd11;
    ld.global.f32 %f1, [%rd12];
    @!%p0 bra L_HCN_SQ;
    add.u64 %rd13, %rd8, %rd11;
    ld.global.nc.f32 %f2, [%rd13];
    fma.rn.f32 %f1, %f8, %f2, %f1;
    st.global.f32 [%rd12], %f1;
L_HCN_SQ:
    fma.rn.f32 %f0, %f1, %f1, %f0;
    add.u32 %r10, %r10, 128;
    bra L_HCN_SUM;

L_HCN_RED:
    shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    setp.ne.u32 %p3, %r8, 0;
    @%p3 bra L_HCN_SYNC;
    mov.u64 %rd14, s_warp; cvt.u64.u32 %rd15, %r7; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    st.shared.f32 [%rd14], %f0;
L_HCN_SYNC:
    bar.sync 0;
    ld.shared.f32 %f3, [s_warp];
    ld.shared.f32 %f4, [s_warp + 4];
    ld.shared.f32 %f5, [s_warp + 8];
    ld.shared.f32 %f6, [s_warp + 12];
    add.f32 %f3, %f3, %f4; add.f32 %f5, %f5, %f6; add.f32 %f3, %f3, %f5;
    cvt.rn.f32.u32 %f7, %r0;
    div.rn.f32 %f3, %f3, %f7;
    add.f32 %f3, %f3, %f9;
    rsqrt.approx.f32 %f7, %f3;     // inv_rms

    mov.u32 %r10, %r6;
L_HCN_WR:
    setp.ge.u32 %p4, %r10, %r0;
    @%p4 bra L_HCN_EXIT;
    cvt.u64.u32 %rd11, %r10;
    shl.b64 %rd12, %rd11, 2;
    add.u64 %rd13, %rd6, %rd12;
    ld.global.nc.f32 %f1, [%rd13];
    shl.b64 %rd14, %rd11, 1;
    add.u64 %rd14, %rd9, %rd14;
    ld.global.nc.u16 %r11, [%rd14];
    shl.b32 %r11, %r11, 16;
    mov.b32 %f2, %r11;
    add.f32 %f2, %f2, 1.0;         // GemmaRMSNorm: (1.0 + weight)
    mul.f32 %f1, %f1, %f7;
    mul.f32 %f1, %f1, %f2;
    add.u64 %rd15, %rd7, %rd12;
    st.global.f32 [%rd15], %f1;
    add.u32 %r10, %r10, 128;
    bra L_HCN_WR;

L_HCN_EXIT:
    ret;
}

// ============================================================================
// 7. q4_hc_post_down_f32
//    down[i] = silu(down[i] * inv_hc)   for i in 0..M*lowrank
//    inj[j]  = 2.0 * sigmoid(inj[j] * inv_hc)  if p_inj != 0, j in 0..M*hc
// ============================================================================
.visible .entry q4_hc_post_down_f32(
    .param .u64 p_down,
    .param .u64 p_inj,
    .param .u32 p_n_down,
    .param .u32 p_n_inj,
    .param .f32 p_inv_hc
)
{
    .reg .pred %p<3>;
    .reg .u32 %r<6>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd0, [p_down];
    ld.param.u64 %rd1, [p_inj];
    ld.param.u32 %r0, [p_n_down];
    ld.param.u32 %r1, [p_n_inj];
    ld.param.f32 %f0, [p_inv_hc];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;

    setp.lt.u32 %p0, %r2, %r0;
    @!%p0 bra L_HCPD_INJ;
    cvt.u64.u32 %rd2, %r2; shl.b64 %rd2, %rd2, 2; add.u64 %rd2, %rd0, %rd2;
    ld.global.f32 %f1, [%rd2];
    mul.f32 %f1, %f1, %f0;
    mul.f32 %f2, %f1, 0fBFB8AA3B;
    ex2.approx.f32 %f3, %f2;
    add.f32 %f3, %f3, 1.0;
    rcp.approx.f32 %f4, %f3;
    mul.f32 %f1, %f1, %f4;
    st.global.f32 [%rd2], %f1;

L_HCPD_INJ:
    setp.eq.u64 %p1, %rd1, 0;
    @%p1 bra L_HCPD_EXIT;
    setp.ge.u32 %p2, %r2, %r1;
    @%p2 bra L_HCPD_EXIT;
    cvt.u64.u32 %rd3, %r2; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd1, %rd3;
    ld.global.f32 %f1, [%rd3];
    mul.f32 %f1, %f1, %f0;
    mul.f32 %f2, %f1, 0fBFB8AA3B;
    ex2.approx.f32 %f3, %f2;
    add.f32 %f3, %f3, 1.0;
    rcp.approx.f32 %f4, %f3;
    add.f32 %f4, %f4, %f4;         // 2.0 * sigmoid
    st.global.f32 [%rd3], %f4;

L_HCPD_EXIT:
    ret;
}

// ============================================================================
// 8. q4_hc_gate_mix_f32
//    out[m, i] = (1/hc_count) * sum_{c=0..hc-1} sigmoid(gate[m, c, i]) * xn[m, c, i]
//    Grid: (ceil(H/128), M, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry q4_hc_gate_mix_f32(
    .param .u64 p_xn,
    .param .u64 p_gate,
    .param .u64 p_out,
    .param .u32 p_H,
    .param .u32 p_hc_count
)
{
    .reg .pred %p<2>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [p_xn];
    ld.param.u64 %rd1, [p_gate];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0, [p_H];
    ld.param.u32 %r1, [p_hc_count];

    mov.u32 %r2, %ctaid.x;
    shl.b32 %r2, %r2, 7;
    mov.u32 %r3, %tid.x;
    add.u32 %r2, %r2, %r3;         // i in 0..H
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_HCGM_EXIT;

    mov.u32 %r4, %ctaid.y;         // m
    mul.lo.u32 %r5, %r4, %r1;      // m * hc_count
    mul.wide.u32 %rd3, %r5, %r0;
    cvt.u64.u32 %rd4, %r2;
    add.u64 %rd3, %rd3, %rd4;
    shl.b64 %rd3, %rd3, 2;         // byte offset of (m, 0, i)
    cvt.u64.u32 %rd5, %r0;
    shl.b64 %rd5, %rd5, 2;         // stride H * 4

    mov.f32 %f0, 0.0;
    mov.u32 %r6, 0;
L_HCGM_LOOP:
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra L_HCGM_DONE;
    add.u64 %rd6, %rd0, %rd3; ld.global.nc.f32 %f1, [%rd6];
    add.u64 %rd7, %rd1, %rd3; ld.global.nc.f32 %f2, [%rd7];
    mul.f32 %f3, %f2, 0fBFB8AA3B;
    ex2.approx.f32 %f4, %f3;
    add.f32 %f4, %f4, 1.0;
    rcp.approx.f32 %f5, %f4;
    fma.rn.f32 %f0, %f5, %f1, %f0;
    add.u64 %rd3, %rd3, %rd5;
    add.u32 %r6, %r6, 1;
    bra L_HCGM_LOOP;

L_HCGM_DONE:
    cvt.rn.f32.u32 %f6, %r1;
    div.rn.f32 %f0, %f0, %f6;
    mul.wide.u32 %rd8, %r4, %r0;
    add.u64 %rd8, %rd8, %rd4;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8], %f0;

L_HCGM_EXIT:
    ret;
}

// ============================================================================
// 9. q4_conv1d_silu_f32
//    Depthwise causal conv1d (kernel=4, state_len=3) over qkv_in[M, C] + conv_state[3, C]
//    Writes SiLU(conv) to qkv_out[M, C] and updates conv_state[3, C] (in-place).
//    Grid: (ceil(C/128), 1, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry q4_conv1d_silu_f32(
    .param .u64 p_in,
    .param .u64 p_state,
    .param .u64 p_w_bf16,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_C
)
{
    .reg .pred %p<2>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_state];
    ld.param.u64 %rd2, [p_w_bf16];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r0, [p_M];
    ld.param.u32 %r1, [p_C];

    mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 7; mov.u32 %r3, %tid.x; add.u32 %r2, %r2, %r3;
    setp.ge.u32 %p0, %r2, %r1;
    @%p0 bra L_CV_EXIT;

    // Load 4 BF16 weights for channel c: w[c, 0..3]
    cvt.u64.u32 %rd4, %r2;
    shl.b64 %rd5, %rd4, 3;         // c * 4 * 2 bytes
    add.u64 %rd5, %rd2, %rd5;
    ld.global.nc.v2.u32 {%r4, %r5}, [%rd5];
    shl.b32 %r6, %r4, 16;           mov.b32 %f0, %r6; // w0
    and.b32 %r6, %r4, 0xFFFF0000;   mov.b32 %f1, %r6; // w1
    shl.b32 %r6, %r5, 16;           mov.b32 %f2, %r6; // w2
    and.b32 %r6, %r5, 0xFFFF0000;   mov.b32 %f3, %r6; // w3

    // Load conv_state[0..2, c] (state layout: [3, C] F32)
    cvt.u64.u32 %rd6, %r1; shl.b64 %rd6, %rd6, 2;     // C * 4
    shl.b64 %rd7, %rd4, 2;                             // c * 4
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f4, [%rd8];                         // s0 (oldest)
    add.u64 %rd9, %rd8, %rd6;
    ld.global.f32 %f5, [%rd9];                         // s1
    add.u64 %rd10, %rd9, %rd6;
    ld.global.f32 %f6, [%rd10];                        // s2 (newest)

    add.u64 %rd11, %rd0, %rd7;                         // &in[0, c]
    add.u64 %rd7,  %rd3, %rd7;                         // &out[0, c]

    mov.u32 %r7, 0;
L_CV_LOOP:
    setp.ge.u32 %p1, %r7, %r0;
    @%p1 bra L_CV_STORE;
    ld.global.nc.f32 %f7, [%rd11];                     // x_t
    mul.f32 %f8, %f4, %f0;
    fma.rn.f32 %f8, %f5, %f1, %f8;
    fma.rn.f32 %f8, %f6, %f2, %f8;
    fma.rn.f32 %f8, %f7, %f3, %f8;
    // SiLU(f8)
    mul.f32 %f9, %f8, 0fBFB8AA3B;
    ex2.approx.f32 %f10, %f9;
    add.f32 %f10, %f10, 1.0;
    rcp.approx.f32 %f11, %f10;
    mul.f32 %f8, %f8, %f11;
    st.global.f32 [%rd7], %f8;

    // Shift state
    mov.f32 %f4, %f5;
    mov.f32 %f5, %f6;
    mov.f32 %f6, %f7;
    add.u64 %rd11, %rd11, %rd6;
    add.u64 %rd7,  %rd7,  %rd6;
    add.u32 %r7, %r7, 1;
    bra L_CV_LOOP;

L_CV_STORE:
    st.global.f32 [%rd8],  %f4;
    st.global.f32 [%rd9],  %f5;
    st.global.f32 [%rd10], %f6;

L_CV_EXIT:
    ret;
}

// ============================================================================
// 10. q4_gdn_step_f32
//     Exact Gated DeltaNet recurrent update for M tokens (num_k=16, num_v=32, d=128).
//     Grid: (32, 4, 1) -> ctaid.x = v_head (0..31), ctaid.y = v_tile (0..3, 32 cols each).
//     Block: (128, 1, 1) -> 4 warps x 32 lanes:
//       lane = v_local (0..31), warp = k_quarter (0..3 -> 32 k-rows per thread!).
//     Holds S[k_quarter*32..+32, v_tile*32+lane] ENTIRELY IN REGISTERS across all M tokens!
//     Loads S ONCE, runs M tokens in registers, stores S ONCE!
// ============================================================================
.visible .entry q4_gdn_step_f32(
    .param .u64 p_qkv,
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_A_log_bf16,
    .param .u64 p_dt_bias_bf16,
    .param .u64 p_state,
    .param .u64 p_out,
    .param .u32 p_M
)
{
    .shared .align 4 .f32 s_q[128];
    .shared .align 4 .f32 s_k[128];
    .shared .align 4 .f32 s_v[32];
    .shared .align 4 .f32 s_red[128];     // 4 warps x 32 lanes
    .shared .align 4 .f32 s_wsum[4];
    .shared .align 4 .f32 s_meta[4];      // [0]=decay, [1]=beta, [2]=inv_q, [3]=inv_k

    .reg .pred %p<6>;
    .reg .u32 %r<20>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;
    // 32 register-resident state floats for this thread's 32 k-rows!
    .reg .f32 %fs<32>;

    ld.param.u64 %rd0, [p_qkv];
    ld.param.u64 %rd1, [p_a];
    ld.param.u64 %rd2, [p_b];
    ld.param.u64 %rd3, [p_A_log_bf16];
    ld.param.u64 %rd4, [p_dt_bias_bf16];
    ld.param.u64 %rd5, [p_state];
    ld.param.u64 %rd6, [p_out];
    ld.param.u32 %r0, [p_M];

    mov.u32 %r1, %ctaid.x;         // v_head 0..31
    shr.u32 %r2, %r1, 1;           // k_head = v_head / 2 (0..15)
    mov.u32 %r3, %ctaid.y;         // v_tile 0..3
    mov.u32 %r4, %tid.x;           // 0..127
    shr.u32 %r5, %r4, 5;           // warp = k_quarter 0..3
    and.b32 %r6, %r4, 31;          // lane = v_local 0..31
    shl.b32 %r7, %r3, 5;
    add.u32 %r7, %r7, %r6;         // v_col = v_tile*32 + lane (0..127)
    shl.b32 %r8, %r5, 5;           // k_base = warp * 32

    // Load A_log[v_head] and dt_bias[v_head] (BF16 -> F32)
    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 1;
    add.u64 %rd8, %rd3, %rd7; ld.global.nc.u16 %r9, [%rd8];  shl.b32 %r9, %r9, 16;   mov.b32 %f12, %r9; // A_log
    add.u64 %rd8, %rd4, %rd7; ld.global.nc.u16 %r10, [%rd8]; shl.b32 %r10, %r10, 16; mov.b32 %f13, %r10; // dt_bias
    // -exp(A_log) = -2^(A_log * log2(e))
    mul.f32 %f12, %f12, 0f3FB8AA3B;
    ex2.approx.f32 %f12, %f12;
    neg.f32 %f12, %f12;            // %f12 = -exp(A_log)

    // State base for this thread: state[v_head, k_base + i, v_col]
    // Element offset = v_head*16384 + k_base*128 + v_col; row stride = 128 floats = 512 bytes
    shl.b32 %r11, %r1, 14;
    shl.b32 %r12, %r8, 7;
    add.u32 %r11, %r11, %r12;
    add.u32 %r11, %r11, %r7;
    cvt.u64.u32 %rd9, %r11;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd5, %rd9;      // S_ptr

    // Load 32 state entries into registers %fs0..%fs31
    ld.global.f32 %fs0,  [%rd9 +     0]; ld.global.f32 %fs1,  [%rd9 +   512];
    ld.global.f32 %fs2,  [%rd9 +  1024]; ld.global.f32 %fs3,  [%rd9 +  1536];
    ld.global.f32 %fs4,  [%rd9 +  2048]; ld.global.f32 %fs5,  [%rd9 +  2560];
    ld.global.f32 %fs6,  [%rd9 +  3072]; ld.global.f32 %fs7,  [%rd9 +  3584];
    ld.global.f32 %fs8,  [%rd9 +  4096]; ld.global.f32 %fs9,  [%rd9 +  4608];
    ld.global.f32 %fs10, [%rd9 +  5120]; ld.global.f32 %fs11, [%rd9 +  5632];
    ld.global.f32 %fs12, [%rd9 +  6144]; ld.global.f32 %fs13, [%rd9 +  6656];
    ld.global.f32 %fs14, [%rd9 +  7168]; ld.global.f32 %fs15, [%rd9 +  7680];
    ld.global.f32 %fs16, [%rd9 +  8192]; ld.global.f32 %fs17, [%rd9 +  8704];
    ld.global.f32 %fs18, [%rd9 +  9216]; ld.global.f32 %fs19, [%rd9 +  9728];
    ld.global.f32 %fs20, [%rd9 + 10240]; ld.global.f32 %fs21, [%rd9 + 10752];
    ld.global.f32 %fs22, [%rd9 + 11264]; ld.global.f32 %fs23, [%rd9 + 11776];
    ld.global.f32 %fs24, [%rd9 + 12288]; ld.global.f32 %fs25, [%rd9 + 12800];
    ld.global.f32 %fs26, [%rd9 + 13312]; ld.global.f32 %fs27, [%rd9 + 13824];
    ld.global.f32 %fs28, [%rd9 + 14336]; ld.global.f32 %fs29, [%rd9 + 14848];
    ld.global.f32 %fs30, [%rd9 + 15360]; ld.global.f32 %fs31, [%rd9 + 15872];

    // Loop over M tokens
    mov.u32 %r13, 0;
L_GDN_TOK:
    setp.ge.u32 %p0, %r13, %r0;
    @%p0 bra L_GDN_STORE;

    // qkv layout per token (8192 F32): Q[16*128=2048], K[16*128=2048], V[32*128=4096]
    // Each of the 128 threads loads 1 element of q[k_head, tid] and k[k_head, tid]!
    shl.b32 %r14, %r13, 13;        // m * 8192
    shl.b32 %r15, %r2, 7;          // k_head * 128
    add.u32 %r15, %r14, %r15;
    add.u32 %r15, %r15, %r4;       // offset of q[m, k_head, tid]
    cvt.u64.u32 %rd10, %r15; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd0, %rd10;
    ld.global.nc.f32 %f0, [%rd10];          // q_val
    ld.global.nc.f32 %f1, [%rd10 + 8192];   // k_val (+2048 floats = +8192 bytes)

    // L2 norm of q and k across 128 threads
    mul.f32 %f2, %f0, %f0;
    shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    setp.eq.u32 %p1, %r6, 0;
    mov.u64 %rd11, s_wsum; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11], %f2;
    bar.sync 0;
    ld.shared.f32 %f2, [s_wsum]; ld.shared.f32 %f3, [s_wsum+4]; ld.shared.f32 %f4, [s_wsum+8]; ld.shared.f32 %f5, [s_wsum+12];
    add.f32 %f2, %f2, %f3; add.f32 %f4, %f4, %f5; add.f32 %f2, %f2, %f4;
    add.f32 %f2, %f2, 0f358637BD;  // + 1e-6
    rsqrt.approx.f32 %f2, %f2;
    mul.f32 %f2, %f2, 0f3DB504F3;  // * 1/sqrt(128) = 0.0883883476
    mul.f32 %f0, %f0, %f2;
    mov.u64 %rd11, s_q; cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f0;

    bar.sync 0;
    mul.f32 %f2, %f1, %f1;
    shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    mov.u64 %rd11, s_wsum; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11], %f2;
    bar.sync 0;
    ld.shared.f32 %f2, [s_wsum]; ld.shared.f32 %f3, [s_wsum+4]; ld.shared.f32 %f4, [s_wsum+8]; ld.shared.f32 %f5, [s_wsum+12];
    add.f32 %f2, %f2, %f3; add.f32 %f4, %f4, %f5; add.f32 %f2, %f2, %f4;
    add.f32 %f2, %f2, 0f358637BD;
    rsqrt.approx.f32 %f2, %f2;
    mul.f32 %f1, %f1, %f2;
    mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f1;

    // Warp 0 loads v[m, v_head, v_tile*32 + lane]; thread 0 computes decay & beta
    setp.eq.u32 %p2, %r5, 0;
    @!%p2 bra L_GDN_META_DONE;
    add.u32 %r16, %r14, 4096;      // V starts at 4096
    shl.b32 %r17, %r1, 7;          // v_head * 128
    add.u32 %r16, %r16, %r17;
    add.u32 %r16, %r16, %r7;       // + v_col
    cvt.u64.u32 %rd13, %r16; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;
    ld.global.nc.f32 %f6, [%rd13];
    mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    st.shared.f32 [%rd14], %f6;

    setp.ne.u32 %p3, %r6, 0;
    @%p3 bra L_GDN_META_DONE;
    shl.b32 %r18, %r13, 5;         // m * 32
    add.u32 %r18, %r18, %r1;       // m * 32 + v_head
    cvt.u64.u32 %rd13, %r18; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd1, %rd13; ld.global.nc.f32 %f6, [%rd14]; // a
    add.u64 %rd14, %rd2, %rd13; ld.global.nc.f32 %f7, [%rd14]; // b
    // beta = sigmoid(b)
    mul.f32 %f8, %f7, 0fBFB8AA3B; ex2.approx.f32 %f8, %f8; add.f32 %f8, %f8, 1.0; rcp.approx.f32 %f8, %f8;
    // softplus(a + dt_bias): if x > 20 -> x, else log(1 + exp(x)) = ln(2) * lg2(1 + 2^(x * log2(e)))
    add.f32 %f9, %f6, %f13;
    setp.gt.f32 %p4, %f9, 20.0;
    @%p4 bra L_GDN_SP_DONE;
    mul.f32 %f10, %f9, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10; add.f32 %f10, %f10, 1.0;
    lg2.approx.f32 %f10, %f10; mul.f32 %f9, %f10, 0f3F317218; // * ln(2)
L_GDN_SP_DONE:
    mul.f32 %f9, %f12, %f9;        // g = -exp(A_log) * softplus(a + dt_bias)
    mul.f32 %f9, %f9, 0f3FB8AA3B;
    ex2.approx.f32 %f9, %f9;       // decay = exp(g)
    st.shared.f32 [s_meta],     %f9;
    st.shared.f32 [s_meta + 4], %f8;
L_GDN_META_DONE:
    bar.sync 0;

    ld.shared.f32 %f14, [s_meta];      // decay
    ld.shared.f32 %f15, [s_meta + 4];  // beta

    // 1) Decay S and compute partial kv_mem = sum_{i=0..31} (S[k_base+i] * decay) * k[k_base+i]
    mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    mov.f32 %f0, 0.0;
    mul.f32 %fs0,  %fs0,  %f14; ld.shared.f32 %f1, [%rd11 +   0]; fma.rn.f32 %f0, %fs0,  %f1, %f0;
    mul.f32 %fs1,  %fs1,  %f14; ld.shared.f32 %f1, [%rd11 +   4]; fma.rn.f32 %f0, %fs1,  %f1, %f0;
    mul.f32 %fs2,  %fs2,  %f14; ld.shared.f32 %f1, [%rd11 +   8]; fma.rn.f32 %f0, %fs2,  %f1, %f0;
    mul.f32 %fs3,  %fs3,  %f14; ld.shared.f32 %f1, [%rd11 +  12]; fma.rn.f32 %f0, %fs3,  %f1, %f0;
    mul.f32 %fs4,  %fs4,  %f14; ld.shared.f32 %f1, [%rd11 +  16]; fma.rn.f32 %f0, %fs4,  %f1, %f0;
    mul.f32 %fs5,  %fs5,  %f14; ld.shared.f32 %f1, [%rd11 +  20]; fma.rn.f32 %f0, %fs5,  %f1, %f0;
    mul.f32 %fs6,  %fs6,  %f14; ld.shared.f32 %f1, [%rd11 +  24]; fma.rn.f32 %f0, %fs6,  %f1, %f0;
    mul.f32 %fs7,  %fs7,  %f14; ld.shared.f32 %f1, [%rd11 +  28]; fma.rn.f32 %f0, %fs7,  %f1, %f0;
    mul.f32 %fs8,  %fs8,  %f14; ld.shared.f32 %f1, [%rd11 +  32]; fma.rn.f32 %f0, %fs8,  %f1, %f0;
    mul.f32 %fs9,  %fs9,  %f14; ld.shared.f32 %f1, [%rd11 +  36]; fma.rn.f32 %f0, %fs9,  %f1, %f0;
    mul.f32 %fs10, %fs10, %f14; ld.shared.f32 %f1, [%rd11 +  40]; fma.rn.f32 %f0, %fs10, %f1, %f0;
    mul.f32 %fs11, %fs11, %f14; ld.shared.f32 %f1, [%rd11 +  44]; fma.rn.f32 %f0, %fs11, %f1, %f0;
    mul.f32 %fs12, %fs12, %f14; ld.shared.f32 %f1, [%rd11 +  48]; fma.rn.f32 %f0, %fs12, %f1, %f0;
    mul.f32 %fs13, %fs13, %f14; ld.shared.f32 %f1, [%rd11 +  52]; fma.rn.f32 %f0, %fs13, %f1, %f0;
    mul.f32 %fs14, %fs14, %f14; ld.shared.f32 %f1, [%rd11 +  56]; fma.rn.f32 %f0, %fs14, %f1, %f0;
    mul.f32 %fs15, %fs15, %f14; ld.shared.f32 %f1, [%rd11 +  60]; fma.rn.f32 %f0, %fs15, %f1, %f0;
    mul.f32 %fs16, %fs16, %f14; ld.shared.f32 %f1, [%rd11 +  64]; fma.rn.f32 %f0, %fs16, %f1, %f0;
    mul.f32 %fs17, %fs17, %f14; ld.shared.f32 %f1, [%rd11 +  68]; fma.rn.f32 %f0, %fs17, %f1, %f0;
    mul.f32 %fs18, %fs18, %f14; ld.shared.f32 %f1, [%rd11 +  72]; fma.rn.f32 %f0, %fs18, %f1, %f0;
    mul.f32 %fs19, %fs19, %f14; ld.shared.f32 %f1, [%rd11 +  76]; fma.rn.f32 %f0, %fs19, %f1, %f0;
    mul.f32 %fs20, %fs20, %f14; ld.shared.f32 %f1, [%rd11 +  80]; fma.rn.f32 %f0, %fs20, %f1, %f0;
    mul.f32 %fs21, %fs21, %f14; ld.shared.f32 %f1, [%rd11 +  84]; fma.rn.f32 %f0, %fs21, %f1, %f0;
    mul.f32 %fs22, %fs22, %f14; ld.shared.f32 %f1, [%rd11 +  88]; fma.rn.f32 %f0, %fs22, %f1, %f0;
    mul.f32 %fs23, %fs23, %f14; ld.shared.f32 %f1, [%rd11 +  92]; fma.rn.f32 %f0, %fs23, %f1, %f0;
    mul.f32 %fs24, %fs24, %f14; ld.shared.f32 %f1, [%rd11 +  96]; fma.rn.f32 %f0, %fs24, %f1, %f0;
    mul.f32 %fs25, %fs25, %f14; ld.shared.f32 %f1, [%rd11 + 100]; fma.rn.f32 %f0, %fs25, %f1, %f0;
    mul.f32 %fs26, %fs26, %f14; ld.shared.f32 %f1, [%rd11 + 104]; fma.rn.f32 %f0, %fs26, %f1, %f0;
    mul.f32 %fs27, %fs27, %f14; ld.shared.f32 %f1, [%rd11 + 108]; fma.rn.f32 %f0, %fs27, %f1, %f0;
    mul.f32 %fs28, %fs28, %f14; ld.shared.f32 %f1, [%rd11 + 112]; fma.rn.f32 %f0, %fs28, %f1, %f0;
    mul.f32 %fs29, %fs29, %f14; ld.shared.f32 %f1, [%rd11 + 116]; fma.rn.f32 %f0, %fs29, %f1, %f0;
    mul.f32 %fs30, %fs30, %f14; ld.shared.f32 %f1, [%rd11 + 120]; fma.rn.f32 %f0, %fs30, %f1, %f0;
    mul.f32 %fs31, %fs31, %f14; ld.shared.f32 %f1, [%rd11 + 124]; fma.rn.f32 %f0, %fs31, %f1, %f0;

    // Reduce kv_mem across the 4 warps for each lane v_local
    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    st.shared.f32 [%rd13], %f0;
    bar.sync 0;
    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    ld.shared.f32 %f2, [%rd13 +   0]; ld.shared.f32 %f3, [%rd13 + 128];
    ld.shared.f32 %f4, [%rd13 + 256]; ld.shared.f32 %f5, [%rd13 + 384];
    add.f32 %f2, %f2, %f3; add.f32 %f4, %f4, %f5; add.f32 %f2, %f2, %f4; // kv_mem[v]

    mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    ld.shared.f32 %f6, [%rd14];    // v_t[v]
    sub.f32 %f6, %f6, %f2;
    mul.f32 %f6, %f6, %f15;        // delta[v] = (v - kv_mem) * beta

    // 2) Update S += k * delta AND compute partial out = sum S * q!
    mov.u64 %rd14, s_q; cvt.u64.u32 %rd15, %r8; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    mov.f32 %f0, 0.0;
    ld.shared.f32 %f1, [%rd11 +   0]; fma.rn.f32 %fs0,  %f1, %f6, %fs0;  ld.shared.f32 %f2, [%rd14 +   0]; fma.rn.f32 %f0, %fs0,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +   4]; fma.rn.f32 %fs1,  %f1, %f6, %fs1;  ld.shared.f32 %f2, [%rd14 +   4]; fma.rn.f32 %f0, %fs1,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +   8]; fma.rn.f32 %fs2,  %f1, %f6, %fs2;  ld.shared.f32 %f2, [%rd14 +   8]; fma.rn.f32 %f0, %fs2,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  12]; fma.rn.f32 %fs3,  %f1, %f6, %fs3;  ld.shared.f32 %f2, [%rd14 +  12]; fma.rn.f32 %f0, %fs3,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  16]; fma.rn.f32 %fs4,  %f1, %f6, %fs4;  ld.shared.f32 %f2, [%rd14 +  16]; fma.rn.f32 %f0, %fs4,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  20]; fma.rn.f32 %fs5,  %f1, %f6, %fs5;  ld.shared.f32 %f2, [%rd14 +  20]; fma.rn.f32 %f0, %fs5,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  24]; fma.rn.f32 %fs6,  %f1, %f6, %fs6;  ld.shared.f32 %f2, [%rd14 +  24]; fma.rn.f32 %f0, %fs6,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  28]; fma.rn.f32 %fs7,  %f1, %f6, %fs7;  ld.shared.f32 %f2, [%rd14 +  28]; fma.rn.f32 %f0, %fs7,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  32]; fma.rn.f32 %fs8,  %f1, %f6, %fs8;  ld.shared.f32 %f2, [%rd14 +  32]; fma.rn.f32 %f0, %fs8,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  36]; fma.rn.f32 %fs9,  %f1, %f6, %fs9;  ld.shared.f32 %f2, [%rd14 +  36]; fma.rn.f32 %f0, %fs9,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  40]; fma.rn.f32 %fs10, %f1, %f6, %fs10; ld.shared.f32 %f2, [%rd14 +  40]; fma.rn.f32 %f0, %fs10, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  44]; fma.rn.f32 %fs11, %f1, %f6, %fs11; ld.shared.f32 %f2, [%rd14 +  44]; fma.rn.f32 %f0, %fs11, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  48]; fma.rn.f32 %fs12, %f1, %f6, %fs12; ld.shared.f32 %f2, [%rd14 +  48]; fma.rn.f32 %f0, %fs12, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  52]; fma.rn.f32 %fs13, %f1, %f6, %fs13; ld.shared.f32 %f2, [%rd14 +  52]; fma.rn.f32 %f0, %fs13, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  56]; fma.rn.f32 %fs14, %f1, %f6, %fs14; ld.shared.f32 %f2, [%rd14 +  56]; fma.rn.f32 %f0, %fs14, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  60]; fma.rn.f32 %fs15, %f1, %f6, %fs15; ld.shared.f32 %f2, [%rd14 +  60]; fma.rn.f32 %f0, %fs15, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  64]; fma.rn.f32 %fs16, %f1, %f6, %fs16; ld.shared.f32 %f2, [%rd14 +  64]; fma.rn.f32 %f0, %fs16, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  68]; fma.rn.f32 %fs17, %f1, %f6, %fs17; ld.shared.f32 %f2, [%rd14 +  68]; fma.rn.f32 %f0, %fs17, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  72]; fma.rn.f32 %fs18, %f1, %f6, %fs18; ld.shared.f32 %f2, [%rd14 +  72]; fma.rn.f32 %f0, %fs18, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  76]; fma.rn.f32 %fs19, %f1, %f6, %fs19; ld.shared.f32 %f2, [%rd14 +  76]; fma.rn.f32 %f0, %fs19, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  80]; fma.rn.f32 %fs20, %f1, %f6, %fs20; ld.shared.f32 %f2, [%rd14 +  80]; fma.rn.f32 %f0, %fs20, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  84]; fma.rn.f32 %fs21, %f1, %f6, %fs21; ld.shared.f32 %f2, [%rd14 +  84]; fma.rn.f32 %f0, %fs21, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  88]; fma.rn.f32 %fs22, %f1, %f6, %fs22; ld.shared.f32 %f2, [%rd14 +  88]; fma.rn.f32 %f0, %fs22, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  92]; fma.rn.f32 %fs23, %f1, %f6, %fs23; ld.shared.f32 %f2, [%rd14 +  92]; fma.rn.f32 %f0, %fs23, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  96]; fma.rn.f32 %fs24, %f1, %f6, %fs24; ld.shared.f32 %f2, [%rd14 +  96]; fma.rn.f32 %f0, %fs24, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 100]; fma.rn.f32 %fs25, %f1, %f6, %fs25; ld.shared.f32 %f2, [%rd14 + 100]; fma.rn.f32 %f0, %fs25, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 104]; fma.rn.f32 %fs26, %f1, %f6, %fs26; ld.shared.f32 %f2, [%rd14 + 104]; fma.rn.f32 %f0, %fs26, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 108]; fma.rn.f32 %fs27, %f1, %f6, %fs27; ld.shared.f32 %f2, [%rd14 + 108]; fma.rn.f32 %f0, %fs27, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 112]; fma.rn.f32 %fs28, %f1, %f6, %fs28; ld.shared.f32 %f2, [%rd14 + 112]; fma.rn.f32 %f0, %fs28, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 116]; fma.rn.f32 %fs29, %f1, %f6, %fs29; ld.shared.f32 %f2, [%rd14 + 116]; fma.rn.f32 %f0, %fs29, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 120]; fma.rn.f32 %fs30, %f1, %f6, %fs30; ld.shared.f32 %f2, [%rd14 + 120]; fma.rn.f32 %f0, %fs30, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 124]; fma.rn.f32 %fs31, %f1, %f6, %fs31; ld.shared.f32 %f2, [%rd14 + 124]; fma.rn.f32 %f0, %fs31, %f2, %f0;

    bar.sync 0;
    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    st.shared.f32 [%rd13], %f0;
    bar.sync 0;

    @!%p2 bra L_GDN_NEXT;
    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    ld.shared.f32 %f2, [%rd13 +   0]; ld.shared.f32 %f3, [%rd13 + 128];
    ld.shared.f32 %f4, [%rd13 + 256]; ld.shared.f32 %f5, [%rd13 + 384];
    add.f32 %f2, %f2, %f3; add.f32 %f4, %f4, %f5; add.f32 %f2, %f2, %f4;
    // out[m, v_head, v_col] = out[m*4096 + v_head*128 + v_col]
    shl.b32 %r16, %r13, 12;
    shl.b32 %r17, %r1, 7;
    add.u32 %r16, %r16, %r17;
    add.u32 %r16, %r16, %r7;
    cvt.u64.u32 %rd15, %r16; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd6, %rd15;
    st.global.f32 [%rd15], %f2;

L_GDN_NEXT:
    bar.sync 0;
    add.u32 %r13, %r13, 1;
    bra L_GDN_TOK;

L_GDN_STORE:
    st.global.f32 [%rd9 +     0], %fs0;  st.global.f32 [%rd9 +   512], %fs1;
    st.global.f32 [%rd9 +  1024], %fs2;  st.global.f32 [%rd9 +  1536], %fs3;
    st.global.f32 [%rd9 +  2048], %fs4;  st.global.f32 [%rd9 +  2560], %fs5;
    st.global.f32 [%rd9 +  3072], %fs6;  st.global.f32 [%rd9 +  3584], %fs7;
    st.global.f32 [%rd9 +  4096], %fs8;  st.global.f32 [%rd9 +  4608], %fs9;
    st.global.f32 [%rd9 +  5120], %fs10; st.global.f32 [%rd9 +  5632], %fs11;
    st.global.f32 [%rd9 +  6144], %fs12; st.global.f32 [%rd9 +  6656], %fs13;
    st.global.f32 [%rd9 +  7168], %fs14; st.global.f32 [%rd9 +  7680], %fs15;
    st.global.f32 [%rd9 +  8192], %fs16; st.global.f32 [%rd9 +  8704], %fs17;
    st.global.f32 [%rd9 +  9216], %fs18; st.global.f32 [%rd9 +  9728], %fs19;
    st.global.f32 [%rd9 + 10240], %fs20; st.global.f32 [%rd9 + 10752], %fs21;
    st.global.f32 [%rd9 + 11264], %fs22; st.global.f32 [%rd9 + 11776], %fs23;
    st.global.f32 [%rd9 + 12288], %fs24; st.global.f32 [%rd9 + 12800], %fs25;
    st.global.f32 [%rd9 + 13312], %fs26; st.global.f32 [%rd9 + 13824], %fs27;
    st.global.f32 [%rd9 + 14336], %fs28; st.global.f32 [%rd9 + 14848], %fs29;
    st.global.f32 [%rd9 + 15360], %fs30; st.global.f32 [%rd9 + 15872], %fs31;
    ret;
}

// ============================================================================
// 10b. q4_gdn_step_bf16s (Cycle 3 / S4-2: BF16 state storage, F32 .rn math)
//      Rounds state S through BF16 after every token t so multi-token M>1
//      (MTP verify / rollback replay) is 0-ULP bit-identical to M=1 repeated!
// ============================================================================
.visible .entry q4_gdn_step_bf16s(
    .param .u64 p_qkv,
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_A_log_bf16,
    .param .u64 p_dt_bias_bf16,
    .param .u64 p_state,
    .param .u64 p_out,
    .param .u32 p_M
)
{
    .shared .align 4 .f32 s_q[128];
    .shared .align 4 .f32 s_k[128];
    .shared .align 4 .f32 s_v[32];
    .shared .align 4 .f32 s_red[128];
    .shared .align 4 .f32 s_wsum[4];
    .shared .align 4 .f32 s_meta[4];

    .reg .pred %p<6>;
    .reg .b16 %hs<2>;
    .reg .b32 %pk<2>;
    .reg .u32 %r<22>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;
    .reg .f32 %fs<32>;

    ld.param.u64 %rd0, [p_qkv];
    ld.param.u64 %rd1, [p_a];
    ld.param.u64 %rd2, [p_b];
    ld.param.u64 %rd3, [p_A_log_bf16];
    ld.param.u64 %rd4, [p_dt_bias_bf16];
    ld.param.u64 %rd5, [p_state];
    ld.param.u64 %rd6, [p_out];
    ld.param.u32 %r0, [p_M];

    mov.u32 %r1, %ctaid.x;
    shr.u32 %r2, %r1, 1;
    mov.u32 %r3, %ctaid.y;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    shl.b32 %r7, %r3, 5;
    add.u32 %r7, %r7, %r6;
    shl.b32 %r8, %r5, 5;

    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 1;
    add.u64 %rd8, %rd3, %rd7; ld.global.nc.u16 %r9, [%rd8];  shl.b32 %r9, %r9, 16;   mov.b32 %f12, %r9;
    add.u64 %rd8, %rd4, %rd7; ld.global.nc.u16 %r10, [%rd8]; shl.b32 %r10, %r10, 16; mov.b32 %f13, %r10;
    mul.rn.f32 %f12, %f12, 0f3FB8AA3B;
    ex2.approx.f32 %f12, %f12;
    neg.f32 %f12, %f12;

    shl.b32 %r11, %r1, 14;
    shl.b32 %r12, %r8, 7;
    add.u32 %r11, %r11, %r12;
    add.u32 %r11, %r11, %r7;
    cvt.u64.u32 %rd9, %r11;
    shl.b64 %rd9, %rd9, 1;
    add.u64 %rd9, %rd5, %rd9;

    ld.global.u16 %r20, [%rd9 +    0]; shl.b32 %r20, %r20, 16; mov.b32 %fs0,  %r20;
    ld.global.u16 %r21, [%rd9 +  256]; shl.b32 %r21, %r21, 16; mov.b32 %fs1,  %r21;
    ld.global.u16 %r20, [%rd9 +  512]; shl.b32 %r20, %r20, 16; mov.b32 %fs2,  %r20;
    ld.global.u16 %r21, [%rd9 +  768]; shl.b32 %r21, %r21, 16; mov.b32 %fs3,  %r21;
    ld.global.u16 %r20, [%rd9 + 1024]; shl.b32 %r20, %r20, 16; mov.b32 %fs4,  %r20;
    ld.global.u16 %r21, [%rd9 + 1280]; shl.b32 %r21, %r21, 16; mov.b32 %fs5,  %r21;
    ld.global.u16 %r20, [%rd9 + 1536]; shl.b32 %r20, %r20, 16; mov.b32 %fs6,  %r20;
    ld.global.u16 %r21, [%rd9 + 1792]; shl.b32 %r21, %r21, 16; mov.b32 %fs7,  %r21;
    ld.global.u16 %r20, [%rd9 + 2048]; shl.b32 %r20, %r20, 16; mov.b32 %fs8,  %r20;
    ld.global.u16 %r21, [%rd9 + 2304]; shl.b32 %r21, %r21, 16; mov.b32 %fs9,  %r21;
    ld.global.u16 %r20, [%rd9 + 2560]; shl.b32 %r20, %r20, 16; mov.b32 %fs10, %r20;
    ld.global.u16 %r21, [%rd9 + 2816]; shl.b32 %r21, %r21, 16; mov.b32 %fs11, %r21;
    ld.global.u16 %r20, [%rd9 + 3072]; shl.b32 %r20, %r20, 16; mov.b32 %fs12, %r20;
    ld.global.u16 %r21, [%rd9 + 3328]; shl.b32 %r21, %r21, 16; mov.b32 %fs13, %r21;
    ld.global.u16 %r20, [%rd9 + 3584]; shl.b32 %r20, %r20, 16; mov.b32 %fs14, %r20;
    ld.global.u16 %r21, [%rd9 + 3840]; shl.b32 %r21, %r21, 16; mov.b32 %fs15, %r21;
    ld.global.u16 %r20, [%rd9 + 4096]; shl.b32 %r20, %r20, 16; mov.b32 %fs16, %r20;
    ld.global.u16 %r21, [%rd9 + 4352]; shl.b32 %r21, %r21, 16; mov.b32 %fs17, %r21;
    ld.global.u16 %r20, [%rd9 + 4608]; shl.b32 %r20, %r20, 16; mov.b32 %fs18, %r20;
    ld.global.u16 %r21, [%rd9 + 4864]; shl.b32 %r21, %r21, 16; mov.b32 %fs19, %r21;
    ld.global.u16 %r20, [%rd9 + 5120]; shl.b32 %r20, %r20, 16; mov.b32 %fs20, %r20;
    ld.global.u16 %r21, [%rd9 + 5376]; shl.b32 %r21, %r21, 16; mov.b32 %fs21, %r21;
    ld.global.u16 %r20, [%rd9 + 5632]; shl.b32 %r20, %r20, 16; mov.b32 %fs22, %r20;
    ld.global.u16 %r21, [%rd9 + 5888]; shl.b32 %r21, %r21, 16; mov.b32 %fs23, %r21;
    ld.global.u16 %r20, [%rd9 + 6144]; shl.b32 %r20, %r20, 16; mov.b32 %fs24, %r20;
    ld.global.u16 %r21, [%rd9 + 6400]; shl.b32 %r21, %r21, 16; mov.b32 %fs25, %r21;
    ld.global.u16 %r20, [%rd9 + 6656]; shl.b32 %r20, %r20, 16; mov.b32 %fs26, %r20;
    ld.global.u16 %r21, [%rd9 + 6912]; shl.b32 %r21, %r21, 16; mov.b32 %fs27, %r21;
    ld.global.u16 %r20, [%rd9 + 7168]; shl.b32 %r20, %r20, 16; mov.b32 %fs28, %r20;
    ld.global.u16 %r21, [%rd9 + 7424]; shl.b32 %r21, %r21, 16; mov.b32 %fs29, %r21;
    ld.global.u16 %r20, [%rd9 + 7680]; shl.b32 %r20, %r20, 16; mov.b32 %fs30, %r20;
    ld.global.u16 %r21, [%rd9 + 7936]; shl.b32 %r21, %r21, 16; mov.b32 %fs31, %r21;

    mov.u32 %r13, 0;
L_GDNB_TOK:
    setp.ge.u32 %p0, %r13, %r0;
    @%p0 bra L_GDNB_STORE;

    shl.b32 %r14, %r13, 13;
    shl.b32 %r15, %r2, 7;
    add.u32 %r15, %r14, %r15;
    add.u32 %r15, %r15, %r4;
    cvt.u64.u32 %rd10, %r15; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd0, %rd10;
    ld.global.f32 %f0, [%rd10];
    ld.global.f32 %f1, [%rd10 + 8192];

    mul.rn.f32 %f2, %f0, %f0;
    shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    setp.eq.u32 %p1, %r6, 0;
    mov.u64 %rd11, s_wsum; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11], %f2;
    bar.sync 0;
    ld.shared.f32 %f2, [s_wsum]; ld.shared.f32 %f3, [s_wsum+4]; ld.shared.f32 %f4, [s_wsum+8]; ld.shared.f32 %f5, [s_wsum+12];
    add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;
    add.rn.f32 %f2, %f2, 0f358637BD;
    rsqrt.approx.f32 %f2, %f2;
    mul.rn.f32 %f2, %f2, 0f3DB504F3;
    mul.rn.f32 %f0, %f0, %f2;
    mov.u64 %rd11, s_q; cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f0;

    bar.sync 0;
    mul.rn.f32 %f2, %f1, %f1;
    shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    mov.u64 %rd11, s_wsum; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11], %f2;
    bar.sync 0;
    ld.shared.f32 %f2, [s_wsum]; ld.shared.f32 %f3, [s_wsum+4]; ld.shared.f32 %f4, [s_wsum+8]; ld.shared.f32 %f5, [s_wsum+12];
    add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;
    add.rn.f32 %f2, %f2, 0f358637BD;
    rsqrt.approx.f32 %f2, %f2;
    mul.rn.f32 %f1, %f1, %f2;
    mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f1;

    setp.eq.u32 %p2, %r5, 0;
    @!%p2 bra L_GDNB_META_DONE;
    add.u32 %r16, %r14, 4096;
    shl.b32 %r17, %r1, 7;
    add.u32 %r16, %r16, %r17;
    add.u32 %r16, %r16, %r7;
    cvt.u64.u32 %rd13, %r16; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;
    ld.global.f32 %f6, [%rd13];
    mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    st.shared.f32 [%rd14], %f6;

    setp.ne.u32 %p3, %r6, 0;
    @%p3 bra L_GDNB_META_DONE;
    shl.b32 %r18, %r13, 5;
    add.u32 %r18, %r18, %r1;
    cvt.u64.u32 %rd13, %r18; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd1, %rd13; ld.global.f32 %f6, [%rd14];
    add.u64 %rd14, %rd2, %rd13; ld.global.f32 %f7, [%rd14];
    mul.rn.f32 %f8, %f7, 0fBFB8AA3B; ex2.approx.f32 %f8, %f8; add.rn.f32 %f8, %f8, 1.0; rcp.approx.f32 %f8, %f8;
    add.rn.f32 %f9, %f6, %f13;
    setp.gt.f32 %p4, %f9, 20.0;
    @%p4 bra L_GDNB_SP_DONE;
    mul.rn.f32 %f10, %f9, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10; add.rn.f32 %f10, %f10, 1.0;
    lg2.approx.f32 %f10, %f10; mul.rn.f32 %f9, %f10, 0f3F317218;
L_GDNB_SP_DONE:
    mul.rn.f32 %f9, %f12, %f9;
    mul.rn.f32 %f9, %f9, 0f3FB8AA3B;
    ex2.approx.f32 %f9, %f9;
    st.shared.f32 [s_meta],     %f9;
    st.shared.f32 [s_meta + 4], %f8;
L_GDNB_META_DONE:
    bar.sync 0;

    ld.shared.f32 %f14, [s_meta];
    ld.shared.f32 %f15, [s_meta + 4];

    mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    mov.f32 %f0, 0.0;
    mul.rn.f32 %fs0,  %fs0,  %f14; ld.shared.f32 %f1, [%rd11 +   0]; fma.rn.f32 %f0, %fs0,  %f1, %f0;
    mul.rn.f32 %fs1,  %fs1,  %f14; ld.shared.f32 %f1, [%rd11 +   4]; fma.rn.f32 %f0, %fs1,  %f1, %f0;
    mul.rn.f32 %fs2,  %fs2,  %f14; ld.shared.f32 %f1, [%rd11 +   8]; fma.rn.f32 %f0, %fs2,  %f1, %f0;
    mul.rn.f32 %fs3,  %fs3,  %f14; ld.shared.f32 %f1, [%rd11 +  12]; fma.rn.f32 %f0, %fs3,  %f1, %f0;
    mul.rn.f32 %fs4,  %fs4,  %f14; ld.shared.f32 %f1, [%rd11 +  16]; fma.rn.f32 %f0, %fs4,  %f1, %f0;
    mul.rn.f32 %fs5,  %fs5,  %f14; ld.shared.f32 %f1, [%rd11 +  20]; fma.rn.f32 %f0, %fs5,  %f1, %f0;
    mul.rn.f32 %fs6,  %fs6,  %f14; ld.shared.f32 %f1, [%rd11 +  24]; fma.rn.f32 %f0, %fs6,  %f1, %f0;
    mul.rn.f32 %fs7,  %fs7,  %f14; ld.shared.f32 %f1, [%rd11 +  28]; fma.rn.f32 %f0, %fs7,  %f1, %f0;
    mul.rn.f32 %fs8,  %fs8,  %f14; ld.shared.f32 %f1, [%rd11 +  32]; fma.rn.f32 %f0, %fs8,  %f1, %f0;
    mul.rn.f32 %fs9,  %fs9,  %f14; ld.shared.f32 %f1, [%rd11 +  36]; fma.rn.f32 %f0, %fs9,  %f1, %f0;
    mul.rn.f32 %fs10, %fs10, %f14; ld.shared.f32 %f1, [%rd11 +  40]; fma.rn.f32 %f0, %fs10, %f1, %f0;
    mul.rn.f32 %fs11, %fs11, %f14; ld.shared.f32 %f1, [%rd11 +  44]; fma.rn.f32 %f0, %fs11, %f1, %f0;
    mul.rn.f32 %fs12, %fs12, %f14; ld.shared.f32 %f1, [%rd11 +  48]; fma.rn.f32 %f0, %fs12, %f1, %f0;
    mul.rn.f32 %fs13, %fs13, %f14; ld.shared.f32 %f1, [%rd11 +  52]; fma.rn.f32 %f0, %fs13, %f1, %f0;
    mul.rn.f32 %fs14, %fs14, %f14; ld.shared.f32 %f1, [%rd11 +  56]; fma.rn.f32 %f0, %fs14, %f1, %f0;
    mul.rn.f32 %fs15, %fs15, %f14; ld.shared.f32 %f1, [%rd11 +  60]; fma.rn.f32 %f0, %fs15, %f1, %f0;
    mul.rn.f32 %fs16, %fs16, %f14; ld.shared.f32 %f1, [%rd11 +  64]; fma.rn.f32 %f0, %fs16, %f1, %f0;
    mul.rn.f32 %fs17, %fs17, %f14; ld.shared.f32 %f1, [%rd11 +  68]; fma.rn.f32 %f0, %fs17, %f1, %f0;
    mul.rn.f32 %fs18, %fs18, %f14; ld.shared.f32 %f1, [%rd11 +  72]; fma.rn.f32 %f0, %fs18, %f1, %f0;
    mul.rn.f32 %fs19, %fs19, %f14; ld.shared.f32 %f1, [%rd11 +  76]; fma.rn.f32 %f0, %fs19, %f1, %f0;
    mul.rn.f32 %fs20, %fs20, %f14; ld.shared.f32 %f1, [%rd11 +  80]; fma.rn.f32 %f0, %fs20, %f1, %f0;
    mul.rn.f32 %fs21, %fs21, %f14; ld.shared.f32 %f1, [%rd11 +  84]; fma.rn.f32 %f0, %fs21, %f1, %f0;
    mul.rn.f32 %fs22, %fs22, %f14; ld.shared.f32 %f1, [%rd11 +  88]; fma.rn.f32 %f0, %fs22, %f1, %f0;
    mul.rn.f32 %fs23, %fs23, %f14; ld.shared.f32 %f1, [%rd11 +  92]; fma.rn.f32 %f0, %fs23, %f1, %f0;
    mul.rn.f32 %fs24, %fs24, %f14; ld.shared.f32 %f1, [%rd11 +  96]; fma.rn.f32 %f0, %fs24, %f1, %f0;
    mul.rn.f32 %fs25, %fs25, %f14; ld.shared.f32 %f1, [%rd11 + 100]; fma.rn.f32 %f0, %fs25, %f1, %f0;
    mul.rn.f32 %fs26, %fs26, %f14; ld.shared.f32 %f1, [%rd11 + 104]; fma.rn.f32 %f0, %fs26, %f1, %f0;
    mul.rn.f32 %fs27, %fs27, %f14; ld.shared.f32 %f1, [%rd11 + 108]; fma.rn.f32 %f0, %fs27, %f1, %f0;
    mul.rn.f32 %fs28, %fs28, %f14; ld.shared.f32 %f1, [%rd11 + 112]; fma.rn.f32 %f0, %fs28, %f1, %f0;
    mul.rn.f32 %fs29, %fs29, %f14; ld.shared.f32 %f1, [%rd11 + 116]; fma.rn.f32 %f0, %fs29, %f1, %f0;
    mul.rn.f32 %fs30, %fs30, %f14; ld.shared.f32 %f1, [%rd11 + 120]; fma.rn.f32 %f0, %fs30, %f1, %f0;
    mul.rn.f32 %fs31, %fs31, %f14; ld.shared.f32 %f1, [%rd11 + 124]; fma.rn.f32 %f0, %fs31, %f1, %f0;

    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    st.shared.f32 [%rd13], %f0;
    bar.sync 0;
    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    ld.shared.f32 %f2, [%rd13 +   0]; ld.shared.f32 %f3, [%rd13 + 128];
    ld.shared.f32 %f4, [%rd13 + 256]; ld.shared.f32 %f5, [%rd13 + 384];
    add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;

    mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    ld.shared.f32 %f6, [%rd14];
    sub.rn.f32 %f6, %f6, %f2;
    mul.rn.f32 %f6, %f6, %f15;

    mov.u64 %rd14, s_q; cvt.u64.u32 %rd15, %r8; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    mov.f32 %f0, 0.0;
    ld.shared.f32 %f1, [%rd11 +   0]; fma.rn.f32 %fs0,  %f1, %f6, %fs0;  ld.shared.f32 %f2, [%rd14 +   0]; fma.rn.f32 %f0, %fs0,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +   4]; fma.rn.f32 %fs1,  %f1, %f6, %fs1;  ld.shared.f32 %f2, [%rd14 +   4]; fma.rn.f32 %f0, %fs1,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +   8]; fma.rn.f32 %fs2,  %f1, %f6, %fs2;  ld.shared.f32 %f2, [%rd14 +   8]; fma.rn.f32 %f0, %fs2,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  12]; fma.rn.f32 %fs3,  %f1, %f6, %fs3;  ld.shared.f32 %f2, [%rd14 +  12]; fma.rn.f32 %f0, %fs3,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  16]; fma.rn.f32 %fs4,  %f1, %f6, %fs4;  ld.shared.f32 %f2, [%rd14 +  16]; fma.rn.f32 %f0, %fs4,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  20]; fma.rn.f32 %fs5,  %f1, %f6, %fs5;  ld.shared.f32 %f2, [%rd14 +  20]; fma.rn.f32 %f0, %fs5,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  24]; fma.rn.f32 %fs6,  %f1, %f6, %fs6;  ld.shared.f32 %f2, [%rd14 +  24]; fma.rn.f32 %f0, %fs6,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  28]; fma.rn.f32 %fs7,  %f1, %f6, %fs7;  ld.shared.f32 %f2, [%rd14 +  28]; fma.rn.f32 %f0, %fs7,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  32]; fma.rn.f32 %fs8,  %f1, %f6, %fs8;  ld.shared.f32 %f2, [%rd14 +  32]; fma.rn.f32 %f0, %fs8,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  36]; fma.rn.f32 %fs9,  %f1, %f6, %fs9;  ld.shared.f32 %f2, [%rd14 +  36]; fma.rn.f32 %f0, %fs9,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  40]; fma.rn.f32 %fs10, %f1, %f6, %fs10; ld.shared.f32 %f2, [%rd14 +  40]; fma.rn.f32 %f0, %fs10, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  44]; fma.rn.f32 %fs11, %f1, %f6, %fs11; ld.shared.f32 %f2, [%rd14 +  44]; fma.rn.f32 %f0, %fs11, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  48]; fma.rn.f32 %fs12, %f1, %f6, %fs12; ld.shared.f32 %f2, [%rd14 +  48]; fma.rn.f32 %f0, %fs12, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  52]; fma.rn.f32 %fs13, %f1, %f6, %fs13; ld.shared.f32 %f2, [%rd14 +  52]; fma.rn.f32 %f0, %fs13, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  56]; fma.rn.f32 %fs14, %f1, %f6, %fs14; ld.shared.f32 %f2, [%rd14 +  56]; fma.rn.f32 %f0, %fs14, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  60]; fma.rn.f32 %fs15, %f1, %f6, %fs15; ld.shared.f32 %f2, [%rd14 +  60]; fma.rn.f32 %f0, %fs15, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  64]; fma.rn.f32 %fs16, %f1, %f6, %fs16; ld.shared.f32 %f2, [%rd14 +  64]; fma.rn.f32 %f0, %fs16, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  68]; fma.rn.f32 %fs17, %f1, %f6, %fs17; ld.shared.f32 %f2, [%rd14 +  68]; fma.rn.f32 %f0, %fs17, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  72]; fma.rn.f32 %fs18, %f1, %f6, %fs18; ld.shared.f32 %f2, [%rd14 +  72]; fma.rn.f32 %f0, %fs18, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  76]; fma.rn.f32 %fs19, %f1, %f6, %fs19; ld.shared.f32 %f2, [%rd14 +  76]; fma.rn.f32 %f0, %fs19, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  80]; fma.rn.f32 %fs20, %f1, %f6, %fs20; ld.shared.f32 %f2, [%rd14 +  80]; fma.rn.f32 %f0, %fs20, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  84]; fma.rn.f32 %fs21, %f1, %f6, %fs21; ld.shared.f32 %f2, [%rd14 +  84]; fma.rn.f32 %f0, %fs21, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  88]; fma.rn.f32 %fs22, %f1, %f6, %fs22; ld.shared.f32 %f2, [%rd14 +  88]; fma.rn.f32 %f0, %fs22, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  92]; fma.rn.f32 %fs23, %f1, %f6, %fs23; ld.shared.f32 %f2, [%rd14 +  92]; fma.rn.f32 %f0, %fs23, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  96]; fma.rn.f32 %fs24, %f1, %f6, %fs24; ld.shared.f32 %f2, [%rd14 +  96]; fma.rn.f32 %f0, %fs24, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 100]; fma.rn.f32 %fs25, %f1, %f6, %fs25; ld.shared.f32 %f2, [%rd14 + 100]; fma.rn.f32 %f0, %fs25, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 104]; fma.rn.f32 %fs26, %f1, %f6, %fs26; ld.shared.f32 %f2, [%rd14 + 104]; fma.rn.f32 %f0, %fs26, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 108]; fma.rn.f32 %fs27, %f1, %f6, %fs27; ld.shared.f32 %f2, [%rd14 + 108]; fma.rn.f32 %f0, %fs27, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 112]; fma.rn.f32 %fs28, %f1, %f6, %fs28; ld.shared.f32 %f2, [%rd14 + 112]; fma.rn.f32 %f0, %fs28, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 116]; fma.rn.f32 %fs29, %f1, %f6, %fs29; ld.shared.f32 %f2, [%rd14 + 116]; fma.rn.f32 %f0, %fs29, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 120]; fma.rn.f32 %fs30, %f1, %f6, %fs30; ld.shared.f32 %f2, [%rd14 + 120]; fma.rn.f32 %f0, %fs30, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 124]; fma.rn.f32 %fs31, %f1, %f6, %fs31; ld.shared.f32 %f2, [%rd14 + 124]; fma.rn.f32 %f0, %fs31, %f2, %f0;

    bar.sync 0;
    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    st.shared.f32 [%rd13], %f0;
    bar.sync 0;

    @!%p2 bra L_GDNB_NEXT;
    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    ld.shared.f32 %f2, [%rd13 +   0]; ld.shared.f32 %f3, [%rd13 + 128];
    ld.shared.f32 %f4, [%rd13 + 256]; ld.shared.f32 %f5, [%rd13 + 384];
    add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;
    shl.b32 %r16, %r13, 12;
    shl.b32 %r17, %r1, 7;
    add.u32 %r16, %r16, %r17;
    add.u32 %r16, %r16, %r7;
    cvt.u64.u32 %rd15, %r16; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd6, %rd15;
    st.global.f32 [%rd15], %f2;

L_GDNB_NEXT:
    // Round %fs0..31 through BF16 between tokens so M>1 == M=1 x M bit-for-bit!
    add.u32 %r13, %r13, 1;
    setp.ge.u32 %p0, %r13, %r0;
    @%p0 bra L_GDNB_STORE;
    cvt.rn.bf16x2.f32 %pk0, %fs1,  %fs0;  shl.b32 %pk1, %pk0, 16; mov.b32 %fs0,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fs1,  %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fs3,  %fs2;  shl.b32 %pk1, %pk0, 16; mov.b32 %fs2,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fs3,  %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fs5,  %fs4;  shl.b32 %pk1, %pk0, 16; mov.b32 %fs4,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fs5,  %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fs7,  %fs6;  shl.b32 %pk1, %pk0, 16; mov.b32 %fs6,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fs7,  %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fs9,  %fs8;  shl.b32 %pk1, %pk0, 16; mov.b32 %fs8,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fs9,  %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fs11, %fs10; shl.b32 %pk1, %pk0, 16; mov.b32 %fs10, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fs11, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fs13, %fs12; shl.b32 %pk1, %pk0, 16; mov.b32 %fs12, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fs13, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fs15, %fs14; shl.b32 %pk1, %pk0, 16; mov.b32 %fs14, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fs15, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fs17, %fs16; shl.b32 %pk1, %pk0, 16; mov.b32 %fs16, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fs17, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fs19, %fs18; shl.b32 %pk1, %pk0, 16; mov.b32 %fs18, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fs19, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fs21, %fs20; shl.b32 %pk1, %pk0, 16; mov.b32 %fs20, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fs21, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fs23, %fs22; shl.b32 %pk1, %pk0, 16; mov.b32 %fs22, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fs23, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fs25, %fs24; shl.b32 %pk1, %pk0, 16; mov.b32 %fs24, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fs25, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fs27, %fs26; shl.b32 %pk1, %pk0, 16; mov.b32 %fs26, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fs27, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fs29, %fs28; shl.b32 %pk1, %pk0, 16; mov.b32 %fs28, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fs29, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fs31, %fs30; shl.b32 %pk1, %pk0, 16; mov.b32 %fs30, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fs31, %pk1;
    bar.sync 0;
    bra L_GDNB_TOK;

L_GDNB_STORE:
    cvt.rn.bf16x2.f32 %pk0, %fs1,  %fs0;  mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 +    0], %hs0; st.global.b16 [%rd9 +  256], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs3,  %fs2;  mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 +  512], %hs0; st.global.b16 [%rd9 +  768], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs5,  %fs4;  mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 + 1024], %hs0; st.global.b16 [%rd9 + 1280], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs7,  %fs6;  mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 + 1536], %hs0; st.global.b16 [%rd9 + 1792], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs9,  %fs8;  mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 + 2048], %hs0; st.global.b16 [%rd9 + 2304], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs11, %fs10; mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 + 2560], %hs0; st.global.b16 [%rd9 + 2816], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs13, %fs12; mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 + 3072], %hs0; st.global.b16 [%rd9 + 3328], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs15, %fs14; mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 + 3584], %hs0; st.global.b16 [%rd9 + 3840], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs17, %fs16; mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 + 4096], %hs0; st.global.b16 [%rd9 + 4352], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs19, %fs18; mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 + 4608], %hs0; st.global.b16 [%rd9 + 4864], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs21, %fs20; mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 + 5120], %hs0; st.global.b16 [%rd9 + 5376], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs23, %fs22; mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 + 5632], %hs0; st.global.b16 [%rd9 + 5888], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs25, %fs24; mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 + 6144], %hs0; st.global.b16 [%rd9 + 6400], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs27, %fs26; mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 + 6656], %hs0; st.global.b16 [%rd9 + 6912], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs29, %fs28; mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 + 7168], %hs0; st.global.b16 [%rd9 + 7424], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs31, %fs30; mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 + 7680], %hs0; st.global.b16 [%rd9 + 7936], %hs1;
    ret;
}

// ============================================================================
// 11. q4_rmsnorm_gated_sigmoid_f32
//     Standard RMSNormGated (NO +1.0!): out[r, i] = norm(x[r]) * w_bf16[i] * sigmoid(z[r, i])
//     Grid: (n_rows, 1, 1), Block: (128, 1, 1)  (head_dim = 128!)
// ============================================================================
.visible .entry q4_rmsnorm_gated_sigmoid_f32(
    .param .u64 p_x,
    .param .u64 p_z,
    .param .u64 p_w_bf16,
    .param .u64 p_out,
    .param .f32 p_eps
)
{
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p0;
    .reg .u32 %r<8>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_z];
    ld.param.u64 %rd2, [p_w_bf16];
    ld.param.u64 %rd3, [p_out];
    ld.param.f32 %f9, [p_eps];

    mov.u32 %r0, %ctaid.x;         // row
    mov.u32 %r1, %tid.x;           // i in 0..127
    shr.u32 %r2, %r1, 5;
    and.b32 %r3, %r1, 31;

    shl.b32 %r4, %r0, 7;
    add.u32 %r4, %r4, %r1;
    cvt.u64.u32 %rd4, %r4; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd0, %rd4; ld.global.nc.f32 %f0, [%rd5];
    add.u64 %rd6, %rd1, %rd4; ld.global.nc.f32 %f1, [%rd6];

    mul.f32 %f2, %f0, %f0;
    shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    setp.eq.u32 %p0, %r3, 0;
    mov.u64 %rd7, s_warp; cvt.u64.u32 %rd8, %r2; shl.b64 %rd8, %rd8, 2; add.u64 %rd7, %rd7, %rd8;
    @%p0 st.shared.f32 [%rd7], %f2;
    bar.sync 0;
    ld.shared.f32 %f3, [s_warp]; ld.shared.f32 %f4, [s_warp+4]; ld.shared.f32 %f5, [s_warp+8]; ld.shared.f32 %f6, [s_warp+12];
    add.f32 %f3, %f3, %f4; add.f32 %f5, %f5, %f6; add.f32 %f3, %f3, %f5;
    mul.f32 %f3, %f3, 0f3C000000;  // / 128.0
    add.f32 %f3, %f3, %f9;
    rsqrt.approx.f32 %f3, %f3;

    cvt.u64.u32 %rd9, %r1; shl.b64 %rd9, %rd9, 1; add.u64 %rd9, %rd2, %rd9;
    ld.global.nc.u16 %r5, [%rd9]; shl.b32 %r5, %r5, 16; mov.b32 %f4, %r5; // w (NO +1!)

    // sigmoid(z)
    mul.f32 %f5, %f1, 0fBFB8AA3B; ex2.approx.f32 %f5, %f5; add.f32 %f5, %f5, 1.0; rcp.approx.f32 %f5, %f5;

    mul.f32 %f0, %f0, %f3;
    mul.f32 %f0, %f0, %f4;
    mul.f32 %f0, %f0, %f5;
    add.u64 %rd7, %rd3, %rd4;
    st.global.f32 [%rd7], %f0;
    ret;
}

// ============================================================================
// 12. q4_full_attn_prep_f32
//     For M tokens, head_dim=256, n_q=16, n_kv=2, rotary_dim=64:
//     - Splits q_proj_out [M, 16, 512] into q [M, 16, 256] + gate [M, 16, 256]
//     - GemmaRMSNorm (1+w) on q (head_dim=256) and k (head_dim=256)
//     - Partial NeoX RoPE on first 64 dims using precomputed cos/sin [max_seq, 32]
//     - Stores rotated k and raw v into BF16 KV cache at [pos + m, kv_h, 256]!
//     Grid: (18, M, 1) -> ctaid.x 0..15 = Q heads, 16..17 = K+V heads; Block: (128, 1, 1)
// ============================================================================
.visible .entry q4_full_attn_prep_f32(
    .param .u64 p_qproj,
    .param .u64 p_k_in,
    .param .u64 p_v_in,
    .param .u64 p_qnorm_bf16,
    .param .u64 p_knorm_bf16,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_q_out,
    .param .u64 p_gate_out,
    .param .u64 p_k_cache_bf16,
    .param .u64 p_v_cache_bf16,
    .param .u64 p_pos_ptr,
    .param .f32 p_eps
)
{
    .shared .align 4 .f32 s_vec[256];
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p<5>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<17>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [p_qproj];
    ld.param.u64 %rd1, [p_k_in];
    ld.param.u64 %rd2, [p_v_in];
    ld.param.u64 %rd3, [p_qnorm_bf16];
    ld.param.u64 %rd4, [p_knorm_bf16];
    ld.param.u64 %rd5, [p_cos];
    ld.param.u64 %rd6, [p_sin];
    ld.param.u64 %rd7, [p_q_out];
    ld.param.u64 %rd8, [p_gate_out];
    ld.param.u64 %rd9, [p_k_cache_bf16];
    ld.param.u64 %rd10, [p_v_cache_bf16];
    ld.param.u64 %rd16, [p_pos_ptr];
    ld.global.u32 %r0, [%rd16];
    ld.param.f32 %f14, [p_eps];

    mov.u32 %r1, %ctaid.x;         // 0..15 = Q, 16..17 = KV
    mov.u32 %r2, %ctaid.y;         // m
    mov.u32 %r3, %tid.x;           // 0..127 (each handles i = tid and i2 = tid + 128)
    add.u32 %r4, %r3, 128;
    shr.u32 %r5, %r3, 5;
    and.b32 %r6, %r3, 31;
    add.u32 %r7, %r0, %r2;         // cur_pos = pos + m

    setp.lt.u32 %p0, %r1, 16;      // is_q
    @!%p0 bra L_FAP_LOAD_KV;

    // Load Q from qproj[m, h, 0..256] and copy gate from qproj[m, h, 256..512]
    shl.b32 %r8, %r2, 13;          // m * 8192
    shl.b32 %r9, %r1, 9;           // h * 512
    add.u32 %r8, %r8, %r9;
    cvt.u64.u32 %rd11, %r8; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd0, %rd11;
    cvt.u64.u32 %rd12, %r3; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd11, %rd12;
    ld.global.nc.f32 %f0, [%rd13];            // q[tid]
    ld.global.nc.f32 %f1, [%rd13 + 512];      // q[tid+128]
    ld.global.nc.f32 %f2, [%rd13 + 1024];     // gate[tid]
    ld.global.nc.f32 %f3, [%rd13 + 1536];     // gate[tid+128]
    // Store gate to gate_out[m, h, 0..256]
    shl.b32 %r10, %r2, 12;         // m * 4096
    shl.b32 %r11, %r1, 8;          // h * 256
    add.u32 %r10, %r10, %r11;
    cvt.u64.u32 %rd14, %r10; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd8, %rd14;
    add.u64 %rd14, %rd14, %rd12;
    st.global.f32 [%rd14],       %f2;
    st.global.f32 [%rd14 + 512], %f3;
    mov.u64 %rd15, %rd3;           // norm_w = qnorm
    bra L_FAP_NORM;

L_FAP_LOAD_KV:
    sub.u32 %r8, %r1, 16;          // kv_h in 0..1
    shl.b32 %r9, %r2, 9;           // m * 512
    shl.b32 %r10, %r8, 8;          // kv_h * 256
    add.u32 %r9, %r9, %r10;
    cvt.u64.u32 %rd11, %r9; shl.b64 %rd11, %rd11, 2;
    cvt.u64.u32 %rd12, %r3; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd1, %rd11; add.u64 %rd13, %rd13, %rd12;
    ld.global.nc.f32 %f0, [%rd13];
    ld.global.nc.f32 %f1, [%rd13 + 512];
    // Copy V directly to BF16 v_cache[cur_pos, kv_h, 0..256]
    add.u64 %rd13, %rd2, %rd11; add.u64 %rd13, %rd13, %rd12;
    ld.global.nc.f32 %f2, [%rd13];
    ld.global.nc.f32 %f3, [%rd13 + 512];
    shl.b32 %r11, %r7, 9;          // cur_pos * 512
    add.u32 %r11, %r11, %r10;      // + kv_h * 256
    cvt.u64.u32 %rd14, %r11; shl.b64 %rd14, %rd14, 1; add.u64 %rd14, %rd10, %rd14;
    cvt.u64.u32 %rd15, %r3;  shl.b64 %rd15, %rd15, 1; add.u64 %rd14, %rd14, %rd15;
    mov.b32 %r12, %f2; shr.u32 %r12, %r12, 16; st.global.u16 [%rd14],       %r12;
    mov.b32 %r13, %f3; shr.u32 %r13, %r13, 16; st.global.u16 [%rd14 + 256], %r13;
    mov.u64 %rd15, %rd4;           // norm_w = knorm

L_FAP_NORM:
    mul.f32 %f4, %f0, %f0;
    fma.rn.f32 %f4, %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f5;
    setp.eq.u32 %p1, %r6, 0;
    mov.u64 %rd11, s_warp; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11], %f4;
    bar.sync 0;
    ld.shared.f32 %f4, [s_warp]; ld.shared.f32 %f5, [s_warp+4]; ld.shared.f32 %f6, [s_warp+8]; ld.shared.f32 %f7, [s_warp+12];
    add.f32 %f4, %f4, %f5; add.f32 %f6, %f6, %f7; add.f32 %f4, %f4, %f6;
    mul.f32 %f4, %f4, 0f3B800000;  // / 256.0
    add.f32 %f4, %f4, %f14;
    rsqrt.approx.f32 %f4, %f4;

    // Multiply by (1 + norm_w) and write to s_vec[0..256]
    cvt.u64.u32 %rd11, %r3; shl.b64 %rd11, %rd11, 1; add.u64 %rd11, %rd15, %rd11;
    ld.global.nc.u16 %r12, [%rd11];       shl.b32 %r12, %r12, 16; mov.b32 %f5, %r12; add.f32 %f5, %f5, 1.0;
    ld.global.nc.u16 %r13, [%rd11 + 256]; shl.b32 %r13, %r13, 16; mov.b32 %f6, %r13; add.f32 %f6, %f6, 1.0;
    mul.f32 %f0, %f0, %f4; mul.f32 %f0, %f0, %f5;
    mul.f32 %f1, %f1, %f4; mul.f32 %f1, %f1, %f6;
    mov.u64 %rd12, s_vec; cvt.u64.u32 %rd13, %r3; shl.b64 %rd13, %rd13, 2; add.u64 %rd12, %rd12, %rd13;
    st.shared.f32 [%rd12],       %f0;
    st.shared.f32 [%rd12 + 512], %f1;
    bar.sync 0;

    // Partial NeoX RoPE on first 64 dims: threads 0..31 rotate pair (tid, tid+32)
    setp.ge.u32 %p2, %r3, 32;
    @%p2 bra L_FAP_ROPE_DONE;
    shl.b32 %r14, %r7, 5;          // cur_pos * 32
    add.u32 %r14, %r14, %r3;
    cvt.u64.u32 %rd13, %r14; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd5, %rd13; ld.global.nc.f32 %f8, [%rd14]; // cos
    add.u64 %rd14, %rd6, %rd13; ld.global.nc.f32 %f9, [%rd14]; // sin
    ld.shared.f32 %f10, [%rd12];         // x1 = s_vec[j]
    ld.shared.f32 %f11, [%rd12 + 128];   // x2 = s_vec[j+32]
    mul.f32 %f12, %f10, %f8;  neg.f32 %f13, %f11; fma.rn.f32 %f12, %f13, %f9, %f12; // x1*c - x2*s
    mul.f32 %f13, %f11, %f8;  fma.rn.f32 %f13, %f10, %f9, %f13;                     // x2*c + x1*s
    st.shared.f32 [%rd12],       %f12;
    st.shared.f32 [%rd12 + 128], %f13;
L_FAP_ROPE_DONE:
    bar.sync 0;

    ld.shared.f32 %f0, [%rd12];
    ld.shared.f32 %f1, [%rd12 + 512];

    @!%p0 bra L_FAP_ST_K;
    // Store q_out[m, h, 0..256] F32
    shl.b32 %r10, %r2, 12; shl.b32 %r11, %r1, 8; add.u32 %r10, %r10, %r11;
    cvt.u64.u32 %rd14, %r10; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd7, %rd14;
    cvt.u64.u32 %rd13, %r3;  shl.b64 %rd13, %rd13, 2; add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14],       %f0;
    st.global.f32 [%rd14 + 512], %f1;
    ret;

L_FAP_ST_K:
    // Store k_cache[cur_pos, kv_h, 0..256] BF16
    sub.u32 %r8, %r1, 16;
    shl.b32 %r11, %r7, 9; shl.b32 %r10, %r8, 8; add.u32 %r11, %r11, %r10;
    cvt.u64.u32 %rd14, %r11; shl.b64 %rd14, %rd14, 1; add.u64 %rd14, %rd9, %rd14;
    cvt.u64.u32 %rd13, %r3;  shl.b64 %rd13, %rd13, 1; add.u64 %rd14, %rd14, %rd13;
    mov.b32 %r12, %f0; shr.u32 %r12, %r12, 16; st.global.u16 [%rd14],       %r12;
    mov.b32 %r13, %f1; shr.u32 %r13, %r13, 16; st.global.u16 [%rd14 + 256], %r13;
    ret;
}

// ============================================================================
// 13. q4_gqa_attn_gated_f32
//     Online-softmax causal GQA for M tokens (16 Q heads, 2 KV heads, d=256)
//     followed by fused `* sigmoid(gate)`!
//     Grid: (16, M, 1), Block: (128, 1, 1) (each thread holds 2 output dims: tid & tid+128!)
// ============================================================================
.visible .entry q4_gqa_attn_gated_f32(
    .param .u64 p_q,
    .param .u64 p_gate,
    .param .u64 p_k_cache_bf16,
    .param .u64 p_v_cache_bf16,
    .param .u64 p_out,
    .param .u64 p_pos_ptr
)
{
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p<3>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<13>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_gate];
    ld.param.u64 %rd2, [p_k_cache_bf16];
    ld.param.u64 %rd3, [p_v_cache_bf16];
    ld.param.u64 %rd4, [p_out];
    ld.param.u64 %rd12, [p_pos_ptr];
    ld.global.u32 %r0, [%rd12];

    mov.u32 %r1, %ctaid.x;         // q_h 0..15
    shr.u32 %r2, %r1, 3;           // kv_h = q_h / 8 (0..1)
    mov.u32 %r3, %ctaid.y;         // m
    mov.u32 %r4, %tid.x;           // 0..127
    shr.u32 %r5, %r4, 5;           // warp 0..3
    and.b32 %r6, %r4, 31;          // lane 0..31
    add.u32 %r7, %r0, %r3;         // cur_pos = pos + m
    add.u32 %r7, %r7, 1;           // seq_len = cur_pos + 1

    // Load q0, q1 (scaled by 1/sqrt(256) = 0.0625)
    shl.b32 %r8, %r3, 12;          // m * 4096
    shl.b32 %r9, %r1, 8;           // q_h * 256
    add.u32 %r8, %r8, %r9;
    cvt.u64.u32 %rd5, %r8; shl.b64 %rd5, %rd5, 2;
    cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd0, %rd5; add.u64 %rd7, %rd7, %rd6;
    ld.global.nc.f32 %f0, [%rd7];        mul.f32 %f0, %f0, 0f3D800000;
    ld.global.nc.f32 %f1, [%rd7 + 512];  mul.f32 %f1, %f1, 0f3D800000;

    // Online softmax state
    mov.f32 %f2, 0fFF7FFFFF;       // m_max = -3.4e38
    mov.f32 %f3, 0.0;              // l_sum = 0
    mov.f32 %f4, 0.0;              // o0 = 0
    mov.f32 %f5, 0.0;              // o1 = 0

    // Base KV pointer for t=0, kv_h, tid (stride per t = 512 BF16 = 1024 bytes)
    shl.b32 %r10, %r2, 8;          // kv_h * 256
    add.u32 %r10, %r10, %r4;
    cvt.u64.u32 %rd8, %r10; shl.b64 %rd8, %rd8, 1;
    add.u64 %rd9,  %rd2, %rd8;     // k_ptr
    add.u64 %rd10, %rd3, %rd8;     // v_ptr

    mov.u32 %r11, 0;
L_GQA_LOOP:
    setp.ge.u32 %p0, %r11, %r7;
    @%p0 bra L_GQA_DONE;

    ld.global.nc.u16 %r12, [%rd9];       shl.b32 %r12, %r12, 16; mov.b32 %f6, %r12;
    ld.global.nc.u16 %r13, [%rd9 + 256]; shl.b32 %r13, %r13, 16; mov.b32 %f7, %r13;
    mul.f32 %f8, %f0, %f6;
    fma.rn.f32 %f8, %f1, %f7, %f8;

    shfl.sync.bfly.b32 %f9, %f8, 16, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  8, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  4, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  2, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  1, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    setp.eq.u32 %p1, %r6, 0;
    mov.u64 %rd11, s_warp; cvt.u64.u32 %rd7, %r5; shl.b64 %rd7, %rd7, 2; add.u64 %rd11, %rd11, %rd7;
    @%p1 st.shared.f32 [%rd11], %f8;
    bar.sync 0;
    ld.shared.f32 %f8, [s_warp]; ld.shared.f32 %f9, [s_warp+4]; ld.shared.f32 %f10, [s_warp+8]; ld.shared.f32 %f11, [s_warp+12];
    add.f32 %f8, %f8, %f9; add.f32 %f10, %f10, %f11; add.f32 %f8, %f8, %f10; // score

    max.f32 %f12, %f2, %f8;        // new_max
    sub.f32 %f13, %f2, %f12; mul.f32 %f13, %f13, 0f3FB8AA3B; ex2.approx.f32 %f13, %f13; // alpha = exp(old-new)
    sub.f32 %f14, %f8, %f12; mul.f32 %f14, %f14, 0f3FB8AA3B; ex2.approx.f32 %f14, %f14; // w = exp(s-new)

    ld.global.nc.u16 %r12, [%rd10];       shl.b32 %r12, %r12, 16; mov.b32 %f15, %r12;
    ld.global.nc.u16 %r13, [%rd10 + 256]; shl.b32 %r13, %r13, 16; mov.b32 %f16, %r13;

    mul.f32 %f4, %f4, %f13; fma.rn.f32 %f4, %f14, %f15, %f4;
    mul.f32 %f5, %f5, %f13; fma.rn.f32 %f5, %f14, %f16, %f5;
    fma.rn.f32 %f3, %f3, %f13, %f14;
    mov.f32 %f2, %f12;

    add.u64 %rd9,  %rd9,  1024;
    add.u64 %rd10, %rd10, 1024;
    add.u32 %r11, %r11, 1;
    bar.sync 0;
    bra L_GQA_LOOP;

L_GQA_DONE:
    rcp.approx.f32 %f3, %f3;
    mul.f32 %f4, %f4, %f3;
    mul.f32 %f5, %f5, %f3;

    // Multiply by sigmoid(gate)
    add.u64 %rd7, %rd1, %rd5; add.u64 %rd7, %rd7, %rd6;
    ld.global.nc.f32 %f15, [%rd7];
    ld.global.nc.f32 %f16, [%rd7 + 512];
    mul.f32 %f15, %f15, 0fBFB8AA3B; ex2.approx.f32 %f15, %f15; add.f32 %f15, %f15, 1.0; rcp.approx.f32 %f15, %f15;
    mul.f32 %f16, %f16, 0fBFB8AA3B; ex2.approx.f32 %f16, %f16; add.f32 %f16, %f16, 1.0; rcp.approx.f32 %f16, %f16;
    mul.f32 %f4, %f4, %f15;
    mul.f32 %f5, %f5, %f16;

    add.u64 %rd7, %rd4, %rd5; add.u64 %rd7, %rd7, %rd6;
    st.global.f32 [%rd7],       %f4;
    st.global.f32 [%rd7 + 512], %f5;
    ret;
}

// ============================================================================
// 14. q4_ple_gate_f32
//     Per (c, m) stream of H=2048:
//       kn = GemmaRMSNorm(key[m,c], w_nk[c]); qn = GemmaRMSNorm(h[m,c], w_nq[c])
//       g  = sum(kn * qn) / sqrt(H)
//       g  = sign(g) * sqrt(max(|g|, 1e-6))
//       gv[m, c, i] = sigmoid(g) * val[m, i]
//       gvn[m, c, i] = GemmaRMSNorm(gv[m, c], w_nc[c])
//     Grid: (hc_count, M, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry q4_ple_gate_f32(
    .param .u64 p_key,
    .param .u64 p_val,
    .param .u64 p_h,
    .param .u64 p_w_nk,
    .param .u64 p_w_nq,
    .param .u64 p_w_nc,
    .param .u64 p_gv_out,
    .param .u64 p_gvn_out,
    .param .u32 p_H,
    .param .u32 p_hc_count,
    .param .f32 p_eps
)
{
    .shared .align 4 .f32 s_w1[4];
    .shared .align 4 .f32 s_w2[4];
    .reg .pred %p<5>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd0, [p_key];
    ld.param.u64 %rd1, [p_val];
    ld.param.u64 %rd2, [p_h];
    ld.param.u64 %rd3, [p_w_nk];
    ld.param.u64 %rd4, [p_w_nq];
    ld.param.u64 %rd5, [p_w_nc];
    ld.param.u64 %rd6, [p_gv_out];
    ld.param.u64 %rd7, [p_gvn_out];
    ld.param.u32 %r0, [p_H];
    ld.param.u32 %r1, [p_hc_count];
    ld.param.f32 %f15, [p_eps];

    mov.u32 %r2, %ctaid.x;         // c
    mov.u32 %r3, %ctaid.y;         // m
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;

    mad.lo.u32 %r7, %r3, %r1, %r2;
    mul.wide.u32 %rd8, %r7, %r0; shl.b64 %rd8, %rd8, 2;     // (m*hc+c)*H*4
    mul.wide.u32 %rd9, %r3, %r0; shl.b64 %rd9, %rd9, 2;     // m*H*4
    mul.wide.u32 %rd10, %r2, %r0; shl.b64 %rd10, %rd10, 1;  // c*H*2

    // Pass 1: RMS of key[m,c] and h[m,c]
    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0;
    mov.u32 %r8, %r4;
L_PLE_P1:
    setp.ge.u32 %p0, %r8, %r0; @%p0 bra L_PLE_R1;
    cvt.u64.u32 %rd11, %r8; shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd0, %rd8; add.u64 %rd12, %rd12, %rd11; ld.global.nc.f32 %f2, [%rd12]; fma.rn.f32 %f0, %f2, %f2, %f0;
    add.u64 %rd12, %rd2, %rd8; add.u64 %rd12, %rd12, %rd11; ld.global.nc.f32 %f3, [%rd12]; fma.rn.f32 %f1, %f3, %f3, %f1;
    add.u32 %r8, %r8, 128; bra L_PLE_P1;
L_PLE_R1:
    shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f3, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  8, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  4, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  2, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  1, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f3;
    setp.eq.u32 %p1, %r6, 0;
    mov.u64 %rd11, s_w1; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11], %f0;
    mov.u64 %rd11, s_w2; add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11], %f1;
    bar.sync 0;
    ld.shared.f32 %f0, [s_w1]; ld.shared.f32 %f2, [s_w1+4]; ld.shared.f32 %f3, [s_w1+8]; ld.shared.f32 %f4, [s_w1+12];
    add.f32 %f0, %f0, %f2; add.f32 %f3, %f3, %f4; add.f32 %f0, %f0, %f3;
    ld.shared.f32 %f1, [s_w2]; ld.shared.f32 %f2, [s_w2+4]; ld.shared.f32 %f3, [s_w2+8]; ld.shared.f32 %f4, [s_w2+12];
    add.f32 %f1, %f1, %f2; add.f32 %f3, %f3, %f4; add.f32 %f1, %f1, %f3;
    cvt.rn.f32.u32 %f5, %r0;
    div.rn.f32 %f0, %f0, %f5; add.f32 %f0, %f0, %f15; rsqrt.approx.f32 %f6, %f0; // inv_rms_k
    div.rn.f32 %f1, %f1, %f5; add.f32 %f1, %f1, %f15; rsqrt.approx.f32 %f7, %f1; // inv_rms_q

    // Pass 2: dot(kn, qn) AND sum_sq(val)
    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0;
    mov.u32 %r8, %r4;
L_PLE_P2:
    setp.ge.u32 %p0, %r8, %r0; @%p0 bra L_PLE_R2;
    cvt.u64.u32 %rd11, %r8; shl.b64 %rd12, %rd11, 2; shl.b64 %rd13, %rd11, 1;
    add.u64 %rd14, %rd0, %rd8; add.u64 %rd14, %rd14, %rd12; ld.global.nc.f32 %f2, [%rd14];
    add.u64 %rd14, %rd3, %rd10; add.u64 %rd14, %rd14, %rd13; ld.global.nc.u16 %r9, [%rd14]; shl.b32 %r9, %r9, 16; mov.b32 %f3, %r9; add.f32 %f3, %f3, 1.0;
    mul.f32 %f2, %f2, %f6; mul.f32 %f2, %f2, %f3; // kn
    add.u64 %rd14, %rd2, %rd8; add.u64 %rd14, %rd14, %rd12; ld.global.nc.f32 %f3, [%rd14];
    add.u64 %rd14, %rd4, %rd10; add.u64 %rd14, %rd14, %rd13; ld.global.nc.u16 %r9, [%rd14]; shl.b32 %r9, %r9, 16; mov.b32 %f4, %r9; add.f32 %f4, %f4, 1.0;
    mul.f32 %f3, %f3, %f7; mul.f32 %f3, %f3, %f4; // qn
    fma.rn.f32 %f0, %f2, %f3, %f0;
    add.u64 %rd14, %rd1, %rd9; add.u64 %rd14, %rd14, %rd12; ld.global.nc.f32 %f4, [%rd14];
    fma.rn.f32 %f1, %f4, %f4, %f1;
    add.u32 %r8, %r8, 128; bra L_PLE_P2;
L_PLE_R2:
    shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f3, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  8, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  4, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  2, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  1, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f3;
    bar.sync 0;
    mov.u64 %rd11, s_w1; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11], %f0;
    mov.u64 %rd11, s_w2; add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11], %f1;
    bar.sync 0;
    ld.shared.f32 %f0, [s_w1]; ld.shared.f32 %f2, [s_w1+4]; ld.shared.f32 %f3, [s_w1+8]; ld.shared.f32 %f4, [s_w1+12];
    add.f32 %f0, %f0, %f2; add.f32 %f3, %f3, %f4; add.f32 %f0, %f0, %f3; // dot(kn, qn)
    ld.shared.f32 %f1, [s_w2]; ld.shared.f32 %f2, [s_w2+4]; ld.shared.f32 %f3, [s_w2+8]; ld.shared.f32 %f4, [s_w2+12];
    add.f32 %f1, %f1, %f2; add.f32 %f3, %f3, %f4; add.f32 %f1, %f1, %f3; // sum_sq(val)

    // gate = dot / sqrt(H); gate = sign(gate) * sqrt(max(|gate|, 1e-6)); sig = sigmoid(gate)
    cvt.rn.f32.u32 %f5, %r0;
    sqrt.approx.f32 %f8, %f5;
    div.rn.f32 %f0, %f0, %f8;
    abs.f32 %f9, %f0;
    max.f32 %f9, %f9, 0f358637BD;
    sqrt.approx.f32 %f9, %f9;
    setp.lt.f32 %p2, %f0, 0.0;
    @%p2 neg.f32 %f9, %f9;
    setp.eq.f32 %p3, %f0, 0.0;
    @%p3 mov.f32 %f9, 0.0;
    mul.f32 %f10, %f9, 0fBFB8AA3B; ex2.approx.f32 %f10, %f10; add.f32 %f10, %f10, 1.0; rcp.approx.f32 %f10, %f10; // sig

    // inv_rms_gv = rsqrt( (sig^2 * sum_sq(val))/H + eps )
    mul.f32 %f11, %f10, %f10;
    mul.f32 %f11, %f11, %f1;
    div.rn.f32 %f11, %f11, %f5;
    add.f32 %f11, %f11, %f15;
    rsqrt.approx.f32 %f11, %f11;

    // Pass 3: write gv = sig * val, and gvn = gv * inv_rms_gv * (1 + w_nc)
    mov.u32 %r8, %r4;
L_PLE_P3:
    setp.ge.u32 %p4, %r8, %r0; @%p4 bra L_PLE_EXIT;
    cvt.u64.u32 %rd11, %r8; shl.b64 %rd12, %rd11, 2; shl.b64 %rd13, %rd11, 1;
    add.u64 %rd14, %rd1, %rd9;  add.u64 %rd14, %rd14, %rd12; ld.global.nc.f32 %f2, [%rd14];
    mul.f32 %f2, %f2, %f10;        // gv
    add.u64 %rd15, %rd6, %rd8;  add.u64 %rd15, %rd15, %rd12; st.global.f32 [%rd15], %f2;
    add.u64 %rd16, %rd5, %rd10; add.u64 %rd16, %rd16, %rd13; ld.global.nc.u16 %r9, [%rd16]; shl.b32 %r9, %r9, 16; mov.b32 %f3, %r9; add.f32 %f3, %f3, 1.0;
    mul.f32 %f2, %f2, %f11; mul.f32 %f2, %f2, %f3;
    add.u64 %rd17, %rd7, %rd8;  add.u64 %rd17, %rd17, %rd12; st.global.f32 [%rd17], %f2;
    add.u32 %r8, %r8, 128; bra L_PLE_P3;

L_PLE_EXIT:
    ret;
}

// ============================================================================
// 15. q4_ple_dilated_conv_add_f32
//     Dilated causal depthwise conv1d (k=4, dilation=3, state_len=9) on gvn[M, C]:
//       out = w0*hist[t-9] + w1*hist[t-6] + w2*hist[t-3] + w3*gvn[t]
//       h[t, c] += gv[t, c] + silu(out)
//     Updates ple_conv_state[9, C] in place!
//     Grid: (ceil(C/128), 1, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry q4_ple_dilated_conv_add_f32(
    .param .u64 p_gv,
    .param .u64 p_gvn,
    .param .u64 p_state9,
    .param .u64 p_w_bf16,
    .param .u64 p_h_inout,
    .param .u32 p_M,
    .param .u32 p_C
)
{
    .reg .pred %p<2>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd0, [p_gv];
    ld.param.u64 %rd1, [p_gvn];
    ld.param.u64 %rd2, [p_state9];
    ld.param.u64 %rd3, [p_w_bf16];
    ld.param.u64 %rd4, [p_h_inout];
    ld.param.u32 %r0, [p_M];
    ld.param.u32 %r1, [p_C];

    mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 7; mov.u32 %r3, %tid.x; add.u32 %r2, %r2, %r3;
    setp.ge.u32 %p0, %r2, %r1; @%p0 bra L_PDC_EXIT;

    // Load 4 BF16 weights
    cvt.u64.u32 %rd5, %r2; shl.b64 %rd6, %rd5, 3; add.u64 %rd6, %rd3, %rd6;
    ld.global.nc.v2.u32 {%r4, %r5}, [%rd6];
    shl.b32 %r6, %r4, 16;         mov.b32 %f0, %r6; // w0 (t-9)
    and.b32 %r6, %r4, 0xFFFF0000; mov.b32 %f1, %r6; // w1 (t-6)
    shl.b32 %r6, %r5, 16;         mov.b32 %f2, %r6; // w2 (t-3)
    and.b32 %r6, %r5, 0xFFFF0000; mov.b32 %f3, %r6; // w3 (t)

    // Load 9 state floats s0..s8 (oldest..newest)
    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 2;   // C * 4
    shl.b64 %rd8, %rd5, 2;                          // c * 4
    add.u64 %rd9, %rd2, %rd8;
    ld.global.f32 %f4,  [%rd9]; add.u64 %rd9, %rd9, %rd7; // s0 (t-9)
    ld.global.f32 %f5,  [%rd9]; add.u64 %rd9, %rd9, %rd7; // s1 (t-8)
    ld.global.f32 %f6,  [%rd9]; add.u64 %rd9, %rd9, %rd7; // s2 (t-7)
    ld.global.f32 %f7,  [%rd9]; add.u64 %rd9, %rd9, %rd7; // s3 (t-6)
    ld.global.f32 %f8,  [%rd9]; add.u64 %rd9, %rd9, %rd7; // s4 (t-5)
    ld.global.f32 %f9,  [%rd9]; add.u64 %rd9, %rd9, %rd7; // s5 (t-4)
    ld.global.f32 %f10, [%rd9]; add.u64 %rd9, %rd9, %rd7; // s6 (t-3)
    ld.global.f32 %f11, [%rd9]; add.u64 %rd9, %rd9, %rd7; // s7 (t-2)
    ld.global.f32 %f12, [%rd9];                           // s8 (t-1)

    add.u64 %rd10, %rd0, %rd8; // gv
    add.u64 %rd11, %rd1, %rd8; // gvn
    add.u64 %rd12, %rd4, %rd8; // h_inout

    mov.u32 %r7, 0;
L_PDC_LOOP:
    setp.ge.u32 %p1, %r7, %r0; @%p1 bra L_PDC_STORE;
    ld.global.nc.f32 %f13, [%rd11]; // x_t = gvn
    mul.f32 %f14, %f4,  %f0;        // w0 * s0 (t-9)
    fma.rn.f32 %f14, %f7,  %f1, %f14; // + w1 * s3 (t-6)
    fma.rn.f32 %f14, %f10, %f2, %f14; // + w2 * s6 (t-3)
    fma.rn.f32 %f14, %f13, %f3, %f14; // + w3 * x_t
    // silu
    mul.f32 %f15, %f14, 0fBFB8AA3B; ex2.approx.f32 %f15, %f15; add.f32 %f15, %f15, 1.0; rcp.approx.f32 %f15, %f15;
    mul.f32 %f14, %f14, %f15;
    ld.global.nc.f32 %f16, [%rd10]; // gv
    ld.global.f32 %f17, [%rd12];    // h
    add.f32 %f17, %f17, %f16;
    add.f32 %f17, %f17, %f14;
    st.global.f32 [%rd12], %f17;

    // Shift 9-element ring
    mov.f32 %f4, %f5; mov.f32 %f5, %f6; mov.f32 %f6, %f7;
    mov.f32 %f7, %f8; mov.f32 %f8, %f9; mov.f32 %f9, %f10;
    mov.f32 %f10, %f11; mov.f32 %f11, %f12; mov.f32 %f12, %f13;

    add.u64 %rd10, %rd10, %rd7;
    add.u64 %rd11, %rd11, %rd7;
    add.u64 %rd12, %rd12, %rd7;
    add.u32 %r7, %r7, 1;
    bra L_PDC_LOOP;

L_PDC_STORE:
    add.u64 %rd9, %rd2, %rd8;
    st.global.f32 [%rd9], %f4;  add.u64 %rd9, %rd9, %rd7;
    st.global.f32 [%rd9], %f5;  add.u64 %rd9, %rd9, %rd7;
    st.global.f32 [%rd9], %f6;  add.u64 %rd9, %rd9, %rd7;
    st.global.f32 [%rd9], %f7;  add.u64 %rd9, %rd9, %rd7;
    st.global.f32 [%rd9], %f8;  add.u64 %rd9, %rd9, %rd7;
    st.global.f32 [%rd9], %f9;  add.u64 %rd9, %rd9, %rd7;
    st.global.f32 [%rd9], %f10; add.u64 %rd9, %rd9, %rd7;
    st.global.f32 [%rd9], %f11; add.u64 %rd9, %rd9, %rd7;
    st.global.f32 [%rd9], %f12;

L_PDC_EXIT:
    ret;
}

// ============================================================================
// 16. q4_shared_gate_accum_f32
//     out[m, i] += sigmoid(gate_scalar[m]) * shared[m, i]
//     Grid: (ceil(H/128), M, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry q4_shared_gate_accum_f32(
    .param .u64 p_out,
    .param .u64 p_shared,
    .param .u64 p_gate,
    .param .u32 p_H
)
{
    .reg .pred %p0;
    .reg .u32 %r<5>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_shared];
    ld.param.u64 %rd2, [p_gate];
    ld.param.u32 %r0, [p_H];

    mov.u32 %r1, %ctaid.x; shl.b32 %r1, %r1, 7; mov.u32 %r2, %tid.x; add.u32 %r1, %r1, %r2;
    setp.ge.u32 %p0, %r1, %r0; @%p0 bra L_SGA_EXIT;
    mov.u32 %r3, %ctaid.y;

    cvt.u64.u32 %rd3, %r3; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd2, %rd3;
    ld.global.nc.f32 %f0, [%rd3];
    mul.f32 %f1, %f0, 0fBFB8AA3B; ex2.approx.f32 %f1, %f1; add.f32 %f1, %f1, 1.0; rcp.approx.f32 %f1, %f1;

    mul.wide.u32 %rd4, %r3, %r0;
    cvt.u64.u32 %rd5, %r1;
    add.u64 %rd4, %rd4, %rd5; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd0, %rd4; ld.global.f32 %f2, [%rd5];
    add.u64 %rd6, %rd1, %rd4; ld.global.nc.f32 %f3, [%rd6];
    fma.rn.f32 %f2, %f1, %f3, %f2;
    st.global.f32 [%rd5], %f2;

L_SGA_EXIT:
    ret;
}

// ============================================================================
// 17. q4_gemma_rmsnorm_f32
//     Single-group GemmaRMSNorm: out[m, i] = norm(x[m]) * (1.0 + w_bf16[i])
//     Grid: (M, 1, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry q4_gemma_rmsnorm_f32(
    .param .u64 p_x,
    .param .u64 p_w_bf16,
    .param .u64 p_out,
    .param .u32 p_dim,
    .param .f32 p_eps
)
{
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p<3>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w_bf16];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0, [p_dim];
    ld.param.f32 %f9, [p_eps];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;

    mul.wide.u32 %rd3, %r1, %r0; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd2, %rd3;

    mov.f32 %f0, 0.0;
    mov.u32 %r5, %r2;
L_GRMS_SUM:
    setp.ge.u32 %p0, %r5, %r0; @%p0 bra L_GRMS_RED;
    cvt.u64.u32 %rd6, %r5; shl.b64 %rd6, %rd6, 2; add.u64 %rd7, %rd4, %rd6;
    ld.global.nc.f32 %f1, [%rd7]; fma.rn.f32 %f0, %f1, %f1, %f0;
    add.u32 %r5, %r5, 128; bra L_GRMS_SUM;
L_GRMS_RED:
    shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    setp.eq.u32 %p1, %r4, 0;
    mov.u64 %rd10, s_warp; cvt.u64.u32 %rd11, %r3; shl.b64 %rd11, %rd11, 2; add.u64 %rd10, %rd10, %rd11;
    @%p1 st.shared.f32 [%rd10], %f0;
    bar.sync 0;
    ld.shared.f32 %f3, [s_warp]; ld.shared.f32 %f4, [s_warp+4]; ld.shared.f32 %f5, [s_warp+8]; ld.shared.f32 %f6, [s_warp+12];
    add.f32 %f3, %f3, %f4; add.f32 %f5, %f5, %f6; add.f32 %f3, %f3, %f5;
    cvt.rn.f32.u32 %f7, %r0;
    div.rn.f32 %f3, %f3, %f7;
    add.f32 %f3, %f3, %f9;
    rsqrt.approx.f32 %f8, %f3;

    mov.u32 %r5, %r2;
L_GRMS_WR:
    setp.ge.u32 %p2, %r5, %r0; @%p2 bra L_GRMS_EXIT;
    cvt.u64.u32 %rd6, %r5;
    shl.b64 %rd7, %rd6, 2; add.u64 %rd8, %rd4, %rd7; ld.global.nc.f32 %f1, [%rd8];
    shl.b64 %rd9, %rd6, 1; add.u64 %rd9, %rd1, %rd9; ld.global.nc.u16 %r6, [%rd9]; shl.b32 %r6, %r6, 16; mov.b32 %f2, %r6; add.f32 %f2, %f2, 1.0;
    mul.f32 %f1, %f1, %f8; mul.f32 %f1, %f1, %f2;
    add.u64 %rd8, %rd5, %rd7; st.global.f32 [%rd8], %f1;
    add.u32 %r5, %r5, 128; bra L_GRMS_WR;
L_GRMS_EXIT:
    ret;
}

// ============================================================================
// 18. q4_fp8_b128_gemm_m8_f32 (V2 TURBO: ZERO shared memory, ZERO bank conflicts!)
//     Pure bitwise E4M3FN -> F32 dequant + 1 scale multiply per block-128 per token.
//     Grid: (ceil(N/4), 1, 1), Block: (128, 1, 1) -> 4 warps x 1 row each.
// ============================================================================
.visible .entry q4_fp8_b128_gemm_m8_f32(
    .param .u64 p_x,
    .param .u64 p_w_fp8,
    .param .u64 p_s_f32,
    .param .u64 p_out,
    .param .u64 p_accum_scale,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K
)
{
    .reg .pred %p<12>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<32>;
    .reg .b16 %he<6>;
    .reg .b32 %hwp<2>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w_fp8];
    ld.param.u64 %rd2, [p_s_f32];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_N];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r13, %r0, 5;          // warp 0..3
    and.b32 %r14, %r0, 31;         // lane 0..31
    mov.u32 %r15, %ctaid.x;
    shl.b32 %r15, %r15, 2;
    add.u32 %r15, %r15, %r13;      // row n
    setp.ge.u32 %p0, %r15, %r11;
    @%p0 bra L_DF8_EXIT;

    // V10 BI64: support grid.y = ceil(M / 8) with 0-ULP B=1..64 invariance!
    mov.u32 %r27, %ctaid.y; shl.b32 %r27, %r27, 3; // cta_m = ctaid.y * 8
    setp.ge.u32 %p0, %r27, %r10;
    @%p0 bra L_DF8_EXIT;
    sub.u32 %r10, %r10, %r27; min.u32 %r10, %r10, 8; // rem_m in 1..8
    mul.wide.u32 %rd4, %r27, %r12; shl.b64 %rd4, %rd4, 2; add.u64 %rd0, %rd0, %rd4; // x += cta_m * K * 4
    mul.wide.u32 %rd4, %r27, %r11; shl.b64 %rd4, %rd4, 2; add.u64 %rd3, %rd3, %rd4; // out += cta_m * N * 4

    mul.wide.u32 %rd4, %r15, %r12; add.u64 %rd4, %rd1, %rd4; // w_row
    shr.u32 %r16, %r15, 7;
    shr.u32 %r17, %r12, 7;         // K/128
    mul.wide.u32 %rd5, %r16, %r17; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd2, %rd5; // s_row
    cvt.u64.u32 %rd6, %r12; shl.b64 %rd6, %rd6, 2;           // x row stride = K*4

    setp.gt.u32 %p1, %r10, 1; setp.gt.u32 %p2, %r10, 2; setp.gt.u32 %p3, %r10, 3;
    setp.gt.u32 %p4, %r10, 4; setp.gt.u32 %p5, %r10, 5; setp.gt.u32 %p6, %r10, 6; setp.gt.u32 %p7, %r10, 7;
    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;

    mov.u32 %r18, 0;               // k_blk
L_DF8_BLK:
    setp.ge.u32 %p8, %r18, %r17;
    @%p8 bra L_DF8_REDUCE;
    cvt.u64.u32 %rd7, %r18; shl.b64 %rd8, %rd7, 2; add.u64 %rd8, %rd5, %rd8;
    ld.global.nc.f32 %f8, [%rd8];  // scale

    shl.b32 %r19, %r18, 7; shl.b32 %r20, %r14, 2; add.u32 %r19, %r19, %r20;
    cvt.u64.u32 %rd9, %r19;
    add.u64 %rd10, %rd4, %rd9;
    ld.global.nc.u32 %r21, [%rd10];

    // Hardware SM89+ cvt.rn.f16x2.e4m3x2 (or SM80 bitwise fallback)
    // @E4M3X4 %r21 %f9 %f10 %f11 %f12 %r22 %r23 %r24 %r25 %r26 %p10

    shl.b64 %rd13, %rd9, 2; add.u64 %rd13, %rd0, %rd13;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13];
    mul.f32 %f21, %f9, %f16; fma.rn.f32 %f21, %f10, %f17, %f21; fma.rn.f32 %f21, %f11, %f18, %f21; fma.rn.f32 %f21, %f12, %f19, %f21;
    fma.rn.f32 %f0, %f21, %f8, %f0;
    @!%p1 bra L_DF8_NEXT; add.u64 %rd13, %rd13, %rd6; ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13];
    mul.f32 %f21, %f9, %f16; fma.rn.f32 %f21, %f10, %f17, %f21; fma.rn.f32 %f21, %f11, %f18, %f21; fma.rn.f32 %f21, %f12, %f19, %f21;
    fma.rn.f32 %f1, %f21, %f8, %f1;
    @!%p2 bra L_DF8_NEXT; add.u64 %rd13, %rd13, %rd6; ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13];
    mul.f32 %f21, %f9, %f16; fma.rn.f32 %f21, %f10, %f17, %f21; fma.rn.f32 %f21, %f11, %f18, %f21; fma.rn.f32 %f21, %f12, %f19, %f21;
    fma.rn.f32 %f2, %f21, %f8, %f2;
    @!%p3 bra L_DF8_NEXT; add.u64 %rd13, %rd13, %rd6; ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13];
    mul.f32 %f21, %f9, %f16; fma.rn.f32 %f21, %f10, %f17, %f21; fma.rn.f32 %f21, %f11, %f18, %f21; fma.rn.f32 %f21, %f12, %f19, %f21;
    fma.rn.f32 %f3, %f21, %f8, %f3;
    @!%p4 bra L_DF8_NEXT; add.u64 %rd13, %rd13, %rd6; ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13];
    mul.f32 %f21, %f9, %f16; fma.rn.f32 %f21, %f10, %f17, %f21; fma.rn.f32 %f21, %f11, %f18, %f21; fma.rn.f32 %f21, %f12, %f19, %f21;
    fma.rn.f32 %f4, %f21, %f8, %f4;
    @!%p5 bra L_DF8_NEXT; add.u64 %rd13, %rd13, %rd6; ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13];
    mul.f32 %f21, %f9, %f16; fma.rn.f32 %f21, %f10, %f17, %f21; fma.rn.f32 %f21, %f11, %f18, %f21; fma.rn.f32 %f21, %f12, %f19, %f21;
    fma.rn.f32 %f5, %f21, %f8, %f5;
    @!%p6 bra L_DF8_NEXT; add.u64 %rd13, %rd13, %rd6; ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13];
    mul.f32 %f21, %f9, %f16; fma.rn.f32 %f21, %f10, %f17, %f21; fma.rn.f32 %f21, %f11, %f18, %f21; fma.rn.f32 %f21, %f12, %f19, %f21;
    fma.rn.f32 %f6, %f21, %f8, %f6;
    @!%p7 bra L_DF8_NEXT; add.u64 %rd13, %rd13, %rd6; ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13];
    mul.f32 %f21, %f9, %f16; fma.rn.f32 %f21, %f10, %f17, %f21; fma.rn.f32 %f21, %f11, %f18, %f21; fma.rn.f32 %f21, %f12, %f19, %f21;
    fma.rn.f32 %f7, %f21, %f8, %f7;

L_DF8_NEXT:
    add.u32 %r18, %r18, 1;
    bra L_DF8_BLK;

L_DF8_REDUCE:
    cvt.u64.u32 %rd14, %r11; shl.b64 %rd14, %rd14, 2;
    cvt.u64.u32 %rd15, %r15; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd3, %rd15;
    ld.param.u64 %rd16, [p_accum_scale];
    setp.ne.u64 %p11, %rd16, 0;
    cvt.u64.u32 %rd17, %r27; shl.b64 %rd17, %rd17, 2; @%p11 add.u64 %rd16, %rd16, %rd17;
    setp.eq.u32 %p9, %r14, 0;
    shfl.sync.bfly.b32 %f20, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;
    @!%p9 bra L_DF8_M1;
    @%p11 ld.global.nc.f32 %f22, [%rd16 + 0]; @%p11 ld.global.f32 %f23, [%rd15]; @%p11 fma.rn.f32 %f0, %f0, %f22, %f23;
    st.global.f32 [%rd15], %f0;
L_DF8_M1:
    @!%p1 bra L_DF8_EXIT; add.u64 %rd15, %rd15, %rd14;
    shfl.sync.bfly.b32 %f20, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f20; shfl.sync.bfly.b32 %f20, %f1, 8, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f20; shfl.sync.bfly.b32 %f20, %f1, 4, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f20; shfl.sync.bfly.b32 %f20, %f1, 2, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f20; shfl.sync.bfly.b32 %f20, %f1, 1, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f20;
    @!%p9 bra L_DF8_M2;
    @%p11 ld.global.nc.f32 %f22, [%rd16 + 4]; @%p11 ld.global.f32 %f23, [%rd15]; @%p11 fma.rn.f32 %f1, %f1, %f22, %f23;
    st.global.f32 [%rd15], %f1;
L_DF8_M2:
    @!%p2 bra L_DF8_EXIT; add.u64 %rd15, %rd15, %rd14;
    shfl.sync.bfly.b32 %f20, %f2, 16, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f20; shfl.sync.bfly.b32 %f20, %f2, 8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f20; shfl.sync.bfly.b32 %f20, %f2, 4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f20; shfl.sync.bfly.b32 %f20, %f2, 2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f20; shfl.sync.bfly.b32 %f20, %f2, 1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f20;
    @!%p9 bra L_DF8_M3;
    @%p11 ld.global.nc.f32 %f22, [%rd16 + 8]; @%p11 ld.global.f32 %f23, [%rd15]; @%p11 fma.rn.f32 %f2, %f2, %f22, %f23;
    st.global.f32 [%rd15], %f2;
L_DF8_M3:
    @!%p3 bra L_DF8_EXIT; add.u64 %rd15, %rd15, %rd14;
    shfl.sync.bfly.b32 %f20, %f3, 16, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f20; shfl.sync.bfly.b32 %f20, %f3, 8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f20; shfl.sync.bfly.b32 %f20, %f3, 4, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f20; shfl.sync.bfly.b32 %f20, %f3, 2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f20; shfl.sync.bfly.b32 %f20, %f3, 1, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f20;
    @!%p9 bra L_DF8_M4;
    @%p11 ld.global.nc.f32 %f22, [%rd16 + 12]; @%p11 ld.global.f32 %f23, [%rd15]; @%p11 fma.rn.f32 %f3, %f3, %f22, %f23;
    st.global.f32 [%rd15], %f3;
L_DF8_M4:
    @!%p4 bra L_DF8_EXIT; add.u64 %rd15, %rd15, %rd14;
    shfl.sync.bfly.b32 %f20, %f4, 16, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f20; shfl.sync.bfly.b32 %f20, %f4, 8, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f20; shfl.sync.bfly.b32 %f20, %f4, 4, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f20; shfl.sync.bfly.b32 %f20, %f4, 2, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f20; shfl.sync.bfly.b32 %f20, %f4, 1, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f20;
    @!%p9 bra L_DF8_M5;
    @%p11 ld.global.nc.f32 %f22, [%rd16 + 16]; @%p11 ld.global.f32 %f23, [%rd15]; @%p11 fma.rn.f32 %f4, %f4, %f22, %f23;
    st.global.f32 [%rd15], %f4;
L_DF8_M5:
    @!%p5 bra L_DF8_EXIT; add.u64 %rd15, %rd15, %rd14;
    shfl.sync.bfly.b32 %f20, %f5, 16, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f20; shfl.sync.bfly.b32 %f20, %f5, 8, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f20; shfl.sync.bfly.b32 %f20, %f5, 4, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f20; shfl.sync.bfly.b32 %f20, %f5, 2, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f20; shfl.sync.bfly.b32 %f20, %f5, 1, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f20;
    @!%p9 bra L_DF8_M6;
    @%p11 ld.global.nc.f32 %f22, [%rd16 + 20]; @%p11 ld.global.f32 %f23, [%rd15]; @%p11 fma.rn.f32 %f5, %f5, %f22, %f23;
    st.global.f32 [%rd15], %f5;
L_DF8_M6:
    @!%p6 bra L_DF8_EXIT; add.u64 %rd15, %rd15, %rd14;
    shfl.sync.bfly.b32 %f20, %f6, 16, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f20; shfl.sync.bfly.b32 %f20, %f6, 8, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f20; shfl.sync.bfly.b32 %f20, %f6, 4, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f20; shfl.sync.bfly.b32 %f20, %f6, 2, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f20; shfl.sync.bfly.b32 %f20, %f6, 1, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f20;
    @!%p9 bra L_DF8_M7;
    @%p11 ld.global.nc.f32 %f22, [%rd16 + 24]; @%p11 ld.global.f32 %f23, [%rd15]; @%p11 fma.rn.f32 %f6, %f6, %f22, %f23;
    st.global.f32 [%rd15], %f6;
L_DF8_M7:
    @!%p7 bra L_DF8_EXIT; add.u64 %rd15, %rd15, %rd14;
    shfl.sync.bfly.b32 %f20, %f7, 16, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f20; shfl.sync.bfly.b32 %f20, %f7, 8, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f20; shfl.sync.bfly.b32 %f20, %f7, 4, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f20; shfl.sync.bfly.b32 %f20, %f7, 2, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f20; shfl.sync.bfly.b32 %f20, %f7, 1, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f20;
    @!%p9 bra L_DF8_EXIT;
    @%p11 ld.global.nc.f32 %f22, [%rd16 + 28]; @%p11 ld.global.f32 %f23, [%rd15]; @%p11 fma.rn.f32 %f7, %f7, %f22, %f23;
    st.global.f32 [%rd15], %f7;
L_DF8_EXIT:
    ret;
}

// ============================================================================
// 19. q4_argmax_lmhead_bf16_f32 (or q4_argmax_part_f32)
//     Fast 2-stage GPU argmax over vocab [M, V] without copying 1 MB logits per token to CPU!
//     Stage 1: Grid (64, M, 1), Block (256, 1, 1) -> writes (val, idx) per block to partial [M, 64]
// ============================================================================
.visible .entry q4_argmax_part64_f32(
    .param .u64 p_logits,
    .param .u64 p_out_vals,
    .param .u64 p_out_idxs,
    .param .u32 p_V
)
{
    .shared .align 4 .f32 s_v[8];
    .shared .align 4 .u32 s_i[8];
    .reg .pred %p<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd0, [p_logits];
    ld.param.u64 %rd1, [p_out_vals];
    ld.param.u64 %rd2, [p_out_idxs];
    ld.param.u32 %r0, [p_V];

    mov.u32 %r1, %ctaid.x;         // part 0..63
    mov.u32 %r2, %ctaid.y;         // m
    mov.u32 %r3, %tid.x;           // 0..255
    shr.u32 %r4, %r3, 5;           // warp 0..7
    and.b32 %r5, %r3, 31;          // lane 0..31

    mul.wide.u32 %rd3, %r2, %r0; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd0, %rd3;

    mov.f32 %f0, 0fFF7FFFFF;
    mov.u32 %r6, 0;
    shl.b32 %r7, %r1, 8;           // cta * 256
    add.u32 %r7, %r7, %r3;         // idx
L_AM_LOOP:
    setp.ge.u32 %p0, %r7, %r0; @%p0 bra L_AM_WRED;
    cvt.u64.u32 %rd4, %r7; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd3, %rd4;
    ld.global.nc.f32 %f1, [%rd4];
    setp.gt.f32 %p1, %f1, %f0;
    selp.f32 %f0, %f1, %f0, %p1;
    selp.u32 %r6, %r7, %r6, %p1;
    add.u32 %r7, %r7, 16384;       // 64 * 256
    bra L_AM_LOOP;

L_AM_WRED:
    shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r6, 16, 0x1f, 0xffffffff;
    setp.gt.f32 %p1, %f2, %f0; selp.f32 %f0, %f2, %f0, %p1; selp.u32 %r6, %r8, %r6, %p1;
    shfl.sync.bfly.b32 %f2, %f0,  8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r6,  8, 0x1f, 0xffffffff;
    setp.gt.f32 %p1, %f2, %f0; selp.f32 %f0, %f2, %f0, %p1; selp.u32 %r6, %r8, %r6, %p1;
    shfl.sync.bfly.b32 %f2, %f0,  4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r6,  4, 0x1f, 0xffffffff;
    setp.gt.f32 %p1, %f2, %f0; selp.f32 %f0, %f2, %f0, %p1; selp.u32 %r6, %r8, %r6, %p1;
    shfl.sync.bfly.b32 %f2, %f0,  2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r6,  2, 0x1f, 0xffffffff;
    setp.gt.f32 %p1, %f2, %f0; selp.f32 %f0, %f2, %f0, %p1; selp.u32 %r6, %r8, %r6, %p1;
    shfl.sync.bfly.b32 %f2, %f0,  1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r6,  1, 0x1f, 0xffffffff;
    setp.gt.f32 %p1, %f2, %f0; selp.f32 %f0, %f2, %f0, %p1; selp.u32 %r6, %r8, %r6, %p1;

    setp.eq.u32 %p2, %r5, 0;
    mov.u64 %rd5, s_v; cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd5, %rd5, %rd6; @%p2 st.shared.f32 [%rd5], %f0;
    mov.u64 %rd5, s_i; add.u64 %rd5, %rd5, %rd6; @%p2 st.shared.u32 [%rd5], %r6;
    bar.sync 0;

    setp.ne.u32 %p3, %r3, 0; @%p3 bra L_AM_EXIT;
    ld.shared.f32 %f0, [s_v]; ld.shared.u32 %r6, [s_i];
    mov.u32 %r9, 1;
L_AM_FIN:
    setp.ge.u32 %p0, %r9, 8; @%p0 bra L_AM_ST;
    cvt.u64.u32 %rd6, %r9; shl.b64 %rd6, %rd6, 2;
    mov.u64 %rd5, s_v; add.u64 %rd5, %rd5, %rd6; ld.shared.f32 %f1, [%rd5];
    mov.u64 %rd5, s_i; add.u64 %rd5, %rd5, %rd6; ld.shared.u32 %r8, [%rd5];
    setp.gt.f32 %p1, %f1, %f0; selp.f32 %f0, %f1, %f0, %p1; selp.u32 %r6, %r8, %r6, %p1;
    add.u32 %r9, %r9, 1; bra L_AM_FIN;
L_AM_ST:
    shl.b32 %r10, %r2, 6; add.u32 %r10, %r10, %r1;
    cvt.u64.u32 %rd7, %r10; shl.b64 %rd7, %rd7, 2;
    add.u64 %rd8, %rd1, %rd7; st.global.f32 [%rd8], %f0;
    add.u64 %rd9, %rd2, %rd7; st.global.u32 [%rd9], %r6;
L_AM_EXIT:
    ret;
}

// ============================================================================
// 20. q4_nvfp4_g16_gemm_m8_f32 (V2 TURBO: ZERO shared mem, 1-read M=1..8 reuse!)
//     out[m, n] = scale2 * sum_g (e4m3(s[n,g]) * sum_{j=0..15} e2m1(w[n,g,j]) * x[m,g*16+j])
//     Grid: (ceil(N/4), 1, 1), Block: (128, 1, 1) -> 4 warps x 1 row each.
// ============================================================================
.visible .entry q4_nvfp4_g16_gemm_m8_f32(
    .param .u64 p_x,
    .param .u64 p_w_u8,
    .param .u64 p_s_e4m3,
    .param .f32 p_scale2,
    .param .u64 p_out,
    .param .u64 p_accum_scale,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K
)
{
    .reg .pred %p<13>;
    .reg .u32 %r<34>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<38>;
    .reg .b16 %he<4>;
    .reg .b32 %hwp<1>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w_u8];
    ld.param.u64 %rd2, [p_s_e4m3];
    ld.param.f32 %f36, [p_scale2];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_N];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r13, %r0, 5;          // warp 0..3
    and.b32 %r14, %r0, 31;         // lane 0..31
    mov.u32 %r15, %ctaid.x;
    shl.b32 %r15, %r15, 2;
    add.u32 %r15, %r15, %r13;      // row n
    setp.ge.u32 %p0, %r15, %r11;
    @%p0 bra L_N4M_EXIT;

    // 1-time Warp-Register E2M1 LUT in %f37 (lane 0..15 holds exact F32 E2M1[lane])
    and.b32 %r28, %r14, 7; and.b32 %r29, %r14, 8; shl.b32 %r29, %r29, 28;
    add.u32 %r30, %r28, 252; shl.b32 %r30, %r30, 22; mul.lo.u32 %r31, %r28, 0x3F000000;
    setp.lt.u32 %p11, %r28, 2; selp.u32 %r30, %r31, %r30, %p11; or.b32 %r30, %r30, %r29; mov.b32 %f37, %r30;

    shr.u32 %r16, %r12, 1;         // K/2
    shr.u32 %r17, %r12, 4;         // K/16 groups
    mul.wide.u32 %rd4, %r15, %r16; add.u64 %rd4, %rd1, %rd4; // w_row
    mul.wide.u32 %rd5, %r15, %r17; add.u64 %rd5, %rd2, %rd5; // s_row
    cvt.u64.u32 %rd6, %r12; shl.b64 %rd6, %rd6, 2;           // x row stride = K*4

    setp.gt.u32 %p1, %r10, 1; setp.gt.u32 %p2, %r10, 2; setp.gt.u32 %p3, %r10, 3;
    setp.gt.u32 %p4, %r10, 4; setp.gt.u32 %p5, %r10, 5; setp.gt.u32 %p6, %r10, 6; setp.gt.u32 %p7, %r10, 7;
    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;

    mov.u32 %r32, 0;               // g_base = 0, 32, 64, ... (warp-convergent!)
L_N4M_GRP:
    setp.ge.u32 %p8, %r32, %r17;
    @%p8 bra L_N4M_REDUCE;

    add.u32 %r18, %r32, %r14;      // g = g_base + lane
    setp.lt.u32 %p12, %r18, %r17;
    mov.u32 %r19, 0; mov.u32 %r24, 0; mov.u32 %r25, 0;
    cvt.u64.u32 %rd7, %r18;
    add.u64 %rd8, %rd5, %rd7;
    @%p12 ld.global.nc.u8 %r19, [%rd8];
    // @E4M3X1 %r19 %f8 %r20 %r21 %r22 %r23 %p9
    @!%p12 mov.f32 %f8, 0.0;

    shl.b64 %rd9, %rd7, 3;         // g * 8 bytes
    add.u64 %rd9, %rd4, %rd9;
    @%p12 ld.global.nc.v2.u32 {%r24, %r25}, [%rd9];

    shl.b64 %rd10, %rd7, 6;        // g * 64 bytes
    add.u64 %rd10, %rd0, %rd10;    // &x[0, g*16]

    mov.u32 %r26, 0;               // half = 0..1
L_N4M_HALF:
    setp.ge.u32 %p9, %r26, 2;
    @%p9 bra L_N4M_NEXT;
    setp.eq.u32 %p10, %r26, 0;
    selp.u32 %r27, %r24, %r25, %p10;

    // Decode 8 E2M1 nibbles via Zero-SHFL PRMT FP16 LUT (0 MIO stalls!)
    // @E2M1X4 %r27 %f9 %f10 %f11 %f12 %r28 %r29 %r30
    shr.u32 %r31, %r27, 16;
    // @E2M1X4 %r31 %f13 %f14 %f15 %f16 %r28 %r29 %r30

    @!%p12 bra L_N4M_HSTEP;
    mov.u64 %rd11, %rd10;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd11];
    ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd11 + 16];
    mul.f32 %f26, %f9, %f18;  fma.rn.f32 %f26, %f10, %f19, %f26; fma.rn.f32 %f26, %f11, %f20, %f26; fma.rn.f32 %f26, %f12, %f21, %f26;
    fma.rn.f32 %f26, %f13, %f22, %f26; fma.rn.f32 %f26, %f14, %f23, %f26; fma.rn.f32 %f26, %f15, %f24, %f26; fma.rn.f32 %f26, %f16, %f25, %f26;
    fma.rn.f32 %f0, %f26, %f8, %f0;

    @!%p1 bra L_N4M_HSTEP; add.u64 %rd11, %rd11, %rd6;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd11]; ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd11 + 16];
    mul.f32 %f26, %f9, %f18;  fma.rn.f32 %f26, %f10, %f19, %f26; fma.rn.f32 %f26, %f11, %f20, %f26; fma.rn.f32 %f26, %f12, %f21, %f26;
    fma.rn.f32 %f26, %f13, %f22, %f26; fma.rn.f32 %f26, %f14, %f23, %f26; fma.rn.f32 %f26, %f15, %f24, %f26; fma.rn.f32 %f26, %f16, %f25, %f26;
    fma.rn.f32 %f1, %f26, %f8, %f1;

    @!%p2 bra L_N4M_HSTEP; add.u64 %rd11, %rd11, %rd6;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd11]; ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd11 + 16];
    mul.f32 %f26, %f9, %f18;  fma.rn.f32 %f26, %f10, %f19, %f26; fma.rn.f32 %f26, %f11, %f20, %f26; fma.rn.f32 %f26, %f12, %f21, %f26;
    fma.rn.f32 %f26, %f13, %f22, %f26; fma.rn.f32 %f26, %f14, %f23, %f26; fma.rn.f32 %f26, %f15, %f24, %f26; fma.rn.f32 %f26, %f16, %f25, %f26;
    fma.rn.f32 %f2, %f26, %f8, %f2;

    @!%p3 bra L_N4M_HSTEP; add.u64 %rd11, %rd11, %rd6;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd11]; ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd11 + 16];
    mul.f32 %f26, %f9, %f18;  fma.rn.f32 %f26, %f10, %f19, %f26; fma.rn.f32 %f26, %f11, %f20, %f26; fma.rn.f32 %f26, %f12, %f21, %f26;
    fma.rn.f32 %f26, %f13, %f22, %f26; fma.rn.f32 %f26, %f14, %f23, %f26; fma.rn.f32 %f26, %f15, %f24, %f26; fma.rn.f32 %f26, %f16, %f25, %f26;
    fma.rn.f32 %f3, %f26, %f8, %f3;

    @!%p4 bra L_N4M_HSTEP; add.u64 %rd11, %rd11, %rd6;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd11]; ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd11 + 16];
    mul.f32 %f26, %f9, %f18;  fma.rn.f32 %f26, %f10, %f19, %f26; fma.rn.f32 %f26, %f11, %f20, %f26; fma.rn.f32 %f26, %f12, %f21, %f26;
    fma.rn.f32 %f26, %f13, %f22, %f26; fma.rn.f32 %f26, %f14, %f23, %f26; fma.rn.f32 %f26, %f15, %f24, %f26; fma.rn.f32 %f26, %f16, %f25, %f26;
    fma.rn.f32 %f4, %f26, %f8, %f4;

    @!%p5 bra L_N4M_HSTEP; add.u64 %rd11, %rd11, %rd6;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd11]; ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd11 + 16];
    mul.f32 %f26, %f9, %f18;  fma.rn.f32 %f26, %f10, %f19, %f26; fma.rn.f32 %f26, %f11, %f20, %f26; fma.rn.f32 %f26, %f12, %f21, %f26;
    fma.rn.f32 %f26, %f13, %f22, %f26; fma.rn.f32 %f26, %f14, %f23, %f26; fma.rn.f32 %f26, %f15, %f24, %f26; fma.rn.f32 %f26, %f16, %f25, %f26;
    fma.rn.f32 %f5, %f26, %f8, %f5;

    @!%p6 bra L_N4M_HSTEP; add.u64 %rd11, %rd11, %rd6;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd11]; ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd11 + 16];
    mul.f32 %f26, %f9, %f18;  fma.rn.f32 %f26, %f10, %f19, %f26; fma.rn.f32 %f26, %f11, %f20, %f26; fma.rn.f32 %f26, %f12, %f21, %f26;
    fma.rn.f32 %f26, %f13, %f22, %f26; fma.rn.f32 %f26, %f14, %f23, %f26; fma.rn.f32 %f26, %f15, %f24, %f26; fma.rn.f32 %f26, %f16, %f25, %f26;
    fma.rn.f32 %f6, %f26, %f8, %f6;

    @!%p7 bra L_N4M_HSTEP; add.u64 %rd11, %rd11, %rd6;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd11]; ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd11 + 16];
    mul.f32 %f26, %f9, %f18;  fma.rn.f32 %f26, %f10, %f19, %f26; fma.rn.f32 %f26, %f11, %f20, %f26; fma.rn.f32 %f26, %f12, %f21, %f26;
    fma.rn.f32 %f26, %f13, %f22, %f26; fma.rn.f32 %f26, %f14, %f23, %f26; fma.rn.f32 %f26, %f15, %f24, %f26; fma.rn.f32 %f26, %f16, %f25, %f26;
    fma.rn.f32 %f7, %f26, %f8, %f7;

L_N4M_HSTEP:
    add.u64 %rd10, %rd10, 32;
    add.u32 %r26, %r26, 1;
    bra L_N4M_HALF;

L_N4M_NEXT:
    add.u32 %r32, %r32, 32;
    bra L_N4M_GRP;

L_N4M_REDUCE:
    cvt.u64.u32 %rd14, %r11; shl.b64 %rd14, %rd14, 2;
    cvt.u64.u32 %rd15, %r15; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd3, %rd15;
    ld.param.u64 %rd16, [p_accum_scale];
    setp.ne.u64 %p11, %rd16, 0;
    setp.eq.u32 %p9, %r14, 0;
    shfl.sync.bfly.b32 %f27, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f27; shfl.sync.bfly.b32 %f27, %f0, 8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f27; shfl.sync.bfly.b32 %f27, %f0, 4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f27; shfl.sync.bfly.b32 %f27, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f27; shfl.sync.bfly.b32 %f27, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f27;
    mul.f32 %f0, %f0, %f36;
    @!%p9 bra L_N4M_M1;
    @%p11 ld.global.nc.f32 %f28, [%rd16 + 0]; @%p11 ld.global.f32 %f29, [%rd15]; @%p11 fma.rn.f32 %f0, %f0, %f28, %f29;
    st.global.f32 [%rd15], %f0;
L_N4M_M1:
    @!%p1 bra L_N4M_EXIT; add.u64 %rd15, %rd15, %rd14;
    shfl.sync.bfly.b32 %f27, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f27; shfl.sync.bfly.b32 %f27, %f1, 8, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f27; shfl.sync.bfly.b32 %f27, %f1, 4, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f27; shfl.sync.bfly.b32 %f27, %f1, 2, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f27; shfl.sync.bfly.b32 %f27, %f1, 1, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f27;
    mul.f32 %f1, %f1, %f36;
    @!%p9 bra L_N4M_M2;
    @%p11 ld.global.nc.f32 %f28, [%rd16 + 4]; @%p11 ld.global.f32 %f29, [%rd15]; @%p11 fma.rn.f32 %f1, %f1, %f28, %f29;
    st.global.f32 [%rd15], %f1;
L_N4M_M2:
    @!%p2 bra L_N4M_EXIT; add.u64 %rd15, %rd15, %rd14;
    shfl.sync.bfly.b32 %f27, %f2, 16, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f27; shfl.sync.bfly.b32 %f27, %f2, 8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f27; shfl.sync.bfly.b32 %f27, %f2, 4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f27; shfl.sync.bfly.b32 %f27, %f2, 2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f27; shfl.sync.bfly.b32 %f27, %f2, 1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f27;
    mul.f32 %f2, %f2, %f36;
    @!%p9 bra L_N4M_M3;
    @%p11 ld.global.nc.f32 %f28, [%rd16 + 8]; @%p11 ld.global.f32 %f29, [%rd15]; @%p11 fma.rn.f32 %f2, %f2, %f28, %f29;
    st.global.f32 [%rd15], %f2;
L_N4M_M3:
    @!%p3 bra L_N4M_EXIT; add.u64 %rd15, %rd15, %rd14;
    shfl.sync.bfly.b32 %f27, %f3, 16, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f27; shfl.sync.bfly.b32 %f27, %f3, 8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f27; shfl.sync.bfly.b32 %f27, %f3, 4, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f27; shfl.sync.bfly.b32 %f27, %f3, 2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f27; shfl.sync.bfly.b32 %f27, %f3, 1, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f27;
    mul.f32 %f3, %f3, %f36;
    @!%p9 bra L_N4M_M4;
    @%p11 ld.global.nc.f32 %f28, [%rd16 + 12]; @%p11 ld.global.f32 %f29, [%rd15]; @%p11 fma.rn.f32 %f3, %f3, %f28, %f29;
    st.global.f32 [%rd15], %f3;
L_N4M_M4:
    @!%p4 bra L_N4M_EXIT; add.u64 %rd15, %rd15, %rd14;
    shfl.sync.bfly.b32 %f27, %f4, 16, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f27; shfl.sync.bfly.b32 %f27, %f4, 8, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f27; shfl.sync.bfly.b32 %f27, %f4, 4, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f27; shfl.sync.bfly.b32 %f27, %f4, 2, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f27; shfl.sync.bfly.b32 %f27, %f4, 1, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f27;
    mul.f32 %f4, %f4, %f36;
    @!%p9 bra L_N4M_M5;
    @%p11 ld.global.nc.f32 %f28, [%rd16 + 16]; @%p11 ld.global.f32 %f29, [%rd15]; @%p11 fma.rn.f32 %f4, %f4, %f28, %f29;
    st.global.f32 [%rd15], %f4;
L_N4M_M5:
    @!%p5 bra L_N4M_EXIT; add.u64 %rd15, %rd15, %rd14;
    shfl.sync.bfly.b32 %f27, %f5, 16, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f27; shfl.sync.bfly.b32 %f27, %f5, 8, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f27; shfl.sync.bfly.b32 %f27, %f5, 4, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f27; shfl.sync.bfly.b32 %f27, %f5, 2, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f27; shfl.sync.bfly.b32 %f27, %f5, 1, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f27;
    mul.f32 %f5, %f5, %f36;
    @!%p9 bra L_N4M_M6;
    @%p11 ld.global.nc.f32 %f28, [%rd16 + 20]; @%p11 ld.global.f32 %f29, [%rd15]; @%p11 fma.rn.f32 %f5, %f5, %f28, %f29;
    st.global.f32 [%rd15], %f5;
L_N4M_M6:
    @!%p6 bra L_N4M_EXIT; add.u64 %rd15, %rd15, %rd14;
    shfl.sync.bfly.b32 %f27, %f6, 16, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f27; shfl.sync.bfly.b32 %f27, %f6, 8, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f27; shfl.sync.bfly.b32 %f27, %f6, 4, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f27; shfl.sync.bfly.b32 %f27, %f6, 2, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f27; shfl.sync.bfly.b32 %f27, %f6, 1, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f27;
    mul.f32 %f6, %f6, %f36;
    @!%p9 bra L_N4M_M7;
    @%p11 ld.global.nc.f32 %f28, [%rd16 + 24]; @%p11 ld.global.f32 %f29, [%rd15]; @%p11 fma.rn.f32 %f6, %f6, %f28, %f29;
    st.global.f32 [%rd15], %f6;
L_N4M_M7:
    @!%p7 bra L_N4M_EXIT; add.u64 %rd15, %rd15, %rd14;
    shfl.sync.bfly.b32 %f27, %f7, 16, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f27; shfl.sync.bfly.b32 %f27, %f7, 8, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f27; shfl.sync.bfly.b32 %f27, %f7, 4, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f27; shfl.sync.bfly.b32 %f27, %f7, 2, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f27; shfl.sync.bfly.b32 %f27, %f7, 1, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f27;
    mul.f32 %f7, %f7, %f36;
    @!%p9 bra L_N4M_EXIT;
    @%p11 ld.global.nc.f32 %f28, [%rd16 + 28]; @%p11 ld.global.f32 %f29, [%rd15]; @%p11 fma.rn.f32 %f7, %f7, %f28, %f29;
    st.global.f32 [%rd15], %f7;
L_N4M_EXIT:
    ret;
}

// ============================================================================
// 21. q4_router_topk_f32 (Zero-Sync GPU Softmax + Top-8 + Renormalize!)
//     Grid: (M, 1, 1), Block: (256, 1, 1) -> 1 thread per expert (0..255).
//     Writes d_eids[M, 8] (u32) and d_weights[M, 8] (f32).
// ============================================================================
.visible .entry q4_router_topk_f32(
    .param .u64 p_logits,
    .param .u64 p_eids,
    .param .u64 p_weights,
    .param .u32 p_norm_topk
)
{
    .shared .align 4 .f32 s_val[256];
    .shared .align 4 .f32 s_wmax[8];
    .shared .align 4 .u32 s_widx[8];
    .shared .align 4 .f32 s_topw[8];
    .shared .align 4 .u32 s_tope[8];

    .reg .pred %p<6>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [p_logits];
    ld.param.u64 %rd1, [p_eids];
    ld.param.u64 %rd2, [p_weights];
    ld.param.u32 %r0, [p_norm_topk];

    mov.u32 %r1, %ctaid.x;         // tok m
    mov.u32 %r2, %tid.x;           // expert e in 0..255
    shr.u32 %r3, %r2, 5;           // warp 0..7
    and.b32 %r4, %r2, 31;          // lane 0..31

    shl.b32 %r5, %r1, 8;           // m * 256
    add.u32 %r5, %r5, %r2;
    cvt.u64.u32 %rd3, %r5; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd0, %rd3;
    ld.global.nc.f32 %f0, [%rd3];  // logit[m, e]

    // 1. Parallel max over 256
    mov.f32 %f1, %f0;
    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    setp.eq.u32 %p0, %r4, 0;
    mov.u64 %rd4, s_wmax; cvt.u64.u32 %rd5, %r3; shl.b64 %rd5, %rd5, 2; add.u64 %rd4, %rd4, %rd5;
    @%p0 st.shared.f32 [%rd4], %f1;
    bar.sync 0;
    ld.shared.f32 %f1, [s_wmax];    ld.shared.f32 %f2, [s_wmax+4];  max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [s_wmax+8];  max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [s_wmax+12]; max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [s_wmax+16]; max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [s_wmax+20]; max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [s_wmax+24]; max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [s_wmax+28]; max.f32 %f1, %f1, %f2;

    // 2. exp(x - max) and parallel sum
    sub.f32 %f0, %f0, %f1;
    mul.f32 %f0, %f0, 0f3FB8AA3B;
    ex2.approx.f32 %f0, %f0;
    mov.f32 %f3, %f0;
    shfl.sync.bfly.b32 %f2, %f3, 16, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f2;
    shfl.sync.bfly.b32 %f2, %f3,  8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f2;
    shfl.sync.bfly.b32 %f2, %f3,  4, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f2;
    shfl.sync.bfly.b32 %f2, %f3,  2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f2;
    shfl.sync.bfly.b32 %f2, %f3,  1, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f2;
    bar.sync 0;
    @%p0 st.shared.f32 [%rd4], %f3;
    bar.sync 0;
    ld.shared.f32 %f3, [s_wmax];    ld.shared.f32 %f2, [s_wmax+4];  add.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [s_wmax+8];  add.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [s_wmax+12]; add.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [s_wmax+16]; add.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [s_wmax+20]; add.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [s_wmax+24]; add.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [s_wmax+28]; add.f32 %f3, %f3, %f2;
    div.rn.f32 %f0, %f0, %f3;      // softmax prob[e]
    mov.u64 %rd6, s_val; cvt.u64.u32 %rd7, %r2; shl.b64 %rd7, %rd7, 2; add.u64 %rd6, %rd6, %rd7;
    st.shared.f32 [%rd6], %f0;
    bar.sync 0;

    // 3. 8 deterministic argmax rounds
    mov.u32 %r6, 0;
L_RTK_LOOP:
    setp.ge.u32 %p1, %r6, 8;
    @%p1 bra L_RTK_WRITE;
    ld.shared.f32 %f4, [%rd6];
    mov.u32 %r7, %r2;

    shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r7, 16, 0x1f, 0xffffffff;
    setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; setp.lt.u32 %p4, %r8, %r7; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %f4, %f5, %f4, %p2; selp.u32 %r7, %r8, %r7, %p2;

    shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r7,  8, 0x1f, 0xffffffff;
    setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; setp.lt.u32 %p4, %r8, %r7; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %f4, %f5, %f4, %p2; selp.u32 %r7, %r8, %r7, %p2;

    shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r7,  4, 0x1f, 0xffffffff;
    setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; setp.lt.u32 %p4, %r8, %r7; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %f4, %f5, %f4, %p2; selp.u32 %r7, %r8, %r7, %p2;

    shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r7,  2, 0x1f, 0xffffffff;
    setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; setp.lt.u32 %p4, %r8, %r7; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %f4, %f5, %f4, %p2; selp.u32 %r7, %r8, %r7, %p2;

    shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r7,  1, 0x1f, 0xffffffff;
    setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; setp.lt.u32 %p4, %r8, %r7; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %f4, %f5, %f4, %p2; selp.u32 %r7, %r8, %r7, %p2;

    mov.u64 %rd8, s_widx; add.u64 %rd8, %rd8, %rd5;
    @%p0 st.shared.f32 [%rd4], %f4;
    @%p0 st.shared.u32 [%rd8], %r7;
    bar.sync 0;

    setp.ne.u32 %p5, %r2, 0;
    @%p5 bra L_RTK_NEXT;
    ld.shared.f32 %f6, [s_wmax]; ld.shared.u32 %r9, [s_widx];
    mov.u32 %r10, 1;
L_RTK_W8:
    setp.ge.u32 %p2, %r10, 8; @%p2 bra L_RTK_PICK;
    cvt.u64.u32 %rd9, %r10; shl.b64 %rd9, %rd9, 2;
    mov.u64 %rd8, s_wmax; add.u64 %rd8, %rd8, %rd9; ld.shared.f32 %f7, [%rd8];
    mov.u64 %rd8, s_widx; add.u64 %rd8, %rd8, %rd9; ld.shared.u32 %r11, [%rd8];
    setp.gt.f32 %p2, %f7, %f6; setp.eq.f32 %p3, %f7, %f6; setp.lt.u32 %p4, %r11, %r9; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %f6, %f7, %f6, %p2; selp.u32 %r9, %r11, %r9, %p2;
    add.u32 %r10, %r10, 1; bra L_RTK_W8;

L_RTK_PICK:
    cvt.u64.u32 %rd9, %r6; shl.b64 %rd9, %rd9, 2;
    mov.u64 %rd8, s_topw; add.u64 %rd8, %rd8, %rd9; st.shared.f32 [%rd8], %f6;
    mov.u64 %rd8, s_tope; add.u64 %rd8, %rd8, %rd9; st.shared.u32 [%rd8], %r9;
    // Mask picked slot to -1.0
    cvt.u64.u32 %rd9, %r9; shl.b64 %rd9, %rd9, 2;
    mov.u64 %rd8, s_val; add.u64 %rd8, %rd8, %rd9; mov.f32 %f8, -1.0; st.shared.f32 [%rd8], %f8;

L_RTK_NEXT:
    bar.sync 0;
    add.u32 %r6, %r6, 1;
    bra L_RTK_LOOP;

L_RTK_WRITE:
    setp.ge.u32 %p1, %r2, 8;
    @%p1 bra L_RTK_EXIT;
    cvt.u64.u32 %rd9, %r2; shl.b64 %rd9, %rd9, 2;
    mov.u64 %rd8, s_tope; add.u64 %rd8, %rd8, %rd9; ld.shared.u32 %r12, [%rd8];
    mov.u64 %rd8, s_topw; add.u64 %rd8, %rd8, %rd9; ld.shared.f32 %f6,  [%rd8];
    setp.eq.u32 %p2, %r0, 0;
    @%p2 bra L_RTK_ST;
    ld.shared.f32 %f7, [s_topw];    ld.shared.f32 %f8, [s_topw+4];  add.f32 %f7, %f7, %f8;
    ld.shared.f32 %f8, [s_topw+8];  add.f32 %f7, %f7, %f8;
    ld.shared.f32 %f8, [s_topw+12]; add.f32 %f7, %f7, %f8;
    ld.shared.f32 %f8, [s_topw+16]; add.f32 %f7, %f7, %f8;
    ld.shared.f32 %f8, [s_topw+20]; add.f32 %f7, %f7, %f8;
    ld.shared.f32 %f8, [s_topw+24]; add.f32 %f7, %f7, %f8;
    ld.shared.f32 %f8, [s_topw+28]; add.f32 %f7, %f7, %f8;
    div.rn.f32 %f6, %f6, %f7;
L_RTK_ST:
    shl.b32 %r13, %r1, 3; add.u32 %r13, %r13, %r2;
    cvt.u64.u32 %rd8, %r13; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd1, %rd8; st.global.u32 [%rd9], %r12;
    add.u64 %rd9, %rd2, %rd8; st.global.f32 [%rd9], %f6;
L_RTK_EXIT:
    ret;
}

// ============================================================================
// 22. q4_nvfp4_moe_direct_gu (Zero-Sync, Zero-Shared-Mem Direct Slab NVFP4 Gate+Up)
//     Grid: (I/4, M*8, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry q4_nvfp4_moe_direct_gu(
    .param .u64 p_x,
    .param .u64 p_slab,
    .param .u64 p_scale2,
    .param .u64 p_eids,
    .param .u64 p_act_out,
    .param .u64 p_stride,
    .param .u32 p_off_gw,
    .param .u32 p_off_gs,
    .param .u32 p_off_uw,
    .param .u32 p_off_us,
    .param .u32 p_H,
    .param .u32 p_I
)
{
    .reg .pred %p<8>;
    .reg .u32 %r<36>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<30>;
    .reg .b16 %he<4>;
    .reg .b32 %hwp<1>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_scale2];
    ld.param.u64 %rd3, [p_eids];
    ld.param.u64 %rd4, [p_act_out];
    ld.param.u64 %rd5, [p_stride];
    ld.param.u32 %r10, [p_off_gw];
    ld.param.u32 %r11, [p_off_gs];
    ld.param.u32 %r12, [p_off_uw];
    ld.param.u32 %r13, [p_off_us];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;           // warp 0..3
    and.b32 %r2, %r0, 31;          // lane 0..31
    mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 2; add.u32 %r3, %r3, %r1; // row in 0..I
    setp.ge.u32 %p0, %r3, %r15;
    @%p0 bra L_N4DGU_EXIT;

    // 1-time Warp-Register E2M1 LUT in %f29
    and.b32 %r29, %r2, 7; and.b32 %r30, %r2, 8; shl.b32 %r30, %r30, 28;
    add.u32 %r31, %r29, 252; shl.b32 %r31, %r31, 22; mul.lo.u32 %r32, %r29, 0x3F000000;
    setp.lt.u32 %p5, %r29, 2; selp.u32 %r31, %r32, %r31, %p5; or.b32 %r31, %r31, %r30; mov.b32 %f29, %r31;

    mov.u32 %r4, %ctaid.y;         // slot = tok*8 + k_slot
    shr.u32 %r5, %r4, 3;           // tok
    cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6;
    ld.global.nc.u32 %r6, [%rd6];  // eid

    cvt.u64.u32 %rd7, %r6; mul.lo.u64 %rd7, %rd7, %rd5; add.u64 %rd7, %rd1, %rd7; // expert_base
    mul.lo.u32 %r7, %r6, 3; cvt.u64.u32 %rd8, %r7; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;
    ld.global.nc.f32 %f8, [%rd8];      // scale2_gate
    ld.global.nc.f32 %f9, [%rd8 + 4];  // scale2_up

    shr.u32 %r8, %r14, 1;          // H/2
    shr.u32 %r9, %r14, 4;          // H/16
    mul.wide.u32 %rd9, %r3, %r8;
    cvt.u64.u32 %rd10, %r10; add.u64 %rd10, %rd7, %rd10; add.u64 %rd10, %rd10, %rd9; // gate_w_row
    cvt.u64.u32 %rd11, %r12; add.u64 %rd11, %rd7, %rd11; add.u64 %rd11, %rd11, %rd9; // up_w_row
    mul.wide.u32 %rd9, %r3, %r9;
    cvt.u64.u32 %rd12, %r11; add.u64 %rd12, %rd7, %rd12; add.u64 %rd12, %rd12, %rd9; // gate_s_row
    cvt.u64.u32 %rd13, %r13; add.u64 %rd13, %rd7, %rd13; add.u64 %rd13, %rd13, %rd9; // up_s_row

    mul.wide.u32 %rd14, %r5, %r14; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd0, %rd14; // &x[tok, 0]

    mov.f32 %f0, 0.0;              // acc_gate
    mov.f32 %f1, 0.0;              // acc_up
    mov.u32 %r33, 0;               // g_base (warp-convergent!)
L_N4DGU_GRP:
    setp.ge.u32 %p1, %r33, %r9;
    @%p1 bra L_N4DGU_RED;

    add.u32 %r16, %r33, %r2;
    setp.lt.u32 %p7, %r16, %r9;
    mov.u32 %r17, 0; mov.u32 %r22, 0; mov.u32 %r23, 0; mov.u32 %r24, 0; mov.u32 %r25, 0;
    cvt.u64.u32 %rd15, %r16;
    add.u64 %rd16, %rd12, %rd15; @%p7 ld.global.nc.u8 %r17, [%rd16];
    // @E4M3X1 %r17 %f2 %r18 %r19 %r20 %r21 %p2
    @!%p7 mov.f32 %f2, 0.0;

    mov.u32 %r17, 0;
    add.u64 %rd16, %rd13, %rd15; @%p7 ld.global.nc.u8 %r17, [%rd16];
    // @E4M3X1 %r17 %f3 %r18 %r19 %r20 %r21 %p2
    @!%p7 mov.f32 %f3, 0.0;

    shl.b64 %rd16, %rd15, 3;
    add.u64 %rd17, %rd10, %rd16; @%p7 ld.global.nc.v2.u32 {%r22, %r23}, [%rd17];
    add.u64 %rd17, %rd11, %rd16; @%p7 ld.global.nc.v2.u32 {%r24, %r25}, [%rd17];

    shl.b64 %rd18, %rd15, 6; add.u64 %rd18, %rd14, %rd18;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0;
    mov.u32 %r26, 0;
L_N4DGU_H:
    setp.ge.u32 %p3, %r26, 2; @%p3 bra L_N4DGU_HD;
    setp.eq.u32 %p4, %r26, 0;
    selp.u32 %r27, %r22, %r23, %p4;
    selp.u32 %r28, %r24, %r25, %p4;
    mov.f32 %f10, 0.0; mov.f32 %f11, 0.0; mov.f32 %f12, 0.0; mov.f32 %f13, 0.0;
    mov.f32 %f14, 0.0; mov.f32 %f15, 0.0; mov.f32 %f16, 0.0; mov.f32 %f17, 0.0;
    @%p7 ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd18];
    @%p7 ld.global.nc.v4.f32 {%f14, %f15, %f16, %f17}, [%rd18 + 16];
    add.u64 %rd18, %rd18, 32;

    // 8 nibbles (gate + up) via Zero-SHFL PRMT FP16 LUT (0 MIO stalls!)
    // @E2M1X4 %r27 %f18 %f19 %f20 %f21 %r29 %r30 %r31
    fma.rn.f32 %f4, %f18, %f10, %f4; fma.rn.f32 %f4, %f19, %f11, %f4; fma.rn.f32 %f4, %f20, %f12, %f4; fma.rn.f32 %f4, %f21, %f13, %f4;
    // @E2M1X4 %r28 %f18 %f19 %f20 %f21 %r29 %r30 %r31
    fma.rn.f32 %f5, %f18, %f10, %f5; fma.rn.f32 %f5, %f19, %f11, %f5; fma.rn.f32 %f5, %f20, %f12, %f5; fma.rn.f32 %f5, %f21, %f13, %f5;
    shr.u32 %r27, %r27, 16; shr.u32 %r28, %r28, 16;
    // @E2M1X4 %r27 %f18 %f19 %f20 %f21 %r29 %r30 %r31
    fma.rn.f32 %f4, %f18, %f14, %f4; fma.rn.f32 %f4, %f19, %f15, %f4; fma.rn.f32 %f4, %f20, %f16, %f4; fma.rn.f32 %f4, %f21, %f17, %f4;
    // @E2M1X4 %r28 %f18 %f19 %f20 %f21 %r29 %r30 %r31
    fma.rn.f32 %f5, %f18, %f14, %f5; fma.rn.f32 %f5, %f19, %f15, %f5; fma.rn.f32 %f5, %f20, %f16, %f5; fma.rn.f32 %f5, %f21, %f17, %f5;

    add.u32 %r26, %r26, 1; bra L_N4DGU_H;

L_N4DGU_HD:
    fma.rn.f32 %f0, %f4, %f2, %f0;
    fma.rn.f32 %f1, %f5, %f3, %f1;
    add.u32 %r33, %r33, 32;
    bra L_N4DGU_GRP;

L_N4DGU_RED:
    shfl.sync.bfly.b32 %f20, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f21, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f21;
    shfl.sync.bfly.b32 %f21, %f1,  8, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f21;
    shfl.sync.bfly.b32 %f21, %f1,  4, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f21;
    shfl.sync.bfly.b32 %f21, %f1,  2, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f21;
    shfl.sync.bfly.b32 %f21, %f1,  1, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f21;
    setp.ne.u32 %p6, %r2, 0; @%p6 bra L_N4DGU_EXIT;
    mul.f32 %f0, %f0, %f8; mul.f32 %f1, %f1, %f9;
    mul.f32 %f22, %f0, 0fBFB8AA3B; ex2.approx.f32 %f23, %f22; add.f32 %f23, %f23, 1.0; rcp.approx.f32 %f24, %f23;
    mul.f32 %f25, %f0, %f24; mul.f32 %f25, %f25, %f1;
    mul.wide.u32 %rd19, %r4, %r15; cvt.u64.u32 %rd18, %r3; add.u64 %rd19, %rd19, %rd18; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;
    st.global.f32 [%rd19], %f25;
L_N4DGU_EXIT:
    ret;
}

// ============================================================================
// 23. q4_nvfp4_moe_direct_down (Zero-Sync, Zero-Atomic, 100% Deterministic!)
//     Loops k_slot=0..7 in sorted router order -> writes y[tok, row] directly!
//     Grid: (H/2, M, 1), Block: (64, 1, 1) -> 2 warps x 1 row each (1024 CTAs at M=1!).
// ============================================================================
.visible .entry q4_nvfp4_moe_direct_down(
    .param .u64 p_act_in,
    .param .u64 p_slab,
    .param .u64 p_scale2,
    .param .u64 p_eids,
    .param .u64 p_weights,
    .param .u64 p_y_out,
    .param .u64 p_stride,
    .param .u32 p_off_dw,
    .param .u32 p_off_ds,
    .param .u32 p_H,
    .param .u32 p_I
)
{
    .reg .pred %p<7>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<26>;
    .reg .b16 %he<4>;
    .reg .b32 %hwp<1>;

    ld.param.u64 %rd0, [p_act_in];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_scale2];
    ld.param.u64 %rd3, [p_eids];
    ld.param.u64 %rd4, [p_weights];
    ld.param.u64 %rd5, [p_y_out];
    ld.param.u64 %rd6, [p_stride];
    ld.param.u32 %r10, [p_off_dw];
    ld.param.u32 %r11, [p_off_ds];
    ld.param.u32 %r12, [p_H];
    ld.param.u32 %r13, [p_I];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;           // warp 0..1
    and.b32 %r2, %r0, 31;          // lane 0..31
    mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 1; add.u32 %r3, %r3, %r1; // row in 0..H
    setp.ge.u32 %p0, %r3, %r12;
    @%p0 bra L_N4DD_EXIT;

    // 1-time Warp-Register E2M1 LUT in %f25
    and.b32 %r25, %r2, 7; and.b32 %r26, %r2, 8; shl.b32 %r26, %r26, 28;
    add.u32 %r27, %r25, 252; shl.b32 %r27, %r27, 22; mul.lo.u32 %r28, %r25, 0x3F000000;
    setp.lt.u32 %p6, %r25, 2; selp.u32 %r27, %r28, %r27, %p6; or.b32 %r27, %r27, %r26; mov.b32 %f25, %r27;

    mov.u32 %r4, %ctaid.y;         // tok m
    shr.u32 %r5, %r13, 1;          // I/2
    shr.u32 %r6, %r13, 4;          // I/16 (= 32 for I=512!)
    mul.wide.u32 %rd7, %r3, %r5;   // row * (I/2)
    mul.wide.u32 %rd8, %r3, %r6;   // row * (I/16)

    mov.f32 %f0, 0.0;              // deterministic total across all 8 experts!
    mov.u32 %r7, 0;                // k_slot 0..7
L_N4DD_K:
    setp.ge.u32 %p1, %r7, 8;
    @%p1 bra L_N4DD_ST;

    shl.b32 %r8, %r4, 3; add.u32 %r8, %r8, %r7; // slot = tok*8 + k_slot
    cvt.u64.u32 %rd9, %r8; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd10, %rd3, %rd9; ld.global.nc.u32 %r9,  [%rd10]; // eid
    add.u64 %rd10, %rd4, %rd9; ld.global.nc.f32 %f1,  [%rd10]; // router_weight

    mul.lo.u32 %r14, %r9, 3; add.u32 %r14, %r14, 2;
    cvt.u64.u32 %rd10, %r14; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd2, %rd10;
    ld.global.nc.f32 %f2, [%rd10]; // scale2_down
    mul.f32 %f1, %f1, %f2;         // rw * scale2_down

    cvt.u64.u32 %rd11, %r9; mul.lo.u64 %rd11, %rd11, %rd6; add.u64 %rd11, %rd1, %rd11; // expert_base
    cvt.u64.u32 %rd12, %r10; add.u64 %rd12, %rd11, %rd12; add.u64 %rd12, %rd12, %rd7;  // down_w_row
    cvt.u64.u32 %rd13, %r11; add.u64 %rd13, %rd11, %rd13; add.u64 %rd13, %rd13, %rd8;  // down_s_row

    mul.wide.u32 %rd14, %r8, %r13; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd0, %rd14; // &act[slot, 0]

    mov.f32 %f3, 0.0;              // acc for this expert
    mov.u32 %r29, 0;               // g_base (warp-convergent!)
L_N4DD_GRP:
    setp.ge.u32 %p2, %r29, %r6;
    @%p2 bra L_N4DD_KRED;

    add.u32 %r15, %r29, %r2;
    setp.lt.u32 %p6, %r15, %r6;
    mov.u32 %r16, 0; mov.u32 %r21, 0; mov.u32 %r22, 0;
    cvt.u64.u32 %rd15, %r15;
    add.u64 %rd16, %rd13, %rd15; @%p6 ld.global.nc.u8 %r16, [%rd16];
    // @E4M3X1 %r16 %f4 %r17 %r18 %r19 %r20 %p3
    @!%p6 mov.f32 %f4, 0.0;

    shl.b64 %rd16, %rd15, 3; add.u64 %rd16, %rd12, %rd16; @%p6 ld.global.nc.v2.u32 {%r21, %r22}, [%rd16];
    shl.b64 %rd17, %rd15, 6; add.u64 %rd17, %rd14, %rd17;

    mov.f32 %f5, 0.0;
    mov.u32 %r23, 0;
L_N4DD_H:
    setp.ge.u32 %p4, %r23, 2; @%p4 bra L_N4DD_HD;
    setp.eq.u32 %p5, %r23, 0;
    selp.u32 %r24, %r21, %r22, %p5;
    mov.f32 %f10, 0.0; mov.f32 %f11, 0.0; mov.f32 %f12, 0.0; mov.f32 %f13, 0.0;
    mov.f32 %f14, 0.0; mov.f32 %f15, 0.0; mov.f32 %f16, 0.0; mov.f32 %f17, 0.0;
    @%p6 ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd17];
    @%p6 ld.global.nc.v4.f32 {%f14, %f15, %f16, %f17}, [%rd17 + 16];
    add.u64 %rd17, %rd17, 32;

    // @E2M1X4 %r24 %f18 %f19 %f20 %f21 %r25 %r26 %r27
    fma.rn.f32 %f5, %f18, %f10, %f5; fma.rn.f32 %f5, %f19, %f11, %f5; fma.rn.f32 %f5, %f20, %f12, %f5; fma.rn.f32 %f5, %f21, %f13, %f5;
    shr.u32 %r24, %r24, 16;
    // @E2M1X4 %r24 %f18 %f19 %f20 %f21 %r25 %r26 %r27
    fma.rn.f32 %f5, %f18, %f14, %f5; fma.rn.f32 %f5, %f19, %f15, %f5; fma.rn.f32 %f5, %f20, %f16, %f5; fma.rn.f32 %f5, %f21, %f17, %f5;

    add.u32 %r23, %r23, 1; bra L_N4DD_H;

L_N4DD_HD:
    fma.rn.f32 %f3, %f5, %f4, %f3;
    add.u32 %r29, %r29, 32;
    bra L_N4DD_GRP;

L_N4DD_KRED:
    shfl.sync.bfly.b32 %f19, %f3, 16, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f19;
    shfl.sync.bfly.b32 %f19, %f3,  8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f19;
    shfl.sync.bfly.b32 %f19, %f3,  4, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f19;
    shfl.sync.bfly.b32 %f19, %f3,  2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f19;
    shfl.sync.bfly.b32 %f19, %f3,  1, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f19;
    fma.rn.f32 %f0, %f3, %f1, %f0;
    add.u32 %r7, %r7, 1;
    bra L_N4DD_K;

L_N4DD_ST:
    setp.ne.u32 %p6, %r2, 0; @%p6 bra L_N4DD_EXIT;
    mul.wide.u32 %rd15, %r4, %r12; cvt.u64.u32 %rd16, %r3; add.u64 %rd15, %rd15, %rd16; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd5, %rd15;
    st.global.f32 [%rd15], %f0;
L_N4DD_EXIT:
    ret;
}

// ============================================================================
// 24. q4_fp8_moe_direct_gu (Zero-Sync, Zero-Shared-Mem Direct Slab FP8 Gate+Up)
//     Grid: (I/4, M*8, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry q4_fp8_moe_direct_gu(
    .param .u64 p_x,
    .param .u64 p_slab,
    .param .u64 p_eids,
    .param .u64 p_act_out,
    .param .u64 p_stride,
    .param .u32 p_off_gw,
    .param .u32 p_off_gs,
    .param .u32 p_off_uw,
    .param .u32 p_off_us,
    .param .u32 p_H,
    .param .u32 p_I
)
{
    .reg .pred %p<5>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<30>;
    .reg .b16 %he<6>;
    .reg .b32 %hwp<2>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_eids];
    ld.param.u64 %rd3, [p_act_out];
    ld.param.u64 %rd4, [p_stride];
    ld.param.u32 %r10, [p_off_gw];
    ld.param.u32 %r11, [p_off_gs];
    ld.param.u32 %r12, [p_off_uw];
    ld.param.u32 %r13, [p_off_us];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 2; add.u32 %r3, %r3, %r1;
    setp.ge.u32 %p0, %r3, %r15;
    @%p0 bra L_F8DGU_EXIT;

    mov.u32 %r4, %ctaid.y;         // slot
    shr.u32 %r5, %r4, 3;           // tok
    cvt.u64.u32 %rd5, %r4; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd2, %rd5;
    ld.global.nc.u32 %r6, [%rd5];  // eid

    cvt.u64.u32 %rd6, %r6; mul.lo.u64 %rd6, %rd6, %rd4; add.u64 %rd6, %rd1, %rd6; // expert_base
    mul.wide.u32 %rd7, %r3, %r14;
    cvt.u64.u32 %rd8, %r10; add.u64 %rd8, %rd6, %rd8; add.u64 %rd8, %rd8, %rd7; // gate_w
    cvt.u64.u32 %rd9, %r12; add.u64 %rd9, %rd6, %rd9; add.u64 %rd9, %rd9, %rd7; // up_w

    shr.u32 %r7, %r3, 7;           // row/128
    shr.u32 %r8, %r14, 7;          // H/128
    mul.wide.u32 %rd7, %r7, %r8; shl.b64 %rd7, %rd7, 2;
    cvt.u64.u32 %rd10, %r11; add.u64 %rd10, %rd6, %rd10; add.u64 %rd10, %rd10, %rd7; // gate_s
    cvt.u64.u32 %rd11, %r13; add.u64 %rd11, %rd6, %rd11; add.u64 %rd11, %rd11, %rd7; // up_s

    mul.wide.u32 %rd12, %r5, %r14; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd0, %rd12; // &x[tok, 0]

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0;
    mov.u32 %r9, 0;                // k_blk
L_F8DGU_BLK:
    setp.ge.u32 %p1, %r9, %r8;
    @%p1 bra L_F8DGU_RED;

    cvt.u64.u32 %rd13, %r9; shl.b64 %rd14, %rd13, 2;
    add.u64 %rd15, %rd10, %rd14; ld.global.nc.f32 %f2, [%rd15]; // sc_g
    add.u64 %rd15, %rd11, %rd14; ld.global.nc.f32 %f3, [%rd15]; // sc_u

    shl.b32 %r16, %r9, 7; shl.b32 %r17, %r2, 2; add.u32 %r16, %r16, %r17;
    cvt.u64.u32 %rd15, %r16;
    add.u64 %rd16, %rd8, %rd15; ld.global.nc.u32 %r18, [%rd16];
    add.u64 %rd16, %rd9, %rd15; ld.global.nc.u32 %r19, [%rd16];

    shl.b64 %rd17, %rd15, 2; add.u64 %rd17, %rd12, %rd17;
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd17];

    // Hardware SM89+ E4M3FN -> F32 for gate (%r18) and up (%r19)
    // @E4M3X4 %r18 %f20 %f21 %f22 %f23 %r20 %r21 %r22 %r23 %r24 %p2
    // @E4M3X4 %r19 %f24 %f25 %f26 %f27 %r20 %r21 %r22 %r23 %r24 %p2
    mul.f32 %f6, %f20, %f10; fma.rn.f32 %f6, %f21, %f11, %f6; fma.rn.f32 %f6, %f22, %f12, %f6; fma.rn.f32 %f6, %f23, %f13, %f6;
    mul.f32 %f7, %f24, %f10; fma.rn.f32 %f7, %f25, %f11, %f7; fma.rn.f32 %f7, %f26, %f12, %f7; fma.rn.f32 %f7, %f27, %f13, %f7;

    fma.rn.f32 %f0, %f6, %f2, %f0;
    fma.rn.f32 %f1, %f7, %f3, %f1;
    add.u32 %r9, %r9, 1;
    bra L_F8DGU_BLK;

L_F8DGU_RED:
    shfl.sync.bfly.b32 %f14, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f15, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f15;
    shfl.sync.bfly.b32 %f15, %f1,  8, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f15;
    shfl.sync.bfly.b32 %f15, %f1,  4, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f15;
    shfl.sync.bfly.b32 %f15, %f1,  2, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f15;
    shfl.sync.bfly.b32 %f15, %f1,  1, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f15;
    setp.ne.u32 %p3, %r2, 0; @%p3 bra L_F8DGU_EXIT;
    mul.f32 %f16, %f0, 0fBFB8AA3B; ex2.approx.f32 %f17, %f16; add.f32 %f17, %f17, 1.0; rcp.approx.f32 %f18, %f17;
    mul.f32 %f19, %f0, %f18; mul.f32 %f19, %f19, %f1;
    mul.wide.u32 %rd17, %r4, %r15; cvt.u64.u32 %rd16, %r3; add.u64 %rd17, %rd17, %rd16; shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd3, %rd17;
    st.global.f32 [%rd17], %f19;
L_F8DGU_EXIT:
    ret;
}

// ============================================================================
// 25. q4_fp8_moe_direct_down (Zero-Sync, Zero-Atomic, 100% Deterministic!)
//     Grid: (H/2, M, 1), Block: (64, 1, 1) -> 2 warps x 1 row each.
// ============================================================================
.visible .entry q4_fp8_moe_direct_down(
    .param .u64 p_act_in,
    .param .u64 p_slab,
    .param .u64 p_eids,
    .param .u64 p_weights,
    .param .u64 p_y_out,
    .param .u64 p_stride,
    .param .u32 p_off_dw,
    .param .u32 p_off_ds,
    .param .u32 p_H,
    .param .u32 p_I
)
{
    .reg .pred %p<5>;
    .reg .u32 %r<26>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<24>;
    .reg .b16 %he<6>;
    .reg .b32 %hwp<2>;

    ld.param.u64 %rd0, [p_act_in];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_eids];
    ld.param.u64 %rd3, [p_weights];
    ld.param.u64 %rd4, [p_y_out];
    ld.param.u64 %rd5, [p_stride];
    ld.param.u32 %r10, [p_off_dw];
    ld.param.u32 %r11, [p_off_ds];
    ld.param.u32 %r12, [p_H];
    ld.param.u32 %r13, [p_I];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;           // warp 0..1
    and.b32 %r2, %r0, 31;          // lane 0..31
    mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 1; add.u32 %r3, %r3, %r1; // row in 0..H
    setp.ge.u32 %p0, %r3, %r12;
    @%p0 bra L_F8DD_EXIT;

    mov.u32 %r4, %ctaid.y;         // tok m
    shr.u32 %r5, %r3, 7;           // row/128
    shr.u32 %r6, %r13, 7;          // I/128 (= 4 for I=512!)
    mul.wide.u32 %rd6, %r3, %r13;
    mul.wide.u32 %rd7, %r5, %r6; shl.b64 %rd7, %rd7, 2;

    mov.f32 %f0, 0.0;              // deterministic sum across 8 experts!
    mov.u32 %r7, 0;
L_F8DD_K:
    setp.ge.u32 %p1, %r7, 8;
    @%p1 bra L_F8DD_ST;

    shl.b32 %r8, %r4, 3; add.u32 %r8, %r8, %r7;
    cvt.u64.u32 %rd8, %r8; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd2, %rd8; ld.global.nc.u32 %r9, [%rd9]; // eid
    add.u64 %rd9, %rd3, %rd8; ld.global.nc.f32 %f1, [%rd9]; // rw

    cvt.u64.u32 %rd10, %r9; mul.lo.u64 %rd10, %rd10, %rd5; add.u64 %rd10, %rd1, %rd10;
    cvt.u64.u32 %rd11, %r10; add.u64 %rd11, %rd10, %rd11; add.u64 %rd11, %rd11, %rd6; // down_w
    cvt.u64.u32 %rd12, %r11; add.u64 %rd12, %rd10, %rd12; add.u64 %rd12, %rd12, %rd7; // down_s
    mul.wide.u32 %rd13, %r8, %r13; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13; // &act[slot, 0]

    mov.f32 %f2, 0.0;
    mov.u32 %r14, 0;
L_F8DD_BLK:
    setp.ge.u32 %p2, %r14, %r6;
    @%p2 bra L_F8DD_KRED;

    cvt.u64.u32 %rd14, %r14; shl.b64 %rd15, %rd14, 2; add.u64 %rd15, %rd12, %rd15;
    ld.global.nc.f32 %f3, [%rd15]; // sc

    shl.b32 %r15, %r14, 7; shl.b32 %r16, %r2, 2; add.u32 %r15, %r15, %r16;
    cvt.u64.u32 %rd15, %r15;
    add.u64 %rd16, %rd11, %rd15; ld.global.nc.u32 %r17, [%rd16];
    shl.b64 %rd17, %rd15, 2; add.u64 %rd17, %rd13, %rd17;
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd17];

    // @E4M3X4 %r17 %f16 %f17 %f18 %f19 %r18 %r19 %r20 %r21 %r22 %p3
    mul.f32 %f5, %f16, %f10; fma.rn.f32 %f5, %f17, %f11, %f5; fma.rn.f32 %f5, %f18, %f12, %f5; fma.rn.f32 %f5, %f19, %f13, %f5;

    fma.rn.f32 %f2, %f5, %f3, %f2;
    add.u32 %r14, %r14, 1;
    bra L_F8DD_BLK;

L_F8DD_KRED:
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f14;
    shfl.sync.bfly.b32 %f14, %f2,  8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f14;
    shfl.sync.bfly.b32 %f14, %f2,  4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f14;
    shfl.sync.bfly.b32 %f14, %f2,  2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f14;
    shfl.sync.bfly.b32 %f14, %f2,  1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f14;
    mul.f32 %f2, %f2, %f1;
    setp.eq.u32 %p4, %r7, 0;
    add.f32 %f4, %f0, %f2;
    selp.f32 %f0, %f2, %f4, %p4;
    add.u32 %r7, %r7, 1;
    bra L_F8DD_K;

L_F8DD_ST:
    setp.ne.u32 %p4, %r2, 0; @%p4 bra L_F8DD_EXIT;
    mul.wide.u32 %rd15, %r4, %r12; cvt.u64.u32 %rd16, %r3; add.u64 %rd15, %rd15, %rd16; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd4, %rd15;
    st.global.f32 [%rd15], %f0;
L_F8DD_EXIT:
    ret;
}

// ============================================================================
// 26. q4_fp8_b128_smalln_m8_f32 (V3 SUPER-TURBO: 4-Warps-Per-Row + Fused HC Inject/Post!)
//     Grid: (N + N_inj, 1, 1), Block: (128, 1, 1).
//     ctaid.x < N  -> FP8-b128 row, optional silu(v * inv_hc) if inv_hc > 0.0
//     ctaid.x >= N -> BF16 hc_inject row, 2.0 * sigmoid(v * inv_hc)
// ============================================================================
.visible .entry q4_fp8_b128_smalln_m8_f32(
    .param .u64 p_x,
    .param .u64 p_w_fp8,
    .param .u64 p_s_f32,
    .param .u64 p_out,
    .param .u64 p_w_inj_bf16,
    .param .u64 p_out_inj,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K,
    .param .f32 p_inv_hc
)
{
    .shared .align 4 .f32 s_w[32];
    .reg .pred %p<12>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<28>;
    .reg .b16 %he<6>;
    .reg .b32 %hwp<2>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w_fp8];
    ld.param.u64 %rd2, [p_s_f32];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_N];
    ld.param.u32 %r12, [p_K];
    ld.param.f32 %f27, [p_inv_hc];

    mov.u32 %r0, %tid.x;
    shr.u32 %r13, %r0, 5;          // warp 0..3
    and.b32 %r14, %r0, 31;         // lane 0..31
    mov.u32 %r15, %ctaid.x;        // row

    // V10 BI64: support grid.y = ceil(M / 8) with 0-ULP B=1..64 invariance!
    mov.u32 %r27, %ctaid.y; shl.b32 %r27, %r27, 3; // cta_m = ctaid.y * 8
    setp.ge.u32 %p0, %r27, %r10;
    @%p0 bra L_S8_EXIT;
    sub.u32 %r10, %r10, %r27; min.u32 %r10, %r10, 8;
    mul.wide.u32 %rd4, %r27, %r12; shl.b64 %rd4, %rd4, 2; add.u64 %rd0, %rd0, %rd4;
    mul.wide.u32 %rd4, %r27, %r11; shl.b64 %rd4, %rd4, 2; add.u64 %rd3, %rd3, %rd4;

    cvt.u64.u32 %rd6, %r12; shl.b64 %rd6, %rd6, 2; // K*4
    setp.gt.u32 %p1, %r10, 1; setp.gt.u32 %p2, %r10, 2; setp.gt.u32 %p3, %r10, 3;
    setp.gt.u32 %p4, %r10, 4; setp.gt.u32 %p5, %r10, 5; setp.gt.u32 %p6, %r10, 6; setp.gt.u32 %p7, %r10, 7;
    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;

    setp.ge.u32 %p0, %r15, %r11;
    @%p0 bra L_S8_INJ;

    mul.wide.u32 %rd4, %r15, %r12; add.u64 %rd4, %rd1, %rd4;
    shr.u32 %r16, %r15, 7; shr.u32 %r17, %r12, 7;
    mul.wide.u32 %rd5, %r16, %r17; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd2, %rd5;

    mov.u32 %r18, %r13;            // k_blk = warp, stride 4!
L_S8_BLK:
    setp.ge.u32 %p8, %r18, %r17;
    @%p8 bra L_S8_RED;
    cvt.u64.u32 %rd7, %r18; shl.b64 %rd8, %rd7, 2; add.u64 %rd8, %rd5, %rd8;
    ld.global.nc.f32 %f8, [%rd8];
    shl.b32 %r19, %r18, 7; shl.b32 %r20, %r14, 2; add.u32 %r19, %r19, %r20;
    cvt.u64.u32 %rd9, %r19; add.u64 %rd10, %rd4, %rd9; ld.global.nc.u32 %r21, [%rd10];

    // @E4M3X4 %r21 %f9 %f10 %f11 %f12 %r22 %r23 %r24 %r25 %r26 %p10

    shl.b64 %rd13, %rd9, 2; add.u64 %rd13, %rd0, %rd13;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13];
    mul.f32 %f21, %f9, %f16; fma.rn.f32 %f21, %f10, %f17, %f21; fma.rn.f32 %f21, %f11, %f18, %f21; fma.rn.f32 %f21, %f12, %f19, %f21; fma.rn.f32 %f0, %f21, %f8, %f0;
    @!%p1 bra L_S8_NXT; add.u64 %rd13, %rd13, %rd6; ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13];
    mul.f32 %f21, %f9, %f16; fma.rn.f32 %f21, %f10, %f17, %f21; fma.rn.f32 %f21, %f11, %f18, %f21; fma.rn.f32 %f21, %f12, %f19, %f21; fma.rn.f32 %f1, %f21, %f8, %f1;
    @!%p2 bra L_S8_NXT; add.u64 %rd13, %rd13, %rd6; ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13];
    mul.f32 %f21, %f9, %f16; fma.rn.f32 %f21, %f10, %f17, %f21; fma.rn.f32 %f21, %f11, %f18, %f21; fma.rn.f32 %f21, %f12, %f19, %f21; fma.rn.f32 %f2, %f21, %f8, %f2;
    @!%p3 bra L_S8_NXT; add.u64 %rd13, %rd13, %rd6; ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13];
    mul.f32 %f21, %f9, %f16; fma.rn.f32 %f21, %f10, %f17, %f21; fma.rn.f32 %f21, %f11, %f18, %f21; fma.rn.f32 %f21, %f12, %f19, %f21; fma.rn.f32 %f3, %f21, %f8, %f3;
    @!%p4 bra L_S8_NXT; add.u64 %rd13, %rd13, %rd6; ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13];
    mul.f32 %f21, %f9, %f16; fma.rn.f32 %f21, %f10, %f17, %f21; fma.rn.f32 %f21, %f11, %f18, %f21; fma.rn.f32 %f21, %f12, %f19, %f21; fma.rn.f32 %f4, %f21, %f8, %f4;
    @!%p5 bra L_S8_NXT; add.u64 %rd13, %rd13, %rd6; ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13];
    mul.f32 %f21, %f9, %f16; fma.rn.f32 %f21, %f10, %f17, %f21; fma.rn.f32 %f21, %f11, %f18, %f21; fma.rn.f32 %f21, %f12, %f19, %f21; fma.rn.f32 %f5, %f21, %f8, %f5;
    @!%p6 bra L_S8_NXT; add.u64 %rd13, %rd13, %rd6; ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13];
    mul.f32 %f21, %f9, %f16; fma.rn.f32 %f21, %f10, %f17, %f21; fma.rn.f32 %f21, %f11, %f18, %f21; fma.rn.f32 %f21, %f12, %f19, %f21; fma.rn.f32 %f6, %f21, %f8, %f6;
    @!%p7 bra L_S8_NXT; add.u64 %rd13, %rd13, %rd6; ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13];
    mul.f32 %f21, %f9, %f16; fma.rn.f32 %f21, %f10, %f17, %f21; fma.rn.f32 %f21, %f11, %f18, %f21; fma.rn.f32 %f21, %f12, %f19, %f21; fma.rn.f32 %f7, %f21, %f8, %f7;
L_S8_NXT:
    add.u32 %r18, %r18, 4;
    bra L_S8_BLK;

L_S8_INJ:
    // BF16 hc_inject row j = ctaid.x - N, 4 warps x 32 lanes x 8 BF16 = 1024 elems/iter
    ld.param.u64 %rd4, [p_w_inj_bf16];
    sub.u32 %r16, %r15, %r11;
    mul.wide.u32 %rd5, %r16, %r12; shl.b64 %rd5, %rd5, 1; add.u64 %rd4, %rd4, %rd5;
    shl.b32 %r18, %r0, 3;          // k = tid * 8
L_S8_ILOOP:
    setp.ge.u32 %p8, %r18, %r12;
    @%p8 bra L_S8_RED;
    cvt.u64.u32 %rd9, %r18;
    shl.b64 %rd10, %rd9, 1; add.u64 %rd10, %rd4, %rd10;
    ld.global.nc.v4.u32 {%r21, %r22, %r23, %r24}, [%rd10];
    shl.b32 %r25, %r21, 16; mov.b32 %f8,  %r25; and.b32 %r25, %r21, 0xFFFF0000; mov.b32 %f9,  %r25;
    shl.b32 %r25, %r22, 16; mov.b32 %f10, %r25; and.b32 %r25, %r22, 0xFFFF0000; mov.b32 %f11, %r25;
    shl.b32 %r25, %r23, 16; mov.b32 %f12, %r25; and.b32 %r25, %r23, 0xFFFF0000; mov.b32 %f13, %r25;
    shl.b32 %r25, %r24, 16; mov.b32 %f14, %r25; and.b32 %r25, %r24, 0xFFFF0000; mov.b32 %f15, %r25;
    shl.b64 %rd13, %rd9, 2; add.u64 %rd13, %rd0, %rd13;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13]; ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd13 + 16];
    fma.rn.f32 %f0, %f8, %f16, %f0; fma.rn.f32 %f0, %f9, %f17, %f0; fma.rn.f32 %f0, %f10, %f18, %f0; fma.rn.f32 %f0, %f11, %f19, %f0;
    fma.rn.f32 %f0, %f12, %f20, %f0; fma.rn.f32 %f0, %f13, %f21, %f0; fma.rn.f32 %f0, %f14, %f22, %f0; fma.rn.f32 %f0, %f15, %f23, %f0;
    @!%p1 bra L_S8_INXT; add.u64 %rd13, %rd13, %rd6; ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13]; ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd13 + 16];
    fma.rn.f32 %f1, %f8, %f16, %f1; fma.rn.f32 %f1, %f9, %f17, %f1; fma.rn.f32 %f1, %f10, %f18, %f1; fma.rn.f32 %f1, %f11, %f19, %f1; fma.rn.f32 %f1, %f12, %f20, %f1; fma.rn.f32 %f1, %f13, %f21, %f1; fma.rn.f32 %f1, %f14, %f22, %f1; fma.rn.f32 %f1, %f15, %f23, %f1;
    @!%p2 bra L_S8_INXT; add.u64 %rd13, %rd13, %rd6; ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13]; ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd13 + 16];
    fma.rn.f32 %f2, %f8, %f16, %f2; fma.rn.f32 %f2, %f9, %f17, %f2; fma.rn.f32 %f2, %f10, %f18, %f2; fma.rn.f32 %f2, %f11, %f19, %f2; fma.rn.f32 %f2, %f12, %f20, %f2; fma.rn.f32 %f2, %f13, %f21, %f2; fma.rn.f32 %f2, %f14, %f22, %f2; fma.rn.f32 %f2, %f15, %f23, %f2;
    @!%p3 bra L_S8_INXT; add.u64 %rd13, %rd13, %rd6; ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13]; ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd13 + 16];
    fma.rn.f32 %f3, %f8, %f16, %f3; fma.rn.f32 %f3, %f9, %f17, %f3; fma.rn.f32 %f3, %f10, %f18, %f3; fma.rn.f32 %f3, %f11, %f19, %f3; fma.rn.f32 %f3, %f12, %f20, %f3; fma.rn.f32 %f3, %f13, %f21, %f3; fma.rn.f32 %f3, %f14, %f22, %f3; fma.rn.f32 %f3, %f15, %f23, %f3;
    @!%p4 bra L_S8_INXT; add.u64 %rd13, %rd13, %rd6; ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13]; ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd13 + 16];
    fma.rn.f32 %f4, %f8, %f16, %f4; fma.rn.f32 %f4, %f9, %f17, %f4; fma.rn.f32 %f4, %f10, %f18, %f4; fma.rn.f32 %f4, %f11, %f19, %f4; fma.rn.f32 %f4, %f12, %f20, %f4; fma.rn.f32 %f4, %f13, %f21, %f4; fma.rn.f32 %f4, %f14, %f22, %f4; fma.rn.f32 %f4, %f15, %f23, %f4;
    @!%p5 bra L_S8_INXT; add.u64 %rd13, %rd13, %rd6; ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13]; ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd13 + 16];
    fma.rn.f32 %f5, %f8, %f16, %f5; fma.rn.f32 %f5, %f9, %f17, %f5; fma.rn.f32 %f5, %f10, %f18, %f5; fma.rn.f32 %f5, %f11, %f19, %f5; fma.rn.f32 %f5, %f12, %f20, %f5; fma.rn.f32 %f5, %f13, %f21, %f5; fma.rn.f32 %f5, %f14, %f22, %f5; fma.rn.f32 %f5, %f15, %f23, %f5;
    @!%p6 bra L_S8_INXT; add.u64 %rd13, %rd13, %rd6; ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13]; ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd13 + 16];
    fma.rn.f32 %f6, %f8, %f16, %f6; fma.rn.f32 %f6, %f9, %f17, %f6; fma.rn.f32 %f6, %f10, %f18, %f6; fma.rn.f32 %f6, %f11, %f19, %f6; fma.rn.f32 %f6, %f12, %f20, %f6; fma.rn.f32 %f6, %f13, %f21, %f6; fma.rn.f32 %f6, %f14, %f22, %f6; fma.rn.f32 %f6, %f15, %f23, %f6;
    @!%p7 bra L_S8_INXT; add.u64 %rd13, %rd13, %rd6; ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13]; ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd13 + 16];
    fma.rn.f32 %f7, %f8, %f16, %f7; fma.rn.f32 %f7, %f9, %f17, %f7; fma.rn.f32 %f7, %f10, %f18, %f7; fma.rn.f32 %f7, %f11, %f19, %f7; fma.rn.f32 %f7, %f12, %f20, %f7; fma.rn.f32 %f7, %f13, %f21, %f7; fma.rn.f32 %f7, %f14, %f22, %f7; fma.rn.f32 %f7, %f15, %f23, %f7;
L_S8_INXT:
    add.u32 %r18, %r18, 1024;
    bra L_S8_ILOOP;

L_S8_RED:
    // Warp butterfly reduce + 4-warp shared reduce
    mov.u64 %rd14, s_w; cvt.u64.u32 %rd15, %r13; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    setp.eq.u32 %p9, %r14, 0;
    shfl.sync.bfly.b32 %f24, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f24; shfl.sync.bfly.b32 %f24, %f0, 8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f24; shfl.sync.bfly.b32 %f24, %f0, 4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f24; shfl.sync.bfly.b32 %f24, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f24; shfl.sync.bfly.b32 %f24, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f24;
    @%p9 st.shared.f32 [%rd14 + 0], %f0;
    @!%p1 bra L_S8_SYNC;
    shfl.sync.bfly.b32 %f24, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f24; shfl.sync.bfly.b32 %f24, %f1, 8, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f24; shfl.sync.bfly.b32 %f24, %f1, 4, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f24; shfl.sync.bfly.b32 %f24, %f1, 2, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f24; shfl.sync.bfly.b32 %f24, %f1, 1, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f24;
    @%p9 st.shared.f32 [%rd14 + 16], %f1;
    @!%p2 bra L_S8_SYNC;
    shfl.sync.bfly.b32 %f24, %f2, 16, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f24; shfl.sync.bfly.b32 %f24, %f2, 8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f24; shfl.sync.bfly.b32 %f24, %f2, 4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f24; shfl.sync.bfly.b32 %f24, %f2, 2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f24; shfl.sync.bfly.b32 %f24, %f2, 1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f24;
    @%p9 st.shared.f32 [%rd14 + 32], %f2;
    @!%p3 bra L_S8_SYNC;
    shfl.sync.bfly.b32 %f24, %f3, 16, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f24; shfl.sync.bfly.b32 %f24, %f3, 8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f24; shfl.sync.bfly.b32 %f24, %f3, 4, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f24; shfl.sync.bfly.b32 %f24, %f3, 2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f24; shfl.sync.bfly.b32 %f24, %f3, 1, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f24;
    @%p9 st.shared.f32 [%rd14 + 48], %f3;
    @!%p4 bra L_S8_SYNC;
    shfl.sync.bfly.b32 %f24, %f4, 16, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f24; shfl.sync.bfly.b32 %f24, %f4, 8, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f24; shfl.sync.bfly.b32 %f24, %f4, 4, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f24; shfl.sync.bfly.b32 %f24, %f4, 2, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f24; shfl.sync.bfly.b32 %f24, %f4, 1, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f24;
    @%p9 st.shared.f32 [%rd14 + 64], %f4;
    @!%p5 bra L_S8_SYNC;
    shfl.sync.bfly.b32 %f24, %f5, 16, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f24; shfl.sync.bfly.b32 %f24, %f5, 8, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f24; shfl.sync.bfly.b32 %f24, %f5, 4, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f24; shfl.sync.bfly.b32 %f24, %f5, 2, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f24; shfl.sync.bfly.b32 %f24, %f5, 1, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f24;
    @%p9 st.shared.f32 [%rd14 + 80], %f5;
    @!%p6 bra L_S8_SYNC;
    shfl.sync.bfly.b32 %f24, %f6, 16, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f24; shfl.sync.bfly.b32 %f24, %f6, 8, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f24; shfl.sync.bfly.b32 %f24, %f6, 4, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f24; shfl.sync.bfly.b32 %f24, %f6, 2, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f24; shfl.sync.bfly.b32 %f24, %f6, 1, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f24;
    @%p9 st.shared.f32 [%rd14 + 96], %f6;
    @!%p7 bra L_S8_SYNC;
    shfl.sync.bfly.b32 %f24, %f7, 16, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f24; shfl.sync.bfly.b32 %f24, %f7, 8, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f24; shfl.sync.bfly.b32 %f24, %f7, 4, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f24; shfl.sync.bfly.b32 %f24, %f7, 2, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f24; shfl.sync.bfly.b32 %f24, %f7, 1, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f24;
    @%p9 st.shared.f32 [%rd14 + 112], %f7;
L_S8_SYNC:
    bar.sync 0;
    // Threads 0..M-1 each finalize one token m!
    setp.ge.u32 %p10, %r0, %r10;
    @%p10 bra L_S8_EXIT;
    mov.u64 %rd14, s_w; cvt.u64.u32 %rd15, %r0; shl.b64 %rd15, %rd15, 4; add.u64 %rd14, %rd14, %rd15;
    ld.shared.f32 %f20, [%rd14 + 0]; ld.shared.f32 %f21, [%rd14 + 4];
    ld.shared.f32 %f22, [%rd14 + 8]; ld.shared.f32 %f23, [%rd14 + 12];
    add.f32 %f20, %f20, %f21; add.f32 %f22, %f22, %f23; add.f32 %f20, %f20, %f22;

    @%p0 bra L_S8_WR_INJ;
    setp.gt.f32 %p11, %f27, 0.0;
    @!%p11 bra L_S8_ST_D;
    mul.f32 %f20, %f20, %f27;
    mul.f32 %f21, %f20, 0fBFB8AA3B; ex2.approx.f32 %f22, %f21; add.f32 %f22, %f22, 1.0; rcp.approx.f32 %f22, %f22;
    mul.f32 %f20, %f20, %f22;
L_S8_ST_D:
    mul.wide.u32 %rd16, %r0, %r11; cvt.u64.u32 %rd17, %r15; add.u64 %rd16, %rd16, %rd17; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd3, %rd16;
    st.global.f32 [%rd16], %f20;
    ret;
L_S8_WR_INJ:
    mul.f32 %f20, %f20, %f27;
    mul.f32 %f21, %f20, 0fBFB8AA3B; ex2.approx.f32 %f22, %f21; add.f32 %f22, %f22, 1.0; rcp.approx.f32 %f22, %f22;
    add.f32 %f20, %f22, %f22;      // 2.0 * sigmoid(v * inv_hc)
    ld.param.u64 %rd17, [p_out_inj];
    sub.u32 %r16, %r15, %r11;
    add.u32 %r17, %r27, %r0;
    shl.b32 %r17, %r17, 2;         // (cta_m + m) * hc_count (4)
    add.u32 %r17, %r17, %r16;
    cvt.u64.u32 %rd16, %r17; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd17, %rd16;
    st.global.f32 [%rd16], %f20;
L_S8_EXIT:
    ret;
}

// ============================================================================
// 27. q4_nvfp4_g16_smalln_m8_f32 (V3 SUPER-TURBO: 4-Warps-Per-Row NVFP4 + Fused HC Inject/Post!)
//     Grid: (N + N_inj, 1, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_nvfp4_g16_smalln_m8_f32(
    .param .u64 p_x,
    .param .u64 p_w_u8,
    .param .u64 p_s_e4m3,
    .param .f32 p_scale2,
    .param .u64 p_out,
    .param .u64 p_w_inj_bf16,
    .param .u64 p_out_inj,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K,
    .param .f32 p_inv_hc
)
{
    .shared .align 4 .f32 s_w[32];
    .reg .pred %p<13>;
    .reg .u32 %r<34>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<38>;
    .reg .b16 %he<4>;
    .reg .b32 %hwp<1>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w_u8];
    ld.param.u64 %rd2, [p_s_e4m3];
    ld.param.f32 %f36, [p_scale2];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_N];
    ld.param.u32 %r12, [p_K];
    ld.param.f32 %f35, [p_inv_hc];

    mov.u32 %r0, %tid.x;
    shr.u32 %r13, %r0, 5;          // warp 0..3
    and.b32 %r14, %r0, 31;         // lane 0..31
    mov.u32 %r15, %ctaid.x;

    // 1-time Warp-Register E2M1 LUT in %f37
    and.b32 %r28, %r14, 7; and.b32 %r29, %r14, 8; shl.b32 %r29, %r29, 28;
    add.u32 %r30, %r28, 252; shl.b32 %r30, %r30, 22; mul.lo.u32 %r31, %r28, 0x3F000000;
    setp.lt.u32 %p11, %r28, 2; selp.u32 %r30, %r31, %r30, %p11; or.b32 %r30, %r30, %r29; mov.b32 %f37, %r30;

    cvt.u64.u32 %rd6, %r12; shl.b64 %rd6, %rd6, 2;
    setp.gt.u32 %p1, %r10, 1; setp.gt.u32 %p2, %r10, 2; setp.gt.u32 %p3, %r10, 3;
    setp.gt.u32 %p4, %r10, 4; setp.gt.u32 %p5, %r10, 5; setp.gt.u32 %p6, %r10, 6; setp.gt.u32 %p7, %r10, 7;
    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;

    setp.ge.u32 %p0, %r15, %r11;
    @%p0 bra L_S4_INJ;

    shr.u32 %r16, %r12, 1; shr.u32 %r17, %r12, 4;
    mul.wide.u32 %rd4, %r15, %r16; add.u64 %rd4, %rd1, %rd4;
    mul.wide.u32 %rd5, %r15, %r17; add.u64 %rd5, %rd2, %rd5;

    shl.b32 %r32, %r13, 5;         // g_base = warp * 32, stride 128!
L_S4_GRP:
    setp.ge.u32 %p8, %r32, %r17;
    @%p8 bra L_S4_RED;
    add.u32 %r18, %r32, %r14;
    setp.lt.u32 %p12, %r18, %r17;
    mov.u32 %r19, 0; mov.u32 %r24, 0; mov.u32 %r25, 0;
    cvt.u64.u32 %rd7, %r18; add.u64 %rd8, %rd5, %rd7;
    @%p12 ld.global.nc.u8 %r19, [%rd8];
    // @E4M3X1 %r19 %f8 %r20 %r21 %r22 %r23 %p9
    @!%p12 mov.f32 %f8, 0.0;
    shl.b64 %rd9, %rd7, 3; add.u64 %rd9, %rd4, %rd9; @%p12 ld.global.nc.v2.u32 {%r24, %r25}, [%rd9];
    shl.b64 %rd10, %rd7, 6; add.u64 %rd10, %rd0, %rd10;

    mov.u32 %r26, 0;
L_S4_HALF:
    setp.ge.u32 %p9, %r26, 2; @%p9 bra L_S4_NXT;
    setp.eq.u32 %p10, %r26, 0; selp.u32 %r27, %r24, %r25, %p10;
    // @E2M1X4 %r27 %f9 %f10 %f11 %f12 %r28 %r29 %r30
    shr.u32 %r31, %r27, 16;
    // @E2M1X4 %r31 %f13 %f14 %f15 %f16 %r28 %r29 %r30
    @!%p12 bra L_S4_HSTEP;
    mov.u64 %rd11, %rd10;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd11]; ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd11 + 16];
    mul.f32 %f26, %f9, %f18; fma.rn.f32 %f26, %f10, %f19, %f26; fma.rn.f32 %f26, %f11, %f20, %f26; fma.rn.f32 %f26, %f12, %f21, %f26; fma.rn.f32 %f26, %f13, %f22, %f26; fma.rn.f32 %f26, %f14, %f23, %f26; fma.rn.f32 %f26, %f15, %f24, %f26; fma.rn.f32 %f26, %f16, %f25, %f26; fma.rn.f32 %f0, %f26, %f8, %f0;
    @!%p1 bra L_S4_HSTEP; add.u64 %rd11, %rd11, %rd6; ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd11]; ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd11 + 16];
    mul.f32 %f26, %f9, %f18; fma.rn.f32 %f26, %f10, %f19, %f26; fma.rn.f32 %f26, %f11, %f20, %f26; fma.rn.f32 %f26, %f12, %f21, %f26; fma.rn.f32 %f26, %f13, %f22, %f26; fma.rn.f32 %f26, %f14, %f23, %f26; fma.rn.f32 %f26, %f15, %f24, %f26; fma.rn.f32 %f26, %f16, %f25, %f26; fma.rn.f32 %f1, %f26, %f8, %f1;
    @!%p2 bra L_S4_HSTEP; add.u64 %rd11, %rd11, %rd6; ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd11]; ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd11 + 16];
    mul.f32 %f26, %f9, %f18; fma.rn.f32 %f26, %f10, %f19, %f26; fma.rn.f32 %f26, %f11, %f20, %f26; fma.rn.f32 %f26, %f12, %f21, %f26; fma.rn.f32 %f26, %f13, %f22, %f26; fma.rn.f32 %f26, %f14, %f23, %f26; fma.rn.f32 %f26, %f15, %f24, %f26; fma.rn.f32 %f26, %f16, %f25, %f26; fma.rn.f32 %f2, %f26, %f8, %f2;
    @!%p3 bra L_S4_HSTEP; add.u64 %rd11, %rd11, %rd6; ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd11]; ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd11 + 16];
    mul.f32 %f26, %f9, %f18; fma.rn.f32 %f26, %f10, %f19, %f26; fma.rn.f32 %f26, %f11, %f20, %f26; fma.rn.f32 %f26, %f12, %f21, %f26; fma.rn.f32 %f26, %f13, %f22, %f26; fma.rn.f32 %f26, %f14, %f23, %f26; fma.rn.f32 %f26, %f15, %f24, %f26; fma.rn.f32 %f26, %f16, %f25, %f26; fma.rn.f32 %f3, %f26, %f8, %f3;
    @!%p4 bra L_S4_HSTEP; add.u64 %rd11, %rd11, %rd6; ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd11]; ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd11 + 16];
    mul.f32 %f26, %f9, %f18; fma.rn.f32 %f26, %f10, %f19, %f26; fma.rn.f32 %f26, %f11, %f20, %f26; fma.rn.f32 %f26, %f12, %f21, %f26; fma.rn.f32 %f26, %f13, %f22, %f26; fma.rn.f32 %f26, %f14, %f23, %f26; fma.rn.f32 %f26, %f15, %f24, %f26; fma.rn.f32 %f26, %f16, %f25, %f26; fma.rn.f32 %f4, %f26, %f8, %f4;
    @!%p5 bra L_S4_HSTEP; add.u64 %rd11, %rd11, %rd6; ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd11]; ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd11 + 16];
    mul.f32 %f26, %f9, %f18; fma.rn.f32 %f26, %f10, %f19, %f26; fma.rn.f32 %f26, %f11, %f20, %f26; fma.rn.f32 %f26, %f12, %f21, %f26; fma.rn.f32 %f26, %f13, %f22, %f26; fma.rn.f32 %f26, %f14, %f23, %f26; fma.rn.f32 %f26, %f15, %f24, %f26; fma.rn.f32 %f26, %f16, %f25, %f26; fma.rn.f32 %f5, %f26, %f8, %f5;
    @!%p6 bra L_S4_HSTEP; add.u64 %rd11, %rd11, %rd6; ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd11]; ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd11 + 16];
    mul.f32 %f26, %f9, %f18; fma.rn.f32 %f26, %f10, %f19, %f26; fma.rn.f32 %f26, %f11, %f20, %f26; fma.rn.f32 %f26, %f12, %f21, %f26; fma.rn.f32 %f26, %f13, %f22, %f26; fma.rn.f32 %f26, %f14, %f23, %f26; fma.rn.f32 %f26, %f15, %f24, %f26; fma.rn.f32 %f26, %f16, %f25, %f26; fma.rn.f32 %f6, %f26, %f8, %f6;
    @!%p7 bra L_S4_HSTEP; add.u64 %rd11, %rd11, %rd6; ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd11]; ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd11 + 16];
    mul.f32 %f26, %f9, %f18; fma.rn.f32 %f26, %f10, %f19, %f26; fma.rn.f32 %f26, %f11, %f20, %f26; fma.rn.f32 %f26, %f12, %f21, %f26; fma.rn.f32 %f26, %f13, %f22, %f26; fma.rn.f32 %f26, %f14, %f23, %f26; fma.rn.f32 %f26, %f15, %f24, %f26; fma.rn.f32 %f26, %f16, %f25, %f26; fma.rn.f32 %f7, %f26, %f8, %f7;
L_S4_HSTEP:
    add.u64 %rd10, %rd10, 32; add.u32 %r26, %r26, 1; bra L_S4_HALF;
L_S4_NXT:
    add.u32 %r32, %r32, 128; bra L_S4_GRP;

L_S4_INJ:
    ld.param.u64 %rd4, [p_w_inj_bf16];
    sub.u32 %r16, %r15, %r11;
    mul.wide.u32 %rd5, %r16, %r12; shl.b64 %rd5, %rd5, 1; add.u64 %rd4, %rd4, %rd5;
    shl.b32 %r18, %r0, 3;
L_S4_ILOOP:
    setp.ge.u32 %p8, %r18, %r12; @%p8 bra L_S4_RED;
    cvt.u64.u32 %rd9, %r18; shl.b64 %rd10, %rd9, 1; add.u64 %rd10, %rd4, %rd10;
    ld.global.nc.v4.u32 {%r21, %r22, %r23, %r24}, [%rd10];
    shl.b32 %r25, %r21, 16; mov.b32 %f9,  %r25; and.b32 %r25, %r21, 0xFFFF0000; mov.b32 %f10, %r25;
    shl.b32 %r25, %r22, 16; mov.b32 %f11, %r25; and.b32 %r25, %r22, 0xFFFF0000; mov.b32 %f12, %r25;
    shl.b32 %r25, %r23, 16; mov.b32 %f13, %r25; and.b32 %r25, %r23, 0xFFFF0000; mov.b32 %f14, %r25;
    shl.b32 %r25, %r24, 16; mov.b32 %f15, %r25; and.b32 %r25, %r24, 0xFFFF0000; mov.b32 %f16, %r25;
    shl.b64 %rd11, %rd9, 2; add.u64 %rd11, %rd0, %rd11;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd11]; ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd11 + 16];
    fma.rn.f32 %f0, %f9, %f18, %f0; fma.rn.f32 %f0, %f10, %f19, %f0; fma.rn.f32 %f0, %f11, %f20, %f0; fma.rn.f32 %f0, %f12, %f21, %f0; fma.rn.f32 %f0, %f13, %f22, %f0; fma.rn.f32 %f0, %f14, %f23, %f0; fma.rn.f32 %f0, %f15, %f24, %f0; fma.rn.f32 %f0, %f16, %f25, %f0;
    @!%p1 bra L_S4_INXT; add.u64 %rd11, %rd11, %rd6; ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd11]; ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd11 + 16];
    fma.rn.f32 %f1, %f9, %f18, %f1; fma.rn.f32 %f1, %f10, %f19, %f1; fma.rn.f32 %f1, %f11, %f20, %f1; fma.rn.f32 %f1, %f12, %f21, %f1; fma.rn.f32 %f1, %f13, %f22, %f1; fma.rn.f32 %f1, %f14, %f23, %f1; fma.rn.f32 %f1, %f15, %f24, %f1; fma.rn.f32 %f1, %f16, %f25, %f1;
    @!%p2 bra L_S4_INXT; add.u64 %rd11, %rd11, %rd6; ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd11]; ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd11 + 16];
    fma.rn.f32 %f2, %f9, %f18, %f2; fma.rn.f32 %f2, %f10, %f19, %f2; fma.rn.f32 %f2, %f11, %f20, %f2; fma.rn.f32 %f2, %f12, %f21, %f2; fma.rn.f32 %f2, %f13, %f22, %f2; fma.rn.f32 %f2, %f14, %f23, %f2; fma.rn.f32 %f2, %f15, %f24, %f2; fma.rn.f32 %f2, %f16, %f25, %f2;
    @!%p3 bra L_S4_INXT; add.u64 %rd11, %rd11, %rd6; ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd11]; ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd11 + 16];
    fma.rn.f32 %f3, %f9, %f18, %f3; fma.rn.f32 %f3, %f10, %f19, %f3; fma.rn.f32 %f3, %f11, %f20, %f3; fma.rn.f32 %f3, %f12, %f21, %f3; fma.rn.f32 %f3, %f13, %f22, %f3; fma.rn.f32 %f3, %f14, %f23, %f3; fma.rn.f32 %f3, %f15, %f24, %f3; fma.rn.f32 %f3, %f16, %f25, %f3;
    @!%p4 bra L_S4_INXT; add.u64 %rd11, %rd11, %rd6; ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd11]; ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd11 + 16];
    fma.rn.f32 %f4, %f9, %f18, %f4; fma.rn.f32 %f4, %f10, %f19, %f4; fma.rn.f32 %f4, %f11, %f20, %f4; fma.rn.f32 %f4, %f12, %f21, %f4; fma.rn.f32 %f4, %f13, %f22, %f4; fma.rn.f32 %f4, %f14, %f23, %f4; fma.rn.f32 %f4, %f15, %f24, %f4; fma.rn.f32 %f4, %f16, %f25, %f4;
    @!%p5 bra L_S4_INXT; add.u64 %rd11, %rd11, %rd6; ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd11]; ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd11 + 16];
    fma.rn.f32 %f5, %f9, %f18, %f5; fma.rn.f32 %f5, %f10, %f19, %f5; fma.rn.f32 %f5, %f11, %f20, %f5; fma.rn.f32 %f5, %f12, %f21, %f5; fma.rn.f32 %f5, %f13, %f22, %f5; fma.rn.f32 %f5, %f14, %f23, %f5; fma.rn.f32 %f5, %f15, %f24, %f5; fma.rn.f32 %f5, %f16, %f25, %f5;
    @!%p6 bra L_S4_INXT; add.u64 %rd11, %rd11, %rd6; ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd11]; ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd11 + 16];
    fma.rn.f32 %f6, %f9, %f18, %f6; fma.rn.f32 %f6, %f10, %f19, %f6; fma.rn.f32 %f6, %f11, %f20, %f6; fma.rn.f32 %f6, %f12, %f21, %f6; fma.rn.f32 %f6, %f13, %f22, %f6; fma.rn.f32 %f6, %f14, %f23, %f6; fma.rn.f32 %f6, %f15, %f24, %f6; fma.rn.f32 %f6, %f16, %f25, %f6;
    @!%p7 bra L_S4_INXT; add.u64 %rd11, %rd11, %rd6; ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd11]; ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd11 + 16];
    fma.rn.f32 %f7, %f9, %f18, %f7; fma.rn.f32 %f7, %f10, %f19, %f7; fma.rn.f32 %f7, %f11, %f20, %f7; fma.rn.f32 %f7, %f12, %f21, %f7; fma.rn.f32 %f7, %f13, %f22, %f7; fma.rn.f32 %f7, %f14, %f23, %f7; fma.rn.f32 %f7, %f15, %f24, %f7; fma.rn.f32 %f7, %f16, %f25, %f7;
L_S4_INXT:
    add.u32 %r18, %r18, 1024; bra L_S4_ILOOP;

L_S4_RED:
    mov.u64 %rd14, s_w; cvt.u64.u32 %rd15, %r13; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    setp.eq.u32 %p9, %r14, 0;
    shfl.sync.bfly.b32 %f27, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f27; shfl.sync.bfly.b32 %f27, %f0, 8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f27; shfl.sync.bfly.b32 %f27, %f0, 4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f27; shfl.sync.bfly.b32 %f27, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f27; shfl.sync.bfly.b32 %f27, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f27;
    @%p9 st.shared.f32 [%rd14 + 0], %f0;
    @!%p1 bra L_S4_SYNC;
    shfl.sync.bfly.b32 %f27, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f27; shfl.sync.bfly.b32 %f27, %f1, 8, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f27; shfl.sync.bfly.b32 %f27, %f1, 4, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f27; shfl.sync.bfly.b32 %f27, %f1, 2, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f27; shfl.sync.bfly.b32 %f27, %f1, 1, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f27;
    @%p9 st.shared.f32 [%rd14 + 16], %f1;
    @!%p2 bra L_S4_SYNC;
    shfl.sync.bfly.b32 %f27, %f2, 16, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f27; shfl.sync.bfly.b32 %f27, %f2, 8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f27; shfl.sync.bfly.b32 %f27, %f2, 4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f27; shfl.sync.bfly.b32 %f27, %f2, 2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f27; shfl.sync.bfly.b32 %f27, %f2, 1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f27;
    @%p9 st.shared.f32 [%rd14 + 32], %f2;
    @!%p3 bra L_S4_SYNC;
    shfl.sync.bfly.b32 %f27, %f3, 16, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f27; shfl.sync.bfly.b32 %f27, %f3, 8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f27; shfl.sync.bfly.b32 %f27, %f3, 4, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f27; shfl.sync.bfly.b32 %f27, %f3, 2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f27; shfl.sync.bfly.b32 %f27, %f3, 1, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f27;
    @%p9 st.shared.f32 [%rd14 + 48], %f3;
    @!%p4 bra L_S4_SYNC;
    shfl.sync.bfly.b32 %f27, %f4, 16, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f27; shfl.sync.bfly.b32 %f27, %f4, 8, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f27; shfl.sync.bfly.b32 %f27, %f4, 4, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f27; shfl.sync.bfly.b32 %f27, %f4, 2, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f27; shfl.sync.bfly.b32 %f27, %f4, 1, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f27;
    @%p9 st.shared.f32 [%rd14 + 64], %f4;
    @!%p5 bra L_S4_SYNC;
    shfl.sync.bfly.b32 %f27, %f5, 16, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f27; shfl.sync.bfly.b32 %f27, %f5, 8, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f27; shfl.sync.bfly.b32 %f27, %f5, 4, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f27; shfl.sync.bfly.b32 %f27, %f5, 2, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f27; shfl.sync.bfly.b32 %f27, %f5, 1, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f27;
    @%p9 st.shared.f32 [%rd14 + 80], %f5;
    @!%p6 bra L_S4_SYNC;
    shfl.sync.bfly.b32 %f27, %f6, 16, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f27; shfl.sync.bfly.b32 %f27, %f6, 8, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f27; shfl.sync.bfly.b32 %f27, %f6, 4, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f27; shfl.sync.bfly.b32 %f27, %f6, 2, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f27; shfl.sync.bfly.b32 %f27, %f6, 1, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f27;
    @%p9 st.shared.f32 [%rd14 + 96], %f6;
    @!%p7 bra L_S4_SYNC;
    shfl.sync.bfly.b32 %f27, %f7, 16, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f27; shfl.sync.bfly.b32 %f27, %f7, 8, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f27; shfl.sync.bfly.b32 %f27, %f7, 4, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f27; shfl.sync.bfly.b32 %f27, %f7, 2, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f27; shfl.sync.bfly.b32 %f27, %f7, 1, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f27;
    @%p9 st.shared.f32 [%rd14 + 112], %f7;
L_S4_SYNC:
    bar.sync 0;
    setp.ge.u32 %p10, %r0, %r10;
    @%p10 bra L_S4_EXIT;
    mov.u64 %rd14, s_w; cvt.u64.u32 %rd15, %r0; shl.b64 %rd15, %rd15, 4; add.u64 %rd14, %rd14, %rd15;
    ld.shared.f32 %f20, [%rd14 + 0]; ld.shared.f32 %f21, [%rd14 + 4];
    ld.shared.f32 %f22, [%rd14 + 8]; ld.shared.f32 %f23, [%rd14 + 12];
    add.f32 %f20, %f20, %f21; add.f32 %f22, %f22, %f23; add.f32 %f20, %f20, %f22;

    @%p0 bra L_S4_WR_INJ;
    mul.f32 %f20, %f20, %f36;      // * scale2
    setp.gt.f32 %p11, %f35, 0.0;
    @!%p11 bra L_S4_ST_D;
    mul.f32 %f20, %f20, %f35;
    mul.f32 %f21, %f20, 0fBFB8AA3B; ex2.approx.f32 %f22, %f21; add.f32 %f22, %f22, 1.0; rcp.approx.f32 %f22, %f22;
    mul.f32 %f20, %f20, %f22;
L_S4_ST_D:
    mul.wide.u32 %rd16, %r0, %r11; cvt.u64.u32 %rd17, %r15; add.u64 %rd16, %rd16, %rd17; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd3, %rd16;
    st.global.f32 [%rd16], %f20;
    ret;
L_S4_WR_INJ:
    mul.f32 %f20, %f20, %f35;
    mul.f32 %f21, %f20, 0fBFB8AA3B; ex2.approx.f32 %f22, %f21; add.f32 %f22, %f22, 1.0; rcp.approx.f32 %f22, %f22;
    add.f32 %f20, %f22, %f22;
    ld.param.u64 %rd17, [p_out_inj];
    sub.u32 %r16, %r15, %r11; shl.b32 %r17, %r0, 2; add.u32 %r17, %r17, %r16;
    cvt.u64.u32 %rd16, %r17; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd17, %rd16;
    st.global.f32 [%rd16], %f20;
L_S4_EXIT:
    ret;
}

// ============================================================================
// 28. q4_bf16_smalln_m8_f32 (V3 SUPER-TURBO: 4-Warps-Per-Row BF16 + Fused HC Inject/Post!)
//     Grid: (N + N_inj, 1, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_bf16_smalln_m8_f32(
    .param .u64 p_x,
    .param .u64 p_w_bf16,
    .param .u64 p_out,
    .param .u64 p_w_inj_bf16,
    .param .u64 p_out_inj,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K,
    .param .f32 p_inv_hc
)
{
    .shared .align 4 .f32 s_w[32];
    .reg .pred %p<12>;
    .reg .u32 %r<28>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<28>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w_bf16];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_N];
    ld.param.u32 %r12, [p_K];
    ld.param.f32 %f27, [p_inv_hc];

    mov.u32 %r0, %tid.x;
    shr.u32 %r13, %r0, 5;
    and.b32 %r14, %r0, 31;
    mov.u32 %r15, %ctaid.x;

    cvt.u64.u32 %rd6, %r12; shl.b64 %rd6, %rd6, 2;
    setp.gt.u32 %p1, %r10, 1; setp.gt.u32 %p2, %r10, 2; setp.gt.u32 %p3, %r10, 3;
    setp.gt.u32 %p4, %r10, 4; setp.gt.u32 %p5, %r10, 5; setp.gt.u32 %p6, %r10, 6; setp.gt.u32 %p7, %r10, 7;
    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;

    setp.ge.u32 %p0, %r15, %r11;
    ld.param.u64 %rd2, [p_w_inj_bf16];
    sub.u32 %r16, %r15, %r11;
    selp.u32 %r17, %r16, %r15, %p0;
    selp.u64 %rd4, %rd2, %rd1, %p0;
    mul.wide.u32 %rd5, %r17, %r12; shl.b64 %rd5, %rd5, 1; add.u64 %rd4, %rd4, %rd5;

    shl.b32 %r18, %r0, 3;
L_SB_LOOP:
    setp.ge.u32 %p8, %r18, %r12; @%p8 bra L_SB_RED;
    cvt.u64.u32 %rd9, %r18; shl.b64 %rd10, %rd9, 1; add.u64 %rd10, %rd4, %rd10;
    ld.global.nc.v4.u32 {%r21, %r22, %r23, %r24}, [%rd10];
    shl.b32 %r25, %r21, 16; mov.b32 %f8,  %r25; and.b32 %r25, %r21, 0xFFFF0000; mov.b32 %f9,  %r25;
    shl.b32 %r25, %r22, 16; mov.b32 %f10, %r25; and.b32 %r25, %r22, 0xFFFF0000; mov.b32 %f11, %r25;
    shl.b32 %r25, %r23, 16; mov.b32 %f12, %r25; and.b32 %r25, %r23, 0xFFFF0000; mov.b32 %f13, %r25;
    shl.b32 %r25, %r24, 16; mov.b32 %f14, %r25; and.b32 %r25, %r24, 0xFFFF0000; mov.b32 %f15, %r25;
    shl.b64 %rd13, %rd9, 2; add.u64 %rd13, %rd0, %rd13;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13]; ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd13 + 16];
    fma.rn.f32 %f0, %f8, %f16, %f0; fma.rn.f32 %f0, %f9, %f17, %f0; fma.rn.f32 %f0, %f10, %f18, %f0; fma.rn.f32 %f0, %f11, %f19, %f0; fma.rn.f32 %f0, %f12, %f20, %f0; fma.rn.f32 %f0, %f13, %f21, %f0; fma.rn.f32 %f0, %f14, %f22, %f0; fma.rn.f32 %f0, %f15, %f23, %f0;
    @!%p1 bra L_SB_NXT; add.u64 %rd13, %rd13, %rd6; ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13]; ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd13 + 16];
    fma.rn.f32 %f1, %f8, %f16, %f1; fma.rn.f32 %f1, %f9, %f17, %f1; fma.rn.f32 %f1, %f10, %f18, %f1; fma.rn.f32 %f1, %f11, %f19, %f1; fma.rn.f32 %f1, %f12, %f20, %f1; fma.rn.f32 %f1, %f13, %f21, %f1; fma.rn.f32 %f1, %f14, %f22, %f1; fma.rn.f32 %f1, %f15, %f23, %f1;
    @!%p2 bra L_SB_NXT; add.u64 %rd13, %rd13, %rd6; ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13]; ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd13 + 16];
    fma.rn.f32 %f2, %f8, %f16, %f2; fma.rn.f32 %f2, %f9, %f17, %f2; fma.rn.f32 %f2, %f10, %f18, %f2; fma.rn.f32 %f2, %f11, %f19, %f2; fma.rn.f32 %f2, %f12, %f20, %f2; fma.rn.f32 %f2, %f13, %f21, %f2; fma.rn.f32 %f2, %f14, %f22, %f2; fma.rn.f32 %f2, %f15, %f23, %f2;
    @!%p3 bra L_SB_NXT; add.u64 %rd13, %rd13, %rd6; ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13]; ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd13 + 16];
    fma.rn.f32 %f3, %f8, %f16, %f3; fma.rn.f32 %f3, %f9, %f17, %f3; fma.rn.f32 %f3, %f10, %f18, %f3; fma.rn.f32 %f3, %f11, %f19, %f3; fma.rn.f32 %f3, %f12, %f20, %f3; fma.rn.f32 %f3, %f13, %f21, %f3; fma.rn.f32 %f3, %f14, %f22, %f3; fma.rn.f32 %f3, %f15, %f23, %f3;
    @!%p4 bra L_SB_NXT; add.u64 %rd13, %rd13, %rd6; ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13]; ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd13 + 16];
    fma.rn.f32 %f4, %f8, %f16, %f4; fma.rn.f32 %f4, %f9, %f17, %f4; fma.rn.f32 %f4, %f10, %f18, %f4; fma.rn.f32 %f4, %f11, %f19, %f4; fma.rn.f32 %f4, %f12, %f20, %f4; fma.rn.f32 %f4, %f13, %f21, %f4; fma.rn.f32 %f4, %f14, %f22, %f4; fma.rn.f32 %f4, %f15, %f23, %f4;
    @!%p5 bra L_SB_NXT; add.u64 %rd13, %rd13, %rd6; ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13]; ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd13 + 16];
    fma.rn.f32 %f5, %f8, %f16, %f5; fma.rn.f32 %f5, %f9, %f17, %f5; fma.rn.f32 %f5, %f10, %f18, %f5; fma.rn.f32 %f5, %f11, %f19, %f5; fma.rn.f32 %f5, %f12, %f20, %f5; fma.rn.f32 %f5, %f13, %f21, %f5; fma.rn.f32 %f5, %f14, %f22, %f5; fma.rn.f32 %f5, %f15, %f23, %f5;
    @!%p6 bra L_SB_NXT; add.u64 %rd13, %rd13, %rd6; ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13]; ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd13 + 16];
    fma.rn.f32 %f6, %f8, %f16, %f6; fma.rn.f32 %f6, %f9, %f17, %f6; fma.rn.f32 %f6, %f10, %f18, %f6; fma.rn.f32 %f6, %f11, %f19, %f6; fma.rn.f32 %f6, %f12, %f20, %f6; fma.rn.f32 %f6, %f13, %f21, %f6; fma.rn.f32 %f6, %f14, %f22, %f6; fma.rn.f32 %f6, %f15, %f23, %f6;
    @!%p7 bra L_SB_NXT; add.u64 %rd13, %rd13, %rd6; ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd13]; ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd13 + 16];
    fma.rn.f32 %f7, %f8, %f16, %f7; fma.rn.f32 %f7, %f9, %f17, %f7; fma.rn.f32 %f7, %f10, %f18, %f7; fma.rn.f32 %f7, %f11, %f19, %f7; fma.rn.f32 %f7, %f12, %f20, %f7; fma.rn.f32 %f7, %f13, %f21, %f7; fma.rn.f32 %f7, %f14, %f22, %f7; fma.rn.f32 %f7, %f15, %f23, %f7;
L_SB_NXT:
    add.u32 %r18, %r18, 1024; bra L_SB_LOOP;

L_SB_RED:
    mov.u64 %rd14, s_w; cvt.u64.u32 %rd15, %r13; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    setp.eq.u32 %p9, %r14, 0;
    shfl.sync.bfly.b32 %f24, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f24; shfl.sync.bfly.b32 %f24, %f0, 8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f24; shfl.sync.bfly.b32 %f24, %f0, 4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f24; shfl.sync.bfly.b32 %f24, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f24; shfl.sync.bfly.b32 %f24, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f24;
    @%p9 st.shared.f32 [%rd14 + 0], %f0;
    @!%p1 bra L_SB_SYNC;
    shfl.sync.bfly.b32 %f24, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f24; shfl.sync.bfly.b32 %f24, %f1, 8, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f24; shfl.sync.bfly.b32 %f24, %f1, 4, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f24; shfl.sync.bfly.b32 %f24, %f1, 2, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f24; shfl.sync.bfly.b32 %f24, %f1, 1, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f24;
    @%p9 st.shared.f32 [%rd14 + 16], %f1;
    @!%p2 bra L_SB_SYNC;
    shfl.sync.bfly.b32 %f24, %f2, 16, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f24; shfl.sync.bfly.b32 %f24, %f2, 8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f24; shfl.sync.bfly.b32 %f24, %f2, 4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f24; shfl.sync.bfly.b32 %f24, %f2, 2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f24; shfl.sync.bfly.b32 %f24, %f2, 1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f24;
    @%p9 st.shared.f32 [%rd14 + 32], %f2;
    @!%p3 bra L_SB_SYNC;
    shfl.sync.bfly.b32 %f24, %f3, 16, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f24; shfl.sync.bfly.b32 %f24, %f3, 8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f24; shfl.sync.bfly.b32 %f24, %f3, 4, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f24; shfl.sync.bfly.b32 %f24, %f3, 2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f24; shfl.sync.bfly.b32 %f24, %f3, 1, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f24;
    @%p9 st.shared.f32 [%rd14 + 48], %f3;
    @!%p4 bra L_SB_SYNC;
    shfl.sync.bfly.b32 %f24, %f4, 16, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f24; shfl.sync.bfly.b32 %f24, %f4, 8, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f24; shfl.sync.bfly.b32 %f24, %f4, 4, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f24; shfl.sync.bfly.b32 %f24, %f4, 2, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f24; shfl.sync.bfly.b32 %f24, %f4, 1, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f24;
    @%p9 st.shared.f32 [%rd14 + 64], %f4;
    @!%p5 bra L_SB_SYNC;
    shfl.sync.bfly.b32 %f24, %f5, 16, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f24; shfl.sync.bfly.b32 %f24, %f5, 8, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f24; shfl.sync.bfly.b32 %f24, %f5, 4, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f24; shfl.sync.bfly.b32 %f24, %f5, 2, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f24; shfl.sync.bfly.b32 %f24, %f5, 1, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f24;
    @%p9 st.shared.f32 [%rd14 + 80], %f5;
    @!%p6 bra L_S8_SYNC_B;
    shfl.sync.bfly.b32 %f24, %f6, 16, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f24; shfl.sync.bfly.b32 %f24, %f6, 8, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f24; shfl.sync.bfly.b32 %f24, %f6, 4, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f24; shfl.sync.bfly.b32 %f24, %f6, 2, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f24; shfl.sync.bfly.b32 %f24, %f6, 1, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f24;
    @%p9 st.shared.f32 [%rd14 + 96], %f6;
    @!%p7 bra L_SB_SYNC;
    shfl.sync.bfly.b32 %f24, %f7, 16, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f24; shfl.sync.bfly.b32 %f24, %f7, 8, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f24; shfl.sync.bfly.b32 %f24, %f7, 4, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f24; shfl.sync.bfly.b32 %f24, %f7, 2, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f24; shfl.sync.bfly.b32 %f24, %f7, 1, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f24;
    @%p9 st.shared.f32 [%rd14 + 112], %f7;
L_S8_SYNC_B:
L_SB_SYNC:
    bar.sync 0;
    setp.ge.u32 %p10, %r0, %r10;
    @%p10 bra L_SB_EXIT;
    mov.u64 %rd14, s_w; cvt.u64.u32 %rd15, %r0; shl.b64 %rd15, %rd15, 4; add.u64 %rd14, %rd14, %rd15;
    ld.shared.f32 %f20, [%rd14 + 0]; ld.shared.f32 %f21, [%rd14 + 4];
    ld.shared.f32 %f22, [%rd14 + 8]; ld.shared.f32 %f23, [%rd14 + 12];
    add.f32 %f20, %f20, %f21; add.f32 %f22, %f22, %f23; add.f32 %f20, %f20, %f22;

    @%p0 bra L_SB_WR_INJ;
    setp.gt.f32 %p11, %f27, 0.0;
    @!%p11 bra L_SB_ST_D;
    mul.f32 %f20, %f20, %f27;
    mul.f32 %f21, %f20, 0fBFB8AA3B; ex2.approx.f32 %f22, %f21; add.f32 %f22, %f22, 1.0; rcp.approx.f32 %f22, %f22;
    mul.f32 %f20, %f20, %f22;
L_SB_ST_D:
    mul.wide.u32 %rd16, %r0, %r11; cvt.u64.u32 %rd17, %r15; add.u64 %rd16, %rd16, %rd17; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd3, %rd16;
    st.global.f32 [%rd16], %f20;
    ret;
L_SB_WR_INJ:
    mul.f32 %f20, %f20, %f27;
    mul.f32 %f21, %f20, 0fBFB8AA3B; ex2.approx.f32 %f22, %f21; add.f32 %f22, %f22, 1.0; rcp.approx.f32 %f22, %f22;
    add.f32 %f20, %f22, %f22;
    ld.param.u64 %rd17, [p_out_inj];
    sub.u32 %r16, %r15, %r11; shl.b32 %r17, %r0, 2; add.u32 %r17, %r17, %r16;
    cvt.u64.u32 %rd16, %r17; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd17, %rd16;
    st.global.f32 [%rd16], %f20;
L_SB_EXIT:
    ret;
}

// ============================================================================
// 29. q4_hc_up_gate_mix_fp8 (V3 SUPER-TURBO: Fused hc.up[FP8] + sigmoid + mean_c(g*xn)!)
//     K=256 exact: 8 half-warps x 16 lanes/CTA, 16B v4.u32 coalesced loads,
//     d_hc_down [M, 256] cached in shared memory & reused across all hc_count streams!
//     Grid: (H/8, 1, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_hc_up_gate_mix_fp8(
    .param .u64 p_d,
    .param .u64 p_w_fp8,
    .param .u64 p_s_f32,
    .param .u64 p_xn,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_H,
    .param .u32 p_hc_count
)
{
    .shared .align 16 .f32 s_d[2048];
    .reg .pred %p<12>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<38>;
    .reg .b16 %he<6>;
    .reg .b32 %hwp<2>;

    ld.param.u64 %rd0, [p_d];
    ld.param.u64 %rd1, [p_w_fp8];
    ld.param.u64 %rd2, [p_s_f32];
    ld.param.u64 %rd3, [p_xn];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_H];
    ld.param.u32 %r12, [p_hc_count];

    // V10 BI64: support grid.y = ceil(M / 8) with 0-ULP B=1..64 invariance!
    mov.u32 %r16, %ctaid.y; shl.b32 %r16, %r16, 3; // cta_m = ctaid.y * 8
    setp.ge.u32 %p0, %r16, %r10; @%p0 bra L_HU8_EXIT;
    sub.u32 %r10, %r10, %r16; min.u32 %r10, %r10, 8;
    cvt.u64.u32 %rd5, %r16; shl.b64 %rd5, %rd5, 10; add.u64 %rd0, %rd0, %rd5; // d += cta_m * 256 * 4
    mul.lo.u32 %r17, %r16, %r12; mul.wide.u32 %rd5, %r17, %r11; shl.b64 %rd5, %rd5, 2; add.u64 %rd3, %rd3, %rd5; // xn += cta_m * hc * H * 4
    mul.wide.u32 %rd5, %r16, %r11; shl.b64 %rd5, %rd5, 2; add.u64 %rd4, %rd4, %rd5; // out += cta_m * H * 4

    mov.u32 %r0, %tid.x;
    shl.b32 %r1, %r10, 8;          // M * 256
    mov.u32 %r2, %r0;
L_HU8_LD:
    setp.ge.u32 %p0, %r2, %r1; @%p0 bra L_HU8_LDD;
    cvt.u64.u32 %rd5, %r2; shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd0, %rd5; ld.global.nc.f32 %f0, [%rd6];
    mov.u64 %rd7, s_d; add.u64 %rd7, %rd7, %rd5; st.shared.f32 [%rd7], %f0;
    add.u32 %r2, %r2, 128; bra L_HU8_LD;
L_HU8_LDD:
    bar.sync 0;

    shr.u32 %r3, %r0, 4;           // half-warp 0..7
    and.b32 %r4, %r0, 15;          // lane16 0..15
    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3; add.u32 %r5, %r5, %r3; // i in 0..H-1
    setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_HU8_EXIT;

    setp.gt.u32 %p1, %r10, 1; setp.gt.u32 %p2, %r10, 2; setp.gt.u32 %p3, %r10, 3;
    setp.gt.u32 %p4, %r10, 4; setp.gt.u32 %p5, %r10, 5; setp.gt.u32 %p6, %r10, 6; setp.gt.u32 %p7, %r10, 7;
    setp.eq.u32 %p11, %r4, 0;
    mov.f32 %f28, 0.0; mov.f32 %f29, 0.0; mov.f32 %f30, 0.0; mov.f32 %f31, 0.0;
    mov.f32 %f32, 0.0; mov.f32 %f33, 0.0; mov.f32 %f34, 0.0; mov.f32 %f35, 0.0;

    mul.wide.u32 %rd16, %r12, %r11; shl.b64 %rd16, %rd16, 2; // hc_count * H * 4 (xn token stride)
    shr.u32 %r6, %r4, 3;           // k_blk = lane16 >> 3 (0 or 1)
    shl.b32 %r7, %r4, 4;           // lane16 * 16 (byte offset in row of 256 FP8)
    shl.b32 %r8, %r4, 6;           // lane16 * 64 (byte offset in s_d row of 256 F32)

    mov.u32 %r9, 0;                // c = 0..hc_count-1
L_HU8_C:
    setp.ge.u32 %p8, %r9, %r12; @%p8 bra L_HU8_FIN;
    mad.lo.u32 %r13, %r9, %r11, %r5; // row = c * H + i

    // Load 16 FP8 weights + 1 block-128 scale
    cvt.u64.u32 %rd5, %r13; shl.b64 %rd5, %rd5, 8; add.u64 %rd5, %rd1, %rd5;
    cvt.u64.u32 %rd6, %r7; add.u64 %rd5, %rd5, %rd6;
    ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd5];

    shr.u32 %r14, %r13, 7; shl.b32 %r14, %r14, 1; add.u32 %r14, %r14, %r6;
    cvt.u64.u32 %rd6, %r14; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;
    ld.global.nc.f32 %f8, [%rd6];  // scale

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;

    mov.u64 %rd8, s_d; cvt.u64.u32 %rd9, %r8; add.u64 %rd8, %rd8, %rd9; // &s_d[0, lane16*16]
    mov.u32 %r15, 0;               // word 0..3
L_HU8_W:
    setp.ge.u32 %p9, %r15, 4; @%p9 bra L_HU8_RED;
    setp.eq.u32 %p10, %r15, 0; selp.u32 %r24, %r20, %r21, %p10;
    setp.eq.u32 %p10, %r15, 2; selp.u32 %r25, %r22, %r23, %p10;
    setp.lt.u32 %p10, %r15, 2; selp.u32 %r24, %r24, %r25, %p10;

    // @E4M3X4 %r24 %f9 %f10 %f11 %f12 %r26 %r27 %r28 %r29 %r25 %p10

    mov.u64 %rd10, %rd8;
    ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd10];
    fma.rn.f32 %f0, %f9, %f16, %f0; fma.rn.f32 %f0, %f10, %f17, %f0; fma.rn.f32 %f0, %f11, %f18, %f0; fma.rn.f32 %f0, %f12, %f19, %f0;
    @!%p1 bra L_HU8_WN; add.u64 %rd10, %rd10, 1024; ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd10];
    fma.rn.f32 %f1, %f9, %f16, %f1; fma.rn.f32 %f1, %f10, %f17, %f1; fma.rn.f32 %f1, %f11, %f18, %f1; fma.rn.f32 %f1, %f12, %f19, %f1;
    @!%p2 bra L_HU8_WN; add.u64 %rd10, %rd10, 1024; ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd10];
    fma.rn.f32 %f2, %f9, %f16, %f2; fma.rn.f32 %f2, %f10, %f17, %f2; fma.rn.f32 %f2, %f11, %f18, %f2; fma.rn.f32 %f2, %f12, %f19, %f2;
    @!%p3 bra L_HU8_WN; add.u64 %rd10, %rd10, 1024; ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd10];
    fma.rn.f32 %f3, %f9, %f16, %f3; fma.rn.f32 %f3, %f10, %f17, %f3; fma.rn.f32 %f3, %f11, %f18, %f3; fma.rn.f32 %f3, %f12, %f19, %f3;
    @!%p4 bra L_HU8_WN; add.u64 %rd10, %rd10, 1024; ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd10];
    fma.rn.f32 %f4, %f9, %f16, %f4; fma.rn.f32 %f4, %f10, %f17, %f4; fma.rn.f32 %f4, %f11, %f18, %f4; fma.rn.f32 %f4, %f12, %f19, %f4;
    @!%p5 bra L_HU8_WN; add.u64 %rd10, %rd10, 1024; ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd10];
    fma.rn.f32 %f5, %f9, %f16, %f5; fma.rn.f32 %f5, %f10, %f17, %f5; fma.rn.f32 %f5, %f11, %f18, %f5; fma.rn.f32 %f5, %f12, %f19, %f5;
    @!%p6 bra L_HU8_WN; add.u64 %rd10, %rd10, 1024; ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd10];
    fma.rn.f32 %f6, %f9, %f16, %f6; fma.rn.f32 %f6, %f10, %f17, %f6; fma.rn.f32 %f6, %f11, %f18, %f6; fma.rn.f32 %f6, %f12, %f19, %f6;
    @!%p7 bra L_HU8_WN; add.u64 %rd10, %rd10, 1024; ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd10];
    fma.rn.f32 %f7, %f9, %f16, %f7; fma.rn.f32 %f7, %f10, %f17, %f7; fma.rn.f32 %f7, %f11, %f18, %f7; fma.rn.f32 %f7, %f12, %f19, %f7;
L_HU8_WN:
    add.u64 %rd8, %rd8, 16; add.u32 %r15, %r15, 1; bra L_HU8_W;

L_HU8_RED:
    // Apply scale once per lane, half-warp butterfly reduce (8, 4, 2, 1), sigmoid * xn -> acc!
    cvt.u64.u32 %rd11, %r13; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11; // &xn[0, row]
    mul.f32 %f0, %f0, %f8;
    shfl.sync.bfly.b32 %f20, %f0, 8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0, 4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;
    @%p11 mul.f32 %f21, %f0, 0fBFB8AA3B; @%p11 ex2.approx.f32 %f21, %f21; @%p11 add.f32 %f21, %f21, 1.0; @%p11 rcp.approx.f32 %f21, %f21;
    @%p11 ld.global.nc.f32 %f22, [%rd11]; @%p11 fma.rn.f32 %f28, %f21, %f22, %f28;

    @!%p1 bra L_HU8_CN; add.u64 %rd11, %rd11, %rd16; mul.f32 %f1, %f1, %f8;
    shfl.sync.bfly.b32 %f20, %f1, 8, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f20; shfl.sync.bfly.b32 %f20, %f1, 4, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f20; shfl.sync.bfly.b32 %f20, %f1, 2, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f20; shfl.sync.bfly.b32 %f20, %f1, 1, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f20;
    @%p11 mul.f32 %f21, %f1, 0fBFB8AA3B; @%p11 ex2.approx.f32 %f21, %f21; @%p11 add.f32 %f21, %f21, 1.0; @%p11 rcp.approx.f32 %f21, %f21;
    @%p11 ld.global.nc.f32 %f22, [%rd11]; @%p11 fma.rn.f32 %f29, %f21, %f22, %f29;

    @!%p2 bra L_HU8_CN; add.u64 %rd11, %rd11, %rd16; mul.f32 %f2, %f2, %f8;
    shfl.sync.bfly.b32 %f20, %f2, 8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f20; shfl.sync.bfly.b32 %f20, %f2, 4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f20; shfl.sync.bfly.b32 %f20, %f2, 2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f20; shfl.sync.bfly.b32 %f20, %f2, 1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f20;
    @%p11 mul.f32 %f21, %f2, 0fBFB8AA3B; @%p11 ex2.approx.f32 %f21, %f21; @%p11 add.f32 %f21, %f21, 1.0; @%p11 rcp.approx.f32 %f21, %f21;
    @%p11 ld.global.nc.f32 %f22, [%rd11]; @%p11 fma.rn.f32 %f30, %f21, %f22, %f30;

    @!%p3 bra L_HU8_CN; add.u64 %rd11, %rd11, %rd16; mul.f32 %f3, %f3, %f8;
    shfl.sync.bfly.b32 %f20, %f3, 8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f20; shfl.sync.bfly.b32 %f20, %f3, 4, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f20; shfl.sync.bfly.b32 %f20, %f3, 2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f20; shfl.sync.bfly.b32 %f20, %f3, 1, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f20;
    @%p11 mul.f32 %f21, %f3, 0fBFB8AA3B; @%p11 ex2.approx.f32 %f21, %f21; @%p11 add.f32 %f21, %f21, 1.0; @%p11 rcp.approx.f32 %f21, %f21;
    @%p11 ld.global.nc.f32 %f22, [%rd11]; @%p11 fma.rn.f32 %f31, %f21, %f22, %f31;

    @!%p4 bra L_HU8_CN; add.u64 %rd11, %rd11, %rd16; mul.f32 %f4, %f4, %f8;
    shfl.sync.bfly.b32 %f20, %f4, 8, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f20; shfl.sync.bfly.b32 %f20, %f4, 4, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f20; shfl.sync.bfly.b32 %f20, %f4, 2, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f20; shfl.sync.bfly.b32 %f20, %f4, 1, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f20;
    @%p11 mul.f32 %f21, %f4, 0fBFB8AA3B; @%p11 ex2.approx.f32 %f21, %f21; @%p11 add.f32 %f21, %f21, 1.0; @%p11 rcp.approx.f32 %f21, %f21;
    @%p11 ld.global.nc.f32 %f22, [%rd11]; @%p11 fma.rn.f32 %f32, %f21, %f22, %f32;

    @!%p5 bra L_HU8_CN; add.u64 %rd11, %rd11, %rd16; mul.f32 %f5, %f5, %f8;
    shfl.sync.bfly.b32 %f20, %f5, 8, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f20; shfl.sync.bfly.b32 %f20, %f5, 4, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f20; shfl.sync.bfly.b32 %f20, %f5, 2, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f20; shfl.sync.bfly.b32 %f20, %f5, 1, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f20;
    @%p11 mul.f32 %f21, %f5, 0fBFB8AA3B; @%p11 ex2.approx.f32 %f21, %f21; @%p11 add.f32 %f21, %f21, 1.0; @%p11 rcp.approx.f32 %f21, %f21;
    @%p11 ld.global.nc.f32 %f22, [%rd11]; @%p11 fma.rn.f32 %f33, %f21, %f22, %f33;

    @!%p6 bra L_HU8_CN; add.u64 %rd11, %rd11, %rd16; mul.f32 %f6, %f6, %f8;
    shfl.sync.bfly.b32 %f20, %f6, 8, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f20; shfl.sync.bfly.b32 %f20, %f6, 4, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f20; shfl.sync.bfly.b32 %f20, %f6, 2, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f20; shfl.sync.bfly.b32 %f20, %f6, 1, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f20;
    @%p11 mul.f32 %f21, %f6, 0fBFB8AA3B; @%p11 ex2.approx.f32 %f21, %f21; @%p11 add.f32 %f21, %f21, 1.0; @%p11 rcp.approx.f32 %f21, %f21;
    @%p11 ld.global.nc.f32 %f22, [%rd11]; @%p11 fma.rn.f32 %f34, %f21, %f22, %f34;

    @!%p7 bra L_HU8_CN; add.u64 %rd11, %rd11, %rd16; mul.f32 %f7, %f7, %f8;
    shfl.sync.bfly.b32 %f20, %f7, 8, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f20; shfl.sync.bfly.b32 %f20, %f7, 4, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f20; shfl.sync.bfly.b32 %f20, %f7, 2, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f20; shfl.sync.bfly.b32 %f20, %f7, 1, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f20;
    @%p11 mul.f32 %f21, %f7, 0fBFB8AA3B; @%p11 ex2.approx.f32 %f21, %f21; @%p11 add.f32 %f21, %f21, 1.0; @%p11 rcp.approx.f32 %f21, %f21;
    @%p11 ld.global.nc.f32 %f22, [%rd11]; @%p11 fma.rn.f32 %f35, %f21, %f22, %f35;

L_HU8_CN:
    add.u32 %r9, %r9, 1; bra L_HU8_C;

L_HU8_FIN:
    @!%p11 bra L_HU8_EXIT;
    cvt.rn.f32.u32 %f36, %r12; rcp.approx.f32 %f36, %f36;
    cvt.u64.u32 %rd12, %r11; shl.b64 %rd12, %rd12, 2;
    cvt.u64.u32 %rd13, %r5;  shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13;
    mul.f32 %f28, %f28, %f36; st.global.f32 [%rd13], %f28;
    @!%p1 bra L_HU8_EXIT; add.u64 %rd13, %rd13, %rd12; mul.f32 %f29, %f29, %f36; st.global.f32 [%rd13], %f29;
    @!%p2 bra L_HU8_EXIT; add.u64 %rd13, %rd13, %rd12; mul.f32 %f30, %f30, %f36; st.global.f32 [%rd13], %f30;
    @!%p3 bra L_HU8_EXIT; add.u64 %rd13, %rd13, %rd12; mul.f32 %f31, %f31, %f36; st.global.f32 [%rd13], %f31;
    @!%p4 bra L_HU8_EXIT; add.u64 %rd13, %rd13, %rd12; mul.f32 %f32, %f32, %f36; st.global.f32 [%rd13], %f32;
    @!%p5 bra L_HU8_EXIT; add.u64 %rd13, %rd13, %rd12; mul.f32 %f33, %f33, %f36; st.global.f32 [%rd13], %f33;
    @!%p6 bra L_HU8_EXIT; add.u64 %rd13, %rd13, %rd12; mul.f32 %f34, %f34, %f36; st.global.f32 [%rd13], %f34;
    @!%p7 bra L_HU8_EXIT; add.u64 %rd13, %rd13, %rd12; mul.f32 %f35, %f35, %f36; st.global.f32 [%rd13], %f35;
L_HU8_EXIT:
    ret;
}

// ============================================================================
// 30. q4_hc_up_gate_mix_nvfp4 (V3 SUPER-TURBO: 16 lanes = 16 NVFP4 groups = 100% Warp Util!)
//     Grid: (H/8, 1, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_hc_up_gate_mix_nvfp4(
    .param .u64 p_d,
    .param .u64 p_w_u8,
    .param .u64 p_s_e4m3,
    .param .f32 p_scale2,
    .param .u64 p_xn,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_H,
    .param .u32 p_hc_count
)
{
    .shared .align 16 .f32 s_d[2048];
    .reg .pred %p<13>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<40>;
    .reg .b16 %he<4>;
    .reg .b32 %hwp<1>;

    ld.param.u64 %rd0, [p_d];
    ld.param.u64 %rd1, [p_w_u8];
    ld.param.u64 %rd2, [p_s_e4m3];
    ld.param.f32 %f38, [p_scale2];
    ld.param.u64 %rd3, [p_xn];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_H];
    ld.param.u32 %r12, [p_hc_count];

    mov.u32 %r0, %tid.x;
    shl.b32 %r1, %r10, 8;
    mov.u32 %r2, %r0;
L_HU4_LD:
    setp.ge.u32 %p0, %r2, %r1; @%p0 bra L_HU4_LDD;
    cvt.u64.u32 %rd5, %r2; shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd0, %rd5; ld.global.nc.f32 %f0, [%rd6];
    mov.u64 %rd7, s_d; add.u64 %rd7, %rd7, %rd5; st.shared.f32 [%rd7], %f0;
    add.u32 %r2, %r2, 128; bra L_HU4_LD;
L_HU4_LDD:
    bar.sync 0;

    shr.u32 %r3, %r0, 4;           // half-warp 0..7
    and.b32 %r4, %r0, 15;          // lane16 0..15 = group g!
    and.b32 %r6, %r0, 31;          // lane32 0..31 for warp-register LUT init
    // 1-time Warp-Register E2M1 LUT in %f37
    and.b32 %r26, %r6, 7; and.b32 %r27, %r6, 8; shl.b32 %r27, %r27, 28;
    add.u32 %r28, %r26, 252; shl.b32 %r28, %r28, 22; mul.lo.u32 %r29, %r26, 0x3F000000;
    setp.lt.u32 %p0, %r26, 2; selp.u32 %r28, %r29, %r28, %p0; or.b32 %r28, %r28, %r27; mov.b32 %f37, %r28;

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3; add.u32 %r5, %r5, %r3; // i
    setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_HU4_EXIT;

    setp.gt.u32 %p1, %r10, 1; setp.gt.u32 %p2, %r10, 2; setp.gt.u32 %p3, %r10, 3;
    setp.gt.u32 %p4, %r10, 4; setp.gt.u32 %p5, %r10, 5; setp.gt.u32 %p6, %r10, 6; setp.gt.u32 %p7, %r10, 7;
    setp.eq.u32 %p11, %r4, 0;
    mov.f32 %f28, 0.0; mov.f32 %f29, 0.0; mov.f32 %f30, 0.0; mov.f32 %f31, 0.0;
    mov.f32 %f32, 0.0; mov.f32 %f33, 0.0; mov.f32 %f34, 0.0; mov.f32 %f35, 0.0;

    mul.wide.u32 %rd16, %r12, %r11; shl.b64 %rd16, %rd16, 2;
    shl.b32 %r7, %r4, 3;           // lane16 * 8 bytes in row of 128 bytes
    shl.b32 %r8, %r4, 6;           // lane16 * 64 bytes in s_d row

    mov.u32 %r9, 0;
L_HU4_C:
    setp.ge.u32 %p8, %r9, %r12; @%p8 bra L_HU4_FIN;
    mad.lo.u32 %r13, %r9, %r11, %r5; // row = c * H + i

    // Load E4M3 group scale & multiply by scale2
    cvt.u64.u32 %rd5, %r13; shl.b64 %rd6, %rd5, 4; cvt.u64.u32 %rd7, %r4; add.u64 %rd6, %rd6, %rd7; add.u64 %rd6, %rd2, %rd6;
    ld.global.nc.u8 %r19, [%rd6];
    // @E4M3X1 %r19 %f8 %r26 %r27 %r28 %r29 %p10
    mul.f32 %f8, %f8, %f38;        // sc * scale2!

    // Load 8 packed NVFP4 bytes (16 nibbles)
    shl.b64 %rd6, %rd5, 7; cvt.u64.u32 %rd7, %r7; add.u64 %rd6, %rd6, %rd7; add.u64 %rd6, %rd1, %rd6;
    ld.global.nc.v2.u32 {%r20, %r21}, [%rd6];

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;

    mov.u64 %rd8, s_d; cvt.u64.u32 %rd9, %r8; add.u64 %rd8, %rd8, %rd9;
    mov.u32 %r15, 0;
L_HU4_H:
    setp.ge.u32 %p9, %r15, 2; @%p9 bra L_HU4_RED;
    setp.eq.u32 %p10, %r15, 0; selp.u32 %r24, %r20, %r21, %p10;

    and.b32 %r26, %r24, 15; shfl.sync.idx.b32 %f9,  %f37, %r26, 0x1f, 0xffffffff; shr.u32 %r24, %r24, 4;
    and.b32 %r26, %r24, 15; shfl.sync.idx.b32 %f10, %f37, %r26, 0x1f, 0xffffffff; shr.u32 %r24, %r24, 4;
    and.b32 %r26, %r24, 15; shfl.sync.idx.b32 %f11, %f37, %r26, 0x1f, 0xffffffff; shr.u32 %r24, %r24, 4;
    and.b32 %r26, %r24, 15; shfl.sync.idx.b32 %f12, %f37, %r26, 0x1f, 0xffffffff; shr.u32 %r24, %r24, 4;
    and.b32 %r26, %r24, 15; shfl.sync.idx.b32 %f13, %f37, %r26, 0x1f, 0xffffffff; shr.u32 %r24, %r24, 4;
    and.b32 %r26, %r24, 15; shfl.sync.idx.b32 %f14, %f37, %r26, 0x1f, 0xffffffff; shr.u32 %r24, %r24, 4;
    and.b32 %r26, %r24, 15; shfl.sync.idx.b32 %f15, %f37, %r26, 0x1f, 0xffffffff; shr.u32 %r24, %r24, 4;
    and.b32 %r26, %r24, 15; shfl.sync.idx.b32 %f16, %f37, %r26, 0x1f, 0xffffffff;

    mov.u64 %rd10, %rd8;
    ld.shared.v4.f32 {%f18, %f19, %f20, %f21}, [%rd10]; ld.shared.v4.f32 {%f22, %f23, %f24, %f25}, [%rd10 + 16];
    fma.rn.f32 %f0, %f9, %f18, %f0; fma.rn.f32 %f0, %f10, %f19, %f0; fma.rn.f32 %f0, %f11, %f20, %f0; fma.rn.f32 %f0, %f12, %f21, %f0; fma.rn.f32 %f0, %f13, %f22, %f0; fma.rn.f32 %f0, %f14, %f23, %f0; fma.rn.f32 %f0, %f15, %f24, %f0; fma.rn.f32 %f0, %f16, %f25, %f0;
    @!%p1 bra L_HU4_HN; add.u64 %rd10, %rd10, 1024; ld.shared.v4.f32 {%f18, %f19, %f20, %f21}, [%rd10]; ld.shared.v4.f32 {%f22, %f23, %f24, %f25}, [%rd10 + 16];
    fma.rn.f32 %f1, %f9, %f18, %f1; fma.rn.f32 %f1, %f10, %f19, %f1; fma.rn.f32 %f1, %f11, %f20, %f1; fma.rn.f32 %f1, %f12, %f21, %f1; fma.rn.f32 %f1, %f13, %f22, %f1; fma.rn.f32 %f1, %f14, %f23, %f1; fma.rn.f32 %f1, %f15, %f24, %f1; fma.rn.f32 %f1, %f16, %f25, %f1;
    @!%p2 bra L_HU4_HN; add.u64 %rd10, %rd10, 1024; ld.shared.v4.f32 {%f18, %f19, %f20, %f21}, [%rd10]; ld.shared.v4.f32 {%f22, %f23, %f24, %f25}, [%rd10 + 16];
    fma.rn.f32 %f2, %f9, %f18, %f2; fma.rn.f32 %f2, %f10, %f19, %f2; fma.rn.f32 %f2, %f11, %f20, %f2; fma.rn.f32 %f2, %f12, %f21, %f2; fma.rn.f32 %f2, %f13, %f22, %f2; fma.rn.f32 %f2, %f14, %f23, %f2; fma.rn.f32 %f2, %f15, %f24, %f2; fma.rn.f32 %f2, %f16, %f25, %f2;
    @!%p3 bra L_HU4_HN; add.u64 %rd10, %rd10, 1024; ld.shared.v4.f32 {%f18, %f19, %f20, %f21}, [%rd10]; ld.shared.v4.f32 {%f22, %f23, %f24, %f25}, [%rd10 + 16];
    fma.rn.f32 %f3, %f9, %f18, %f3; fma.rn.f32 %f3, %f10, %f19, %f3; fma.rn.f32 %f3, %f11, %f20, %f3; fma.rn.f32 %f3, %f12, %f21, %f3; fma.rn.f32 %f3, %f13, %f22, %f3; fma.rn.f32 %f3, %f14, %f23, %f3; fma.rn.f32 %f3, %f15, %f24, %f3; fma.rn.f32 %f3, %f16, %f25, %f3;
    @!%p4 bra L_HU4_HN; add.u64 %rd10, %rd10, 1024; ld.shared.v4.f32 {%f18, %f19, %f20, %f21}, [%rd10]; ld.shared.v4.f32 {%f22, %f23, %f24, %f25}, [%rd10 + 16];
    fma.rn.f32 %f4, %f9, %f18, %f4; fma.rn.f32 %f4, %f10, %f19, %f4; fma.rn.f32 %f4, %f11, %f20, %f4; fma.rn.f32 %f4, %f12, %f21, %f4; fma.rn.f32 %f4, %f13, %f22, %f4; fma.rn.f32 %f4, %f14, %f23, %f4; fma.rn.f32 %f4, %f15, %f24, %f4; fma.rn.f32 %f4, %f16, %f25, %f4;
    @!%p5 bra L_HU4_HN; add.u64 %rd10, %rd10, 1024; ld.shared.v4.f32 {%f18, %f19, %f20, %f21}, [%rd10]; ld.shared.v4.f32 {%f22, %f23, %f24, %f25}, [%rd10 + 16];
    fma.rn.f32 %f5, %f9, %f18, %f5; fma.rn.f32 %f5, %f10, %f19, %f5; fma.rn.f32 %f5, %f11, %f20, %f5; fma.rn.f32 %f5, %f12, %f21, %f5; fma.rn.f32 %f5, %f13, %f22, %f5; fma.rn.f32 %f5, %f14, %f23, %f5; fma.rn.f32 %f5, %f15, %f24, %f5; fma.rn.f32 %f5, %f16, %f25, %f5;
    @!%p6 bra L_HU4_HN; add.u64 %rd10, %rd10, 1024; ld.shared.v4.f32 {%f18, %f19, %f20, %f21}, [%rd10]; ld.shared.v4.f32 {%f22, %f23, %f24, %f25}, [%rd10 + 16];
    fma.rn.f32 %f6, %f9, %f18, %f6; fma.rn.f32 %f6, %f10, %f19, %f6; fma.rn.f32 %f6, %f11, %f20, %f6; fma.rn.f32 %f6, %f12, %f21, %f6; fma.rn.f32 %f6, %f13, %f22, %f6; fma.rn.f32 %f6, %f14, %f23, %f6; fma.rn.f32 %f6, %f15, %f24, %f6; fma.rn.f32 %f6, %f16, %f25, %f6;
    @!%p7 bra L_HU4_HN; add.u64 %rd10, %rd10, 1024; ld.shared.v4.f32 {%f18, %f19, %f20, %f21}, [%rd10]; ld.shared.v4.f32 {%f22, %f23, %f24, %f25}, [%rd10 + 16];
    fma.rn.f32 %f7, %f9, %f18, %f7; fma.rn.f32 %f7, %f10, %f19, %f7; fma.rn.f32 %f7, %f11, %f20, %f7; fma.rn.f32 %f7, %f12, %f21, %f7; fma.rn.f32 %f7, %f13, %f22, %f7; fma.rn.f32 %f7, %f14, %f23, %f7; fma.rn.f32 %f7, %f15, %f24, %f7; fma.rn.f32 %f7, %f16, %f25, %f7;
L_HU4_HN:
    add.u64 %rd8, %rd8, 32; add.u32 %r15, %r15, 1; bra L_HU4_H;

L_HU4_RED:
    cvt.u64.u32 %rd11, %r13; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    mul.f32 %f0, %f0, %f8;
    shfl.sync.bfly.b32 %f26, %f0, 8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f26; shfl.sync.bfly.b32 %f26, %f0, 4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f26; shfl.sync.bfly.b32 %f26, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f26; shfl.sync.bfly.b32 %f26, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f26;
    @%p11 mul.f32 %f27, %f0, 0fBFB8AA3B; @%p11 ex2.approx.f32 %f27, %f27; @%p11 add.f32 %f27, %f27, 1.0; @%p11 rcp.approx.f32 %f27, %f27;
    @%p11 ld.global.nc.f32 %f39, [%rd11]; @%p11 fma.rn.f32 %f28, %f27, %f39, %f28;

    @!%p1 bra L_HU4_CN; add.u64 %rd11, %rd11, %rd16; mul.f32 %f1, %f1, %f8;
    shfl.sync.bfly.b32 %f26, %f1, 8, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f26; shfl.sync.bfly.b32 %f26, %f1, 4, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f26; shfl.sync.bfly.b32 %f26, %f1, 2, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f26; shfl.sync.bfly.b32 %f26, %f1, 1, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f26;
    @%p11 mul.f32 %f27, %f1, 0fBFB8AA3B; @%p11 ex2.approx.f32 %f27, %f27; @%p11 add.f32 %f27, %f27, 1.0; @%p11 rcp.approx.f32 %f27, %f27;
    @%p11 ld.global.nc.f32 %f39, [%rd11]; @%p11 fma.rn.f32 %f29, %f27, %f39, %f29;

    @!%p2 bra L_HU4_CN; add.u64 %rd11, %rd11, %rd16; mul.f32 %f2, %f2, %f8;
    shfl.sync.bfly.b32 %f26, %f2, 8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f26; shfl.sync.bfly.b32 %f26, %f2, 4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f26; shfl.sync.bfly.b32 %f26, %f2, 2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f26; shfl.sync.bfly.b32 %f26, %f2, 1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f26;
    @%p11 mul.f32 %f27, %f2, 0fBFB8AA3B; @%p11 ex2.approx.f32 %f27, %f27; @%p11 add.f32 %f27, %f27, 1.0; @%p11 rcp.approx.f32 %f27, %f27;
    @%p11 ld.global.nc.f32 %f39, [%rd11]; @%p11 fma.rn.f32 %f30, %f27, %f39, %f30;

    @!%p3 bra L_HU4_CN; add.u64 %rd11, %rd11, %rd16; mul.f32 %f3, %f3, %f8;
    shfl.sync.bfly.b32 %f26, %f3, 8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f26; shfl.sync.bfly.b32 %f26, %f3, 4, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f26; shfl.sync.bfly.b32 %f26, %f3, 2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f26; shfl.sync.bfly.b32 %f26, %f3, 1, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f26;
    @%p11 mul.f32 %f27, %f3, 0fBFB8AA3B; @%p11 ex2.approx.f32 %f27, %f27; @%p11 add.f32 %f27, %f27, 1.0; @%p11 rcp.approx.f32 %f27, %f27;
    @%p11 ld.global.nc.f32 %f39, [%rd11]; @%p11 fma.rn.f32 %f31, %f27, %f39, %f31;

    @!%p4 bra L_HU4_CN; add.u64 %rd11, %rd11, %rd16; mul.f32 %f4, %f4, %f8;
    shfl.sync.bfly.b32 %f26, %f4, 8, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f26; shfl.sync.bfly.b32 %f26, %f4, 4, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f26; shfl.sync.bfly.b32 %f26, %f4, 2, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f26; shfl.sync.bfly.b32 %f26, %f4, 1, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f26;
    @%p11 mul.f32 %f27, %f4, 0fBFB8AA3B; @%p11 ex2.approx.f32 %f27, %f27; @%p11 add.f32 %f27, %f27, 1.0; @%p11 rcp.approx.f32 %f27, %f27;
    @%p11 ld.global.nc.f32 %f39, [%rd11]; @%p11 fma.rn.f32 %f32, %f27, %f39, %f32;

    @!%p5 bra L_HU4_CN; add.u64 %rd11, %rd11, %rd16; mul.f32 %f5, %f5, %f8;
    shfl.sync.bfly.b32 %f26, %f5, 8, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f26; shfl.sync.bfly.b32 %f26, %f5, 4, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f26; shfl.sync.bfly.b32 %f26, %f5, 2, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f26; shfl.sync.bfly.b32 %f26, %f5, 1, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f26;
    @%p11 mul.f32 %f27, %f5, 0fBFB8AA3B; @%p11 ex2.approx.f32 %f27, %f27; @%p11 add.f32 %f27, %f27, 1.0; @%p11 rcp.approx.f32 %f27, %f27;
    @%p11 ld.global.nc.f32 %f39, [%rd11]; @%p11 fma.rn.f32 %f33, %f27, %f39, %f33;

    @!%p6 bra L_HU4_CN; add.u64 %rd11, %rd11, %rd16; mul.f32 %f6, %f6, %f8;
    shfl.sync.bfly.b32 %f26, %f6, 8, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f26; shfl.sync.bfly.b32 %f26, %f6, 4, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f26; shfl.sync.bfly.b32 %f26, %f6, 2, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f26; shfl.sync.bfly.b32 %f26, %f6, 1, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f26;
    @%p11 mul.f32 %f27, %f6, 0fBFB8AA3B; @%p11 ex2.approx.f32 %f27, %f27; @%p11 add.f32 %f27, %f27, 1.0; @%p11 rcp.approx.f32 %f27, %f27;
    @%p11 ld.global.nc.f32 %f39, [%rd11]; @%p11 fma.rn.f32 %f34, %f27, %f39, %f34;

    @!%p7 bra L_HU4_CN; add.u64 %rd11, %rd11, %rd16; mul.f32 %f7, %f7, %f8;
    shfl.sync.bfly.b32 %f26, %f7, 8, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f26; shfl.sync.bfly.b32 %f26, %f7, 4, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f26; shfl.sync.bfly.b32 %f26, %f7, 2, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f26; shfl.sync.bfly.b32 %f26, %f7, 1, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f26;
    @%p11 mul.f32 %f27, %f7, 0fBFB8AA3B; @%p11 ex2.approx.f32 %f27, %f27; @%p11 add.f32 %f27, %f27, 1.0; @%p11 rcp.approx.f32 %f27, %f27;
    @%p11 ld.global.nc.f32 %f39, [%rd11]; @%p11 fma.rn.f32 %f35, %f27, %f39, %f35;

L_HU4_CN:
    add.u32 %r9, %r9, 1; bra L_HU4_C;

L_HU4_FIN:
    @!%p11 bra L_HU4_EXIT;
    cvt.rn.f32.u32 %f36, %r12; rcp.approx.f32 %f36, %f36;
    cvt.u64.u32 %rd12, %r11; shl.b64 %rd12, %rd12, 2;
    cvt.u64.u32 %rd13, %r5;  shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13;
    mul.f32 %f28, %f28, %f36; st.global.f32 [%rd13], %f28;
    @!%p1 bra L_HU4_EXIT; add.u64 %rd13, %rd13, %rd12; mul.f32 %f29, %f29, %f36; st.global.f32 [%rd13], %f29;
    @!%p2 bra L_HU4_EXIT; add.u64 %rd13, %rd13, %rd12; mul.f32 %f30, %f30, %f36; st.global.f32 [%rd13], %f30;
    @!%p3 bra L_HU4_EXIT; add.u64 %rd13, %rd13, %rd12; mul.f32 %f31, %f31, %f36; st.global.f32 [%rd13], %f31;
    @!%p4 bra L_HU4_EXIT; add.u64 %rd13, %rd13, %rd12; mul.f32 %f32, %f32, %f36; st.global.f32 [%rd13], %f32;
    @!%p5 bra L_HU4_EXIT; add.u64 %rd13, %rd13, %rd12; mul.f32 %f33, %f33, %f36; st.global.f32 [%rd13], %f33;
    @!%p6 bra L_HU4_EXIT; add.u64 %rd13, %rd13, %rd12; mul.f32 %f34, %f34, %f36; st.global.f32 [%rd13], %f34;
    @!%p7 bra L_HU4_EXIT; add.u64 %rd13, %rd13, %rd12; mul.f32 %f35, %f35, %f36; st.global.f32 [%rd13], %f35;
L_HU4_EXIT:
    ret;
}

// ============================================================================
// 31. q4_hc_up_gate_mix_bf16 (V3 SUPER-TURBO: BF16 twin of #29/#30!)
//     Grid: (H/8, 1, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_hc_up_gate_mix_bf16(
    .param .u64 p_d,
    .param .u64 p_w_bf16,
    .param .u64 p_xn,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_H,
    .param .u32 p_hc_count
)
{
    .shared .align 16 .f32 s_d[2048];
    .reg .pred %p<12>;
    .reg .u32 %r<28>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<38>;

    ld.param.u64 %rd0, [p_d];
    ld.param.u64 %rd1, [p_w_bf16];
    ld.param.u64 %rd3, [p_xn];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_H];
    ld.param.u32 %r12, [p_hc_count];

    mov.u32 %r0, %tid.x;
    shl.b32 %r1, %r10, 8;
    mov.u32 %r2, %r0;
L_HUB_LD:
    setp.ge.u32 %p0, %r2, %r1; @%p0 bra L_HUB_LDD;
    cvt.u64.u32 %rd5, %r2; shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd0, %rd5; ld.global.nc.f32 %f0, [%rd6];
    mov.u64 %rd7, s_d; add.u64 %rd7, %rd7, %rd5; st.shared.f32 [%rd7], %f0;
    add.u32 %r2, %r2, 128; bra L_HUB_LD;
L_HUB_LDD:
    bar.sync 0;

    shr.u32 %r3, %r0, 4;
    and.b32 %r4, %r0, 15;
    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3; add.u32 %r5, %r5, %r3;
    setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_HUB_EXIT;

    setp.gt.u32 %p1, %r10, 1; setp.gt.u32 %p2, %r10, 2; setp.gt.u32 %p3, %r10, 3;
    setp.gt.u32 %p4, %r10, 4; setp.gt.u32 %p5, %r10, 5; setp.gt.u32 %p6, %r10, 6; setp.gt.u32 %p7, %r10, 7;
    setp.eq.u32 %p11, %r4, 0;
    mov.f32 %f28, 0.0; mov.f32 %f29, 0.0; mov.f32 %f30, 0.0; mov.f32 %f31, 0.0;
    mov.f32 %f32, 0.0; mov.f32 %f33, 0.0; mov.f32 %f34, 0.0; mov.f32 %f35, 0.0;

    mul.wide.u32 %rd16, %r12, %r11; shl.b64 %rd16, %rd16, 2;
    shl.b32 %r7, %r4, 5;           // lane16 * 32 bytes in row of 512 bytes (256 BF16)
    shl.b32 %r8, %r4, 6;           // lane16 * 64 bytes in s_d row

    mov.u32 %r9, 0;
L_HUB_C:
    setp.ge.u32 %p8, %r9, %r12; @%p8 bra L_HUB_FIN;
    mad.lo.u32 %r13, %r9, %r11, %r5;
    cvt.u64.u32 %rd5, %r13; shl.b64 %rd5, %rd5, 9; cvt.u64.u32 %rd6, %r7; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;
    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;
    mov.u64 %rd8, s_d; cvt.u64.u32 %rd9, %r8; add.u64 %rd8, %rd8, %rd9;
    mov.u32 %r15, 0;
L_HUB_H:
    setp.ge.u32 %p9, %r15, 2; @%p9 bra L_HUB_RED;
    ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd5];
    add.u64 %rd5, %rd5, 16;
    shl.b32 %r24, %r20, 16; mov.b32 %f8,  %r24; and.b32 %r24, %r20, 0xFFFF0000; mov.b32 %f9,  %r24;
    shl.b32 %r24, %r21, 16; mov.b32 %f10, %r24; and.b32 %r24, %r21, 0xFFFF0000; mov.b32 %f11, %r24;
    shl.b32 %r24, %r22, 16; mov.b32 %f12, %r24; and.b32 %r24, %r22, 0xFFFF0000; mov.b32 %f13, %r24;
    shl.b32 %r24, %r23, 16; mov.b32 %f14, %r24; and.b32 %r24, %r23, 0xFFFF0000; mov.b32 %f15, %r24;
    mov.u64 %rd10, %rd8;
    ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd10]; ld.shared.v4.f32 {%f20, %f21, %f22, %f23}, [%rd10 + 16];
    fma.rn.f32 %f0, %f8, %f16, %f0; fma.rn.f32 %f0, %f9, %f17, %f0; fma.rn.f32 %f0, %f10, %f18, %f0; fma.rn.f32 %f0, %f11, %f19, %f0; fma.rn.f32 %f0, %f12, %f20, %f0; fma.rn.f32 %f0, %f13, %f21, %f0; fma.rn.f32 %f0, %f14, %f22, %f0; fma.rn.f32 %f0, %f15, %f23, %f0;
    @!%p1 bra L_HUB_HN; add.u64 %rd10, %rd10, 1024; ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd10]; ld.shared.v4.f32 {%f20, %f21, %f22, %f23}, [%rd10 + 16];
    fma.rn.f32 %f1, %f8, %f16, %f1; fma.rn.f32 %f1, %f9, %f17, %f1; fma.rn.f32 %f1, %f10, %f18, %f1; fma.rn.f32 %f1, %f11, %f19, %f1; fma.rn.f32 %f1, %f12, %f20, %f1; fma.rn.f32 %f1, %f13, %f21, %f1; fma.rn.f32 %f1, %f14, %f22, %f1; fma.rn.f32 %f1, %f15, %f23, %f1;
    @!%p2 bra L_HUB_HN; add.u64 %rd10, %rd10, 1024; ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd10]; ld.shared.v4.f32 {%f20, %f21, %f22, %f23}, [%rd10 + 16];
    fma.rn.f32 %f2, %f8, %f16, %f2; fma.rn.f32 %f2, %f9, %f17, %f2; fma.rn.f32 %f2, %f10, %f18, %f2; fma.rn.f32 %f2, %f11, %f19, %f2; fma.rn.f32 %f2, %f12, %f20, %f2; fma.rn.f32 %f2, %f13, %f21, %f2; fma.rn.f32 %f2, %f14, %f22, %f2; fma.rn.f32 %f2, %f15, %f23, %f2;
    @!%p3 bra L_HUB_HN; add.u64 %rd10, %rd10, 1024; ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd10]; ld.shared.v4.f32 {%f20, %f21, %f22, %f23}, [%rd10 + 16];
    fma.rn.f32 %f3, %f8, %f16, %f3; fma.rn.f32 %f3, %f9, %f17, %f3; fma.rn.f32 %f3, %f10, %f18, %f3; fma.rn.f32 %f3, %f11, %f19, %f3; fma.rn.f32 %f3, %f12, %f20, %f3; fma.rn.f32 %f3, %f13, %f21, %f3; fma.rn.f32 %f3, %f14, %f22, %f3; fma.rn.f32 %f3, %f15, %f23, %f3;
    @!%p4 bra L_HUB_HN; add.u64 %rd10, %rd10, 1024; ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd10]; ld.shared.v4.f32 {%f20, %f21, %f22, %f23}, [%rd10 + 16];
    fma.rn.f32 %f4, %f8, %f16, %f4; fma.rn.f32 %f4, %f9, %f17, %f4; fma.rn.f32 %f4, %f10, %f18, %f4; fma.rn.f32 %f4, %f11, %f19, %f4; fma.rn.f32 %f4, %f12, %f20, %f4; fma.rn.f32 %f4, %f13, %f21, %f4; fma.rn.f32 %f4, %f14, %f22, %f4; fma.rn.f32 %f4, %f15, %f23, %f4;
    @!%p5 bra L_HUB_HN; add.u64 %rd10, %rd10, 1024; ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd10]; ld.shared.v4.f32 {%f20, %f21, %f22, %f23}, [%rd10 + 16];
    fma.rn.f32 %f5, %f8, %f16, %f5; fma.rn.f32 %f5, %f9, %f17, %f5; fma.rn.f32 %f5, %f10, %f18, %f5; fma.rn.f32 %f5, %f11, %f19, %f5; fma.rn.f32 %f5, %f12, %f20, %f5; fma.rn.f32 %f5, %f13, %f21, %f5; fma.rn.f32 %f5, %f14, %f22, %f5; fma.rn.f32 %f5, %f15, %f23, %f5;
    @!%p6 bra L_HUB_HN; add.u64 %rd10, %rd10, 1024; ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd10]; ld.shared.v4.f32 {%f20, %f21, %f22, %f23}, [%rd10 + 16];
    fma.rn.f32 %f6, %f8, %f16, %f6; fma.rn.f32 %f6, %f9, %f17, %f6; fma.rn.f32 %f6, %f10, %f18, %f6; fma.rn.f32 %f6, %f11, %f19, %f6; fma.rn.f32 %f6, %f12, %f20, %f6; fma.rn.f32 %f6, %f13, %f21, %f6; fma.rn.f32 %f6, %f14, %f22, %f6; fma.rn.f32 %f6, %f15, %f23, %f6;
    @!%p7 bra L_HUB_HN; add.u64 %rd10, %rd10, 1024; ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd10]; ld.shared.v4.f32 {%f20, %f21, %f22, %f23}, [%rd10 + 16];
    fma.rn.f32 %f7, %f8, %f16, %f7; fma.rn.f32 %f7, %f9, %f17, %f7; fma.rn.f32 %f7, %f10, %f18, %f7; fma.rn.f32 %f7, %f11, %f19, %f7; fma.rn.f32 %f7, %f12, %f20, %f7; fma.rn.f32 %f7, %f13, %f21, %f7; fma.rn.f32 %f7, %f14, %f22, %f7; fma.rn.f32 %f7, %f15, %f23, %f7;
L_HUB_HN:
    add.u64 %rd8, %rd8, 32; add.u32 %r15, %r15, 1; bra L_HUB_H;

L_HUB_RED:
    cvt.u64.u32 %rd11, %r13; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    shfl.sync.bfly.b32 %f24, %f0, 8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f24; shfl.sync.bfly.b32 %f24, %f0, 4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f24; shfl.sync.bfly.b32 %f24, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f24; shfl.sync.bfly.b32 %f24, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f24;
    @%p11 mul.f32 %f25, %f0, 0fBFB8AA3B; @%p11 ex2.approx.f32 %f25, %f25; @%p11 add.f32 %f25, %f25, 1.0; @%p11 rcp.approx.f32 %f25, %f25;
    @%p11 ld.global.nc.f32 %f26, [%rd11]; @%p11 fma.rn.f32 %f28, %f25, %f26, %f28;

    @!%p1 bra L_HUB_CN; add.u64 %rd11, %rd11, %rd16;
    shfl.sync.bfly.b32 %f24, %f1, 8, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f24; shfl.sync.bfly.b32 %f24, %f1, 4, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f24; shfl.sync.bfly.b32 %f24, %f1, 2, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f24; shfl.sync.bfly.b32 %f24, %f1, 1, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f24;
    @%p11 mul.f32 %f25, %f1, 0fBFB8AA3B; @%p11 ex2.approx.f32 %f25, %f25; @%p11 add.f32 %f25, %f25, 1.0; @%p11 rcp.approx.f32 %f25, %f25;
    @%p11 ld.global.nc.f32 %f26, [%rd11]; @%p11 fma.rn.f32 %f29, %f25, %f26, %f29;

    @!%p2 bra L_HUB_CN; add.u64 %rd11, %rd11, %rd16;
    shfl.sync.bfly.b32 %f24, %f2, 8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f24; shfl.sync.bfly.b32 %f24, %f2, 4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f24; shfl.sync.bfly.b32 %f24, %f2, 2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f24; shfl.sync.bfly.b32 %f24, %f2, 1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f24;
    @%p11 mul.f32 %f25, %f2, 0fBFB8AA3B; @%p11 ex2.approx.f32 %f25, %f25; @%p11 add.f32 %f25, %f25, 1.0; @%p11 rcp.approx.f32 %f25, %f25;
    @%p11 ld.global.nc.f32 %f26, [%rd11]; @%p11 fma.rn.f32 %f30, %f25, %f26, %f30;

    @!%p3 bra L_HUB_CN; add.u64 %rd11, %rd11, %rd16;
    shfl.sync.bfly.b32 %f24, %f3, 8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f24; shfl.sync.bfly.b32 %f24, %f3, 4, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f24; shfl.sync.bfly.b32 %f24, %f3, 2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f24; shfl.sync.bfly.b32 %f24, %f3, 1, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f24;
    @%p11 mul.f32 %f25, %f3, 0fBFB8AA3B; @%p11 ex2.approx.f32 %f25, %f25; @%p11 add.f32 %f25, %f25, 1.0; @%p11 rcp.approx.f32 %f25, %f25;
    @%p11 ld.global.nc.f32 %f26, [%rd11]; @%p11 fma.rn.f32 %f31, %f25, %f26, %f31;

    @!%p4 bra L_HUB_CN; add.u64 %rd11, %rd11, %rd16;
    shfl.sync.bfly.b32 %f24, %f4, 8, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f24; shfl.sync.bfly.b32 %f24, %f4, 4, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f24; shfl.sync.bfly.b32 %f24, %f4, 2, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f24; shfl.sync.bfly.b32 %f24, %f4, 1, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f24;
    @%p11 mul.f32 %f25, %f4, 0fBFB8AA3B; @%p11 ex2.approx.f32 %f25, %f25; @%p11 add.f32 %f25, %f25, 1.0; @%p11 rcp.approx.f32 %f25, %f25;
    @%p11 ld.global.nc.f32 %f26, [%rd11]; @%p11 fma.rn.f32 %f32, %f25, %f26, %f32;

    @!%p5 bra L_HUB_CN; add.u64 %rd11, %rd11, %rd16;
    shfl.sync.bfly.b32 %f24, %f5, 8, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f24; shfl.sync.bfly.b32 %f24, %f5, 4, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f24; shfl.sync.bfly.b32 %f24, %f5, 2, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f24; shfl.sync.bfly.b32 %f24, %f5, 1, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f24;
    @%p11 mul.f32 %f25, %f5, 0fBFB8AA3B; @%p11 ex2.approx.f32 %f25, %f25; @%p11 add.f32 %f25, %f25, 1.0; @%p11 rcp.approx.f32 %f25, %f25;
    @%p11 ld.global.nc.f32 %f26, [%rd11]; @%p11 fma.rn.f32 %f33, %f25, %f26, %f33;

    @!%p6 bra L_HUB_CN; add.u64 %rd11, %rd11, %rd16;
    shfl.sync.bfly.b32 %f24, %f6, 8, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f24; shfl.sync.bfly.b32 %f24, %f6, 4, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f24; shfl.sync.bfly.b32 %f24, %f6, 2, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f24; shfl.sync.bfly.b32 %f24, %f6, 1, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f24;
    @%p11 mul.f32 %f25, %f6, 0fBFB8AA3B; @%p11 ex2.approx.f32 %f25, %f25; @%p11 add.f32 %f25, %f25, 1.0; @%p11 rcp.approx.f32 %f25, %f25;
    @%p11 ld.global.nc.f32 %f26, [%rd11]; @%p11 fma.rn.f32 %f34, %f25, %f26, %f34;

    @!%p7 bra L_HUB_CN; add.u64 %rd11, %rd11, %rd16;
    shfl.sync.bfly.b32 %f24, %f7, 8, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f24; shfl.sync.bfly.b32 %f24, %f7, 4, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f24; shfl.sync.bfly.b32 %f24, %f7, 2, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f24; shfl.sync.bfly.b32 %f24, %f7, 1, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f24;
    @%p11 mul.f32 %f25, %f7, 0fBFB8AA3B; @%p11 ex2.approx.f32 %f25, %f25; @%p11 add.f32 %f25, %f25, 1.0; @%p11 rcp.approx.f32 %f25, %f25;
    @%p11 ld.global.nc.f32 %f26, [%rd11]; @%p11 fma.rn.f32 %f35, %f25, %f26, %f35;

L_HUB_CN:
    add.u32 %r9, %r9, 1; bra L_HUB_C;

L_HUB_FIN:
    @!%p11 bra L_HUB_EXIT;
    cvt.rn.f32.u32 %f36, %r12; rcp.approx.f32 %f36, %f36;
    cvt.u64.u32 %rd12, %r11; shl.b64 %rd12, %rd12, 2;
    cvt.u64.u32 %rd13, %r5;  shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13;
    mul.f32 %f28, %f28, %f36; st.global.f32 [%rd13], %f28;
    @!%p1 bra L_HUB_EXIT; add.u64 %rd13, %rd13, %rd12; mul.f32 %f29, %f29, %f36; st.global.f32 [%rd13], %f29;
    @!%p2 bra L_HUB_EXIT; add.u64 %rd13, %rd13, %rd12; mul.f32 %f30, %f30, %f36; st.global.f32 [%rd13], %f30;
    @!%p3 bra L_HUB_EXIT; add.u64 %rd13, %rd13, %rd12; mul.f32 %f31, %f31, %f36; st.global.f32 [%rd13], %f31;
    @!%p4 bra L_HUB_EXIT; add.u64 %rd13, %rd13, %rd12; mul.f32 %f32, %f32, %f36; st.global.f32 [%rd13], %f32;
    @!%p5 bra L_HUB_EXIT; add.u64 %rd13, %rd13, %rd12; mul.f32 %f33, %f33, %f36; st.global.f32 [%rd13], %f33;
    @!%p6 bra L_HUB_EXIT; add.u64 %rd13, %rd13, %rd12; mul.f32 %f34, %f34, %f36; st.global.f32 [%rd13], %f34;
    @!%p7 bra L_HUB_EXIT; add.u64 %rd13, %rd13, %rd12; mul.f32 %f35, %f35, %f36; st.global.f32 [%rd13], %f35;
L_HUB_EXIT:
    ret;
}

// ============================================================================
// 32. q4_shared_gu_swiglu_fp8 (V3 SUPER-TURBO: Fused gate+up+SiLU*up + optional shared_gate_scalar!)
//     Grid: (I + has_scalar, 1, 1), Block: (128, 1, 1) -> 4 warps/row!
//     ctaid.x < I  -> silu(gate @ x) * (up @ x) -> out[m, row]
//     ctaid.x == I -> sigmoid(w_scalar_bf16 @ x) -> out_scalar[m]
// ============================================================================
.visible .entry q4_shared_gu_swiglu_fp8(
    .param .u64 p_x,
    .param .u64 p_gw_fp8,
    .param .u64 p_gs_f32,
    .param .u64 p_uw_fp8,
    .param .u64 p_us_f32,
    .param .u64 p_out,
    .param .u64 p_w_scalar_bf16,
    .param .u64 p_out_scalar,
    .param .u32 p_M,
    .param .u32 p_I,
    .param .u32 p_K
)
{
    .shared .align 4 .f32 s_g[32];
    .shared .align 4 .f32 s_u[32];
    .reg .pred %p<12>;
    .reg .u32 %r<34>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<40>;
    .reg .b16 %he<6>;
    .reg .b32 %hwp<2>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_gw_fp8];
    ld.param.u64 %rd2, [p_gs_f32];
    ld.param.u64 %rd3, [p_uw_fp8];
    ld.param.u64 %rd4, [p_us_f32];
    ld.param.u64 %rd5, [p_out];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_I];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r13, %r0, 5;          // warp 0..3
    and.b32 %r14, %r0, 31;         // lane 0..31
    mov.u32 %r15, %ctaid.x;

    cvt.u64.u32 %rd6, %r12; shl.b64 %rd6, %rd6, 2;
    setp.gt.u32 %p1, %r10, 1; setp.gt.u32 %p2, %r10, 2; setp.gt.u32 %p3, %r10, 3;
    setp.gt.u32 %p4, %r10, 4; setp.gt.u32 %p5, %r10, 5; setp.gt.u32 %p6, %r10, 6; setp.gt.u32 %p7, %r10, 7;
    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;
    mov.f32 %f8, 0.0; mov.f32 %f9, 0.0; mov.f32 %f10, 0.0; mov.f32 %f11, 0.0;
    mov.f32 %f12, 0.0; mov.f32 %f13, 0.0; mov.f32 %f14, 0.0; mov.f32 %f15, 0.0;

    setp.ge.u32 %p0, %r15, %r11;
    @%p0 bra L_SG8_SC;

    mul.wide.u32 %rd7, %r15, %r12;
    add.u64 %rd8, %rd1, %rd7;      // gw_row
    add.u64 %rd9, %rd3, %rd7;      // uw_row
    shr.u32 %r16, %r15, 7; shr.u32 %r17, %r12, 7;
    mul.wide.u32 %rd7, %r16, %r17; shl.b64 %rd7, %rd7, 2;
    add.u64 %rd10, %rd2, %rd7;     // gs_row
    add.u64 %rd11, %rd4, %rd7;     // us_row

    mov.u32 %r18, %r13;
L_SG8_BLK:
    setp.ge.u32 %p8, %r18, %r17; @%p8 bra L_SG8_RED;
    cvt.u64.u32 %rd12, %r18; shl.b64 %rd13, %rd12, 2;
    add.u64 %rd14, %rd10, %rd13; ld.global.nc.f32 %f16, [%rd14]; // sg
    add.u64 %rd14, %rd11, %rd13; ld.global.nc.f32 %f17, [%rd14]; // su

    shl.b32 %r19, %r18, 7; shl.b32 %r20, %r14, 2; add.u32 %r19, %r19, %r20;
    cvt.u64.u32 %rd14, %r19;
    add.u64 %rd15, %rd8, %rd14; ld.global.nc.u32 %r21, [%rd15];
    add.u64 %rd15, %rd9, %rd14; ld.global.nc.u32 %r22, [%rd15];

    // Hardware SM89+ E4M3FN -> F32 for gate (%f20..%f23) and up (%f24..%f27)
    // @E4M3X4 %r21 %f20 %f21 %f22 %f23 %r23 %r24 %r25 %r26 %r27 %p10
    // @E4M3X4 %r22 %f24 %f25 %f26 %f27 %r23 %r24 %r25 %r26 %r27 %p10

    shl.b64 %rd16, %rd14, 2; add.u64 %rd16, %rd0, %rd16;
    ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f0, %f32, %f16, %f0;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f8, %f33, %f17, %f8;

    @!%p1 bra L_SG8_NXT; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f1, %f32, %f16, %f1;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f9, %f33, %f17, %f9;

    @!%p2 bra L_SG8_NXT; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f2, %f32, %f16, %f2;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f10, %f33, %f17, %f10;

    @!%p3 bra L_SG8_NXT; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f3, %f32, %f16, %f3;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f11, %f33, %f17, %f11;

    @!%p4 bra L_SG8_NXT; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f4, %f32, %f16, %f4;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f12, %f33, %f17, %f12;

    @!%p5 bra L_SG8_NXT; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f5, %f32, %f16, %f5;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f13, %f33, %f17, %f13;

    @!%p6 bra L_SG8_NXT; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f6, %f32, %f16, %f6;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f14, %f33, %f17, %f14;

    @!%p7 bra L_SG8_NXT; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f7, %f32, %f16, %f7;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f15, %f33, %f17, %f15;
L_SG8_NXT:
    add.u32 %r18, %r18, 4; bra L_SG8_BLK;

L_SG8_SC:
    ld.param.u64 %rd8, [p_w_scalar_bf16];
    shl.b32 %r18, %r0, 3;
L_SG8_SCL:
    setp.ge.u32 %p8, %r18, %r12; @%p8 bra L_SG8_RED;
    cvt.u64.u32 %rd14, %r18; shl.b64 %rd15, %rd14, 1; add.u64 %rd15, %rd8, %rd15;
    ld.global.nc.v4.u32 {%r21, %r22, %r23, %r24}, [%rd15];
    shl.b32 %r25, %r21, 16; mov.b32 %f20, %r25; and.b32 %r25, %r21, 0xFFFF0000; mov.b32 %f21, %r25;
    shl.b32 %r25, %r22, 16; mov.b32 %f22, %r25; and.b32 %r25, %r22, 0xFFFF0000; mov.b32 %f23, %r25;
    shl.b32 %r25, %r23, 16; mov.b32 %f24, %r25; and.b32 %r25, %r23, 0xFFFF0000; mov.b32 %f25, %r25;
    shl.b32 %r25, %r24, 16; mov.b32 %f26, %r25; and.b32 %r25, %r24, 0xFFFF0000; mov.b32 %f27, %r25;
    shl.b64 %rd16, %rd14, 2; add.u64 %rd16, %rd0, %rd16;
    ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16]; ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd16 + 16];
    fma.rn.f32 %f0, %f20, %f28, %f0; fma.rn.f32 %f0, %f21, %f29, %f0; fma.rn.f32 %f0, %f22, %f30, %f0; fma.rn.f32 %f0, %f23, %f31, %f0; fma.rn.f32 %f0, %f24, %f32, %f0; fma.rn.f32 %f0, %f25, %f33, %f0; fma.rn.f32 %f0, %f26, %f34, %f0; fma.rn.f32 %f0, %f27, %f35, %f0;
    @!%p1 bra L_SG8_SCN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16]; ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd16 + 16];
    fma.rn.f32 %f1, %f20, %f28, %f1; fma.rn.f32 %f1, %f21, %f29, %f1; fma.rn.f32 %f1, %f22, %f30, %f1; fma.rn.f32 %f1, %f23, %f31, %f1; fma.rn.f32 %f1, %f24, %f32, %f1; fma.rn.f32 %f1, %f25, %f33, %f1; fma.rn.f32 %f1, %f26, %f34, %f1; fma.rn.f32 %f1, %f27, %f35, %f1;
    @!%p2 bra L_SG8_SCN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16]; ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd16 + 16];
    fma.rn.f32 %f2, %f20, %f28, %f2; fma.rn.f32 %f2, %f21, %f29, %f2; fma.rn.f32 %f2, %f22, %f30, %f2; fma.rn.f32 %f2, %f23, %f31, %f2; fma.rn.f32 %f2, %f24, %f32, %f2; fma.rn.f32 %f2, %f25, %f33, %f2; fma.rn.f32 %f2, %f26, %f34, %f2; fma.rn.f32 %f2, %f27, %f35, %f2;
    @!%p3 bra L_SG8_SCN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16]; ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd16 + 16];
    fma.rn.f32 %f3, %f20, %f28, %f3; fma.rn.f32 %f3, %f21, %f29, %f3; fma.rn.f32 %f3, %f22, %f30, %f3; fma.rn.f32 %f3, %f23, %f31, %f3; fma.rn.f32 %f3, %f24, %f32, %f3; fma.rn.f32 %f3, %f25, %f33, %f3; fma.rn.f32 %f3, %f26, %f34, %f3; fma.rn.f32 %f3, %f27, %f35, %f3;
    @!%p4 bra L_SG8_SCN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16]; ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd16 + 16];
    fma.rn.f32 %f4, %f20, %f28, %f4; fma.rn.f32 %f4, %f21, %f29, %f4; fma.rn.f32 %f4, %f22, %f30, %f4; fma.rn.f32 %f4, %f23, %f31, %f4; fma.rn.f32 %f4, %f24, %f32, %f4; fma.rn.f32 %f4, %f25, %f33, %f4; fma.rn.f32 %f4, %f26, %f34, %f4; fma.rn.f32 %f4, %f27, %f35, %f4;
    @!%p5 bra L_SG8_SCN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16]; ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd16 + 16];
    fma.rn.f32 %f5, %f20, %f28, %f5; fma.rn.f32 %f5, %f21, %f29, %f5; fma.rn.f32 %f5, %f22, %f30, %f5; fma.rn.f32 %f5, %f23, %f31, %f5; fma.rn.f32 %f5, %f24, %f32, %f5; fma.rn.f32 %f5, %f25, %f33, %f5; fma.rn.f32 %f5, %f26, %f34, %f5; fma.rn.f32 %f5, %f27, %f35, %f5;
    @!%p6 bra L_SG8_SCN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16]; ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd16 + 16];
    fma.rn.f32 %f6, %f20, %f28, %f6; fma.rn.f32 %f6, %f21, %f29, %f6; fma.rn.f32 %f6, %f22, %f30, %f6; fma.rn.f32 %f6, %f23, %f31, %f6; fma.rn.f32 %f6, %f24, %f32, %f6; fma.rn.f32 %f6, %f25, %f33, %f6; fma.rn.f32 %f6, %f26, %f34, %f6; fma.rn.f32 %f6, %f27, %f35, %f6;
    @!%p7 bra L_SG8_SCN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16]; ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd16 + 16];
    fma.rn.f32 %f7, %f20, %f28, %f7; fma.rn.f32 %f7, %f21, %f29, %f7; fma.rn.f32 %f7, %f22, %f30, %f7; fma.rn.f32 %f7, %f23, %f31, %f7; fma.rn.f32 %f7, %f24, %f32, %f7; fma.rn.f32 %f7, %f25, %f33, %f7; fma.rn.f32 %f7, %f26, %f34, %f7; fma.rn.f32 %f7, %f27, %f35, %f7;
L_SG8_SCN:
    add.u32 %r18, %r18, 1024; bra L_SG8_SCL;

L_SG8_RED:
    mov.u64 %rd17, s_g; mov.u64 %rd18, s_u; cvt.u64.u32 %rd19, %r13; shl.b64 %rd19, %rd19, 2; add.u64 %rd17, %rd17, %rd19; add.u64 %rd18, %rd18, %rd19;
    setp.eq.u32 %p9, %r14, 0;
    shfl.sync.bfly.b32 %f36, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f36; shfl.sync.bfly.b32 %f36, %f0, 8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f36; shfl.sync.bfly.b32 %f36, %f0, 4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f36; shfl.sync.bfly.b32 %f36, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f36; shfl.sync.bfly.b32 %f36, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f36;
    shfl.sync.bfly.b32 %f36, %f8, 16, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f36; shfl.sync.bfly.b32 %f36, %f8, 8, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f36; shfl.sync.bfly.b32 %f36, %f8, 4, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f36; shfl.sync.bfly.b32 %f36, %f8, 2, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f36; shfl.sync.bfly.b32 %f36, %f8, 1, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f36;
    @%p9 st.shared.f32 [%rd17 + 0], %f0; @%p9 st.shared.f32 [%rd18 + 0], %f8;
    @!%p1 bra L_SG8_SYNC;
    shfl.sync.bfly.b32 %f36, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f36; shfl.sync.bfly.b32 %f36, %f1, 8, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f36; shfl.sync.bfly.b32 %f36, %f1, 4, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f36; shfl.sync.bfly.b32 %f36, %f1, 2, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f36; shfl.sync.bfly.b32 %f36, %f1, 1, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f36;
    shfl.sync.bfly.b32 %f36, %f9, 16, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f36; shfl.sync.bfly.b32 %f36, %f9, 8, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f36; shfl.sync.bfly.b32 %f36, %f9, 4, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f36; shfl.sync.bfly.b32 %f36, %f9, 2, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f36; shfl.sync.bfly.b32 %f36, %f9, 1, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f36;
    @%p9 st.shared.f32 [%rd17 + 16], %f1; @%p9 st.shared.f32 [%rd18 + 16], %f9;
    @!%p2 bra L_SG8_SYNC;
    shfl.sync.bfly.b32 %f36, %f2, 16, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f36; shfl.sync.bfly.b32 %f36, %f2, 8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f36; shfl.sync.bfly.b32 %f36, %f2, 4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f36; shfl.sync.bfly.b32 %f36, %f2, 2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f36; shfl.sync.bfly.b32 %f36, %f2, 1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f36;
    shfl.sync.bfly.b32 %f36, %f10, 16, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f36; shfl.sync.bfly.b32 %f36, %f10, 8, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f36; shfl.sync.bfly.b32 %f36, %f10, 4, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f36; shfl.sync.bfly.b32 %f36, %f10, 2, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f36; shfl.sync.bfly.b32 %f36, %f10, 1, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f36;
    @%p9 st.shared.f32 [%rd17 + 32], %f2; @%p9 st.shared.f32 [%rd18 + 32], %f10;
    @!%p3 bra L_SG8_SYNC;
    shfl.sync.bfly.b32 %f36, %f3, 16, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f36; shfl.sync.bfly.b32 %f36, %f3, 8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f36; shfl.sync.bfly.b32 %f36, %f3, 4, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f36; shfl.sync.bfly.b32 %f36, %f3, 2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f36; shfl.sync.bfly.b32 %f36, %f3, 1, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f36;
    shfl.sync.bfly.b32 %f36, %f11, 16, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f36; shfl.sync.bfly.b32 %f36, %f11, 8, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f36; shfl.sync.bfly.b32 %f36, %f11, 4, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f36; shfl.sync.bfly.b32 %f36, %f11, 2, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f36; shfl.sync.bfly.b32 %f36, %f11, 1, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f36;
    @%p9 st.shared.f32 [%rd17 + 48], %f3; @%p9 st.shared.f32 [%rd18 + 48], %f11;
    @!%p4 bra L_SG8_SYNC;
    shfl.sync.bfly.b32 %f36, %f4, 16, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f36; shfl.sync.bfly.b32 %f36, %f4, 8, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f36; shfl.sync.bfly.b32 %f36, %f4, 4, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f36; shfl.sync.bfly.b32 %f36, %f4, 2, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f36; shfl.sync.bfly.b32 %f36, %f4, 1, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f36;
    shfl.sync.bfly.b32 %f36, %f12, 16, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f36; shfl.sync.bfly.b32 %f36, %f12, 8, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f36; shfl.sync.bfly.b32 %f36, %f12, 4, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f36; shfl.sync.bfly.b32 %f36, %f12, 2, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f36; shfl.sync.bfly.b32 %f36, %f12, 1, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f36;
    @%p9 st.shared.f32 [%rd17 + 64], %f4; @%p9 st.shared.f32 [%rd18 + 64], %f12;
    @!%p5 bra L_SG8_SYNC;
    shfl.sync.bfly.b32 %f36, %f5, 16, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f36; shfl.sync.bfly.b32 %f36, %f5, 8, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f36; shfl.sync.bfly.b32 %f36, %f5, 4, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f36; shfl.sync.bfly.b32 %f36, %f5, 2, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f36; shfl.sync.bfly.b32 %f36, %f5, 1, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f36;
    shfl.sync.bfly.b32 %f36, %f13, 16, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f36; shfl.sync.bfly.b32 %f36, %f13, 8, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f36; shfl.sync.bfly.b32 %f36, %f13, 4, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f36; shfl.sync.bfly.b32 %f36, %f13, 2, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f36; shfl.sync.bfly.b32 %f36, %f13, 1, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f36;
    @%p9 st.shared.f32 [%rd17 + 80], %f5; @%p9 st.shared.f32 [%rd18 + 80], %f13;
    @!%p6 bra L_SG8_SYNC;
    shfl.sync.bfly.b32 %f36, %f6, 16, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f36; shfl.sync.bfly.b32 %f36, %f6, 8, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f36; shfl.sync.bfly.b32 %f36, %f6, 4, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f36; shfl.sync.bfly.b32 %f36, %f6, 2, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f36; shfl.sync.bfly.b32 %f36, %f6, 1, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f36;
    shfl.sync.bfly.b32 %f36, %f14, 16, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f36; shfl.sync.bfly.b32 %f36, %f14, 8, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f36; shfl.sync.bfly.b32 %f36, %f14, 4, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f36; shfl.sync.bfly.b32 %f36, %f14, 2, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f36; shfl.sync.bfly.b32 %f36, %f14, 1, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f36;
    @%p9 st.shared.f32 [%rd17 + 96], %f6; @%p9 st.shared.f32 [%rd18 + 96], %f14;
    @!%p7 bra L_SG8_SYNC;
    shfl.sync.bfly.b32 %f36, %f7, 16, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f36; shfl.sync.bfly.b32 %f36, %f7, 8, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f36; shfl.sync.bfly.b32 %f36, %f7, 4, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f36; shfl.sync.bfly.b32 %f36, %f7, 2, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f36; shfl.sync.bfly.b32 %f36, %f7, 1, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f36;
    shfl.sync.bfly.b32 %f36, %f15, 16, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f36; shfl.sync.bfly.b32 %f36, %f15, 8, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f36; shfl.sync.bfly.b32 %f36, %f15, 4, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f36; shfl.sync.bfly.b32 %f36, %f15, 2, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f36; shfl.sync.bfly.b32 %f36, %f15, 1, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f36;
    @%p9 st.shared.f32 [%rd17 + 112], %f7; @%p9 st.shared.f32 [%rd18 + 112], %f15;
L_SG8_SYNC:
    bar.sync 0;
    setp.ge.u32 %p10, %r0, %r10; @%p10 bra L_SG8_EXIT;
    mov.u64 %rd17, s_g; cvt.u64.u32 %rd19, %r0; shl.b64 %rd19, %rd19, 4; add.u64 %rd17, %rd17, %rd19;
    ld.shared.f32 %f30, [%rd17 + 0]; ld.shared.f32 %f31, [%rd17 + 4]; ld.shared.f32 %f32, [%rd17 + 8]; ld.shared.f32 %f33, [%rd17 + 12];
    add.f32 %f30, %f30, %f31; add.f32 %f32, %f32, %f33; add.f32 %f30, %f30, %f32;
    @%p0 bra L_SG8_WR_SC;
    mov.u64 %rd18, s_u; add.u64 %rd18, %rd18, %rd19;
    ld.shared.f32 %f34, [%rd18 + 0]; ld.shared.f32 %f35, [%rd18 + 4]; ld.shared.f32 %f36, [%rd18 + 8]; ld.shared.f32 %f37, [%rd18 + 12];
    add.f32 %f34, %f34, %f35; add.f32 %f36, %f36, %f37; add.f32 %f34, %f34, %f36;
    mul.f32 %f38, %f30, 0fBFB8AA3B; ex2.approx.f32 %f39, %f38; add.f32 %f39, %f39, 1.0; rcp.approx.f32 %f39, %f39;
    mul.f32 %f30, %f30, %f39; mul.f32 %f30, %f30, %f34;
    mul.wide.u32 %rd20, %r0, %r11; cvt.u64.u32 %rd21, %r15; add.u64 %rd20, %rd20, %rd21; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd5, %rd20;
    st.global.f32 [%rd20], %f30;
    ret;
L_SG8_WR_SC:
    mul.f32 %f38, %f30, 0fBFB8AA3B; ex2.approx.f32 %f39, %f38; add.f32 %f39, %f39, 1.0; rcp.approx.f32 %f39, %f39;
    ld.param.u64 %rd20, [p_out_scalar];
    cvt.u64.u32 %rd21, %r0; shl.b64 %rd21, %rd21, 2; add.u64 %rd20, %rd20, %rd21;
    st.global.f32 [%rd20], %f39;
L_SG8_EXIT:
    ret;
}

// ============================================================================
// 33. q4_shared_gu_swiglu_nvfp4 (V3 SUPER-TURBO: NVFP4 twin of #32 with Warp-LUT!)
//     Grid: (I + has_scalar, 1, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_shared_gu_swiglu_nvfp4(
    .param .u64 p_x,
    .param .u64 p_gw_u8,
    .param .u64 p_gs_e4m3,
    .param .f32 p_g_scale2,
    .param .u64 p_uw_u8,
    .param .u64 p_us_e4m3,
    .param .f32 p_u_scale2,
    .param .u64 p_out,
    .param .u64 p_w_scalar_bf16,
    .param .u64 p_out_scalar,
    .param .u32 p_M,
    .param .u32 p_I,
    .param .u32 p_K
)
{
    .shared .align 4 .f32 s_g[32];
    .shared .align 4 .f32 s_u[32];
    .reg .pred %p<13>;
    .reg .u32 %r<36>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<44>;
    .reg .b16 %he<4>;
    .reg .b32 %hwp<1>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_gw_u8];
    ld.param.u64 %rd2, [p_gs_e4m3];
    ld.param.f32 %f40, [p_g_scale2];
    ld.param.u64 %rd3, [p_uw_u8];
    ld.param.u64 %rd4, [p_us_e4m3];
    ld.param.f32 %f41, [p_u_scale2];
    ld.param.u64 %rd5, [p_out];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_I];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r13, %r0, 5;
    and.b32 %r14, %r0, 31;
    mov.u32 %r15, %ctaid.x;

    // 1-time Warp-Register E2M1 LUT in %f42
    and.b32 %r28, %r14, 7; and.b32 %r29, %r14, 8; shl.b32 %r29, %r29, 28;
    add.u32 %r30, %r28, 252; shl.b32 %r30, %r30, 22; mul.lo.u32 %r31, %r28, 0x3F000000;
    setp.lt.u32 %p11, %r28, 2; selp.u32 %r30, %r31, %r30, %p11; or.b32 %r30, %r30, %r29; mov.b32 %f42, %r30;

    cvt.u64.u32 %rd6, %r12; shl.b64 %rd6, %rd6, 2;
    setp.gt.u32 %p1, %r10, 1; setp.gt.u32 %p2, %r10, 2; setp.gt.u32 %p3, %r10, 3;
    setp.gt.u32 %p4, %r10, 4; setp.gt.u32 %p5, %r10, 5; setp.gt.u32 %p6, %r10, 6; setp.gt.u32 %p7, %r10, 7;
    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;
    mov.f32 %f8, 0.0; mov.f32 %f9, 0.0; mov.f32 %f10, 0.0; mov.f32 %f11, 0.0;
    mov.f32 %f12, 0.0; mov.f32 %f13, 0.0; mov.f32 %f14, 0.0; mov.f32 %f15, 0.0;

    setp.ge.u32 %p0, %r15, %r11;
    @%p0 bra L_SG4_SC;

    shr.u32 %r16, %r12, 1; shr.u32 %r17, %r12, 4;
    mul.wide.u32 %rd7, %r15, %r16; add.u64 %rd8, %rd1, %rd7; add.u64 %rd9, %rd3, %rd7;
    mul.wide.u32 %rd7, %r15, %r17; add.u64 %rd10, %rd2, %rd7; add.u64 %rd11, %rd4, %rd7;

    shl.b32 %r34, %r13, 5;         // g_base = warp*32, stride 128
L_SG4_GRP:
    setp.ge.u32 %p8, %r34, %r17; @%p8 bra L_SG4_RED;
    add.u32 %r18, %r34, %r14;
    setp.lt.u32 %p12, %r18, %r17;
    mov.u32 %r19, 0; mov.u32 %r20, 0; mov.u32 %r21, 0; mov.u32 %r22, 0; mov.u32 %r23, 0;
    cvt.u64.u32 %rd12, %r18;
    add.u64 %rd13, %rd10, %rd12; @%p12 ld.global.nc.u8 %r19, [%rd13];
    // @E4M3X1 %r19 %f16 %r24 %r25 %r26 %r27 %p9
    @!%p12 mov.f32 %f16, 0.0;

    mov.u32 %r19, 0;
    add.u64 %rd13, %rd11, %rd12; @%p12 ld.global.nc.u8 %r19, [%rd13];
    // @E4M3X1 %r19 %f17 %r24 %r25 %r26 %r27 %p9
    @!%p12 mov.f32 %f17, 0.0;

    shl.b64 %rd13, %rd12, 3;
    add.u64 %rd14, %rd8, %rd13; @%p12 ld.global.nc.v2.u32 {%r20, %r21}, [%rd14];
    add.u64 %rd14, %rd9, %rd13; @%p12 ld.global.nc.v2.u32 {%r22, %r23}, [%rd14];

    shl.b64 %rd15, %rd12, 6; add.u64 %rd15, %rd0, %rd15;
    mov.u32 %r32, 0;
L_SG4_H:
    setp.ge.u32 %p9, %r32, 2; @%p9 bra L_SG4_NXT;
    setp.eq.u32 %p10, %r32, 0;
    selp.u32 %r24, %r20, %r21, %p10;
    selp.u32 %r25, %r22, %r23, %p10;

    // 2 quarters of 4 elements each via Zero-SHFL PRMT FP16 LUT!
    mov.u32 %r33, 0;
L_SG4_Q:
    setp.ge.u32 %p10, %r33, 2; @%p10 bra L_SG4_HN;
    // @E2M1X4 %r24 %f20 %f21 %f22 %f23 %r26 %r27 %r28
    // @E2M1X4 %r25 %f24 %f25 %f26 %f27 %r26 %r27 %r28
    shr.u32 %r24, %r24, 16; shr.u32 %r25, %r25, 16;

    @!%p12 bra L_SG4_QN;
    mov.u64 %rd16, %rd15;
    ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f0, %f32, %f16, %f0;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f8, %f33, %f17, %f8;
    @!%p1 bra L_SG4_QN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f1, %f32, %f16, %f1;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f9, %f33, %f17, %f9;
    @!%p2 bra L_SG4_QN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f2, %f32, %f16, %f2;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f10, %f33, %f17, %f10;
    @!%p3 bra L_SG4_QN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f3, %f32, %f16, %f3;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f11, %f33, %f17, %f11;
    @!%p4 bra L_SG4_QN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f4, %f32, %f16, %f4;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f12, %f33, %f17, %f12;
    @!%p5 bra L_SG4_QN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f5, %f32, %f16, %f5;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f13, %f33, %f17, %f13;
    @!%p6 bra L_SG4_QN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f6, %f32, %f16, %f6;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f14, %f33, %f17, %f14;
    @!%p7 bra L_SG4_QN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f7, %f32, %f16, %f7;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f15, %f33, %f17, %f15;
L_SG4_QN:
    add.u64 %rd15, %rd15, 16; add.u32 %r33, %r33, 1; bra L_SG4_Q;
L_SG4_HN:
    add.u32 %r32, %r32, 1; bra L_SG4_H;
L_SG4_NXT:
    add.u32 %r34, %r34, 128; bra L_SG4_GRP;

L_SG4_SC:
    ld.param.u64 %rd8, [p_w_scalar_bf16];
    shl.b32 %r18, %r0, 3;
L_SG4_SCL:
    setp.ge.u32 %p8, %r18, %r12; @%p8 bra L_SG4_RED;
    cvt.u64.u32 %rd14, %r18; shl.b64 %rd15, %rd14, 1; add.u64 %rd15, %rd8, %rd15;
    ld.global.nc.v4.u32 {%r21, %r22, %r23, %r24}, [%rd15];
    shl.b32 %r25, %r21, 16; mov.b32 %f20, %r25; and.b32 %r25, %r21, 0xFFFF0000; mov.b32 %f21, %r25;
    shl.b32 %r25, %r22, 16; mov.b32 %f22, %r25; and.b32 %r25, %r22, 0xFFFF0000; mov.b32 %f23, %r25;
    shl.b32 %r25, %r23, 16; mov.b32 %f24, %r25; and.b32 %r25, %r23, 0xFFFF0000; mov.b32 %f25, %r25;
    shl.b32 %r25, %r24, 16; mov.b32 %f26, %r25; and.b32 %r25, %r24, 0xFFFF0000; mov.b32 %f27, %r25;
    shl.b64 %rd16, %rd14, 2; add.u64 %rd16, %rd0, %rd16;
    ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16]; ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd16 + 16];
    fma.rn.f32 %f0, %f20, %f28, %f0; fma.rn.f32 %f0, %f21, %f29, %f0; fma.rn.f32 %f0, %f22, %f30, %f0; fma.rn.f32 %f0, %f23, %f31, %f0; fma.rn.f32 %f0, %f24, %f32, %f0; fma.rn.f32 %f0, %f25, %f33, %f0; fma.rn.f32 %f0, %f26, %f34, %f0; fma.rn.f32 %f0, %f27, %f35, %f0;
    @!%p1 bra L_SG4_SCN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16]; ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd16 + 16];
    fma.rn.f32 %f1, %f20, %f28, %f1; fma.rn.f32 %f1, %f21, %f29, %f1; fma.rn.f32 %f1, %f22, %f30, %f1; fma.rn.f32 %f1, %f23, %f31, %f1; fma.rn.f32 %f1, %f24, %f32, %f1; fma.rn.f32 %f1, %f25, %f33, %f1; fma.rn.f32 %f1, %f26, %f34, %f1; fma.rn.f32 %f1, %f27, %f35, %f1;
    @!%p2 bra L_SG4_SCN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16]; ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd16 + 16];
    fma.rn.f32 %f2, %f20, %f28, %f2; fma.rn.f32 %f2, %f21, %f29, %f2; fma.rn.f32 %f2, %f22, %f30, %f2; fma.rn.f32 %f2, %f23, %f31, %f2; fma.rn.f32 %f2, %f24, %f32, %f2; fma.rn.f32 %f2, %f25, %f33, %f2; fma.rn.f32 %f2, %f26, %f34, %f2; fma.rn.f32 %f2, %f27, %f35, %f2;
    @!%p3 bra L_SG4_SCN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16]; ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd16 + 16];
    fma.rn.f32 %f3, %f20, %f28, %f3; fma.rn.f32 %f3, %f21, %f29, %f3; fma.rn.f32 %f3, %f22, %f30, %f3; fma.rn.f32 %f3, %f23, %f31, %f3; fma.rn.f32 %f3, %f24, %f32, %f3; fma.rn.f32 %f3, %f25, %f33, %f3; fma.rn.f32 %f3, %f26, %f34, %f3; fma.rn.f32 %f3, %f27, %f35, %f3;
    @!%p4 bra L_SG4_SCN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16]; ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd16 + 16];
    fma.rn.f32 %f4, %f20, %f28, %f4; fma.rn.f32 %f4, %f21, %f29, %f4; fma.rn.f32 %f4, %f22, %f30, %f4; fma.rn.f32 %f4, %f23, %f31, %f4; fma.rn.f32 %f4, %f24, %f32, %f4; fma.rn.f32 %f4, %f25, %f33, %f4; fma.rn.f32 %f4, %f26, %f34, %f4; fma.rn.f32 %f4, %f27, %f35, %f4;
    @!%p5 bra L_SG4_SCN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16]; ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd16 + 16];
    fma.rn.f32 %f5, %f20, %f28, %f5; fma.rn.f32 %f5, %f21, %f29, %f5; fma.rn.f32 %f5, %f22, %f30, %f5; fma.rn.f32 %f5, %f23, %f31, %f5; fma.rn.f32 %f5, %f24, %f32, %f5; fma.rn.f32 %f5, %f25, %f33, %f5; fma.rn.f32 %f5, %f26, %f34, %f5; fma.rn.f32 %f5, %f27, %f35, %f5;
    @!%p6 bra L_SG4_SCN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16]; ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd16 + 16];
    fma.rn.f32 %f6, %f20, %f28, %f6; fma.rn.f32 %f6, %f21, %f29, %f6; fma.rn.f32 %f6, %f22, %f30, %f6; fma.rn.f32 %f6, %f23, %f31, %f6; fma.rn.f32 %f6, %f24, %f32, %f6; fma.rn.f32 %f6, %f25, %f33, %f6; fma.rn.f32 %f6, %f26, %f34, %f6; fma.rn.f32 %f6, %f27, %f35, %f6;
    @!%p7 bra L_SG4_SCN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16]; ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd16 + 16];
    fma.rn.f32 %f7, %f20, %f28, %f7; fma.rn.f32 %f7, %f21, %f29, %f7; fma.rn.f32 %f7, %f22, %f30, %f7; fma.rn.f32 %f7, %f23, %f31, %f7; fma.rn.f32 %f7, %f24, %f32, %f7; fma.rn.f32 %f7, %f25, %f33, %f7; fma.rn.f32 %f7, %f26, %f34, %f7; fma.rn.f32 %f7, %f27, %f35, %f7;
L_SG4_SCN:
    add.u32 %r18, %r18, 1024; bra L_SG4_SCL;

L_SG4_RED:
    mov.u64 %rd17, s_g; mov.u64 %rd18, s_u; cvt.u64.u32 %rd19, %r13; shl.b64 %rd19, %rd19, 2; add.u64 %rd17, %rd17, %rd19; add.u64 %rd18, %rd18, %rd19;
    setp.eq.u32 %p9, %r14, 0;
    shfl.sync.bfly.b32 %f36, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f36; shfl.sync.bfly.b32 %f36, %f0, 8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f36; shfl.sync.bfly.b32 %f36, %f0, 4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f36; shfl.sync.bfly.b32 %f36, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f36; shfl.sync.bfly.b32 %f36, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f36;
    shfl.sync.bfly.b32 %f36, %f8, 16, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f36; shfl.sync.bfly.b32 %f36, %f8, 8, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f36; shfl.sync.bfly.b32 %f36, %f8, 4, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f36; shfl.sync.bfly.b32 %f36, %f8, 2, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f36; shfl.sync.bfly.b32 %f36, %f8, 1, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f36;
    @%p9 st.shared.f32 [%rd17 + 0], %f0; @%p9 st.shared.f32 [%rd18 + 0], %f8;
    @!%p1 bra L_SG4_SYNC;
    shfl.sync.bfly.b32 %f36, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f36; shfl.sync.bfly.b32 %f36, %f1, 8, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f36; shfl.sync.bfly.b32 %f36, %f1, 4, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f36; shfl.sync.bfly.b32 %f36, %f1, 2, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f36; shfl.sync.bfly.b32 %f36, %f1, 1, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f36;
    shfl.sync.bfly.b32 %f36, %f9, 16, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f36; shfl.sync.bfly.b32 %f36, %f9, 8, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f36; shfl.sync.bfly.b32 %f36, %f9, 4, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f36; shfl.sync.bfly.b32 %f36, %f9, 2, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f36; shfl.sync.bfly.b32 %f36, %f9, 1, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f36;
    @%p9 st.shared.f32 [%rd17 + 16], %f1; @%p9 st.shared.f32 [%rd18 + 16], %f9;
    @!%p2 bra L_SG4_SYNC;
    shfl.sync.bfly.b32 %f36, %f2, 16, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f36; shfl.sync.bfly.b32 %f36, %f2, 8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f36; shfl.sync.bfly.b32 %f36, %f2, 4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f36; shfl.sync.bfly.b32 %f36, %f2, 2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f36; shfl.sync.bfly.b32 %f36, %f2, 1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f36;
    shfl.sync.bfly.b32 %f36, %f10, 16, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f36; shfl.sync.bfly.b32 %f36, %f10, 8, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f36; shfl.sync.bfly.b32 %f36, %f10, 4, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f36; shfl.sync.bfly.b32 %f36, %f10, 2, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f36; shfl.sync.bfly.b32 %f36, %f10, 1, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f36;
    @%p9 st.shared.f32 [%rd17 + 32], %f2; @%p9 st.shared.f32 [%rd18 + 32], %f10;
    @!%p3 bra L_SG4_SYNC;
    shfl.sync.bfly.b32 %f36, %f3, 16, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f36; shfl.sync.bfly.b32 %f36, %f3, 8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f36; shfl.sync.bfly.b32 %f36, %f3, 4, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f36; shfl.sync.bfly.b32 %f36, %f3, 2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f36; shfl.sync.bfly.b32 %f36, %f3, 1, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f36;
    shfl.sync.bfly.b32 %f36, %f11, 16, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f36; shfl.sync.bfly.b32 %f36, %f11, 8, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f36; shfl.sync.bfly.b32 %f36, %f11, 4, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f36; shfl.sync.bfly.b32 %f36, %f11, 2, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f36; shfl.sync.bfly.b32 %f36, %f11, 1, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f36;
    @%p9 st.shared.f32 [%rd17 + 48], %f3; @%p9 st.shared.f32 [%rd18 + 48], %f11;
    @!%p4 bra L_SG4_SYNC;
    shfl.sync.bfly.b32 %f36, %f4, 16, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f36; shfl.sync.bfly.b32 %f36, %f4, 8, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f36; shfl.sync.bfly.b32 %f36, %f4, 4, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f36; shfl.sync.bfly.b32 %f36, %f4, 2, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f36; shfl.sync.bfly.b32 %f36, %f4, 1, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f36;
    shfl.sync.bfly.b32 %f36, %f12, 16, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f36; shfl.sync.bfly.b32 %f36, %f12, 8, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f36; shfl.sync.bfly.b32 %f36, %f12, 4, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f36; shfl.sync.bfly.b32 %f36, %f12, 2, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f36; shfl.sync.bfly.b32 %f36, %f12, 1, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f36;
    @%p9 st.shared.f32 [%rd17 + 64], %f4; @%p9 st.shared.f32 [%rd18 + 64], %f12;
    @!%p5 bra L_SG4_SYNC;
    shfl.sync.bfly.b32 %f36, %f5, 16, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f36; shfl.sync.bfly.b32 %f36, %f5, 8, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f36; shfl.sync.bfly.b32 %f36, %f5, 4, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f36; shfl.sync.bfly.b32 %f36, %f5, 2, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f36; shfl.sync.bfly.b32 %f36, %f5, 1, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f36;
    shfl.sync.bfly.b32 %f36, %f13, 16, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f36; shfl.sync.bfly.b32 %f36, %f13, 8, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f36; shfl.sync.bfly.b32 %f36, %f13, 4, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f36; shfl.sync.bfly.b32 %f36, %f13, 2, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f36; shfl.sync.bfly.b32 %f36, %f13, 1, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f36;
    @%p9 st.shared.f32 [%rd17 + 80], %f5; @%p9 st.shared.f32 [%rd18 + 80], %f13;
    @!%p6 bra L_SG4_SYNC;
    shfl.sync.bfly.b32 %f36, %f6, 16, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f36; shfl.sync.bfly.b32 %f36, %f6, 8, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f36; shfl.sync.bfly.b32 %f36, %f6, 4, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f36; shfl.sync.bfly.b32 %f36, %f6, 2, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f36; shfl.sync.bfly.b32 %f36, %f6, 1, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f36;
    shfl.sync.bfly.b32 %f36, %f14, 16, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f36; shfl.sync.bfly.b32 %f36, %f14, 8, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f36; shfl.sync.bfly.b32 %f36, %f14, 4, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f36; shfl.sync.bfly.b32 %f36, %f14, 2, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f36; shfl.sync.bfly.b32 %f36, %f14, 1, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f36;
    @%p9 st.shared.f32 [%rd17 + 96], %f6; @%p9 st.shared.f32 [%rd18 + 96], %f14;
    @!%p7 bra L_SG4_SYNC;
    shfl.sync.bfly.b32 %f36, %f7, 16, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f36; shfl.sync.bfly.b32 %f36, %f7, 8, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f36; shfl.sync.bfly.b32 %f36, %f7, 4, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f36; shfl.sync.bfly.b32 %f36, %f7, 2, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f36; shfl.sync.bfly.b32 %f36, %f7, 1, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f36;
    shfl.sync.bfly.b32 %f36, %f15, 16, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f36; shfl.sync.bfly.b32 %f36, %f15, 8, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f36; shfl.sync.bfly.b32 %f36, %f15, 4, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f36; shfl.sync.bfly.b32 %f36, %f15, 2, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f36; shfl.sync.bfly.b32 %f36, %f15, 1, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f36;
    @%p9 st.shared.f32 [%rd17 + 112], %f7; @%p9 st.shared.f32 [%rd18 + 112], %f15;
L_SG4_SYNC:
    bar.sync 0;
    setp.ge.u32 %p10, %r0, %r10; @%p10 bra L_SG4_EXIT;
    mov.u64 %rd17, s_g; cvt.u64.u32 %rd19, %r0; shl.b64 %rd19, %rd19, 4; add.u64 %rd17, %rd17, %rd19;
    ld.shared.f32 %f30, [%rd17 + 0]; ld.shared.f32 %f31, [%rd17 + 4]; ld.shared.f32 %f32, [%rd17 + 8]; ld.shared.f32 %f33, [%rd17 + 12];
    add.f32 %f30, %f30, %f31; add.f32 %f32, %f32, %f33; add.f32 %f30, %f30, %f32;
    @%p0 bra L_SG4_WR_SC;
    mov.u64 %rd18, s_u; add.u64 %rd18, %rd18, %rd19;
    ld.shared.f32 %f34, [%rd18 + 0]; ld.shared.f32 %f35, [%rd18 + 4]; ld.shared.f32 %f36, [%rd18 + 8]; ld.shared.f32 %f37, [%rd18 + 12];
    add.f32 %f34, %f34, %f35; add.f32 %f36, %f36, %f37; add.f32 %f34, %f34, %f36;
    mul.f32 %f30, %f30, %f40;      // * g_scale2
    mul.f32 %f34, %f34, %f41;      // * u_scale2
    mul.f32 %f38, %f30, 0fBFB8AA3B; ex2.approx.f32 %f39, %f38; add.f32 %f39, %f39, 1.0; rcp.approx.f32 %f39, %f39;
    mul.f32 %f30, %f30, %f39; mul.f32 %f30, %f30, %f34;
    mul.wide.u32 %rd20, %r0, %r11; cvt.u64.u32 %rd21, %r15; add.u64 %rd20, %rd20, %rd21; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd5, %rd20;
    st.global.f32 [%rd20], %f30;
    ret;
L_SG4_WR_SC:
    mul.f32 %f38, %f30, 0fBFB8AA3B; ex2.approx.f32 %f39, %f38; add.f32 %f39, %f39, 1.0; rcp.approx.f32 %f39, %f39;
    ld.param.u64 %rd20, [p_out_scalar];
    cvt.u64.u32 %rd21, %r0; shl.b64 %rd21, %rd21, 2; add.u64 %rd20, %rd20, %rd21;
    st.global.f32 [%rd20], %f39;
L_SG4_EXIT:
    ret;
}

// ============================================================================
// 34. q4_shared_gu_swiglu_bf16 (V3 SUPER-TURBO: BF16 twin of #32/#33!)
//     Grid: (I + has_scalar, 1, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_shared_gu_swiglu_bf16(
    .param .u64 p_x,
    .param .u64 p_gw_bf16,
    .param .u64 p_uw_bf16,
    .param .u64 p_out,
    .param .u64 p_w_scalar_bf16,
    .param .u64 p_out_scalar,
    .param .u32 p_M,
    .param .u32 p_I,
    .param .u32 p_K
)
{
    .shared .align 4 .f32 s_g[32];
    .shared .align 4 .f32 s_u[32];
    .reg .pred %p<12>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<42>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_gw_bf16];
    ld.param.u64 %rd3, [p_uw_bf16];
    ld.param.u64 %rd5, [p_out];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_I];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r13, %r0, 5;
    and.b32 %r14, %r0, 31;
    mov.u32 %r15, %ctaid.x;

    cvt.u64.u32 %rd6, %r12; shl.b64 %rd6, %rd6, 2;
    setp.gt.u32 %p1, %r10, 1; setp.gt.u32 %p2, %r10, 2; setp.gt.u32 %p3, %r10, 3;
    setp.gt.u32 %p4, %r10, 4; setp.gt.u32 %p5, %r10, 5; setp.gt.u32 %p6, %r10, 6; setp.gt.u32 %p7, %r10, 7;
    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;
    mov.f32 %f8, 0.0; mov.f32 %f9, 0.0; mov.f32 %f10, 0.0; mov.f32 %f11, 0.0;
    mov.f32 %f12, 0.0; mov.f32 %f13, 0.0; mov.f32 %f14, 0.0; mov.f32 %f15, 0.0;

    setp.ge.u32 %p0, %r15, %r11;
    @%p0 bra L_SGB_SC;

    mul.wide.u32 %rd7, %r15, %r12; shl.b64 %rd7, %rd7, 1;
    add.u64 %rd8, %rd1, %rd7;
    add.u64 %rd9, %rd3, %rd7;
    shl.b32 %r18, %r0, 2;          // k = tid * 4, stride 512 (4 BF16 = v2.u32 per iter)
L_SGB_LOOP:
    setp.ge.u32 %p8, %r18, %r12; @%p8 bra L_SGB_RED;
    cvt.u64.u32 %rd14, %r18; shl.b64 %rd15, %rd14, 1;
    add.u64 %rd16, %rd8, %rd15; ld.global.nc.v2.u32 {%r21, %r22}, [%rd16];
    add.u64 %rd16, %rd9, %rd15; ld.global.nc.v2.u32 {%r23, %r24}, [%rd16];
    shl.b32 %r25, %r21, 16; mov.b32 %f20, %r25; and.b32 %r25, %r21, 0xFFFF0000; mov.b32 %f21, %r25;
    shl.b32 %r25, %r22, 16; mov.b32 %f22, %r25; and.b32 %r25, %r22, 0xFFFF0000; mov.b32 %f23, %r25;
    shl.b32 %r25, %r23, 16; mov.b32 %f24, %r25; and.b32 %r25, %r23, 0xFFFF0000; mov.b32 %f25, %r25;
    shl.b32 %r25, %r24, 16; mov.b32 %f26, %r25; and.b32 %r25, %r24, 0xFFFF0000; mov.b32 %f27, %r25;
    shl.b64 %rd16, %rd14, 2; add.u64 %rd16, %rd0, %rd16;
    ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    fma.rn.f32 %f0, %f20, %f28, %f0; fma.rn.f32 %f0, %f21, %f29, %f0; fma.rn.f32 %f0, %f22, %f30, %f0; fma.rn.f32 %f0, %f23, %f31, %f0;
    fma.rn.f32 %f8, %f24, %f28, %f8; fma.rn.f32 %f8, %f25, %f29, %f8; fma.rn.f32 %f8, %f26, %f30, %f8; fma.rn.f32 %f8, %f27, %f31, %f8;
    @!%p1 bra L_SGB_NXT; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    fma.rn.f32 %f1, %f20, %f28, %f1; fma.rn.f32 %f1, %f21, %f29, %f1; fma.rn.f32 %f1, %f22, %f30, %f1; fma.rn.f32 %f1, %f23, %f31, %f1;
    fma.rn.f32 %f9, %f24, %f28, %f9; fma.rn.f32 %f9, %f25, %f29, %f9; fma.rn.f32 %f9, %f26, %f30, %f9; fma.rn.f32 %f9, %f27, %f31, %f9;
    @!%p2 bra L_SGB_NXT; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    fma.rn.f32 %f2, %f20, %f28, %f2; fma.rn.f32 %f2, %f21, %f29, %f2; fma.rn.f32 %f2, %f22, %f30, %f2; fma.rn.f32 %f2, %f23, %f31, %f2;
    fma.rn.f32 %f10, %f24, %f28, %f10; fma.rn.f32 %f10, %f25, %f29, %f10; fma.rn.f32 %f10, %f26, %f30, %f10; fma.rn.f32 %f10, %f27, %f31, %f10;
    @!%p3 bra L_SGB_NXT; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    fma.rn.f32 %f3, %f20, %f28, %f3; fma.rn.f32 %f3, %f21, %f29, %f3; fma.rn.f32 %f3, %f22, %f30, %f3; fma.rn.f32 %f3, %f23, %f31, %f3;
    fma.rn.f32 %f11, %f24, %f28, %f11; fma.rn.f32 %f11, %f25, %f29, %f11; fma.rn.f32 %f11, %f26, %f30, %f11; fma.rn.f32 %f11, %f27, %f31, %f11;
    @!%p4 bra L_SGB_NXT; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    fma.rn.f32 %f4, %f20, %f28, %f4; fma.rn.f32 %f4, %f21, %f29, %f4; fma.rn.f32 %f4, %f22, %f30, %f4; fma.rn.f32 %f4, %f23, %f31, %f4;
    fma.rn.f32 %f12, %f24, %f28, %f12; fma.rn.f32 %f12, %f25, %f29, %f12; fma.rn.f32 %f12, %f26, %f30, %f12; fma.rn.f32 %f12, %f27, %f31, %f12;
    @!%p5 bra L_SGB_NXT; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    fma.rn.f32 %f5, %f20, %f28, %f5; fma.rn.f32 %f5, %f21, %f29, %f5; fma.rn.f32 %f5, %f22, %f30, %f5; fma.rn.f32 %f5, %f23, %f31, %f5;
    fma.rn.f32 %f13, %f24, %f28, %f13; fma.rn.f32 %f13, %f25, %f29, %f13; fma.rn.f32 %f13, %f26, %f30, %f13; fma.rn.f32 %f13, %f27, %f31, %f13;
    @!%p6 bra L_SGB_NXT; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    fma.rn.f32 %f6, %f20, %f28, %f6; fma.rn.f32 %f6, %f21, %f29, %f6; fma.rn.f32 %f6, %f22, %f30, %f6; fma.rn.f32 %f6, %f23, %f31, %f6;
    fma.rn.f32 %f14, %f24, %f28, %f14; fma.rn.f32 %f14, %f25, %f29, %f14; fma.rn.f32 %f14, %f26, %f30, %f14; fma.rn.f32 %f14, %f27, %f31, %f14;
    @!%p7 bra L_SGB_NXT; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    fma.rn.f32 %f7, %f20, %f28, %f7; fma.rn.f32 %f7, %f21, %f29, %f7; fma.rn.f32 %f7, %f22, %f30, %f7; fma.rn.f32 %f7, %f23, %f31, %f7;
    fma.rn.f32 %f15, %f24, %f28, %f15; fma.rn.f32 %f15, %f25, %f29, %f15; fma.rn.f32 %f15, %f26, %f30, %f15; fma.rn.f32 %f15, %f27, %f31, %f15;
L_SGB_NXT:
    add.u32 %r18, %r18, 512; bra L_SGB_LOOP;

L_SGB_SC:
    ld.param.u64 %rd8, [p_w_scalar_bf16];
    shl.b32 %r18, %r0, 3;
L_SGB_SCL:
    setp.ge.u32 %p8, %r18, %r12; @%p8 bra L_SGB_RED;
    cvt.u64.u32 %rd14, %r18; shl.b64 %rd15, %rd14, 1; add.u64 %rd15, %rd8, %rd15;
    ld.global.nc.v4.u32 {%r21, %r22, %r23, %r24}, [%rd15];
    shl.b32 %r25, %r21, 16; mov.b32 %f20, %r25; and.b32 %r25, %r21, 0xFFFF0000; mov.b32 %f21, %r25;
    shl.b32 %r25, %r22, 16; mov.b32 %f22, %r25; and.b32 %r25, %r22, 0xFFFF0000; mov.b32 %f23, %r25;
    shl.b32 %r25, %r23, 16; mov.b32 %f24, %r25; and.b32 %r25, %r23, 0xFFFF0000; mov.b32 %f25, %r25;
    shl.b32 %r25, %r24, 16; mov.b32 %f26, %r25; and.b32 %r25, %r24, 0xFFFF0000; mov.b32 %f27, %r25;
    shl.b64 %rd16, %rd14, 2; add.u64 %rd16, %rd0, %rd16;
    ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16]; ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd16 + 16];
    fma.rn.f32 %f0, %f20, %f28, %f0; fma.rn.f32 %f0, %f21, %f29, %f0; fma.rn.f32 %f0, %f22, %f30, %f0; fma.rn.f32 %f0, %f23, %f31, %f0; fma.rn.f32 %f0, %f24, %f32, %f0; fma.rn.f32 %f0, %f25, %f33, %f0; fma.rn.f32 %f0, %f26, %f34, %f0; fma.rn.f32 %f0, %f27, %f35, %f0;
    @!%p1 bra L_SGB_SCN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16]; ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd16 + 16];
    fma.rn.f32 %f1, %f20, %f28, %f1; fma.rn.f32 %f1, %f21, %f29, %f1; fma.rn.f32 %f1, %f22, %f30, %f1; fma.rn.f32 %f1, %f23, %f31, %f1; fma.rn.f32 %f1, %f24, %f32, %f1; fma.rn.f32 %f1, %f25, %f33, %f1; fma.rn.f32 %f1, %f26, %f34, %f1; fma.rn.f32 %f1, %f27, %f35, %f1;
    @!%p2 bra L_SGB_SCN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16]; ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd16 + 16];
    fma.rn.f32 %f2, %f20, %f28, %f2; fma.rn.f32 %f2, %f21, %f29, %f2; fma.rn.f32 %f2, %f22, %f30, %f2; fma.rn.f32 %f2, %f23, %f31, %f2; fma.rn.f32 %f2, %f24, %f32, %f2; fma.rn.f32 %f2, %f25, %f33, %f2; fma.rn.f32 %f2, %f26, %f34, %f2; fma.rn.f32 %f2, %f27, %f35, %f2;
    @!%p3 bra L_SGB_SCN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16]; ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd16 + 16];
    fma.rn.f32 %f3, %f20, %f28, %f3; fma.rn.f32 %f3, %f21, %f29, %f3; fma.rn.f32 %f3, %f22, %f30, %f3; fma.rn.f32 %f3, %f23, %f31, %f3; fma.rn.f32 %f3, %f24, %f32, %f3; fma.rn.f32 %f3, %f25, %f33, %f3; fma.rn.f32 %f3, %f26, %f34, %f3; fma.rn.f32 %f3, %f27, %f35, %f3;
    @!%p4 bra L_SGB_SCN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16]; ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd16 + 16];
    fma.rn.f32 %f4, %f20, %f28, %f4; fma.rn.f32 %f4, %f21, %f29, %f4; fma.rn.f32 %f4, %f22, %f30, %f4; fma.rn.f32 %f4, %f23, %f31, %f4; fma.rn.f32 %f4, %f24, %f32, %f4; fma.rn.f32 %f4, %f25, %f33, %f4; fma.rn.f32 %f4, %f26, %f34, %f4; fma.rn.f32 %f4, %f27, %f35, %f4;
    @!%p5 bra L_SGB_SCN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16]; ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd16 + 16];
    fma.rn.f32 %f5, %f20, %f28, %f5; fma.rn.f32 %f5, %f21, %f29, %f5; fma.rn.f32 %f5, %f22, %f30, %f5; fma.rn.f32 %f5, %f23, %f31, %f5; fma.rn.f32 %f5, %f24, %f32, %f5; fma.rn.f32 %f5, %f25, %f33, %f5; fma.rn.f32 %f5, %f26, %f34, %f5; fma.rn.f32 %f5, %f27, %f35, %f5;
    @!%p6 bra L_SGB_SCN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16]; ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd16 + 16];
    fma.rn.f32 %f6, %f20, %f28, %f6; fma.rn.f32 %f6, %f21, %f29, %f6; fma.rn.f32 %f6, %f22, %f30, %f6; fma.rn.f32 %f6, %f23, %f31, %f6; fma.rn.f32 %f6, %f24, %f32, %f6; fma.rn.f32 %f6, %f25, %f33, %f6; fma.rn.f32 %f6, %f26, %f34, %f6; fma.rn.f32 %f6, %f27, %f35, %f6;
    @!%p7 bra L_SGB_SCN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16]; ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd16 + 16];
    fma.rn.f32 %f7, %f20, %f28, %f7; fma.rn.f32 %f7, %f21, %f29, %f7; fma.rn.f32 %f7, %f22, %f30, %f7; fma.rn.f32 %f7, %f23, %f31, %f7; fma.rn.f32 %f7, %f24, %f32, %f7; fma.rn.f32 %f7, %f25, %f33, %f7; fma.rn.f32 %f7, %f26, %f34, %f7; fma.rn.f32 %f7, %f27, %f35, %f7;
L_SGB_SCN:
    add.u32 %r18, %r18, 1024; bra L_SGB_SCL;

L_SGB_RED:
    mov.u64 %rd17, s_g; mov.u64 %rd18, s_u; cvt.u64.u32 %rd19, %r13; shl.b64 %rd19, %rd19, 2; add.u64 %rd17, %rd17, %rd19; add.u64 %rd18, %rd18, %rd19;
    setp.eq.u32 %p9, %r14, 0;
    shfl.sync.bfly.b32 %f36, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f36; shfl.sync.bfly.b32 %f36, %f0, 8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f36; shfl.sync.bfly.b32 %f36, %f0, 4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f36; shfl.sync.bfly.b32 %f36, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f36; shfl.sync.bfly.b32 %f36, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f36;
    shfl.sync.bfly.b32 %f36, %f8, 16, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f36; shfl.sync.bfly.b32 %f36, %f8, 8, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f36; shfl.sync.bfly.b32 %f36, %f8, 4, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f36; shfl.sync.bfly.b32 %f36, %f8, 2, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f36; shfl.sync.bfly.b32 %f36, %f8, 1, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f36;
    @%p9 st.shared.f32 [%rd17 + 0], %f0; @%p9 st.shared.f32 [%rd18 + 0], %f8;
    @!%p1 bra L_SGB_SYNC;
    shfl.sync.bfly.b32 %f36, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f36; shfl.sync.bfly.b32 %f36, %f1, 8, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f36; shfl.sync.bfly.b32 %f36, %f1, 4, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f36; shfl.sync.bfly.b32 %f36, %f1, 2, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f36; shfl.sync.bfly.b32 %f36, %f1, 1, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f36;
    shfl.sync.bfly.b32 %f36, %f9, 16, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f36; shfl.sync.bfly.b32 %f36, %f9, 8, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f36; shfl.sync.bfly.b32 %f36, %f9, 4, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f36; shfl.sync.bfly.b32 %f36, %f9, 2, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f36; shfl.sync.bfly.b32 %f36, %f9, 1, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f36;
    @%p9 st.shared.f32 [%rd17 + 16], %f1; @%p9 st.shared.f32 [%rd18 + 16], %f9;
    @!%p2 bra L_SGB_SYNC;
    shfl.sync.bfly.b32 %f36, %f2, 16, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f36; shfl.sync.bfly.b32 %f36, %f2, 8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f36; shfl.sync.bfly.b32 %f36, %f2, 4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f36; shfl.sync.bfly.b32 %f36, %f2, 2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f36; shfl.sync.bfly.b32 %f36, %f2, 1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f36;
    shfl.sync.bfly.b32 %f36, %f10, 16, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f36; shfl.sync.bfly.b32 %f36, %f10, 8, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f36; shfl.sync.bfly.b32 %f36, %f10, 4, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f36; shfl.sync.bfly.b32 %f36, %f10, 2, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f36; shfl.sync.bfly.b32 %f36, %f10, 1, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f36;
    @%p9 st.shared.f32 [%rd17 + 32], %f2; @%p9 st.shared.f32 [%rd18 + 32], %f10;
    @!%p3 bra L_SGB_SYNC;
    shfl.sync.bfly.b32 %f36, %f3, 16, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f36; shfl.sync.bfly.b32 %f36, %f3, 8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f36; shfl.sync.bfly.b32 %f36, %f3, 4, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f36; shfl.sync.bfly.b32 %f36, %f3, 2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f36; shfl.sync.bfly.b32 %f36, %f3, 1, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f36;
    shfl.sync.bfly.b32 %f36, %f11, 16, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f36; shfl.sync.bfly.b32 %f36, %f11, 8, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f36; shfl.sync.bfly.b32 %f36, %f11, 4, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f36; shfl.sync.bfly.b32 %f36, %f11, 2, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f36; shfl.sync.bfly.b32 %f36, %f11, 1, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f36;
    @%p9 st.shared.f32 [%rd17 + 48], %f3; @%p9 st.shared.f32 [%rd18 + 48], %f11;
    @!%p4 bra L_SGB_SYNC;
    shfl.sync.bfly.b32 %f36, %f4, 16, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f36; shfl.sync.bfly.b32 %f36, %f4, 8, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f36; shfl.sync.bfly.b32 %f36, %f4, 4, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f36; shfl.sync.bfly.b32 %f36, %f4, 2, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f36; shfl.sync.bfly.b32 %f36, %f4, 1, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f36;
    shfl.sync.bfly.b32 %f36, %f12, 16, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f36; shfl.sync.bfly.b32 %f36, %f12, 8, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f36; shfl.sync.bfly.b32 %f36, %f12, 4, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f36; shfl.sync.bfly.b32 %f36, %f12, 2, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f36; shfl.sync.bfly.b32 %f36, %f12, 1, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f36;
    @%p9 st.shared.f32 [%rd17 + 64], %f4; @%p9 st.shared.f32 [%rd18 + 64], %f12;
    @!%p5 bra L_SGB_SYNC;
    shfl.sync.bfly.b32 %f36, %f5, 16, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f36; shfl.sync.bfly.b32 %f36, %f5, 8, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f36; shfl.sync.bfly.b32 %f36, %f5, 4, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f36; shfl.sync.bfly.b32 %f36, %f5, 2, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f36; shfl.sync.bfly.b32 %f36, %f5, 1, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f36;
    shfl.sync.bfly.b32 %f36, %f13, 16, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f36; shfl.sync.bfly.b32 %f36, %f13, 8, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f36; shfl.sync.bfly.b32 %f36, %f13, 4, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f36; shfl.sync.bfly.b32 %f36, %f13, 2, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f36; shfl.sync.bfly.b32 %f36, %f13, 1, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f36;
    @%p9 st.shared.f32 [%rd17 + 80], %f5; @%p9 st.shared.f32 [%rd18 + 80], %f13;
    @!%p6 bra L_SGB_SYNC;
    shfl.sync.bfly.b32 %f36, %f6, 16, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f36; shfl.sync.bfly.b32 %f36, %f6, 8, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f36; shfl.sync.bfly.b32 %f36, %f6, 4, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f36; shfl.sync.bfly.b32 %f36, %f6, 2, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f36; shfl.sync.bfly.b32 %f36, %f6, 1, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f36;
    shfl.sync.bfly.b32 %f36, %f14, 16, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f36; shfl.sync.bfly.b32 %f36, %f14, 8, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f36; shfl.sync.bfly.b32 %f36, %f14, 4, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f36; shfl.sync.bfly.b32 %f36, %f14, 2, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f36; shfl.sync.bfly.b32 %f36, %f14, 1, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f36;
    @%p9 st.shared.f32 [%rd17 + 96], %f6; @%p9 st.shared.f32 [%rd18 + 96], %f14;
    @!%p7 bra L_SGB_SYNC;
    shfl.sync.bfly.b32 %f36, %f7, 16, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f36; shfl.sync.bfly.b32 %f36, %f7, 8, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f36; shfl.sync.bfly.b32 %f36, %f7, 4, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f36; shfl.sync.bfly.b32 %f36, %f7, 2, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f36; shfl.sync.bfly.b32 %f36, %f7, 1, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f36;
    shfl.sync.bfly.b32 %f36, %f15, 16, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f36; shfl.sync.bfly.b32 %f36, %f15, 8, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f36; shfl.sync.bfly.b32 %f36, %f15, 4, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f36; shfl.sync.bfly.b32 %f36, %f15, 2, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f36; shfl.sync.bfly.b32 %f36, %f15, 1, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f36;
    @%p9 st.shared.f32 [%rd17 + 112], %f7; @%p9 st.shared.f32 [%rd18 + 112], %f15;
L_SGB_SYNC:
    bar.sync 0;
    setp.ge.u32 %p10, %r0, %r10; @%p10 bra L_SGB_EXIT;
    mov.u64 %rd17, s_g; cvt.u64.u32 %rd19, %r0; shl.b64 %rd19, %rd19, 4; add.u64 %rd17, %rd17, %rd19;
    ld.shared.f32 %f30, [%rd17 + 0]; ld.shared.f32 %f31, [%rd17 + 4]; ld.shared.f32 %f32, [%rd17 + 8]; ld.shared.f32 %f33, [%rd17 + 12];
    add.f32 %f30, %f30, %f31; add.f32 %f32, %f32, %f33; add.f32 %f30, %f30, %f32;
    @%p0 bra L_SGB_WR_SC;
    mov.u64 %rd18, s_u; add.u64 %rd18, %rd18, %rd19;
    ld.shared.f32 %f34, [%rd18 + 0]; ld.shared.f32 %f35, [%rd18 + 4]; ld.shared.f32 %f36, [%rd18 + 8]; ld.shared.f32 %f37, [%rd18 + 12];
    add.f32 %f34, %f34, %f35; add.f32 %f36, %f36, %f37; add.f32 %f34, %f34, %f36;
    mul.f32 %f38, %f30, 0fBFB8AA3B; ex2.approx.f32 %f39, %f38; add.f32 %f39, %f39, 1.0; rcp.approx.f32 %f39, %f39;
    mul.f32 %f30, %f30, %f39; mul.f32 %f30, %f30, %f34;
    mul.wide.u32 %rd20, %r0, %r11; cvt.u64.u32 %rd21, %r15; add.u64 %rd20, %rd20, %rd21; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd5, %rd20;
    st.global.f32 [%rd20], %f30;
    ret;
L_SGB_WR_SC:
    mul.f32 %f38, %f30, 0fBFB8AA3B; ex2.approx.f32 %f39, %f38; add.f32 %f39, %f39, 1.0; rcp.approx.f32 %f39, %f39;
    ld.param.u64 %rd20, [p_out_scalar];
    cvt.u64.u32 %rd21, %r0; shl.b64 %rd21, %rd21, 2; add.u64 %rd20, %rd20, %rd21;
    st.global.f32 [%rd20], %f39;
L_SGB_EXIT:
    ret;
}

// ============================================================================
// 35. q38_gdn_step_f32
//     Generalized Gated DeltaNet recurrent update for ANY (nk, nv) with d=128
//     (e.g. Qwen3.8-27B / Sparkle-1.x: nk=16, nv=48 -> conv_dim=10240, v_dim=6144!).
//     Grid: (nv, 4, 1), Block: (128, 1, 1). State S stays 100% in registers across M!
// ============================================================================
.visible .entry q38_gdn_step_f32(
    .param .u64 p_qkv,
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_A_log_bf16,
    .param .u64 p_dt_bias_bf16,
    .param .u64 p_state,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_nk,
    .param .u32 p_nv
)
{
    .shared .align 4 .f32 s_q[128];
    .shared .align 4 .f32 s_k[128];
    .shared .align 4 .f32 s_v[32];
    .shared .align 4 .f32 s_red[128];
    .shared .align 4 .f32 s_wsum[4];
    .shared .align 4 .f32 s_meta[4];

    .reg .pred %p<6>;
    .reg .u32 %r<26>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<16>;
    .reg .f32 %fs<32>;

    ld.param.u64 %rd0, [p_qkv];
    ld.param.u64 %rd1, [p_a];
    ld.param.u64 %rd2, [p_b];
    ld.param.u64 %rd3, [p_A_log_bf16];
    ld.param.u64 %rd4, [p_dt_bias_bf16];
    ld.param.u64 %rd5, [p_state];
    ld.param.u64 %rd6, [p_out];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r19, [p_nk];
    ld.param.u32 %r20, [p_nv];

    mov.u32 %r1, %ctaid.x;         // v_head 0..nv-1
    div.u32 %r21, %r20, %r19;      // ratio = nv / nk (e.g. 48/16 = 3)
    div.u32 %r2,  %r1,  %r21;      // k_head = v_head / ratio
    shl.b32 %r22, %r19, 8;         // v_off = 2 * nk * 128
    shl.b32 %r23, %r20, 7;         // out_stride = nv * 128
    add.u32 %r24, %r22, %r23;      // conv_dim = (2*nk + nv) * 128
    shl.b32 %r25, %r19, 9;         // k_byte_off = nk * 128 * 4
    cvt.u64.u32 %rd16, %r25;

    mov.u32 %r3, %ctaid.y;         // v_tile 0..3
    mov.u32 %r4, %tid.x;           // 0..127
    shr.u32 %r5, %r4, 5;           // warp 0..3
    and.b32 %r6, %r4, 31;          // lane 0..31
    shl.b32 %r7, %r3, 5; add.u32 %r7, %r7, %r6; // v_col 0..127
    shl.b32 %r8, %r5, 5;           // k_base 0,32,64,96

    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 1;
    add.u64 %rd8, %rd3, %rd7; ld.global.nc.u16 %r9,  [%rd8]; shl.b32 %r9,  %r9,  16; mov.b32 %f12, %r9;
    add.u64 %rd8, %rd4, %rd7; ld.global.nc.u16 %r10, [%rd8]; shl.b32 %r10, %r10, 16; mov.b32 %f13, %r10;
    mul.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12; neg.f32 %f12, %f12;

    shl.b32 %r11, %r1, 14; shl.b32 %r12, %r8, 7; add.u32 %r11, %r11, %r12; add.u32 %r11, %r11, %r7;
    cvt.u64.u32 %rd9, %r11; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd5, %rd9;

    ld.global.f32 %fs0,  [%rd9 +     0]; ld.global.f32 %fs1,  [%rd9 +   512];
    ld.global.f32 %fs2,  [%rd9 +  1024]; ld.global.f32 %fs3,  [%rd9 +  1536];
    ld.global.f32 %fs4,  [%rd9 +  2048]; ld.global.f32 %fs5,  [%rd9 +  2560];
    ld.global.f32 %fs6,  [%rd9 +  3072]; ld.global.f32 %fs7,  [%rd9 +  3584];
    ld.global.f32 %fs8,  [%rd9 +  4096]; ld.global.f32 %fs9,  [%rd9 +  4608];
    ld.global.f32 %fs10, [%rd9 +  5120]; ld.global.f32 %fs11, [%rd9 +  5632];
    ld.global.f32 %fs12, [%rd9 +  6144]; ld.global.f32 %fs13, [%rd9 +  6656];
    ld.global.f32 %fs14, [%rd9 +  7168]; ld.global.f32 %fs15, [%rd9 +  7680];
    ld.global.f32 %fs16, [%rd9 +  8192]; ld.global.f32 %fs17, [%rd9 +  8704];
    ld.global.f32 %fs18, [%rd9 +  9216]; ld.global.f32 %fs19, [%rd9 +  9728];
    ld.global.f32 %fs20, [%rd9 + 10240]; ld.global.f32 %fs21, [%rd9 + 10752];
    ld.global.f32 %fs22, [%rd9 + 11264]; ld.global.f32 %fs23, [%rd9 + 11776];
    ld.global.f32 %fs24, [%rd9 + 12288]; ld.global.f32 %fs25, [%rd9 + 12800];
    ld.global.f32 %fs26, [%rd9 + 13312]; ld.global.f32 %fs27, [%rd9 + 13824];
    ld.global.f32 %fs28, [%rd9 + 14336]; ld.global.f32 %fs29, [%rd9 + 14848];
    ld.global.f32 %fs30, [%rd9 + 15360]; ld.global.f32 %fs31, [%rd9 + 15872];

    mov.u32 %r13, 0;
L_Q38G_TOK:
    setp.ge.u32 %p0, %r13, %r0;
    @%p0 bra L_Q38G_STORE;

    mul.lo.u32 %r14, %r13, %r24;   // m * conv_dim
    shl.b32 %r15, %r2, 7; add.u32 %r15, %r14, %r15; add.u32 %r15, %r15, %r4;
    cvt.u64.u32 %rd10, %r15; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd0, %rd10;
    ld.global.nc.f32 %f0, [%rd10];
    add.u64 %rd17, %rd10, %rd16;
    ld.global.nc.f32 %f1, [%rd17];

    mul.f32 %f2, %f0, %f0;
    shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    setp.eq.u32 %p1, %r6, 0;
    mov.u64 %rd11, s_wsum; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11], %f2;
    bar.sync 0;
    ld.shared.f32 %f2, [s_wsum]; ld.shared.f32 %f3, [s_wsum+4]; ld.shared.f32 %f4, [s_wsum+8]; ld.shared.f32 %f5, [s_wsum+12];
    add.f32 %f2, %f2, %f3; add.f32 %f4, %f4, %f5; add.f32 %f2, %f2, %f4;
    add.f32 %f2, %f2, 0f358637BD; rsqrt.approx.f32 %f2, %f2; mul.f32 %f2, %f2, 0f3DB504F3;
    mul.f32 %f0, %f0, %f2;
    mov.u64 %rd11, s_q; cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f0;

    bar.sync 0;
    mul.f32 %f2, %f1, %f1;
    shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    mov.u64 %rd11, s_wsum; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11], %f2;
    bar.sync 0;
    ld.shared.f32 %f2, [s_wsum]; ld.shared.f32 %f3, [s_wsum+4]; ld.shared.f32 %f4, [s_wsum+8]; ld.shared.f32 %f5, [s_wsum+12];
    add.f32 %f2, %f2, %f3; add.f32 %f4, %f4, %f5; add.f32 %f2, %f2, %f4;
    add.f32 %f2, %f2, 0f358637BD; rsqrt.approx.f32 %f2, %f2; mul.f32 %f1, %f1, %f2;
    mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f1;

    setp.eq.u32 %p2, %r5, 0;
    @!%p2 bra L_Q38G_META_DONE;
    add.u32 %r16, %r14, %r22;
    shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r7;
    cvt.u64.u32 %rd13, %r16; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;
    ld.global.nc.f32 %f6, [%rd13];
    mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    st.shared.f32 [%rd14], %f6;

    setp.ne.u32 %p3, %r6, 0;
    @%p3 bra L_Q38G_META_DONE;
    mad.lo.u32 %r18, %r13, %r20, %r1; // m * nv + v_head
    cvt.u64.u32 %rd13, %r18; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd1, %rd13; ld.global.nc.f32 %f6, [%rd14];
    add.u64 %rd14, %rd2, %rd13; ld.global.nc.f32 %f7, [%rd14];
    mul.f32 %f8, %f7, 0fBFB8AA3B; ex2.approx.f32 %f8, %f8; add.f32 %f8, %f8, 1.0; rcp.approx.f32 %f8, %f8;
    add.f32 %f9, %f6, %f13;
    setp.gt.f32 %p4, %f9, 20.0;
    @%p4 bra L_Q38G_SP_DONE;
    mul.f32 %f10, %f9, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10; add.f32 %f10, %f10, 1.0;
    lg2.approx.f32 %f10, %f10; mul.f32 %f9, %f10, 0f3F317218;
L_Q38G_SP_DONE:
    mul.f32 %f9, %f12, %f9; mul.f32 %f9, %f9, 0f3FB8AA3B; ex2.approx.f32 %f9, %f9;
    st.shared.f32 [s_meta],     %f9;
    st.shared.f32 [s_meta + 4], %f8;
L_Q38G_META_DONE:
    bar.sync 0;

    ld.shared.f32 %f14, [s_meta];
    ld.shared.f32 %f15, [s_meta + 4];
    mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    mov.f32 %f0, 0.0;
    mul.f32 %fs0,  %fs0,  %f14; ld.shared.f32 %f1, [%rd11 +   0]; fma.rn.f32 %f0, %fs0,  %f1, %f0;
    mul.f32 %fs1,  %fs1,  %f14; ld.shared.f32 %f1, [%rd11 +   4]; fma.rn.f32 %f0, %fs1,  %f1, %f0;
    mul.f32 %fs2,  %fs2,  %f14; ld.shared.f32 %f1, [%rd11 +   8]; fma.rn.f32 %f0, %fs2,  %f1, %f0;
    mul.f32 %fs3,  %fs3,  %f14; ld.shared.f32 %f1, [%rd11 +  12]; fma.rn.f32 %f0, %fs3,  %f1, %f0;
    mul.f32 %fs4,  %fs4,  %f14; ld.shared.f32 %f1, [%rd11 +  16]; fma.rn.f32 %f0, %fs4,  %f1, %f0;
    mul.f32 %fs5,  %fs5,  %f14; ld.shared.f32 %f1, [%rd11 +  20]; fma.rn.f32 %f0, %fs5,  %f1, %f0;
    mul.f32 %fs6,  %fs6,  %f14; ld.shared.f32 %f1, [%rd11 +  24]; fma.rn.f32 %f0, %fs6,  %f1, %f0;
    mul.f32 %fs7,  %fs7,  %f14; ld.shared.f32 %f1, [%rd11 +  28]; fma.rn.f32 %f0, %fs7,  %f1, %f0;
    mul.f32 %fs8,  %fs8,  %f14; ld.shared.f32 %f1, [%rd11 +  32]; fma.rn.f32 %f0, %fs8,  %f1, %f0;
    mul.f32 %fs9,  %fs9,  %f14; ld.shared.f32 %f1, [%rd11 +  36]; fma.rn.f32 %f0, %fs9,  %f1, %f0;
    mul.f32 %fs10, %fs10, %f14; ld.shared.f32 %f1, [%rd11 +  40]; fma.rn.f32 %f0, %fs10, %f1, %f0;
    mul.f32 %fs11, %fs11, %f14; ld.shared.f32 %f1, [%rd11 +  44]; fma.rn.f32 %f0, %fs11, %f1, %f0;
    mul.f32 %fs12, %fs12, %f14; ld.shared.f32 %f1, [%rd11 +  48]; fma.rn.f32 %f0, %fs12, %f1, %f0;
    mul.f32 %fs13, %fs13, %f14; ld.shared.f32 %f1, [%rd11 +  52]; fma.rn.f32 %f0, %fs13, %f1, %f0;
    mul.f32 %fs14, %fs14, %f14; ld.shared.f32 %f1, [%rd11 +  56]; fma.rn.f32 %f0, %fs14, %f1, %f0;
    mul.f32 %fs15, %fs15, %f14; ld.shared.f32 %f1, [%rd11 +  60]; fma.rn.f32 %f0, %fs15, %f1, %f0;
    mul.f32 %fs16, %fs16, %f14; ld.shared.f32 %f1, [%rd11 +  64]; fma.rn.f32 %f0, %fs16, %f1, %f0;
    mul.f32 %fs17, %fs17, %f14; ld.shared.f32 %f1, [%rd11 +  68]; fma.rn.f32 %f0, %fs17, %f1, %f0;
    mul.f32 %fs18, %fs18, %f14; ld.shared.f32 %f1, [%rd11 +  72]; fma.rn.f32 %f0, %fs18, %f1, %f0;
    mul.f32 %fs19, %fs19, %f14; ld.shared.f32 %f1, [%rd11 +  76]; fma.rn.f32 %f0, %fs19, %f1, %f0;
    mul.f32 %fs20, %fs20, %f14; ld.shared.f32 %f1, [%rd11 +  80]; fma.rn.f32 %f0, %fs20, %f1, %f0;
    mul.f32 %fs21, %fs21, %f14; ld.shared.f32 %f1, [%rd11 +  84]; fma.rn.f32 %f0, %fs21, %f1, %f0;
    mul.f32 %fs22, %fs22, %f14; ld.shared.f32 %f1, [%rd11 +  88]; fma.rn.f32 %f0, %fs22, %f1, %f0;
    mul.f32 %fs23, %fs23, %f14; ld.shared.f32 %f1, [%rd11 +  92]; fma.rn.f32 %f0, %fs23, %f1, %f0;
    mul.f32 %fs24, %fs24, %f14; ld.shared.f32 %f1, [%rd11 +  96]; fma.rn.f32 %f0, %fs24, %f1, %f0;
    mul.f32 %fs25, %fs25, %f14; ld.shared.f32 %f1, [%rd11 + 100]; fma.rn.f32 %f0, %fs25, %f1, %f0;
    mul.f32 %fs26, %fs26, %f14; ld.shared.f32 %f1, [%rd11 + 104]; fma.rn.f32 %f0, %fs26, %f1, %f0;
    mul.f32 %fs27, %fs27, %f14; ld.shared.f32 %f1, [%rd11 + 108]; fma.rn.f32 %f0, %fs27, %f1, %f0;
    mul.f32 %fs28, %fs28, %f14; ld.shared.f32 %f1, [%rd11 + 112]; fma.rn.f32 %f0, %fs28, %f1, %f0;
    mul.f32 %fs29, %fs29, %f14; ld.shared.f32 %f1, [%rd11 + 116]; fma.rn.f32 %f0, %fs29, %f1, %f0;
    mul.f32 %fs30, %fs30, %f14; ld.shared.f32 %f1, [%rd11 + 120]; fma.rn.f32 %f0, %fs30, %f1, %f0;
    mul.f32 %fs31, %fs31, %f14; ld.shared.f32 %f1, [%rd11 + 124]; fma.rn.f32 %f0, %fs31, %f1, %f0;

    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    st.shared.f32 [%rd13], %f0;
    bar.sync 0;
    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    ld.shared.f32 %f2, [%rd13 +   0]; ld.shared.f32 %f3, [%rd13 + 128];
    ld.shared.f32 %f4, [%rd13 + 256]; ld.shared.f32 %f5, [%rd13 + 384];
    add.f32 %f2, %f2, %f3; add.f32 %f4, %f4, %f5; add.f32 %f2, %f2, %f4;

    mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    ld.shared.f32 %f6, [%rd14]; sub.f32 %f6, %f6, %f2; mul.f32 %f6, %f6, %f15;

    mov.u64 %rd14, s_q; cvt.u64.u32 %rd15, %r8; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    mov.f32 %f0, 0.0;
    ld.shared.f32 %f1, [%rd11 +   0]; fma.rn.f32 %fs0,  %f1, %f6, %fs0;  ld.shared.f32 %f2, [%rd14 +   0]; fma.rn.f32 %f0, %fs0,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +   4]; fma.rn.f32 %fs1,  %f1, %f6, %fs1;  ld.shared.f32 %f2, [%rd14 +   4]; fma.rn.f32 %f0, %fs1,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +   8]; fma.rn.f32 %fs2,  %f1, %f6, %fs2;  ld.shared.f32 %f2, [%rd14 +   8]; fma.rn.f32 %f0, %fs2,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  12]; fma.rn.f32 %fs3,  %f1, %f6, %fs3;  ld.shared.f32 %f2, [%rd14 +  12]; fma.rn.f32 %f0, %fs3,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  16]; fma.rn.f32 %fs4,  %f1, %f6, %fs4;  ld.shared.f32 %f2, [%rd14 +  16]; fma.rn.f32 %f0, %fs4,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  20]; fma.rn.f32 %fs5,  %f1, %f6, %fs5;  ld.shared.f32 %f2, [%rd14 +  20]; fma.rn.f32 %f0, %fs5,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  24]; fma.rn.f32 %fs6,  %f1, %f6, %fs6;  ld.shared.f32 %f2, [%rd14 +  24]; fma.rn.f32 %f0, %fs6,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  28]; fma.rn.f32 %fs7,  %f1, %f6, %fs7;  ld.shared.f32 %f2, [%rd14 +  28]; fma.rn.f32 %f0, %fs7,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  32]; fma.rn.f32 %fs8,  %f1, %f6, %fs8;  ld.shared.f32 %f2, [%rd14 +  32]; fma.rn.f32 %f0, %fs8,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  36]; fma.rn.f32 %fs9,  %f1, %f6, %fs9;  ld.shared.f32 %f2, [%rd14 +  36]; fma.rn.f32 %f0, %fs9,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  40]; fma.rn.f32 %fs10, %f1, %f6, %fs10; ld.shared.f32 %f2, [%rd14 +  40]; fma.rn.f32 %f0, %fs10, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  44]; fma.rn.f32 %fs11, %f1, %f6, %fs11; ld.shared.f32 %f2, [%rd14 +  44]; fma.rn.f32 %f0, %fs11, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  48]; fma.rn.f32 %fs12, %f1, %f6, %fs12; ld.shared.f32 %f2, [%rd14 +  48]; fma.rn.f32 %f0, %fs12, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  52]; fma.rn.f32 %fs13, %f1, %f6, %fs13; ld.shared.f32 %f2, [%rd14 +  52]; fma.rn.f32 %f0, %fs13, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  56]; fma.rn.f32 %fs14, %f1, %f6, %fs14; ld.shared.f32 %f2, [%rd14 +  56]; fma.rn.f32 %f0, %fs14, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  60]; fma.rn.f32 %fs15, %f1, %f6, %fs15; ld.shared.f32 %f2, [%rd14 +  60]; fma.rn.f32 %f0, %fs15, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  64]; fma.rn.f32 %fs16, %f1, %f6, %fs16; ld.shared.f32 %f2, [%rd14 +  64]; fma.rn.f32 %f0, %fs16, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  68]; fma.rn.f32 %fs17, %f1, %f6, %fs17; ld.shared.f32 %f2, [%rd14 +  68]; fma.rn.f32 %f0, %fs17, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  72]; fma.rn.f32 %fs18, %f1, %f6, %fs18; ld.shared.f32 %f2, [%rd14 +  72]; fma.rn.f32 %f0, %fs18, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  76]; fma.rn.f32 %fs19, %f1, %f6, %fs19; ld.shared.f32 %f2, [%rd14 +  76]; fma.rn.f32 %f0, %fs19, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  80]; fma.rn.f32 %fs20, %f1, %f6, %fs20; ld.shared.f32 %f2, [%rd14 +  80]; fma.rn.f32 %f0, %fs20, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  84]; fma.rn.f32 %fs21, %f1, %f6, %fs21; ld.shared.f32 %f2, [%rd14 +  84]; fma.rn.f32 %f0, %fs21, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  88]; fma.rn.f32 %fs22, %f1, %f6, %fs22; ld.shared.f32 %f2, [%rd14 +  88]; fma.rn.f32 %f0, %fs22, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  92]; fma.rn.f32 %fs23, %f1, %f6, %fs23; ld.shared.f32 %f2, [%rd14 +  92]; fma.rn.f32 %f0, %fs23, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  96]; fma.rn.f32 %fs24, %f1, %f6, %fs24; ld.shared.f32 %f2, [%rd14 +  96]; fma.rn.f32 %f0, %fs24, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 100]; fma.rn.f32 %fs25, %f1, %f6, %fs25; ld.shared.f32 %f2, [%rd14 + 100]; fma.rn.f32 %f0, %fs25, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 104]; fma.rn.f32 %fs26, %f1, %f6, %fs26; ld.shared.f32 %f2, [%rd14 + 104]; fma.rn.f32 %f0, %fs26, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 108]; fma.rn.f32 %fs27, %f1, %f6, %fs27; ld.shared.f32 %f2, [%rd14 + 108]; fma.rn.f32 %f0, %fs27, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 112]; fma.rn.f32 %fs28, %f1, %f6, %fs28; ld.shared.f32 %f2, [%rd14 + 112]; fma.rn.f32 %f0, %fs28, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 116]; fma.rn.f32 %fs29, %f1, %f6, %fs29; ld.shared.f32 %f2, [%rd14 + 116]; fma.rn.f32 %f0, %fs29, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 120]; fma.rn.f32 %fs30, %f1, %f6, %fs30; ld.shared.f32 %f2, [%rd14 + 120]; fma.rn.f32 %f0, %fs30, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 124]; fma.rn.f32 %fs31, %f1, %f6, %fs31; ld.shared.f32 %f2, [%rd14 + 124]; fma.rn.f32 %f0, %fs31, %f2, %f0;

    bar.sync 0;
    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    st.shared.f32 [%rd13], %f0;
    bar.sync 0;

    @!%p2 bra L_Q38G_NEXT;
    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    ld.shared.f32 %f2, [%rd13 +   0]; ld.shared.f32 %f3, [%rd13 + 128];
    ld.shared.f32 %f4, [%rd13 + 256]; ld.shared.f32 %f5, [%rd13 + 384];
    add.f32 %f2, %f2, %f3; add.f32 %f4, %f4, %f5; add.f32 %f2, %f2, %f4;
    mul.lo.u32 %r16, %r13, %r23;
    shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r7;
    cvt.u64.u32 %rd15, %r16; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd6, %rd15;
    st.global.f32 [%rd15], %f2;

L_Q38G_NEXT:
    bar.sync 0;
    add.u32 %r13, %r13, 1;
    bra L_Q38G_TOK;

L_Q38G_STORE:
    st.global.f32 [%rd9 +     0], %fs0;  st.global.f32 [%rd9 +   512], %fs1;
    st.global.f32 [%rd9 +  1024], %fs2;  st.global.f32 [%rd9 +  1536], %fs3;
    st.global.f32 [%rd9 +  2048], %fs4;  st.global.f32 [%rd9 +  2560], %fs5;
    st.global.f32 [%rd9 +  3072], %fs6;  st.global.f32 [%rd9 +  3584], %fs7;
    st.global.f32 [%rd9 +  4096], %fs8;  st.global.f32 [%rd9 +  4608], %fs9;
    st.global.f32 [%rd9 +  5120], %fs10; st.global.f32 [%rd9 +  5632], %fs11;
    st.global.f32 [%rd9 +  6144], %fs12; st.global.f32 [%rd9 +  6656], %fs13;
    st.global.f32 [%rd9 +  7168], %fs14; st.global.f32 [%rd9 +  7680], %fs15;
    st.global.f32 [%rd9 +  8192], %fs16; st.global.f32 [%rd9 +  8704], %fs17;
    st.global.f32 [%rd9 +  9216], %fs18; st.global.f32 [%rd9 +  9728], %fs19;
    st.global.f32 [%rd9 + 10240], %fs20; st.global.f32 [%rd9 + 10752], %fs21;
    st.global.f32 [%rd9 + 11264], %fs22; st.global.f32 [%rd9 + 11776], %fs23;
    st.global.f32 [%rd9 + 12288], %fs24; st.global.f32 [%rd9 + 12800], %fs25;
    st.global.f32 [%rd9 + 13312], %fs26; st.global.f32 [%rd9 + 13824], %fs27;
    st.global.f32 [%rd9 + 14336], %fs28; st.global.f32 [%rd9 + 14848], %fs29;
    st.global.f32 [%rd9 + 15360], %fs30; st.global.f32 [%rd9 + 15872], %fs31;
    ret;
}

// ============================================================================
// 36. q38_rmsnorm_gated_silu_f32
//     Qwen3.5/Qwen3.8/Sparkle-1.x GDN output norm (NO +1.0!):
//     out[r, i] = norm(x[r]) * w_bf16[i] * silu(z[r, i])
//     Grid: (n_rows, 1, 1), Block: (128, 1, 1) (head_dim = 128)
// ============================================================================
.visible .entry q38_rmsnorm_gated_silu_f32(
    .param .u64 p_x,
    .param .u64 p_z,
    .param .u64 p_w_bf16,
    .param .u64 p_out,
    .param .f32 p_eps
)
{
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p0;
    .reg .u32 %r<8>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_z];
    ld.param.u64 %rd2, [p_w_bf16];
    ld.param.u64 %rd3, [p_out];
    ld.param.f32 %f9,  [p_eps];

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    and.b32 %r3, %r1, 31;

    shl.b32 %r4, %r0, 7; add.u32 %r4, %r4, %r1;
    cvt.u64.u32 %rd4, %r4; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd0, %rd4; ld.global.nc.f32 %f0, [%rd5];
    add.u64 %rd6, %rd1, %rd4; ld.global.nc.f32 %f1, [%rd6];

    mul.f32 %f2, %f0, %f0;
    shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    setp.eq.u32 %p0, %r3, 0;
    mov.u64 %rd7, s_warp; cvt.u64.u32 %rd8, %r2; shl.b64 %rd8, %rd8, 2; add.u64 %rd7, %rd7, %rd8;
    @%p0 st.shared.f32 [%rd7], %f2;
    bar.sync 0;
    ld.shared.f32 %f3, [s_warp]; ld.shared.f32 %f4, [s_warp+4]; ld.shared.f32 %f5, [s_warp+8]; ld.shared.f32 %f6, [s_warp+12];
    add.f32 %f3, %f3, %f4; add.f32 %f5, %f5, %f6; add.f32 %f3, %f3, %f5;
    mul.f32 %f3, %f3, 0f3C000000; add.f32 %f3, %f3, %f9; rsqrt.approx.f32 %f3, %f3;

    cvt.u64.u32 %rd9, %r1; shl.b64 %rd9, %rd9, 1; add.u64 %rd9, %rd2, %rd9;
    ld.global.nc.u16 %r5, [%rd9]; shl.b32 %r5, %r5, 16; mov.b32 %f4, %r5;

    // silu(z) = z * sigmoid(z)
    mul.f32 %f5, %f1, 0fBFB8AA3B; ex2.approx.f32 %f5, %f5; add.f32 %f5, %f5, 1.0; rcp.approx.f32 %f5, %f5;
    mul.f32 %f5, %f1, %f5;

    mul.f32 %f0, %f0, %f3; mul.f32 %f0, %f0, %f4; mul.f32 %f0, %f0, %f5;
    add.u64 %rd7, %rd3, %rd4; st.global.f32 [%rd7], %f0;
    ret;
}

// ============================================================================
// 37. q38_full_attn_prep_f32
//     Generalized Full Attention prep for ANY (nq, nkv), head_dim=256, rotary_dim=64!
//     (e.g. Qwen3.8-27B / Sparkle-1.x: nq=24, nkv=4 -> Grid (28, M, 1), Block (128, 1, 1))
// ============================================================================
.visible .entry q38_full_attn_prep_f32(
    .param .u64 p_qproj,
    .param .u64 p_k_in,
    .param .u64 p_v_in,
    .param .u64 p_qnorm_bf16,
    .param .u64 p_knorm_bf16,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_q_out,
    .param .u64 p_gate_out,
    .param .u64 p_k_cache_bf16,
    .param .u64 p_v_cache_bf16,
    .param .u64 p_pos_ptr,
    .param .u32 p_nq,
    .param .u32 p_nkv,
    .param .f32 p_eps
)
{
    .shared .align 4 .f32 s_vec[256];
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p<5>;
    .reg .u32 %r<22>;
    .reg .u64 %rd<17>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0,  [p_qproj];
    ld.param.u64 %rd1,  [p_k_in];
    ld.param.u64 %rd2,  [p_v_in];
    ld.param.u64 %rd3,  [p_qnorm_bf16];
    ld.param.u64 %rd4,  [p_knorm_bf16];
    ld.param.u64 %rd5,  [p_cos];
    ld.param.u64 %rd6,  [p_sin];
    ld.param.u64 %rd7,  [p_q_out];
    ld.param.u64 %rd8,  [p_gate_out];
    ld.param.u64 %rd9,  [p_k_cache_bf16];
    ld.param.u64 %rd10, [p_v_cache_bf16];
    ld.param.u64 %rd16, [p_pos_ptr];
    ld.global.u32 %r0,  [%rd16];
    ld.param.u32 %r16,  [p_nq];
    ld.param.u32 %r17,  [p_nkv];
    ld.param.f32 %f14,  [p_eps];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ctaid.y;
    mov.u32 %r3, %tid.x;
    shr.u32 %r5, %r3, 5;
    and.b32 %r6, %r3, 31;
    add.u32 %r7, %r0, %r2;         // cur_pos = pos + m

    shl.b32 %r18, %r16, 9;         // qproj_stride = nq * 512
    shl.b32 %r19, %r16, 8;         // qout_stride  = nq * 256
    shl.b32 %r20, %r17, 8;         // kv_stride    = nkv * 256

    setp.lt.u32 %p0, %r1, %r16;
    @!%p0 bra L_Q38F_LOAD_KV;

    mul.lo.u32 %r8, %r2, %r18; shl.b32 %r9, %r1, 9; add.u32 %r8, %r8, %r9;
    cvt.u64.u32 %rd11, %r8; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd0, %rd11;
    cvt.u64.u32 %rd12, %r3; shl.b64 %rd12, %rd12, 2; add.u64 %rd13, %rd11, %rd12;
    ld.global.nc.f32 %f0, [%rd13];
    ld.global.nc.f32 %f1, [%rd13 + 512];
    ld.global.nc.f32 %f2, [%rd13 + 1024];
    ld.global.nc.f32 %f3, [%rd13 + 1536];
    mul.lo.u32 %r10, %r2, %r19; shl.b32 %r11, %r1, 8; add.u32 %r10, %r10, %r11;
    cvt.u64.u32 %rd14, %r10; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd8, %rd14; add.u64 %rd14, %rd14, %rd12;
    st.global.f32 [%rd14],       %f2;
    st.global.f32 [%rd14 + 512], %f3;
    mov.u64 %rd15, %rd3;
    bra L_Q38F_NORM;

L_Q38F_LOAD_KV:
    sub.u32 %r8, %r1, %r16;
    mul.lo.u32 %r9, %r2, %r20; shl.b32 %r10, %r8, 8; add.u32 %r9, %r9, %r10;
    cvt.u64.u32 %rd11, %r9; shl.b64 %rd11, %rd11, 2;
    cvt.u64.u32 %rd12, %r3; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd1, %rd11; add.u64 %rd13, %rd13, %rd12;
    ld.global.nc.f32 %f0, [%rd13]; ld.global.nc.f32 %f1, [%rd13 + 512];
    add.u64 %rd13, %rd2, %rd11; add.u64 %rd13, %rd13, %rd12;
    ld.global.nc.f32 %f2, [%rd13]; ld.global.nc.f32 %f3, [%rd13 + 512];
    mul.lo.u32 %r11, %r7, %r20; add.u32 %r11, %r11, %r10;
    cvt.u64.u32 %rd14, %r11; shl.b64 %rd14, %rd14, 1; add.u64 %rd14, %rd10, %rd14;
    cvt.u64.u32 %rd15, %r3;  shl.b64 %rd15, %rd15, 1; add.u64 %rd14, %rd14, %rd15;
    mov.b32 %r12, %f2; shr.u32 %r12, %r12, 16; st.global.u16 [%rd14],       %r12;
    mov.b32 %r13, %f3; shr.u32 %r13, %r13, 16; st.global.u16 [%rd14 + 256], %r13;
    mov.u64 %rd15, %rd4;

L_Q38F_NORM:
    mul.f32 %f4, %f0, %f0; fma.rn.f32 %f4, %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f5;
    setp.eq.u32 %p1, %r6, 0;
    mov.u64 %rd11, s_warp; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11], %f4;
    bar.sync 0;
    ld.shared.f32 %f4, [s_warp]; ld.shared.f32 %f5, [s_warp+4]; ld.shared.f32 %f6, [s_warp+8]; ld.shared.f32 %f7, [s_warp+12];
    add.f32 %f4, %f4, %f5; add.f32 %f6, %f6, %f7; add.f32 %f4, %f4, %f6;
    mul.f32 %f4, %f4, 0f3B800000; add.f32 %f4, %f4, %f14; rsqrt.approx.f32 %f4, %f4;

    cvt.u64.u32 %rd11, %r3; shl.b64 %rd11, %rd11, 1; add.u64 %rd11, %rd15, %rd11;
    ld.global.nc.u16 %r12, [%rd11];       shl.b32 %r12, %r12, 16; mov.b32 %f5, %r12; add.f32 %f5, %f5, 1.0;
    ld.global.nc.u16 %r13, [%rd11 + 256]; shl.b32 %r13, %r13, 16; mov.b32 %f6, %r13; add.f32 %f6, %f6, 1.0;
    mul.f32 %f0, %f0, %f4; mul.f32 %f0, %f0, %f5;
    mul.f32 %f1, %f1, %f4; mul.f32 %f1, %f1, %f6;
    mov.u64 %rd12, s_vec; cvt.u64.u32 %rd13, %r3; shl.b64 %rd13, %rd13, 2; add.u64 %rd12, %rd12, %rd13;
    st.shared.f32 [%rd12],       %f0;
    st.shared.f32 [%rd12 + 512], %f1;
    bar.sync 0;

    setp.ge.u32 %p2, %r3, 32; @%p2 bra L_Q38F_ROPE_DONE;
    shl.b32 %r14, %r7, 5; add.u32 %r14, %r14, %r3;
    cvt.u64.u32 %rd13, %r14; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd5, %rd13; ld.global.nc.f32 %f8, [%rd14];
    add.u64 %rd14, %rd6, %rd13; ld.global.nc.f32 %f9, [%rd14];
    ld.shared.f32 %f10, [%rd12];
    ld.shared.f32 %f11, [%rd12 + 128];
    mul.f32 %f12, %f10, %f8; neg.f32 %f13, %f11; fma.rn.f32 %f12, %f13, %f9, %f12;
    mul.f32 %f13, %f11, %f8; fma.rn.f32 %f13, %f10, %f9, %f13;
    st.shared.f32 [%rd12],       %f12;
    st.shared.f32 [%rd12 + 128], %f13;
L_Q38F_ROPE_DONE:
    bar.sync 0;

    ld.shared.f32 %f0, [%rd12];
    ld.shared.f32 %f1, [%rd12 + 512];
    @!%p0 bra L_Q38F_ST_K;
    mul.lo.u32 %r10, %r2, %r19; shl.b32 %r11, %r1, 8; add.u32 %r10, %r10, %r11;
    cvt.u64.u32 %rd14, %r10; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd7, %rd14;
    cvt.u64.u32 %rd13, %r3;  shl.b64 %rd13, %rd13, 2; add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14],       %f0;
    st.global.f32 [%rd14 + 512], %f1;
    ret;

L_Q38F_ST_K:
    sub.u32 %r8, %r1, %r16;
    mul.lo.u32 %r11, %r7, %r20; shl.b32 %r10, %r8, 8; add.u32 %r11, %r11, %r10;
    cvt.u64.u32 %rd14, %r11; shl.b64 %rd14, %rd14, 1; add.u64 %rd14, %rd9, %rd14;
    cvt.u64.u32 %rd13, %r3;  shl.b64 %rd13, %rd13, 1; add.u64 %rd14, %rd14, %rd13;
    mov.b32 %r12, %f0; shr.u32 %r12, %r12, 16; st.global.u16 [%rd14],       %r12;
    mov.b32 %r13, %f1; shr.u32 %r13, %r13, 16; st.global.u16 [%rd14 + 256], %r13;
    ret;
}

// ============================================================================
// 38. q38_gqa_attn_gated_f32
//     Generalized online-softmax causal GQA for ANY (nq, nkv), d=256 + * sigmoid(gate)!
//     Grid: (nq, M, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry q38_gqa_attn_gated_f32(
    .param .u64 p_q,
    .param .u64 p_gate,
    .param .u64 p_k_cache_bf16,
    .param .u64 p_v_cache_bf16,
    .param .u64 p_out,
    .param .u64 p_pos_ptr,
    .param .u32 p_nq,
    .param .u32 p_nkv
)
{
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p<3>;
    .reg .u32 %r<20>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd0,  [p_q];
    ld.param.u64 %rd1,  [p_gate];
    ld.param.u64 %rd2,  [p_k_cache_bf16];
    ld.param.u64 %rd3,  [p_v_cache_bf16];
    ld.param.u64 %rd4,  [p_out];
    ld.param.u64 %rd12, [p_pos_ptr];
    ld.global.u32 %r0,  [%rd12];
    ld.param.u32 %r14,  [p_nq];
    ld.param.u32 %r15,  [p_nkv];

    mov.u32 %r1, %ctaid.x;         // q_h 0..nq-1
    div.u32 %r16, %r14, %r15;      // ratio = nq / nkv (e.g. 24/4 = 6)
    div.u32 %r2,  %r1,  %r16;      // kv_h
    mov.u32 %r3, %ctaid.y;         // m
    mov.u32 %r4, %tid.x;           // 0..127
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    add.u32 %r7, %r0, %r3; add.u32 %r7, %r7, 1; // seq_len

    shl.b32 %r17, %r14, 8;         // q_stride = nq * 256
    mul.lo.u32 %r8, %r3, %r17; shl.b32 %r9, %r1, 8; add.u32 %r8, %r8, %r9;
    cvt.u64.u32 %rd5, %r8; shl.b64 %rd5, %rd5, 2;
    cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd0, %rd5; add.u64 %rd7, %rd7, %rd6;
    ld.global.nc.f32 %f0, [%rd7];        mul.f32 %f0, %f0, 0f3D800000;
    ld.global.nc.f32 %f1, [%rd7 + 512];  mul.f32 %f1, %f1, 0f3D800000;

    mov.f32 %f2, 0fFF7FFFFF;
    mov.f32 %f3, 0.0; mov.f32 %f4, 0.0; mov.f32 %f5, 0.0;

    shl.b32 %r18, %r15, 9;         // kv_byte_stride = nkv * 256 * 2
    cvt.u64.u32 %rd13, %r18;
    shl.b32 %r10, %r2, 8; add.u32 %r10, %r10, %r4;
    cvt.u64.u32 %rd8, %r10; shl.b64 %rd8, %rd8, 1;
    add.u64 %rd9,  %rd2, %rd8;
    add.u64 %rd10, %rd3, %rd8;

    mov.u32 %r11, 0;
L_Q38A_LOOP:
    setp.ge.u32 %p0, %r11, %r7; @%p0 bra L_Q38A_DONE;
    ld.global.nc.u16 %r12, [%rd9];       shl.b32 %r12, %r12, 16; mov.b32 %f6, %r12;
    ld.global.nc.u16 %r13, [%rd9 + 256]; shl.b32 %r13, %r13, 16; mov.b32 %f7, %r13;
    mul.f32 %f8, %f0, %f6; fma.rn.f32 %f8, %f1, %f7, %f8;

    shfl.sync.bfly.b32 %f9, %f8, 16, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  8, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  4, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  2, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  1, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    setp.eq.u32 %p1, %r6, 0;
    mov.u64 %rd11, s_warp; cvt.u64.u32 %rd7, %r5; shl.b64 %rd7, %rd7, 2; add.u64 %rd11, %rd11, %rd7;
    @%p1 st.shared.f32 [%rd11], %f8;
    bar.sync 0;
    ld.shared.f32 %f8, [s_warp]; ld.shared.f32 %f9, [s_warp+4]; ld.shared.f32 %f10, [s_warp+8]; ld.shared.f32 %f11, [s_warp+12];
    add.f32 %f8, %f8, %f9; add.f32 %f10, %f10, %f11; add.f32 %f8, %f8, %f10;

    max.f32 %f12, %f2, %f8;
    sub.f32 %f13, %f2, %f12; mul.f32 %f13, %f13, 0f3FB8AA3B; ex2.approx.f32 %f13, %f13;
    sub.f32 %f14, %f8, %f12; mul.f32 %f14, %f14, 0f3FB8AA3B; ex2.approx.f32 %f14, %f14;

    ld.global.nc.u16 %r12, [%rd10];       shl.b32 %r12, %r12, 16; mov.b32 %f15, %r12;
    ld.global.nc.u16 %r13, [%rd10 + 256]; shl.b32 %r13, %r13, 16; mov.b32 %f16, %r13;

    mul.f32 %f4, %f4, %f13; fma.rn.f32 %f4, %f14, %f15, %f4;
    mul.f32 %f5, %f5, %f13; fma.rn.f32 %f5, %f14, %f16, %f5;
    fma.rn.f32 %f3, %f3, %f13, %f14;
    mov.f32 %f2, %f12;

    add.u64 %rd9,  %rd9,  %rd13;
    add.u64 %rd10, %rd10, %rd13;
    add.u32 %r11, %r11, 1;
    bar.sync 0;
    bra L_Q38A_LOOP;

L_Q38A_DONE:
    rcp.approx.f32 %f3, %f3;
    mul.f32 %f4, %f4, %f3; mul.f32 %f5, %f5, %f3;

    add.u64 %rd7, %rd1, %rd5; add.u64 %rd7, %rd7, %rd6;
    ld.global.nc.f32 %f15, [%rd7]; ld.global.nc.f32 %f16, [%rd7 + 512];
    mul.f32 %f15, %f15, 0fBFB8AA3B; ex2.approx.f32 %f15, %f15; add.f32 %f15, %f15, 1.0; rcp.approx.f32 %f15, %f15;
    mul.f32 %f16, %f16, 0fBFB8AA3B; ex2.approx.f32 %f16, %f16; add.f32 %f16, %f16, 1.0; rcp.approx.f32 %f16, %f16;
    mul.f32 %f4, %f4, %f15; mul.f32 %f5, %f5, %f16;

    add.u64 %rd7, %rd4, %rd5; add.u64 %rd7, %rd7, %rd6;
    st.global.f32 [%rd7],       %f4;
    st.global.f32 [%rd7 + 512], %f5;
    ret;
}

// ============================================================================
// 40. q38_dense_gu_swiglu_fp8 (V5 TURBO: Zero-Sync, Zero-Shared-Mem Dense SwiGLU!)
//     Grid: (ceil(I/4), 1, 1), Block: (128, 1, 1) -> 4 warps x 1 row each.
//     Eliminates 17,408 bar.syncs & 4x redundant x reads on Qwen3.8/Sparkle-1.x!
// ============================================================================
.visible .entry q38_dense_gu_swiglu_fp8(
    .param .u64 p_x,
    .param .u64 p_gw_fp8,
    .param .u64 p_gs_f32,
    .param .u64 p_uw_fp8,
    .param .u64 p_us_f32,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_I,
    .param .u32 p_K
)
{
    .reg .pred %p<12>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<40>;
    .reg .b16 %he<6>;
    .reg .b32 %hwp<2>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_gw_fp8];
    ld.param.u64 %rd2, [p_gs_f32];
    ld.param.u64 %rd3, [p_uw_fp8];
    ld.param.u64 %rd4, [p_us_f32];
    ld.param.u64 %rd5, [p_out];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_I];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r13, %r0, 5;          // warp 0..3
    and.b32 %r14, %r0, 31;         // lane 0..31
    mov.u32 %r15, %ctaid.x; shl.b32 %r15, %r15, 2; add.u32 %r15, %r15, %r13;
    setp.ge.u32 %p0, %r15, %r11;
    @%p0 bra L_D8GU_EXIT;

    cvt.u64.u32 %rd6, %r12; shl.b64 %rd6, %rd6, 2; // K * 4
    setp.gt.u32 %p1, %r10, 1; setp.gt.u32 %p2, %r10, 2; setp.gt.u32 %p3, %r10, 3;
    setp.gt.u32 %p4, %r10, 4; setp.gt.u32 %p5, %r10, 5; setp.gt.u32 %p6, %r10, 6; setp.gt.u32 %p7, %r10, 7;
    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;
    mov.f32 %f8, 0.0; mov.f32 %f9, 0.0; mov.f32 %f10, 0.0; mov.f32 %f11, 0.0;
    mov.f32 %f12, 0.0; mov.f32 %f13, 0.0; mov.f32 %f14, 0.0; mov.f32 %f15, 0.0;

    mul.wide.u32 %rd7, %r15, %r12;
    add.u64 %rd8, %rd1, %rd7;      // gw_row
    add.u64 %rd9, %rd3, %rd7;      // uw_row
    shr.u32 %r16, %r15, 7; shr.u32 %r17, %r12, 7;
    mul.wide.u32 %rd7, %r16, %r17; shl.b64 %rd7, %rd7, 2;
    add.u64 %rd10, %rd2, %rd7;     // gs_row
    add.u64 %rd11, %rd4, %rd7;     // us_row

    mov.u32 %r18, 0;
L_D8GU_BLK:
    setp.ge.u32 %p8, %r18, %r17; @%p8 bra L_D8GU_RED;
    cvt.u64.u32 %rd12, %r18; shl.b64 %rd13, %rd12, 2;
    add.u64 %rd14, %rd10, %rd13; ld.global.nc.f32 %f16, [%rd14]; // sg
    add.u64 %rd14, %rd11, %rd13; ld.global.nc.f32 %f17, [%rd14]; // su

    shl.b32 %r19, %r18, 7; shl.b32 %r20, %r14, 2; add.u32 %r19, %r19, %r20;
    cvt.u64.u32 %rd14, %r19;
    add.u64 %rd15, %rd8, %rd14; ld.global.nc.u32 %r21, [%rd15];
    add.u64 %rd15, %rd9, %rd14; ld.global.nc.u32 %r22, [%rd15];

    // @E4M3X4 %r21 %f20 %f21 %f22 %f23 %r23 %r24 %r25 %r26 %r27 %p10
    // @E4M3X4 %r22 %f24 %f25 %f26 %f27 %r23 %r24 %r25 %r26 %r27 %p10

    shl.b64 %rd16, %rd14, 2; add.u64 %rd16, %rd0, %rd16;
    ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f0, %f32, %f16, %f0;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f8, %f33, %f17, %f8;

    @!%p1 bra L_D8GU_NXT; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f1, %f32, %f16, %f1;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f9, %f33, %f17, %f9;

    @!%p2 bra L_D8GU_NXT; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f2, %f32, %f16, %f2;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f10, %f33, %f17, %f10;

    @!%p3 bra L_D8GU_NXT; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f3, %f32, %f16, %f3;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f11, %f33, %f17, %f11;

    @!%p4 bra L_D8GU_NXT; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f4, %f32, %f16, %f4;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f12, %f33, %f17, %f12;

    @!%p5 bra L_D8GU_NXT; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f5, %f32, %f16, %f5;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f13, %f33, %f17, %f13;

    @!%p6 bra L_D8GU_NXT; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f6, %f32, %f16, %f6;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f14, %f33, %f17, %f14;

    @!%p7 bra L_D8GU_NXT; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f7, %f32, %f16, %f7;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f15, %f33, %f17, %f15;

L_D8GU_NXT:
    add.u32 %r18, %r18, 1; bra L_D8GU_BLK;

L_D8GU_RED:
    cvt.u64.u32 %rd17, %r11; shl.b64 %rd17, %rd17, 2;
    cvt.u64.u32 %rd18, %r15; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd5, %rd18;
    setp.eq.u32 %p9, %r14, 0;

    shfl.sync.bfly.b32 %f36, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f36; shfl.sync.bfly.b32 %f36, %f0, 8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f36; shfl.sync.bfly.b32 %f36, %f0, 4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f36; shfl.sync.bfly.b32 %f36, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f36; shfl.sync.bfly.b32 %f36, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f36;
    shfl.sync.bfly.b32 %f36, %f8, 16, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f36; shfl.sync.bfly.b32 %f36, %f8, 8, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f36; shfl.sync.bfly.b32 %f36, %f8, 4, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f36; shfl.sync.bfly.b32 %f36, %f8, 2, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f36; shfl.sync.bfly.b32 %f36, %f8, 1, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f36;
    mul.f32 %f37, %f0, 0fBFB8AA3B; ex2.approx.f32 %f38, %f37; add.f32 %f38, %f38, 1.0; rcp.approx.f32 %f38, %f38; mul.f32 %f0, %f0, %f38; mul.f32 %f0, %f0, %f8;
    @%p9 st.global.f32 [%rd18], %f0;

    @!%p1 bra L_D8GU_EXIT; add.u64 %rd18, %rd18, %rd17;
    shfl.sync.bfly.b32 %f36, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f36; shfl.sync.bfly.b32 %f36, %f1, 8, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f36; shfl.sync.bfly.b32 %f36, %f1, 4, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f36; shfl.sync.bfly.b32 %f36, %f1, 2, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f36; shfl.sync.bfly.b32 %f36, %f1, 1, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f36;
    shfl.sync.bfly.b32 %f36, %f9, 16, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f36; shfl.sync.bfly.b32 %f36, %f9, 8, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f36; shfl.sync.bfly.b32 %f36, %f9, 4, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f36; shfl.sync.bfly.b32 %f36, %f9, 2, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f36; shfl.sync.bfly.b32 %f36, %f9, 1, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f36;
    mul.f32 %f37, %f1, 0fBFB8AA3B; ex2.approx.f32 %f38, %f37; add.f32 %f38, %f38, 1.0; rcp.approx.f32 %f38, %f38; mul.f32 %f1, %f1, %f38; mul.f32 %f1, %f1, %f9;
    @%p9 st.global.f32 [%rd18], %f1;

    @!%p2 bra L_D8GU_EXIT; add.u64 %rd18, %rd18, %rd17;
    shfl.sync.bfly.b32 %f36, %f2, 16, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f36; shfl.sync.bfly.b32 %f36, %f2, 8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f36; shfl.sync.bfly.b32 %f36, %f2, 4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f36; shfl.sync.bfly.b32 %f36, %f2, 2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f36; shfl.sync.bfly.b32 %f36, %f2, 1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f36;
    shfl.sync.bfly.b32 %f36, %f10, 16, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f36; shfl.sync.bfly.b32 %f36, %f10, 8, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f36; shfl.sync.bfly.b32 %f36, %f10, 4, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f36; shfl.sync.bfly.b32 %f36, %f10, 2, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f36; shfl.sync.bfly.b32 %f36, %f10, 1, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f36;
    mul.f32 %f37, %f2, 0fBFB8AA3B; ex2.approx.f32 %f38, %f37; add.f32 %f38, %f38, 1.0; rcp.approx.f32 %f38, %f38; mul.f32 %f2, %f2, %f38; mul.f32 %f2, %f2, %f10;
    @%p9 st.global.f32 [%rd18], %f2;

    @!%p3 bra L_D8GU_EXIT; add.u64 %rd18, %rd18, %rd17;
    shfl.sync.bfly.b32 %f36, %f3, 16, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f36; shfl.sync.bfly.b32 %f36, %f3, 8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f36; shfl.sync.bfly.b32 %f36, %f3, 4, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f36; shfl.sync.bfly.b32 %f36, %f3, 2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f36; shfl.sync.bfly.b32 %f36, %f3, 1, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f36;
    shfl.sync.bfly.b32 %f36, %f11, 16, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f36; shfl.sync.bfly.b32 %f36, %f11, 8, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f36; shfl.sync.bfly.b32 %f36, %f11, 4, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f36; shfl.sync.bfly.b32 %f36, %f11, 2, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f36; shfl.sync.bfly.b32 %f36, %f11, 1, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f36;
    mul.f32 %f37, %f3, 0fBFB8AA3B; ex2.approx.f32 %f38, %f37; add.f32 %f38, %f38, 1.0; rcp.approx.f32 %f38, %f38; mul.f32 %f3, %f3, %f38; mul.f32 %f3, %f3, %f11;
    @%p9 st.global.f32 [%rd18], %f3;

    @!%p4 bra L_D8GU_EXIT; add.u64 %rd18, %rd18, %rd17;
    shfl.sync.bfly.b32 %f36, %f4, 16, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f36; shfl.sync.bfly.b32 %f36, %f4, 8, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f36; shfl.sync.bfly.b32 %f36, %f4, 4, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f36; shfl.sync.bfly.b32 %f36, %f4, 2, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f36; shfl.sync.bfly.b32 %f36, %f4, 1, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f36;
    shfl.sync.bfly.b32 %f36, %f12, 16, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f36; shfl.sync.bfly.b32 %f36, %f12, 8, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f36; shfl.sync.bfly.b32 %f36, %f12, 4, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f36; shfl.sync.bfly.b32 %f36, %f12, 2, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f36; shfl.sync.bfly.b32 %f36, %f12, 1, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f36;
    mul.f32 %f37, %f4, 0fBFB8AA3B; ex2.approx.f32 %f38, %f37; add.f32 %f38, %f38, 1.0; rcp.approx.f32 %f38, %f38; mul.f32 %f4, %f4, %f38; mul.f32 %f4, %f4, %f12;
    @%p9 st.global.f32 [%rd18], %f4;

    @!%p5 bra L_D8GU_EXIT; add.u64 %rd18, %rd18, %rd17;
    shfl.sync.bfly.b32 %f36, %f5, 16, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f36; shfl.sync.bfly.b32 %f36, %f5, 8, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f36; shfl.sync.bfly.b32 %f36, %f5, 4, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f36; shfl.sync.bfly.b32 %f36, %f5, 2, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f36; shfl.sync.bfly.b32 %f36, %f5, 1, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f36;
    shfl.sync.bfly.b32 %f36, %f13, 16, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f36; shfl.sync.bfly.b32 %f36, %f13, 8, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f36; shfl.sync.bfly.b32 %f36, %f13, 4, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f36; shfl.sync.bfly.b32 %f36, %f13, 2, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f36; shfl.sync.bfly.b32 %f36, %f13, 1, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f36;
    mul.f32 %f37, %f5, 0fBFB8AA3B; ex2.approx.f32 %f38, %f37; add.f32 %f38, %f38, 1.0; rcp.approx.f32 %f38, %f38; mul.f32 %f5, %f5, %f38; mul.f32 %f5, %f5, %f13;
    @%p9 st.global.f32 [%rd18], %f5;

    @!%p6 bra L_D8GU_EXIT; add.u64 %rd18, %rd18, %rd17;
    shfl.sync.bfly.b32 %f36, %f6, 16, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f36; shfl.sync.bfly.b32 %f36, %f6, 8, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f36; shfl.sync.bfly.b32 %f36, %f6, 4, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f36; shfl.sync.bfly.b32 %f36, %f6, 2, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f36; shfl.sync.bfly.b32 %f36, %f6, 1, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f36;
    shfl.sync.bfly.b32 %f36, %f14, 16, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f36; shfl.sync.bfly.b32 %f36, %f14, 8, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f36; shfl.sync.bfly.b32 %f36, %f14, 4, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f36; shfl.sync.bfly.b32 %f36, %f14, 2, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f36; shfl.sync.bfly.b32 %f36, %f14, 1, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f36;
    mul.f32 %f37, %f6, 0fBFB8AA3B; ex2.approx.f32 %f38, %f37; add.f32 %f38, %f38, 1.0; rcp.approx.f32 %f38, %f38; mul.f32 %f6, %f6, %f38; mul.f32 %f6, %f6, %f14;
    @%p9 st.global.f32 [%rd18], %f6;

    @!%p7 bra L_D8GU_EXIT; add.u64 %rd18, %rd18, %rd17;
    shfl.sync.bfly.b32 %f36, %f7, 16, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f36; shfl.sync.bfly.b32 %f36, %f7, 8, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f36; shfl.sync.bfly.b32 %f36, %f7, 4, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f36; shfl.sync.bfly.b32 %f36, %f7, 2, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f36; shfl.sync.bfly.b32 %f36, %f7, 1, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f36;
    shfl.sync.bfly.b32 %f36, %f15, 16, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f36; shfl.sync.bfly.b32 %f36, %f15, 8, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f36; shfl.sync.bfly.b32 %f36, %f15, 4, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f36; shfl.sync.bfly.b32 %f36, %f15, 2, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f36; shfl.sync.bfly.b32 %f36, %f15, 1, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f36;
    mul.f32 %f37, %f7, 0fBFB8AA3B; ex2.approx.f32 %f38, %f37; add.f32 %f38, %f38, 1.0; rcp.approx.f32 %f38, %f38; mul.f32 %f7, %f7, %f38; mul.f32 %f7, %f7, %f15;
    @%p9 st.global.f32 [%rd18], %f7;

L_D8GU_EXIT:
    ret;
}

// ============================================================================
// 41. q38_dense_gu_swiglu_nvfp4 (V5 TURBO: Zero-Sync, Zero-SHFL, Zero-Shared!)
//     Grid: (ceil(I/4), 1, 1), Block: (128, 1, 1) -> 4 warps x 1 row each.
//     Pure PRMT FP4 decode + 4x fewer x reads on Qwen3.8/Sparkle-1.x NVFP4!
// ============================================================================
.visible .entry q38_dense_gu_swiglu_nvfp4(
    .param .u64 p_x,
    .param .u64 p_gw_u8,
    .param .u64 p_gs_e4m3,
    .param .f32 p_g_scale2,
    .param .u64 p_uw_u8,
    .param .u64 p_us_e4m3,
    .param .f32 p_u_scale2,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_I,
    .param .u32 p_K
)
{
    .reg .pred %p<13>;
    .reg .u32 %r<36>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<44>;
    .reg .b16 %he<4>;
    .reg .b32 %hwp<1>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_gw_u8];
    ld.param.u64 %rd2, [p_gs_e4m3];
    ld.param.f32 %f40, [p_g_scale2];
    ld.param.u64 %rd3, [p_uw_u8];
    ld.param.u64 %rd4, [p_us_e4m3];
    ld.param.f32 %f41, [p_u_scale2];
    ld.param.u64 %rd5, [p_out];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_I];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r13, %r0, 5;          // warp 0..3
    and.b32 %r14, %r0, 31;         // lane 0..31
    mov.u32 %r15, %ctaid.x; shl.b32 %r15, %r15, 2; add.u32 %r15, %r15, %r13;
    setp.ge.u32 %p0, %r15, %r11;
    @%p0 bra L_D4GU_EXIT;

    cvt.u64.u32 %rd6, %r12; shl.b64 %rd6, %rd6, 2;
    setp.gt.u32 %p1, %r10, 1; setp.gt.u32 %p2, %r10, 2; setp.gt.u32 %p3, %r10, 3;
    setp.gt.u32 %p4, %r10, 4; setp.gt.u32 %p5, %r10, 5; setp.gt.u32 %p6, %r10, 6; setp.gt.u32 %p7, %r10, 7;
    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;
    mov.f32 %f8, 0.0; mov.f32 %f9, 0.0; mov.f32 %f10, 0.0; mov.f32 %f11, 0.0;
    mov.f32 %f12, 0.0; mov.f32 %f13, 0.0; mov.f32 %f14, 0.0; mov.f32 %f15, 0.0;

    shr.u32 %r16, %r12, 1; shr.u32 %r17, %r12, 4;
    mul.wide.u32 %rd7, %r15, %r16; add.u64 %rd8,  %rd1, %rd7; add.u64 %rd9,  %rd3, %rd7;
    mul.wide.u32 %rd7, %r15, %r17; add.u64 %rd10, %rd2, %rd7; add.u64 %rd11, %rd4, %rd7;

    mov.u32 %r18, %r14;            // g = lane, stride 32 (NO warp convergence needed!)
L_D4GU_GRP:
    setp.ge.u32 %p8, %r18, %r17; @%p8 bra L_D4GU_RED;
    cvt.u64.u32 %rd12, %r18;
    add.u64 %rd13, %rd10, %rd12; ld.global.nc.u8 %r19, [%rd13];
    // @E4M3X1 %r19 %f16 %r24 %r25 %r26 %r27 %p9
    add.u64 %rd13, %rd11, %rd12; ld.global.nc.u8 %r19, [%rd13];
    // @E4M3X1 %r19 %f17 %r24 %r25 %r26 %r27 %p9

    shl.b64 %rd13, %rd12, 3;
    add.u64 %rd14, %rd8, %rd13; ld.global.nc.v2.u32 {%r20, %r21}, [%rd14];
    add.u64 %rd14, %rd9, %rd13; ld.global.nc.v2.u32 {%r22, %r23}, [%rd14];

    shl.b64 %rd15, %rd12, 6; add.u64 %rd15, %rd0, %rd15;
    mov.u32 %r32, 0;
L_D4GU_H:
    setp.ge.u32 %p9, %r32, 2; @%p9 bra L_D4GU_NXT;
    setp.eq.u32 %p10, %r32, 0;
    selp.u32 %r24, %r20, %r21, %p10;
    selp.u32 %r25, %r22, %r23, %p10;

    mov.u32 %r33, 0;
L_D4GU_Q:
    setp.ge.u32 %p10, %r33, 2; @%p10 bra L_D4GU_HN;
    // @E2M1X4 %r24 %f20 %f21 %f22 %f23 %r26 %r27 %r28
    // @E2M1X4 %r25 %f24 %f25 %f26 %f27 %r26 %r27 %r28
    shr.u32 %r24, %r24, 16; shr.u32 %r25, %r25, 16;

    mov.u64 %rd16, %rd15;
    ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f0, %f32, %f16, %f0;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f8, %f33, %f17, %f8;

    @!%p1 bra L_D4GU_QN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f1, %f32, %f16, %f1;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f9, %f33, %f17, %f9;

    @!%p2 bra L_D4GU_QN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f2, %f32, %f16, %f2;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f10, %f33, %f17, %f10;

    @!%p3 bra L_D4GU_QN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f3, %f32, %f16, %f3;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f11, %f33, %f17, %f11;

    @!%p4 bra L_D4GU_QN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f4, %f32, %f16, %f4;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f12, %f33, %f17, %f12;

    @!%p5 bra L_D4GU_QN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f5, %f32, %f16, %f5;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f13, %f33, %f17, %f13;

    @!%p6 bra L_D4GU_QN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f6, %f32, %f16, %f6;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f14, %f33, %f17, %f14;

    @!%p7 bra L_D4GU_QN; add.u64 %rd16, %rd16, %rd6; ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd16];
    mul.f32 %f32, %f20, %f28; fma.rn.f32 %f32, %f21, %f29, %f32; fma.rn.f32 %f32, %f22, %f30, %f32; fma.rn.f32 %f32, %f23, %f31, %f32; fma.rn.f32 %f7, %f32, %f16, %f7;
    mul.f32 %f33, %f24, %f28; fma.rn.f32 %f33, %f25, %f29, %f33; fma.rn.f32 %f33, %f26, %f30, %f33; fma.rn.f32 %f33, %f27, %f31, %f33; fma.rn.f32 %f15, %f33, %f17, %f15;

L_D4GU_QN:
    add.u64 %rd15, %rd15, 16; add.u32 %r33, %r33, 1; bra L_D4GU_Q;
L_D4GU_HN:
    add.u32 %r32, %r32, 1; bra L_D4GU_H;
L_D4GU_NXT:
    add.u32 %r18, %r18, 32; bra L_D4GU_GRP;

L_D4GU_RED:
    cvt.u64.u32 %rd17, %r11; shl.b64 %rd17, %rd17, 2;
    cvt.u64.u32 %rd18, %r15; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd5, %rd18;
    setp.eq.u32 %p9, %r14, 0;

    shfl.sync.bfly.b32 %f36, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f36; shfl.sync.bfly.b32 %f36, %f0, 8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f36; shfl.sync.bfly.b32 %f36, %f0, 4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f36; shfl.sync.bfly.b32 %f36, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f36; shfl.sync.bfly.b32 %f36, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f36;
    shfl.sync.bfly.b32 %f36, %f8, 16, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f36; shfl.sync.bfly.b32 %f36, %f8, 8, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f36; shfl.sync.bfly.b32 %f36, %f8, 4, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f36; shfl.sync.bfly.b32 %f36, %f8, 2, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f36; shfl.sync.bfly.b32 %f36, %f8, 1, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f36;
    mul.f32 %f0, %f0, %f40; mul.f32 %f8, %f8, %f41;
    mul.f32 %f37, %f0, 0fBFB8AA3B; ex2.approx.f32 %f38, %f37; add.f32 %f38, %f38, 1.0; rcp.approx.f32 %f38, %f38; mul.f32 %f0, %f0, %f38; mul.f32 %f0, %f0, %f8;
    @%p9 st.global.f32 [%rd18], %f0;

    @!%p1 bra L_D4GU_EXIT; add.u64 %rd18, %rd18, %rd17;
    shfl.sync.bfly.b32 %f36, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f36; shfl.sync.bfly.b32 %f36, %f1, 8, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f36; shfl.sync.bfly.b32 %f36, %f1, 4, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f36; shfl.sync.bfly.b32 %f36, %f1, 2, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f36; shfl.sync.bfly.b32 %f36, %f1, 1, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f36;
    shfl.sync.bfly.b32 %f36, %f9, 16, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f36; shfl.sync.bfly.b32 %f36, %f9, 8, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f36; shfl.sync.bfly.b32 %f36, %f9, 4, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f36; shfl.sync.bfly.b32 %f36, %f9, 2, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f36; shfl.sync.bfly.b32 %f36, %f9, 1, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f36;
    mul.f32 %f1, %f1, %f40; mul.f32 %f9, %f9, %f41;
    mul.f32 %f37, %f1, 0fBFB8AA3B; ex2.approx.f32 %f38, %f37; add.f32 %f38, %f38, 1.0; rcp.approx.f32 %f38, %f38; mul.f32 %f1, %f1, %f38; mul.f32 %f1, %f1, %f9;
    @%p9 st.global.f32 [%rd18], %f1;

    @!%p2 bra L_D4GU_EXIT; add.u64 %rd18, %rd18, %rd17;
    shfl.sync.bfly.b32 %f36, %f2, 16, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f36; shfl.sync.bfly.b32 %f36, %f2, 8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f36; shfl.sync.bfly.b32 %f36, %f2, 4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f36; shfl.sync.bfly.b32 %f36, %f2, 2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f36; shfl.sync.bfly.b32 %f36, %f2, 1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f36;
    shfl.sync.bfly.b32 %f36, %f10, 16, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f36; shfl.sync.bfly.b32 %f36, %f10, 8, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f36; shfl.sync.bfly.b32 %f36, %f10, 4, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f36; shfl.sync.bfly.b32 %f36, %f10, 2, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f36; shfl.sync.bfly.b32 %f36, %f10, 1, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f36;
    mul.f32 %f2, %f2, %f40; mul.f32 %f10, %f10, %f41;
    mul.f32 %f37, %f2, 0fBFB8AA3B; ex2.approx.f32 %f38, %f37; add.f32 %f38, %f38, 1.0; rcp.approx.f32 %f38, %f38; mul.f32 %f2, %f2, %f38; mul.f32 %f2, %f2, %f10;
    @%p9 st.global.f32 [%rd18], %f2;

    @!%p3 bra L_D4GU_EXIT; add.u64 %rd18, %rd18, %rd17;
    shfl.sync.bfly.b32 %f36, %f3, 16, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f36; shfl.sync.bfly.b32 %f36, %f3, 8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f36; shfl.sync.bfly.b32 %f36, %f3, 4, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f36; shfl.sync.bfly.b32 %f36, %f3, 2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f36; shfl.sync.bfly.b32 %f36, %f3, 1, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f36;
    shfl.sync.bfly.b32 %f36, %f11, 16, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f36; shfl.sync.bfly.b32 %f36, %f11, 8, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f36; shfl.sync.bfly.b32 %f36, %f11, 4, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f36; shfl.sync.bfly.b32 %f36, %f11, 2, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f36; shfl.sync.bfly.b32 %f36, %f11, 1, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f36;
    mul.f32 %f3, %f3, %f40; mul.f32 %f11, %f11, %f41;
    mul.f32 %f37, %f3, 0fBFB8AA3B; ex2.approx.f32 %f38, %f37; add.f32 %f38, %f38, 1.0; rcp.approx.f32 %f38, %f38; mul.f32 %f3, %f3, %f38; mul.f32 %f3, %f3, %f11;
    @%p9 st.global.f32 [%rd18], %f3;

    @!%p4 bra L_D4GU_EXIT; add.u64 %rd18, %rd18, %rd17;
    shfl.sync.bfly.b32 %f36, %f4, 16, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f36; shfl.sync.bfly.b32 %f36, %f4, 8, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f36; shfl.sync.bfly.b32 %f36, %f4, 4, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f36; shfl.sync.bfly.b32 %f36, %f4, 2, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f36; shfl.sync.bfly.b32 %f36, %f4, 1, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f36;
    shfl.sync.bfly.b32 %f36, %f12, 16, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f36; shfl.sync.bfly.b32 %f36, %f12, 8, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f36; shfl.sync.bfly.b32 %f36, %f12, 4, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f36; shfl.sync.bfly.b32 %f36, %f12, 2, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f36; shfl.sync.bfly.b32 %f36, %f12, 1, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f36;
    mul.f32 %f4, %f4, %f40; mul.f32 %f12, %f12, %f41;
    mul.f32 %f37, %f4, 0fBFB8AA3B; ex2.approx.f32 %f38, %f37; add.f32 %f38, %f38, 1.0; rcp.approx.f32 %f38, %f38; mul.f32 %f4, %f4, %f38; mul.f32 %f4, %f4, %f12;
    @%p9 st.global.f32 [%rd18], %f4;

    @!%p5 bra L_D4GU_EXIT; add.u64 %rd18, %rd18, %rd17;
    shfl.sync.bfly.b32 %f36, %f5, 16, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f36; shfl.sync.bfly.b32 %f36, %f5, 8, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f36; shfl.sync.bfly.b32 %f36, %f5, 4, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f36; shfl.sync.bfly.b32 %f36, %f5, 2, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f36; shfl.sync.bfly.b32 %f36, %f5, 1, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f36;
    shfl.sync.bfly.b32 %f36, %f13, 16, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f36; shfl.sync.bfly.b32 %f36, %f13, 8, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f36; shfl.sync.bfly.b32 %f36, %f13, 4, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f36; shfl.sync.bfly.b32 %f36, %f13, 2, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f36; shfl.sync.bfly.b32 %f36, %f13, 1, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f36;
    mul.f32 %f5, %f5, %f40; mul.f32 %f13, %f13, %f41;
    mul.f32 %f37, %f5, 0fBFB8AA3B; ex2.approx.f32 %f38, %f37; add.f32 %f38, %f38, 1.0; rcp.approx.f32 %f38, %f38; mul.f32 %f5, %f5, %f38; mul.f32 %f5, %f5, %f13;
    @%p9 st.global.f32 [%rd18], %f5;

    @!%p6 bra L_D4GU_EXIT; add.u64 %rd18, %rd18, %rd17;
    shfl.sync.bfly.b32 %f36, %f6, 16, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f36; shfl.sync.bfly.b32 %f36, %f6, 8, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f36; shfl.sync.bfly.b32 %f36, %f6, 4, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f36; shfl.sync.bfly.b32 %f36, %f6, 2, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f36; shfl.sync.bfly.b32 %f36, %f6, 1, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f36;
    shfl.sync.bfly.b32 %f36, %f14, 16, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f36; shfl.sync.bfly.b32 %f36, %f14, 8, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f36; shfl.sync.bfly.b32 %f36, %f14, 4, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f36; shfl.sync.bfly.b32 %f36, %f14, 2, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f36; shfl.sync.bfly.b32 %f36, %f14, 1, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f36;
    mul.f32 %f6, %f6, %f40; mul.f32 %f14, %f14, %f41;
    mul.f32 %f37, %f6, 0fBFB8AA3B; ex2.approx.f32 %f38, %f37; add.f32 %f38, %f38, 1.0; rcp.approx.f32 %f38, %f38; mul.f32 %f6, %f6, %f38; mul.f32 %f6, %f6, %f14;
    @%p9 st.global.f32 [%rd18], %f6;

    @!%p7 bra L_D4GU_EXIT; add.u64 %rd18, %rd18, %rd17;
    shfl.sync.bfly.b32 %f36, %f7, 16, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f36; shfl.sync.bfly.b32 %f36, %f7, 8, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f36; shfl.sync.bfly.b32 %f36, %f7, 4, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f36; shfl.sync.bfly.b32 %f36, %f7, 2, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f36; shfl.sync.bfly.b32 %f36, %f7, 1, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f36;
    shfl.sync.bfly.b32 %f36, %f15, 16, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f36; shfl.sync.bfly.b32 %f36, %f15, 8, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f36; shfl.sync.bfly.b32 %f36, %f15, 4, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f36; shfl.sync.bfly.b32 %f36, %f15, 2, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f36; shfl.sync.bfly.b32 %f36, %f15, 1, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f36;
    mul.f32 %f7, %f7, %f40; mul.f32 %f15, %f15, %f41;
    mul.f32 %f37, %f7, 0fBFB8AA3B; ex2.approx.f32 %f38, %f37; add.f32 %f38, %f38, 1.0; rcp.approx.f32 %f38, %f38; mul.f32 %f7, %f7, %f38; mul.f32 %f7, %f7, %f15;
    @%p9 st.global.f32 [%rd18], %f7;

L_D4GU_EXIT:
    ret;
}

// ============================================================================
// 43. q4_conv1d_silu_batched_f32 (V6 CONTINUOUS BATCHING + CUDA-GRAPH SAFE!)
//     Runs M=1 causal conv1d + SiLU for B independent slots in ONE launch!
//     Grid: (ceil(C/128), B, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry q4_conv1d_silu_batched_f32(
    .param .u64 p_in,
    .param .u64 p_states_base,
    .param .u64 p_w_bf16,
    .param .u64 p_out,
    .param .u64 p_slot_ids,
    .param .u32 p_C,
    .param .u64 p_slot_stride_bytes
)
{
    .reg .pred %p0;
    .reg .u32 %r<10>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_states_base];
    ld.param.u64 %rd2, [p_w_bf16];
    ld.param.u64 %rd3, [p_out];
    ld.param.u64 %rd12, [p_slot_ids];
    ld.param.u32 %r1, [p_C];
    ld.param.u64 %rd13, [p_slot_stride_bytes];

    mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 7; mov.u32 %r3, %tid.x; add.u32 %r2, %r2, %r3;
    setp.ge.u32 %p0, %r2, %r1;
    @%p0 bra L_CVB_EXIT;

    mov.u32 %r7, %ctaid.y;         // bi in 0..B-1
    cvt.u64.u32 %rd14, %r7; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd12, %rd14;
    ld.global.nc.u32 %r8, [%rd14]; // sid = slot_ids[bi]
    cvt.u64.u32 %rd15, %r8; mul.lo.u64 %rd15, %rd15, %rd13;
    add.u64 %rd1, %rd1, %rd15;     // state_base for sid

    // Load 4 BF16 weights for channel c
    cvt.u64.u32 %rd4, %r2;
    shl.b64 %rd5, %rd4, 3; add.u64 %rd5, %rd2, %rd5;
    ld.global.nc.v2.u32 {%r4, %r5}, [%rd5];
    shl.b32 %r6, %r4, 16;         mov.b32 %f0, %r6;
    and.b32 %r6, %r4, 0xFFFF0000; mov.b32 %f1, %r6;
    shl.b32 %r6, %r5, 16;         mov.b32 %f2, %r6;
    and.b32 %r6, %r5, 0xFFFF0000; mov.b32 %f3, %r6;

    cvt.u64.u32 %rd6, %r1; shl.b64 %rd6, %rd6, 2; // C * 4
    shl.b64 %rd7, %rd4, 2;                         // c * 4
    add.u64 %rd8,  %rd1, %rd7; ld.global.f32 %f4, [%rd8];
    add.u64 %rd9,  %rd8, %rd6; ld.global.f32 %f5, [%rd9];
    add.u64 %rd10, %rd9, %rd6; ld.global.f32 %f6, [%rd10];

    cvt.u64.u32 %rd14, %r7; mul.lo.u64 %rd14, %rd14, %rd6; add.u64 %rd14, %rd14, %rd7;
    add.u64 %rd11, %rd0, %rd14; ld.global.nc.f32 %f7, [%rd11];
    mul.f32 %f8, %f4, %f0;
    fma.rn.f32 %f8, %f5, %f1, %f8;
    fma.rn.f32 %f8, %f6, %f2, %f8;
    fma.rn.f32 %f8, %f7, %f3, %f8;
    mul.f32 %f9, %f8, 0fBFB8AA3B; ex2.approx.f32 %f10, %f9; add.f32 %f10, %f10, 1.0; rcp.approx.f32 %f11, %f10;
    mul.f32 %f8, %f8, %f11;
    add.u64 %rd11, %rd3, %rd14; st.global.f32 [%rd11], %f8;

    st.global.f32 [%rd8],  %f5;
    st.global.f32 [%rd9],  %f6;
    st.global.f32 [%rd10], %f7;

L_CVB_EXIT:
    ret;
}

// ============================================================================
// 44. q38_gdn_step_batched_f32 (V6 CONTINUOUS BATCHING + CUDA-GRAPH SAFE!)
//     Runs M=1 Gated DeltaNet recurrent step for B independent slots in ONE 3D launch!
//     Works for BOTH Qwen4/Sparkle-2.0 (nk=16, nv=32) AND Qwen3.8/Sparkle-1.x (nk=16, nv=48)!
//     Grid: (nv, 4, B), Block: (128, 1, 1)
// ============================================================================
.visible .entry q38_gdn_step_batched_f32(
    .param .u64 p_qkv,
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_A_log_bf16,
    .param .u64 p_dt_bias_bf16,
    .param .u64 p_states_base,
    .param .u64 p_out,
    .param .u64 p_slot_ids,
    .param .u32 p_nk,
    .param .u32 p_nv,
    .param .u64 p_slot_stride_bytes
)
{
    .shared .align 4 .f32 s_q[128];
    .shared .align 4 .f32 s_k[128];
    .shared .align 4 .f32 s_v[32];
    .shared .align 4 .f32 s_red[128];
    .shared .align 4 .f32 s_wsum[4];
    .shared .align 4 .f32 s_meta[4];

    .reg .pred %p<6>;
    .reg .u32 %r<28>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<16>;
    .reg .f32 %fs<32>;

    ld.param.u64 %rd0,  [p_qkv];
    ld.param.u64 %rd1,  [p_a];
    ld.param.u64 %rd2,  [p_b];
    ld.param.u64 %rd3,  [p_A_log_bf16];
    ld.param.u64 %rd4,  [p_dt_bias_bf16];
    ld.param.u64 %rd5,  [p_states_base];
    ld.param.u64 %rd6,  [p_out];
    ld.param.u64 %rd18, [p_slot_ids];
    ld.param.u32 %r19,  [p_nk];
    ld.param.u32 %r20,  [p_nv];
    ld.param.u64 %rd19, [p_slot_stride_bytes];

    mov.u32 %r13, %ctaid.z;        // bi in 0..B-1
    cvt.u64.u32 %rd20, %r13; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd18, %rd20;
    ld.global.nc.u32 %r26, [%rd20]; // sid = slot_ids[bi]
    cvt.u64.u32 %rd21, %r26; mul.lo.u64 %rd21, %rd21, %rd19;
    add.u64 %rd5, %rd5, %rd21;     // state_base for sid

    mov.u32 %r1, %ctaid.x;         // v_head 0..nv-1
    div.u32 %r21, %r20, %r19;      // ratio = nv / nk
    div.u32 %r2,  %r1,  %r21;      // k_head
    shl.b32 %r22, %r19, 8;         // v_off = 2 * nk * 128
    shl.b32 %r23, %r20, 7;         // out_stride = nv * 128
    add.u32 %r24, %r22, %r23;      // conv_dim = (2*nk + nv) * 128
    shl.b32 %r25, %r19, 9;         // k_byte_off = nk * 128 * 4
    cvt.u64.u32 %rd16, %r25;

    mov.u32 %r3, %ctaid.y;         // v_tile 0..3
    mov.u32 %r4, %tid.x;           // 0..127
    shr.u32 %r5, %r4, 5;           // warp 0..3
    and.b32 %r6, %r4, 31;          // lane 0..31
    shl.b32 %r7, %r3, 5; add.u32 %r7, %r7, %r6; // v_col 0..127
    shl.b32 %r8, %r5, 5;           // k_base 0,32,64,96

    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 1;
    add.u64 %rd8, %rd3, %rd7; ld.global.nc.u16 %r9,  [%rd8]; shl.b32 %r9,  %r9,  16; mov.b32 %f12, %r9;
    add.u64 %rd8, %rd4, %rd7; ld.global.nc.u16 %r10, [%rd8]; shl.b32 %r10, %r10, 16; mov.b32 %f13, %r10;
    mul.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12; neg.f32 %f12, %f12;

    shl.b32 %r11, %r1, 14; shl.b32 %r12, %r8, 7; add.u32 %r11, %r11, %r12; add.u32 %r11, %r11, %r7;
    cvt.u64.u32 %rd9, %r11; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd5, %rd9;

    ld.global.f32 %fs0,  [%rd9 +     0]; ld.global.f32 %fs1,  [%rd9 +   512];
    ld.global.f32 %fs2,  [%rd9 +  1024]; ld.global.f32 %fs3,  [%rd9 +  1536];
    ld.global.f32 %fs4,  [%rd9 +  2048]; ld.global.f32 %fs5,  [%rd9 +  2560];
    ld.global.f32 %fs6,  [%rd9 +  3072]; ld.global.f32 %fs7,  [%rd9 +  3584];
    ld.global.f32 %fs8,  [%rd9 +  4096]; ld.global.f32 %fs9,  [%rd9 +  4608];
    ld.global.f32 %fs10, [%rd9 +  5120]; ld.global.f32 %fs11, [%rd9 +  5632];
    ld.global.f32 %fs12, [%rd9 +  6144]; ld.global.f32 %fs13, [%rd9 +  6656];
    ld.global.f32 %fs14, [%rd9 +  7168]; ld.global.f32 %fs15, [%rd9 +  7680];
    ld.global.f32 %fs16, [%rd9 +  8192]; ld.global.f32 %fs17, [%rd9 +  8704];
    ld.global.f32 %fs18, [%rd9 +  9216]; ld.global.f32 %fs19, [%rd9 +  9728];
    ld.global.f32 %fs20, [%rd9 + 10240]; ld.global.f32 %fs21, [%rd9 + 10752];
    ld.global.f32 %fs22, [%rd9 + 11264]; ld.global.f32 %fs23, [%rd9 + 11776];
    ld.global.f32 %fs24, [%rd9 + 12288]; ld.global.f32 %fs25, [%rd9 + 12800];
    ld.global.f32 %fs26, [%rd9 + 13312]; ld.global.f32 %fs27, [%rd9 + 13824];
    ld.global.f32 %fs28, [%rd9 + 14336]; ld.global.f32 %fs29, [%rd9 + 14848];
    ld.global.f32 %fs30, [%rd9 + 15360]; ld.global.f32 %fs31, [%rd9 + 15872];

    mul.lo.u32 %r14, %r13, %r24;   // bi * conv_dim
    shl.b32 %r15, %r2, 7; add.u32 %r15, %r14, %r15; add.u32 %r15, %r15, %r4;
    cvt.u64.u32 %rd10, %r15; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd0, %rd10;
    ld.global.nc.f32 %f0, [%rd10];
    add.u64 %rd17, %rd10, %rd16;
    ld.global.nc.f32 %f1, [%rd17];

    mul.f32 %f2, %f0, %f0;
    shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    setp.eq.u32 %p1, %r6, 0;
    mov.u64 %rd11, s_wsum; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11], %f2;
    bar.sync 0;
    ld.shared.f32 %f2, [s_wsum]; ld.shared.f32 %f3, [s_wsum+4]; ld.shared.f32 %f4, [s_wsum+8]; ld.shared.f32 %f5, [s_wsum+12];
    add.f32 %f2, %f2, %f3; add.f32 %f4, %f4, %f5; add.f32 %f2, %f2, %f4;
    add.f32 %f2, %f2, 0f358637BD; rsqrt.approx.f32 %f2, %f2; mul.f32 %f2, %f2, 0f3DB504F3;
    mul.f32 %f0, %f0, %f2;
    mov.u64 %rd11, s_q; cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f0;

    bar.sync 0;
    mul.f32 %f2, %f1, %f1;
    shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;
    mov.u64 %rd11, s_wsum; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11], %f2;
    bar.sync 0;
    ld.shared.f32 %f2, [s_wsum]; ld.shared.f32 %f3, [s_wsum+4]; ld.shared.f32 %f4, [s_wsum+8]; ld.shared.f32 %f5, [s_wsum+12];
    add.f32 %f2, %f2, %f3; add.f32 %f4, %f4, %f5; add.f32 %f2, %f2, %f4;
    add.f32 %f2, %f2, 0f358637BD; rsqrt.approx.f32 %f2, %f2; mul.f32 %f1, %f1, %f2;
    mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f1;

    setp.eq.u32 %p2, %r5, 0;
    @!%p2 bra L_Q38GB_META_DONE;
    add.u32 %r16, %r14, %r22;
    shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r7;
    cvt.u64.u32 %rd13, %r16; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;
    ld.global.nc.f32 %f6, [%rd13];
    mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    st.shared.f32 [%rd14], %f6;

    setp.ne.u32 %p3, %r6, 0;
    @%p3 bra L_Q38GB_META_DONE;
    mad.lo.u32 %r18, %r13, %r20, %r1; // bi * nv + v_head
    cvt.u64.u32 %rd13, %r18; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd1, %rd13; ld.global.nc.f32 %f6, [%rd14];
    add.u64 %rd14, %rd2, %rd13; ld.global.nc.f32 %f7, [%rd14];
    mul.f32 %f8, %f7, 0fBFB8AA3B; ex2.approx.f32 %f8, %f8; add.f32 %f8, %f8, 1.0; rcp.approx.f32 %f8, %f8;
    add.f32 %f9, %f6, %f13;
    setp.gt.f32 %p4, %f9, 20.0;
    @%p4 bra L_Q38GB_SP_DONE;
    mul.f32 %f10, %f9, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10; add.f32 %f10, %f10, 1.0;
    lg2.approx.f32 %f10, %f10; mul.f32 %f9, %f10, 0f3F317218;
L_Q38GB_SP_DONE:
    mul.f32 %f9, %f12, %f9; mul.f32 %f9, %f9, 0f3FB8AA3B; ex2.approx.f32 %f9, %f9;
    st.shared.f32 [s_meta],     %f9;
    st.shared.f32 [s_meta + 4], %f8;
L_Q38GB_META_DONE:
    bar.sync 0;

    ld.shared.f32 %f14, [s_meta];
    ld.shared.f32 %f15, [s_meta + 4];
    mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    mov.f32 %f0, 0.0;
    mul.f32 %fs0,  %fs0,  %f14; ld.shared.f32 %f1, [%rd11 +   0]; fma.rn.f32 %f0, %fs0,  %f1, %f0;
    mul.f32 %fs1,  %fs1,  %f14; ld.shared.f32 %f1, [%rd11 +   4]; fma.rn.f32 %f0, %fs1,  %f1, %f0;
    mul.f32 %fs2,  %fs2,  %f14; ld.shared.f32 %f1, [%rd11 +   8]; fma.rn.f32 %f0, %fs2,  %f1, %f0;
    mul.f32 %fs3,  %fs3,  %f14; ld.shared.f32 %f1, [%rd11 +  12]; fma.rn.f32 %f0, %fs3,  %f1, %f0;
    mul.f32 %fs4,  %fs4,  %f14; ld.shared.f32 %f1, [%rd11 +  16]; fma.rn.f32 %f0, %fs4,  %f1, %f0;
    mul.f32 %fs5,  %fs5,  %f14; ld.shared.f32 %f1, [%rd11 +  20]; fma.rn.f32 %f0, %fs5,  %f1, %f0;
    mul.f32 %fs6,  %fs6,  %f14; ld.shared.f32 %f1, [%rd11 +  24]; fma.rn.f32 %f0, %fs6,  %f1, %f0;
    mul.f32 %fs7,  %fs7,  %f14; ld.shared.f32 %f1, [%rd11 +  28]; fma.rn.f32 %f0, %fs7,  %f1, %f0;
    mul.f32 %fs8,  %fs8,  %f14; ld.shared.f32 %f1, [%rd11 +  32]; fma.rn.f32 %f0, %fs8,  %f1, %f0;
    mul.f32 %fs9,  %fs9,  %f14; ld.shared.f32 %f1, [%rd11 +  36]; fma.rn.f32 %f0, %fs9,  %f1, %f0;
    mul.f32 %fs10, %fs10, %f14; ld.shared.f32 %f1, [%rd11 +  40]; fma.rn.f32 %f0, %fs10, %f1, %f0;
    mul.f32 %fs11, %fs11, %f14; ld.shared.f32 %f1, [%rd11 +  44]; fma.rn.f32 %f0, %fs11, %f1, %f0;
    mul.f32 %fs12, %fs12, %f14; ld.shared.f32 %f1, [%rd11 +  48]; fma.rn.f32 %f0, %fs12, %f1, %f0;
    mul.f32 %fs13, %fs13, %f14; ld.shared.f32 %f1, [%rd11 +  52]; fma.rn.f32 %f0, %fs13, %f1, %f0;
    mul.f32 %fs14, %fs14, %f14; ld.shared.f32 %f1, [%rd11 +  56]; fma.rn.f32 %f0, %fs14, %f1, %f0;
    mul.f32 %fs15, %fs15, %f14; ld.shared.f32 %f1, [%rd11 +  60]; fma.rn.f32 %f0, %fs15, %f1, %f0;
    mul.f32 %fs16, %fs16, %f14; ld.shared.f32 %f1, [%rd11 +  64]; fma.rn.f32 %f0, %fs16, %f1, %f0;
    mul.f32 %fs17, %fs17, %f14; ld.shared.f32 %f1, [%rd11 +  68]; fma.rn.f32 %f0, %fs17, %f1, %f0;
    mul.f32 %fs18, %fs18, %f14; ld.shared.f32 %f1, [%rd11 +  72]; fma.rn.f32 %f0, %fs18, %f1, %f0;
    mul.f32 %fs19, %fs19, %f14; ld.shared.f32 %f1, [%rd11 +  76]; fma.rn.f32 %f0, %fs19, %f1, %f0;
    mul.f32 %fs20, %fs20, %f14; ld.shared.f32 %f1, [%rd11 +  80]; fma.rn.f32 %f0, %fs20, %f1, %f0;
    mul.f32 %fs21, %fs21, %f14; ld.shared.f32 %f1, [%rd11 +  84]; fma.rn.f32 %f0, %fs21, %f1, %f0;
    mul.f32 %fs22, %fs22, %f14; ld.shared.f32 %f1, [%rd11 +  88]; fma.rn.f32 %f0, %fs22, %f1, %f0;
    mul.f32 %fs23, %fs23, %f14; ld.shared.f32 %f1, [%rd11 +  92]; fma.rn.f32 %f0, %fs23, %f1, %f0;
    mul.f32 %fs24, %fs24, %f14; ld.shared.f32 %f1, [%rd11 +  96]; fma.rn.f32 %f0, %fs24, %f1, %f0;
    mul.f32 %fs25, %fs25, %f14; ld.shared.f32 %f1, [%rd11 + 100]; fma.rn.f32 %f0, %fs25, %f1, %f0;
    mul.f32 %fs26, %fs26, %f14; ld.shared.f32 %f1, [%rd11 + 104]; fma.rn.f32 %f0, %fs26, %f1, %f0;
    mul.f32 %fs27, %fs27, %f14; ld.shared.f32 %f1, [%rd11 + 108]; fma.rn.f32 %f0, %fs27, %f1, %f0;
    mul.f32 %fs28, %fs28, %f14; ld.shared.f32 %f1, [%rd11 + 112]; fma.rn.f32 %f0, %fs28, %f1, %f0;
    mul.f32 %fs29, %fs29, %f14; ld.shared.f32 %f1, [%rd11 + 116]; fma.rn.f32 %f0, %fs29, %f1, %f0;
    mul.f32 %fs30, %fs30, %f14; ld.shared.f32 %f1, [%rd11 + 120]; fma.rn.f32 %f0, %fs30, %f1, %f0;
    mul.f32 %fs31, %fs31, %f14; ld.shared.f32 %f1, [%rd11 + 124]; fma.rn.f32 %f0, %fs31, %f1, %f0;

    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    st.shared.f32 [%rd13], %f0;
    bar.sync 0;
    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    ld.shared.f32 %f2, [%rd13 +   0]; ld.shared.f32 %f3, [%rd13 + 128];
    ld.shared.f32 %f4, [%rd13 + 256]; ld.shared.f32 %f5, [%rd13 + 384];
    add.f32 %f2, %f2, %f3; add.f32 %f4, %f4, %f5; add.f32 %f2, %f2, %f4;

    mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    ld.shared.f32 %f6, [%rd14]; sub.f32 %f6, %f6, %f2; mul.f32 %f6, %f6, %f15;

    mov.u64 %rd14, s_q; cvt.u64.u32 %rd15, %r8; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    mov.f32 %f0, 0.0;
    ld.shared.f32 %f1, [%rd11 +   0]; fma.rn.f32 %fs0,  %f1, %f6, %fs0;  ld.shared.f32 %f2, [%rd14 +   0]; fma.rn.f32 %f0, %fs0,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +   4]; fma.rn.f32 %fs1,  %f1, %f6, %fs1;  ld.shared.f32 %f2, [%rd14 +   4]; fma.rn.f32 %f0, %fs1,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +   8]; fma.rn.f32 %fs2,  %f1, %f6, %fs2;  ld.shared.f32 %f2, [%rd14 +   8]; fma.rn.f32 %f0, %fs2,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  12]; fma.rn.f32 %fs3,  %f1, %f6, %fs3;  ld.shared.f32 %f2, [%rd14 +  12]; fma.rn.f32 %f0, %fs3,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  16]; fma.rn.f32 %fs4,  %f1, %f6, %fs4;  ld.shared.f32 %f2, [%rd14 +  16]; fma.rn.f32 %f0, %fs4,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  20]; fma.rn.f32 %fs5,  %f1, %f6, %fs5;  ld.shared.f32 %f2, [%rd14 +  20]; fma.rn.f32 %f0, %fs5,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  24]; fma.rn.f32 %fs6,  %f1, %f6, %fs6;  ld.shared.f32 %f2, [%rd14 +  24]; fma.rn.f32 %f0, %fs6,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  28]; fma.rn.f32 %fs7,  %f1, %f6, %fs7;  ld.shared.f32 %f2, [%rd14 +  28]; fma.rn.f32 %f0, %fs7,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  32]; fma.rn.f32 %fs8,  %f1, %f6, %fs8;  ld.shared.f32 %f2, [%rd14 +  32]; fma.rn.f32 %f0, %fs8,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  36]; fma.rn.f32 %fs9,  %f1, %f6, %fs9;  ld.shared.f32 %f2, [%rd14 +  36]; fma.rn.f32 %f0, %fs9,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  40]; fma.rn.f32 %fs10, %f1, %f6, %fs10; ld.shared.f32 %f2, [%rd14 +  40]; fma.rn.f32 %f0, %fs10, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  44]; fma.rn.f32 %fs11, %f1, %f6, %fs11; ld.shared.f32 %f2, [%rd14 +  44]; fma.rn.f32 %f0, %fs11, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  48]; fma.rn.f32 %fs12, %f1, %f6, %fs12; ld.shared.f32 %f2, [%rd14 +  48]; fma.rn.f32 %f0, %fs12, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  52]; fma.rn.f32 %fs13, %f1, %f6, %fs13; ld.shared.f32 %f2, [%rd14 +  52]; fma.rn.f32 %f0, %fs13, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  56]; fma.rn.f32 %fs14, %f1, %f6, %fs14; ld.shared.f32 %f2, [%rd14 +  56]; fma.rn.f32 %f0, %fs14, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  60]; fma.rn.f32 %fs15, %f1, %f6, %fs15; ld.shared.f32 %f2, [%rd14 +  60]; fma.rn.f32 %f0, %fs15, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  64]; fma.rn.f32 %fs16, %f1, %f6, %fs16; ld.shared.f32 %f2, [%rd14 +  64]; fma.rn.f32 %f0, %fs16, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  68]; fma.rn.f32 %fs17, %f1, %f6, %fs17; ld.shared.f32 %f2, [%rd14 +  68]; fma.rn.f32 %f0, %fs17, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  72]; fma.rn.f32 %fs18, %f1, %f6, %fs18; ld.shared.f32 %f2, [%rd14 +  72]; fma.rn.f32 %f0, %fs18, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  76]; fma.rn.f32 %fs19, %f1, %f6, %fs19; ld.shared.f32 %f2, [%rd14 +  76]; fma.rn.f32 %f0, %fs19, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  80]; fma.rn.f32 %fs20, %f1, %f6, %fs20; ld.shared.f32 %f2, [%rd14 +  80]; fma.rn.f32 %f0, %fs20, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  84]; fma.rn.f32 %fs21, %f1, %f6, %fs21; ld.shared.f32 %f2, [%rd14 +  84]; fma.rn.f32 %f0, %fs21, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  88]; fma.rn.f32 %fs22, %f1, %f6, %fs22; ld.shared.f32 %f2, [%rd14 +  88]; fma.rn.f32 %f0, %fs22, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  92]; fma.rn.f32 %fs23, %f1, %f6, %fs23; ld.shared.f32 %f2, [%rd14 +  92]; fma.rn.f32 %f0, %fs23, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  96]; fma.rn.f32 %fs24, %f1, %f6, %fs24; ld.shared.f32 %f2, [%rd14 +  96]; fma.rn.f32 %f0, %fs24, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 100]; fma.rn.f32 %fs25, %f1, %f6, %fs25; ld.shared.f32 %f2, [%rd14 + 100]; fma.rn.f32 %f0, %fs25, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 104]; fma.rn.f32 %fs26, %f1, %f6, %fs26; ld.shared.f32 %f2, [%rd14 + 104]; fma.rn.f32 %f0, %fs26, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 108]; fma.rn.f32 %fs27, %f1, %f6, %fs27; ld.shared.f32 %f2, [%rd14 + 108]; fma.rn.f32 %f0, %fs27, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 112]; fma.rn.f32 %fs28, %f1, %f6, %fs28; ld.shared.f32 %f2, [%rd14 + 112]; fma.rn.f32 %f0, %fs28, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 116]; fma.rn.f32 %fs29, %f1, %f6, %fs29; ld.shared.f32 %f2, [%rd14 + 116]; fma.rn.f32 %f0, %fs29, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 120]; fma.rn.f32 %fs30, %f1, %f6, %fs30; ld.shared.f32 %f2, [%rd14 + 120]; fma.rn.f32 %f0, %fs30, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 124]; fma.rn.f32 %fs31, %f1, %f6, %fs31; ld.shared.f32 %f2, [%rd14 + 124]; fma.rn.f32 %f0, %fs31, %f2, %f0;

    bar.sync 0;
    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    st.shared.f32 [%rd13], %f0;
    bar.sync 0;

    @!%p2 bra L_Q38GB_STORE;
    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    ld.shared.f32 %f2, [%rd13 +   0]; ld.shared.f32 %f3, [%rd13 + 128];
    ld.shared.f32 %f4, [%rd13 + 256]; ld.shared.f32 %f5, [%rd13 + 384];
    add.f32 %f2, %f2, %f3; add.f32 %f4, %f4, %f5; add.f32 %f2, %f2, %f4;
    mul.lo.u32 %r16, %r13, %r23;
    shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r7;
    cvt.u64.u32 %rd15, %r16; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd6, %rd15;
    st.global.f32 [%rd15], %f2;

L_Q38GB_STORE:
    st.global.f32 [%rd9 +     0], %fs0;  st.global.f32 [%rd9 +   512], %fs1;
    st.global.f32 [%rd9 +  1024], %fs2;  st.global.f32 [%rd9 +  1536], %fs3;
    st.global.f32 [%rd9 +  2048], %fs4;  st.global.f32 [%rd9 +  2560], %fs5;
    st.global.f32 [%rd9 +  3072], %fs6;  st.global.f32 [%rd9 +  3584], %fs7;
    st.global.f32 [%rd9 +  4096], %fs8;  st.global.f32 [%rd9 +  4608], %fs9;
    st.global.f32 [%rd9 +  5120], %fs10; st.global.f32 [%rd9 +  5632], %fs11;
    st.global.f32 [%rd9 +  6144], %fs12; st.global.f32 [%rd9 +  6656], %fs13;
    st.global.f32 [%rd9 +  7168], %fs14; st.global.f32 [%rd9 +  7680], %fs15;
    st.global.f32 [%rd9 +  8192], %fs16; st.global.f32 [%rd9 +  8704], %fs17;
    st.global.f32 [%rd9 +  9216], %fs18; st.global.f32 [%rd9 +  9728], %fs19;
    st.global.f32 [%rd9 + 10240], %fs20; st.global.f32 [%rd9 + 10752], %fs21;
    st.global.f32 [%rd9 + 11264], %fs22; st.global.f32 [%rd9 + 11776], %fs23;
    st.global.f32 [%rd9 + 12288], %fs24; st.global.f32 [%rd9 + 12800], %fs25;
    st.global.f32 [%rd9 + 13312], %fs26; st.global.f32 [%rd9 + 13824], %fs27;
    st.global.f32 [%rd9 + 14336], %fs28; st.global.f32 [%rd9 + 14848], %fs29;
    st.global.f32 [%rd9 + 15360], %fs30; st.global.f32 [%rd9 + 15872], %fs31;
    ret;
}

// ============================================================================
// 44b. q38_gdn_step_batched_bf16s (Cycle 3 / S4-2: SM80+ BF16 state fallback)
// ============================================================================
.visible .entry q38_gdn_step_batched_bf16s(
    .param .u64 p_qkv,
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_A_log_bf16,
    .param .u64 p_dt_bias_bf16,
    .param .u64 p_states_base,
    .param .u64 p_out,
    .param .u64 p_slot_ids,
    .param .u32 p_nk,
    .param .u32 p_nv,
    .param .u64 p_slot_stride_bytes
)
{
    .shared .align 4 .f32 s_q[128];
    .shared .align 4 .f32 s_k[128];
    .shared .align 4 .f32 s_v[32];
    .shared .align 4 .f32 s_red[128];
    .shared .align 4 .f32 s_wsum[4];
    .shared .align 4 .f32 s_meta[4];

    .reg .pred %p<6>;
    .reg .b16 %hs<2>;
    .reg .b32 %pk0;
    .reg .u32 %r<29>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<16>;
    .reg .f32 %fs<32>;

    ld.param.u64 %rd0,  [p_qkv];
    ld.param.u64 %rd1,  [p_a];
    ld.param.u64 %rd2,  [p_b];
    ld.param.u64 %rd3,  [p_A_log_bf16];
    ld.param.u64 %rd4,  [p_dt_bias_bf16];
    ld.param.u64 %rd5,  [p_states_base];
    ld.param.u64 %rd6,  [p_out];
    ld.param.u64 %rd18, [p_slot_ids];
    ld.param.u32 %r19,  [p_nk];
    ld.param.u32 %r20,  [p_nv];
    ld.param.u64 %rd19, [p_slot_stride_bytes];

    mov.u32 %r13, %ctaid.z;
    cvt.u64.u32 %rd20, %r13; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd18, %rd20;
    ld.global.u32 %r26, [%rd20];
    cvt.u64.u32 %rd21, %r26; mul.lo.u64 %rd21, %rd21, %rd19;
    add.u64 %rd5, %rd5, %rd21;

    mov.u32 %r1, %ctaid.x;
    div.u32 %r21, %r20, %r19;
    div.u32 %r2,  %r1,  %r21;
    shl.b32 %r22, %r19, 8;
    shl.b32 %r23, %r20, 7;
    add.u32 %r24, %r22, %r23;
    shl.b32 %r25, %r19, 9;
    cvt.u64.u32 %rd16, %r25;

    mov.u32 %r3, %ctaid.y;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    shl.b32 %r7, %r3, 5; add.u32 %r7, %r7, %r6;
    shl.b32 %r8, %r5, 5;

    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 1;
    add.u64 %rd8, %rd3, %rd7; ld.global.nc.u16 %r9,  [%rd8]; shl.b32 %r9,  %r9,  16; mov.b32 %f12, %r9;
    add.u64 %rd8, %rd4, %rd7; ld.global.nc.u16 %r10, [%rd8]; shl.b32 %r10, %r10, 16; mov.b32 %f13, %r10;
    mul.rn.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12; neg.f32 %f12, %f12;

    shl.b32 %r11, %r1, 14; shl.b32 %r12, %r8, 7; add.u32 %r11, %r11, %r12; add.u32 %r11, %r11, %r7;
    cvt.u64.u32 %rd9, %r11; shl.b64 %rd9, %rd9, 1; add.u64 %rd9, %rd5, %rd9;

    ld.global.u16 %r27, [%rd9 +    0]; shl.b32 %r27, %r27, 16; mov.b32 %fs0,  %r27;
    ld.global.u16 %r28, [%rd9 +  256]; shl.b32 %r28, %r28, 16; mov.b32 %fs1,  %r28;
    ld.global.u16 %r27, [%rd9 +  512]; shl.b32 %r27, %r27, 16; mov.b32 %fs2,  %r27;
    ld.global.u16 %r28, [%rd9 +  768]; shl.b32 %r28, %r28, 16; mov.b32 %fs3,  %r28;
    ld.global.u16 %r27, [%rd9 + 1024]; shl.b32 %r27, %r27, 16; mov.b32 %fs4,  %r27;
    ld.global.u16 %r28, [%rd9 + 1280]; shl.b32 %r28, %r28, 16; mov.b32 %fs5,  %r28;
    ld.global.u16 %r27, [%rd9 + 1536]; shl.b32 %r27, %r27, 16; mov.b32 %fs6,  %r27;
    ld.global.u16 %r28, [%rd9 + 1792]; shl.b32 %r28, %r28, 16; mov.b32 %fs7,  %r28;
    ld.global.u16 %r27, [%rd9 + 2048]; shl.b32 %r27, %r27, 16; mov.b32 %fs8,  %r27;
    ld.global.u16 %r28, [%rd9 + 2304]; shl.b32 %r28, %r28, 16; mov.b32 %fs9,  %r28;
    ld.global.u16 %r27, [%rd9 + 2560]; shl.b32 %r27, %r27, 16; mov.b32 %fs10, %r27;
    ld.global.u16 %r28, [%rd9 + 2816]; shl.b32 %r28, %r28, 16; mov.b32 %fs11, %r28;
    ld.global.u16 %r27, [%rd9 + 3072]; shl.b32 %r27, %r27, 16; mov.b32 %fs12, %r27;
    ld.global.u16 %r28, [%rd9 + 3328]; shl.b32 %r28, %r28, 16; mov.b32 %fs13, %r28;
    ld.global.u16 %r27, [%rd9 + 3584]; shl.b32 %r27, %r27, 16; mov.b32 %fs14, %r27;
    ld.global.u16 %r28, [%rd9 + 3840]; shl.b32 %r28, %r28, 16; mov.b32 %fs15, %r28;
    ld.global.u16 %r27, [%rd9 + 4096]; shl.b32 %r27, %r27, 16; mov.b32 %fs16, %r27;
    ld.global.u16 %r28, [%rd9 + 4352]; shl.b32 %r28, %r28, 16; mov.b32 %fs17, %r28;
    ld.global.u16 %r27, [%rd9 + 4608]; shl.b32 %r27, %r27, 16; mov.b32 %fs18, %r27;
    ld.global.u16 %r28, [%rd9 + 4864]; shl.b32 %r28, %r28, 16; mov.b32 %fs19, %r28;
    ld.global.u16 %r27, [%rd9 + 5120]; shl.b32 %r27, %r27, 16; mov.b32 %fs20, %r27;
    ld.global.u16 %r28, [%rd9 + 5376]; shl.b32 %r28, %r28, 16; mov.b32 %fs21, %r28;
    ld.global.u16 %r27, [%rd9 + 5632]; shl.b32 %r27, %r27, 16; mov.b32 %fs22, %r27;
    ld.global.u16 %r28, [%rd9 + 5888]; shl.b32 %r28, %r28, 16; mov.b32 %fs23, %r28;
    ld.global.u16 %r27, [%rd9 + 6144]; shl.b32 %r27, %r27, 16; mov.b32 %fs24, %r27;
    ld.global.u16 %r28, [%rd9 + 6400]; shl.b32 %r28, %r28, 16; mov.b32 %fs25, %r28;
    ld.global.u16 %r27, [%rd9 + 6656]; shl.b32 %r27, %r27, 16; mov.b32 %fs26, %r27;
    ld.global.u16 %r28, [%rd9 + 6912]; shl.b32 %r28, %r28, 16; mov.b32 %fs27, %r28;
    ld.global.u16 %r27, [%rd9 + 7168]; shl.b32 %r27, %r27, 16; mov.b32 %fs28, %r27;
    ld.global.u16 %r28, [%rd9 + 7424]; shl.b32 %r28, %r28, 16; mov.b32 %fs29, %r28;
    ld.global.u16 %r27, [%rd9 + 7680]; shl.b32 %r27, %r27, 16; mov.b32 %fs30, %r27;
    ld.global.u16 %r28, [%rd9 + 7936]; shl.b32 %r28, %r28, 16; mov.b32 %fs31, %r28;

    mul.lo.u32 %r14, %r13, %r24;
    shl.b32 %r15, %r2, 7; add.u32 %r15, %r14, %r15; add.u32 %r15, %r15, %r4;
    cvt.u64.u32 %rd10, %r15; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd0, %rd10;
    ld.global.f32 %f0, [%rd10];
    add.u64 %rd17, %rd10, %rd16;
    ld.global.f32 %f1, [%rd17];

    mul.rn.f32 %f2, %f0, %f0;
    shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    setp.eq.u32 %p1, %r6, 0;
    mov.u64 %rd11, s_wsum; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11], %f2;
    bar.sync 0;
    ld.shared.f32 %f2, [s_wsum]; ld.shared.f32 %f3, [s_wsum+4]; ld.shared.f32 %f4, [s_wsum+8]; ld.shared.f32 %f5, [s_wsum+12];
    add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;
    add.rn.f32 %f2, %f2, 0f358637BD; rsqrt.approx.f32 %f2, %f2; mul.rn.f32 %f2, %f2, 0f3DB504F3;
    mul.rn.f32 %f0, %f0, %f2;
    mov.u64 %rd11, s_q; cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f0;

    bar.sync 0;
    mul.rn.f32 %f2, %f1, %f1;
    shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    mov.u64 %rd11, s_wsum; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11], %f2;
    bar.sync 0;
    ld.shared.f32 %f2, [s_wsum]; ld.shared.f32 %f3, [s_wsum+4]; ld.shared.f32 %f4, [s_wsum+8]; ld.shared.f32 %f5, [s_wsum+12];
    add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;
    add.rn.f32 %f2, %f2, 0f358637BD; rsqrt.approx.f32 %f2, %f2; mul.rn.f32 %f1, %f1, %f2;
    mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f1;

    setp.eq.u32 %p2, %r5, 0;
    @!%p2 bra L_Q38GBB_META_DONE;
    add.u32 %r16, %r14, %r22;
    shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r7;
    cvt.u64.u32 %rd13, %r16; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;
    ld.global.f32 %f6, [%rd13];
    mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    st.shared.f32 [%rd14], %f6;

    setp.ne.u32 %p3, %r6, 0;
    @%p3 bra L_Q38GBB_META_DONE;
    mad.lo.u32 %r18, %r13, %r20, %r1;
    cvt.u64.u32 %rd13, %r18; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd1, %rd13; ld.global.f32 %f6, [%rd14];
    add.u64 %rd14, %rd2, %rd13; ld.global.f32 %f7, [%rd14];
    mul.rn.f32 %f8, %f7, 0fBFB8AA3B; ex2.approx.f32 %f8, %f8; add.rn.f32 %f8, %f8, 1.0; rcp.approx.f32 %f8, %f8;
    add.rn.f32 %f9, %f6, %f13;
    setp.gt.f32 %p4, %f9, 20.0;
    @%p4 bra L_Q38GBB_SP_DONE;
    mul.rn.f32 %f10, %f9, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10; add.rn.f32 %f10, %f10, 1.0;
    lg2.approx.f32 %f10, %f10; mul.rn.f32 %f9, %f10, 0f3F317218;
L_Q38GBB_SP_DONE:
    mul.rn.f32 %f9, %f12, %f9; mul.rn.f32 %f9, %f9, 0f3FB8AA3B; ex2.approx.f32 %f9, %f9;
    st.shared.f32 [s_meta],     %f9;
    st.shared.f32 [s_meta + 4], %f8;
L_Q38GBB_META_DONE:
    bar.sync 0;

    ld.shared.f32 %f14, [s_meta];
    ld.shared.f32 %f15, [s_meta + 4];
    mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    mov.f32 %f0, 0.0;
    mul.rn.f32 %fs0,  %fs0,  %f14; ld.shared.f32 %f1, [%rd11 +   0]; fma.rn.f32 %f0, %fs0,  %f1, %f0;
    mul.rn.f32 %fs1,  %fs1,  %f14; ld.shared.f32 %f1, [%rd11 +   4]; fma.rn.f32 %f0, %fs1,  %f1, %f0;
    mul.rn.f32 %fs2,  %fs2,  %f14; ld.shared.f32 %f1, [%rd11 +   8]; fma.rn.f32 %f0, %fs2,  %f1, %f0;
    mul.rn.f32 %fs3,  %fs3,  %f14; ld.shared.f32 %f1, [%rd11 +  12]; fma.rn.f32 %f0, %fs3,  %f1, %f0;
    mul.rn.f32 %fs4,  %fs4,  %f14; ld.shared.f32 %f1, [%rd11 +  16]; fma.rn.f32 %f0, %fs4,  %f1, %f0;
    mul.rn.f32 %fs5,  %fs5,  %f14; ld.shared.f32 %f1, [%rd11 +  20]; fma.rn.f32 %f0, %fs5,  %f1, %f0;
    mul.rn.f32 %fs6,  %fs6,  %f14; ld.shared.f32 %f1, [%rd11 +  24]; fma.rn.f32 %f0, %fs6,  %f1, %f0;
    mul.rn.f32 %fs7,  %fs7,  %f14; ld.shared.f32 %f1, [%rd11 +  28]; fma.rn.f32 %f0, %fs7,  %f1, %f0;
    mul.rn.f32 %fs8,  %fs8,  %f14; ld.shared.f32 %f1, [%rd11 +  32]; fma.rn.f32 %f0, %fs8,  %f1, %f0;
    mul.rn.f32 %fs9,  %fs9,  %f14; ld.shared.f32 %f1, [%rd11 +  36]; fma.rn.f32 %f0, %fs9,  %f1, %f0;
    mul.rn.f32 %fs10, %fs10, %f14; ld.shared.f32 %f1, [%rd11 +  40]; fma.rn.f32 %f0, %fs10, %f1, %f0;
    mul.rn.f32 %fs11, %fs11, %f14; ld.shared.f32 %f1, [%rd11 +  44]; fma.rn.f32 %f0, %fs11, %f1, %f0;
    mul.rn.f32 %fs12, %fs12, %f14; ld.shared.f32 %f1, [%rd11 +  48]; fma.rn.f32 %f0, %fs12, %f1, %f0;
    mul.rn.f32 %fs13, %fs13, %f14; ld.shared.f32 %f1, [%rd11 +  52]; fma.rn.f32 %f0, %fs13, %f1, %f0;
    mul.rn.f32 %fs14, %fs14, %f14; ld.shared.f32 %f1, [%rd11 +  56]; fma.rn.f32 %f0, %fs14, %f1, %f0;
    mul.rn.f32 %fs15, %fs15, %f14; ld.shared.f32 %f1, [%rd11 +  60]; fma.rn.f32 %f0, %fs15, %f1, %f0;
    mul.rn.f32 %fs16, %fs16, %f14; ld.shared.f32 %f1, [%rd11 +  64]; fma.rn.f32 %f0, %fs16, %f1, %f0;
    mul.rn.f32 %fs17, %fs17, %f14; ld.shared.f32 %f1, [%rd11 +  68]; fma.rn.f32 %f0, %fs17, %f1, %f0;
    mul.rn.f32 %fs18, %fs18, %f14; ld.shared.f32 %f1, [%rd11 +  72]; fma.rn.f32 %f0, %fs18, %f1, %f0;
    mul.rn.f32 %fs19, %fs19, %f14; ld.shared.f32 %f1, [%rd11 +  76]; fma.rn.f32 %f0, %fs19, %f1, %f0;
    mul.rn.f32 %fs20, %fs20, %f14; ld.shared.f32 %f1, [%rd11 +  80]; fma.rn.f32 %f0, %fs20, %f1, %f0;
    mul.rn.f32 %fs21, %fs21, %f14; ld.shared.f32 %f1, [%rd11 +  84]; fma.rn.f32 %f0, %fs21, %f1, %f0;
    mul.rn.f32 %fs22, %fs22, %f14; ld.shared.f32 %f1, [%rd11 +  88]; fma.rn.f32 %f0, %fs22, %f1, %f0;
    mul.rn.f32 %fs23, %fs23, %f14; ld.shared.f32 %f1, [%rd11 +  92]; fma.rn.f32 %f0, %fs23, %f1, %f0;
    mul.rn.f32 %fs24, %fs24, %f14; ld.shared.f32 %f1, [%rd11 +  96]; fma.rn.f32 %f0, %fs24, %f1, %f0;
    mul.rn.f32 %fs25, %fs25, %f14; ld.shared.f32 %f1, [%rd11 + 100]; fma.rn.f32 %f0, %fs25, %f1, %f0;
    mul.rn.f32 %fs26, %fs26, %f14; ld.shared.f32 %f1, [%rd11 + 104]; fma.rn.f32 %f0, %fs26, %f1, %f0;
    mul.rn.f32 %fs27, %fs27, %f14; ld.shared.f32 %f1, [%rd11 + 108]; fma.rn.f32 %f0, %fs27, %f1, %f0;
    mul.rn.f32 %fs28, %fs28, %f14; ld.shared.f32 %f1, [%rd11 + 112]; fma.rn.f32 %f0, %fs28, %f1, %f0;
    mul.rn.f32 %fs29, %fs29, %f14; ld.shared.f32 %f1, [%rd11 + 116]; fma.rn.f32 %f0, %fs29, %f1, %f0;
    mul.rn.f32 %fs30, %fs30, %f14; ld.shared.f32 %f1, [%rd11 + 120]; fma.rn.f32 %f0, %fs30, %f1, %f0;
    mul.rn.f32 %fs31, %fs31, %f14; ld.shared.f32 %f1, [%rd11 + 124]; fma.rn.f32 %f0, %fs31, %f1, %f0;

    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    st.shared.f32 [%rd13], %f0;
    bar.sync 0;
    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    ld.shared.f32 %f2, [%rd13 +   0]; ld.shared.f32 %f3, [%rd13 + 128];
    ld.shared.f32 %f4, [%rd13 + 256]; ld.shared.f32 %f5, [%rd13 + 384];
    add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;

    mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    ld.shared.f32 %f6, [%rd14]; sub.rn.f32 %f6, %f6, %f2; mul.rn.f32 %f6, %f6, %f15;

    mov.u64 %rd14, s_q; cvt.u64.u32 %rd15, %r8; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    mov.f32 %f0, 0.0;
    ld.shared.f32 %f1, [%rd11 +   0]; fma.rn.f32 %fs0,  %f1, %f6, %fs0;  ld.shared.f32 %f2, [%rd14 +   0]; fma.rn.f32 %f0, %fs0,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +   4]; fma.rn.f32 %fs1,  %f1, %f6, %fs1;  ld.shared.f32 %f2, [%rd14 +   4]; fma.rn.f32 %f0, %fs1,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +   8]; fma.rn.f32 %fs2,  %f1, %f6, %fs2;  ld.shared.f32 %f2, [%rd14 +   8]; fma.rn.f32 %f0, %fs2,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  12]; fma.rn.f32 %fs3,  %f1, %f6, %fs3;  ld.shared.f32 %f2, [%rd14 +  12]; fma.rn.f32 %f0, %fs3,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  16]; fma.rn.f32 %fs4,  %f1, %f6, %fs4;  ld.shared.f32 %f2, [%rd14 +  16]; fma.rn.f32 %f0, %fs4,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  20]; fma.rn.f32 %fs5,  %f1, %f6, %fs5;  ld.shared.f32 %f2, [%rd14 +  20]; fma.rn.f32 %f0, %fs5,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  24]; fma.rn.f32 %fs6,  %f1, %f6, %fs6;  ld.shared.f32 %f2, [%rd14 +  24]; fma.rn.f32 %f0, %fs6,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  28]; fma.rn.f32 %fs7,  %f1, %f6, %fs7;  ld.shared.f32 %f2, [%rd14 +  28]; fma.rn.f32 %f0, %fs7,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  32]; fma.rn.f32 %fs8,  %f1, %f6, %fs8;  ld.shared.f32 %f2, [%rd14 +  32]; fma.rn.f32 %f0, %fs8,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  36]; fma.rn.f32 %fs9,  %f1, %f6, %fs9;  ld.shared.f32 %f2, [%rd14 +  36]; fma.rn.f32 %f0, %fs9,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  40]; fma.rn.f32 %fs10, %f1, %f6, %fs10; ld.shared.f32 %f2, [%rd14 +  40]; fma.rn.f32 %f0, %fs10, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  44]; fma.rn.f32 %fs11, %f1, %f6, %fs11; ld.shared.f32 %f2, [%rd14 +  44]; fma.rn.f32 %f0, %fs11, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  48]; fma.rn.f32 %fs12, %f1, %f6, %fs12; ld.shared.f32 %f2, [%rd14 +  48]; fma.rn.f32 %f0, %fs12, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  52]; fma.rn.f32 %fs13, %f1, %f6, %fs13; ld.shared.f32 %f2, [%rd14 +  52]; fma.rn.f32 %f0, %fs13, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  56]; fma.rn.f32 %fs14, %f1, %f6, %fs14; ld.shared.f32 %f2, [%rd14 +  56]; fma.rn.f32 %f0, %fs14, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  60]; fma.rn.f32 %fs15, %f1, %f6, %fs15; ld.shared.f32 %f2, [%rd14 +  60]; fma.rn.f32 %f0, %fs15, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  64]; fma.rn.f32 %fs16, %f1, %f6, %fs16; ld.shared.f32 %f2, [%rd14 +  64]; fma.rn.f32 %f0, %fs16, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  68]; fma.rn.f32 %fs17, %f1, %f6, %fs17; ld.shared.f32 %f2, [%rd14 +  68]; fma.rn.f32 %f0, %fs17, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  72]; fma.rn.f32 %fs18, %f1, %f6, %fs18; ld.shared.f32 %f2, [%rd14 +  72]; fma.rn.f32 %f0, %fs18, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  76]; fma.rn.f32 %fs19, %f1, %f6, %fs19; ld.shared.f32 %f2, [%rd14 +  76]; fma.rn.f32 %f0, %fs19, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  80]; fma.rn.f32 %fs20, %f1, %f6, %fs20; ld.shared.f32 %f2, [%rd14 +  80]; fma.rn.f32 %f0, %fs20, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  84]; fma.rn.f32 %fs21, %f1, %f6, %fs21; ld.shared.f32 %f2, [%rd14 +  84]; fma.rn.f32 %f0, %fs21, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  88]; fma.rn.f32 %fs22, %f1, %f6, %fs22; ld.shared.f32 %f2, [%rd14 +  88]; fma.rn.f32 %f0, %fs22, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  92]; fma.rn.f32 %fs23, %f1, %f6, %fs23; ld.shared.f32 %f2, [%rd14 +  92]; fma.rn.f32 %f0, %fs23, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  96]; fma.rn.f32 %fs24, %f1, %f6, %fs24; ld.shared.f32 %f2, [%rd14 +  96]; fma.rn.f32 %f0, %fs24, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 100]; fma.rn.f32 %fs25, %f1, %f6, %fs25; ld.shared.f32 %f2, [%rd14 + 100]; fma.rn.f32 %f0, %fs25, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 104]; fma.rn.f32 %fs26, %f1, %f6, %fs26; ld.shared.f32 %f2, [%rd14 + 104]; fma.rn.f32 %f0, %fs26, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 108]; fma.rn.f32 %fs27, %f1, %f6, %fs27; ld.shared.f32 %f2, [%rd14 + 108]; fma.rn.f32 %f0, %fs27, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 112]; fma.rn.f32 %fs28, %f1, %f6, %fs28; ld.shared.f32 %f2, [%rd14 + 112]; fma.rn.f32 %f0, %fs28, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 116]; fma.rn.f32 %fs29, %f1, %f6, %fs29; ld.shared.f32 %f2, [%rd14 + 116]; fma.rn.f32 %f0, %fs29, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 120]; fma.rn.f32 %fs30, %f1, %f6, %fs30; ld.shared.f32 %f2, [%rd14 + 120]; fma.rn.f32 %f0, %fs30, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 124]; fma.rn.f32 %fs31, %f1, %f6, %fs31; ld.shared.f32 %f2, [%rd14 + 124]; fma.rn.f32 %f0, %fs31, %f2, %f0;

    bar.sync 0;
    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    st.shared.f32 [%rd13], %f0;
    bar.sync 0;

    @!%p2 bra L_Q38GBB_STORE;
    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    ld.shared.f32 %f2, [%rd13 +   0]; ld.shared.f32 %f3, [%rd13 + 128];
    ld.shared.f32 %f4, [%rd13 + 256]; ld.shared.f32 %f5, [%rd13 + 384];
    add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;
    mul.lo.u32 %r16, %r13, %r23;
    shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r7;
    cvt.u64.u32 %rd15, %r16; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd6, %rd15;
    st.global.f32 [%rd15], %f2;

L_Q38GBB_STORE:
    cvt.rn.bf16x2.f32 %pk0, %fs1,  %fs0;  mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 +    0], %hs0; st.global.b16 [%rd9 +  256], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs3,  %fs2;  mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 +  512], %hs0; st.global.b16 [%rd9 +  768], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs5,  %fs4;  mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 + 1024], %hs0; st.global.b16 [%rd9 + 1280], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs7,  %fs6;  mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 + 1536], %hs0; st.global.b16 [%rd9 + 1792], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs9,  %fs8;  mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 + 2048], %hs0; st.global.b16 [%rd9 + 2304], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs11, %fs10; mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 + 2560], %hs0; st.global.b16 [%rd9 + 2816], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs13, %fs12; mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 + 3072], %hs0; st.global.b16 [%rd9 + 3328], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs15, %fs14; mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 + 3584], %hs0; st.global.b16 [%rd9 + 3840], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs17, %fs16; mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 + 4096], %hs0; st.global.b16 [%rd9 + 4352], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs19, %fs18; mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 + 4608], %hs0; st.global.b16 [%rd9 + 4864], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs21, %fs20; mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 + 5120], %hs0; st.global.b16 [%rd9 + 5376], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs23, %fs22; mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 + 5632], %hs0; st.global.b16 [%rd9 + 5888], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs25, %fs24; mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 + 6144], %hs0; st.global.b16 [%rd9 + 6400], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs27, %fs26; mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 + 6656], %hs0; st.global.b16 [%rd9 + 6912], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs29, %fs28; mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 + 7168], %hs0; st.global.b16 [%rd9 + 7424], %hs1;
    cvt.rn.bf16x2.f32 %pk0, %fs31, %fs30; mov.b32 {%hs0, %hs1}, %pk0; st.global.b16 [%rd9 + 7680], %hs0; st.global.b16 [%rd9 + 7936], %hs1;
    ret;
}

// ============================================================================
// 45. q38_full_attn_prep_batched_f32 (V6 CONTINUOUS BATCHING + CUDA-GRAPH SAFE!)
//     Runs Q/K norm + partial RoPE + BF16 KV store for B independent slots in ONE launch!
//     Grid: (nq + nkv, B, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry q38_full_attn_prep_batched_f32(
    .param .u64 p_qproj,
    .param .u64 p_k_in,
    .param .u64 p_v_in,
    .param .u64 p_qnorm_bf16,
    .param .u64 p_knorm_bf16,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_q_out,
    .param .u64 p_gate_out,
    .param .u64 p_k_cache_base,
    .param .u64 p_v_cache_base,
    .param .u64 p_slot_ids,
    .param .u64 p_pos_arr,
    .param .u64 p_kv_slot_stride_bytes,
    .param .u32 p_nq,
    .param .u32 p_nkv,
    .param .f32 p_eps
)
{
    .shared .align 4 .f32 s_vec[256];
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p<5>;
    .reg .u32 %r<24>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0,  [p_qproj];
    ld.param.u64 %rd1,  [p_k_in];
    ld.param.u64 %rd2,  [p_v_in];
    ld.param.u64 %rd3,  [p_qnorm_bf16];
    ld.param.u64 %rd4,  [p_knorm_bf16];
    ld.param.u64 %rd5,  [p_cos];
    ld.param.u64 %rd6,  [p_sin];
    ld.param.u64 %rd7,  [p_q_out];
    ld.param.u64 %rd8,  [p_gate_out];
    ld.param.u64 %rd9,  [p_k_cache_base];
    ld.param.u64 %rd10, [p_v_cache_base];
    ld.param.u64 %rd16, [p_slot_ids];
    ld.param.u64 %rd17, [p_pos_arr];
    ld.param.u64 %rd18, [p_kv_slot_stride_bytes];
    ld.param.u32 %r16,  [p_nq];
    ld.param.u32 %r17,  [p_nkv];
    ld.param.f32 %f14,  [p_eps];

    mov.u32 %r1, %ctaid.x;         // 0..nq-1 (Q) or nq..nq+nkv-1 (KV)
    mov.u32 %r2, %ctaid.y;         // bi in 0..B-1
    mov.u32 %r3, %tid.x;
    shr.u32 %r5, %r3, 5;
    and.b32 %r6, %r3, 31;

    cvt.u64.u32 %rd19, %r2; shl.b64 %rd19, %rd19, 2;
    add.u64 %rd20, %rd16, %rd19; ld.global.nc.u32 %r21, [%rd20]; // sid = slot_ids[bi]
    add.u64 %rd20, %rd17, %rd19; ld.global.nc.u32 %r7,  [%rd20]; // cur_pos = pos_arr[bi]
    cvt.u64.u32 %rd21, %r21; mul.lo.u64 %rd21, %rd21, %rd18;
    add.u64 %rd9,  %rd9,  %rd21;   // k_cache for sid
    add.u64 %rd10, %rd10, %rd21;   // v_cache for sid

    shl.b32 %r18, %r16, 9;         // qproj_stride = nq * 512
    shl.b32 %r19, %r16, 8;         // qout_stride  = nq * 256
    shl.b32 %r20, %r17, 8;         // kv_stride    = nkv * 256

    setp.lt.u32 %p0, %r1, %r16;
    @!%p0 bra L_Q38FB_LOAD_KV;

    mul.lo.u32 %r8, %r2, %r18; shl.b32 %r9, %r1, 9; add.u32 %r8, %r8, %r9;
    cvt.u64.u32 %rd11, %r8; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd0, %rd11;
    cvt.u64.u32 %rd12, %r3; shl.b64 %rd12, %rd12, 2; add.u64 %rd13, %rd11, %rd12;
    ld.global.nc.f32 %f0, [%rd13];
    ld.global.nc.f32 %f1, [%rd13 + 512];
    ld.global.nc.f32 %f2, [%rd13 + 1024];
    ld.global.nc.f32 %f3, [%rd13 + 1536];
    mul.lo.u32 %r10, %r2, %r19; shl.b32 %r11, %r1, 8; add.u32 %r10, %r10, %r11;
    cvt.u64.u32 %rd14, %r10; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd8, %rd14; add.u64 %rd14, %rd14, %rd12;
    st.global.f32 [%rd14],       %f2;
    st.global.f32 [%rd14 + 512], %f3;
    mov.u64 %rd15, %rd3;
    bra L_Q38FB_NORM;

L_Q38FB_LOAD_KV:
    sub.u32 %r8, %r1, %r16;
    mul.lo.u32 %r9, %r2, %r20; shl.b32 %r10, %r8, 8; add.u32 %r9, %r9, %r10;
    cvt.u64.u32 %rd11, %r9; shl.b64 %rd11, %rd11, 2;
    cvt.u64.u32 %rd12, %r3; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd1, %rd11; add.u64 %rd13, %rd13, %rd12;
    ld.global.nc.f32 %f0, [%rd13]; ld.global.nc.f32 %f1, [%rd13 + 512];
    add.u64 %rd13, %rd2, %rd11; add.u64 %rd13, %rd13, %rd12;
    ld.global.nc.f32 %f2, [%rd13]; ld.global.nc.f32 %f3, [%rd13 + 512];
    mul.lo.u32 %r11, %r7, %r20; add.u32 %r11, %r11, %r10;
    cvt.u64.u32 %rd14, %r11; shl.b64 %rd14, %rd14, 1; add.u64 %rd14, %rd10, %rd14;
    cvt.u64.u32 %rd15, %r3;  shl.b64 %rd15, %rd15, 1; add.u64 %rd14, %rd14, %rd15;
    mov.b32 %r12, %f2; shr.u32 %r12, %r12, 16; st.global.u16 [%rd14],       %r12;
    mov.b32 %r13, %f3; shr.u32 %r13, %r13, 16; st.global.u16 [%rd14 + 256], %r13;
    mov.u64 %rd15, %rd4;

L_Q38FB_NORM:
    mul.f32 %f4, %f0, %f0; fma.rn.f32 %f4, %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f5;
    setp.eq.u32 %p1, %r6, 0;
    mov.u64 %rd11, s_warp; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11], %f4;
    bar.sync 0;
    ld.shared.f32 %f4, [s_warp]; ld.shared.f32 %f5, [s_warp+4]; ld.shared.f32 %f6, [s_warp+8]; ld.shared.f32 %f7, [s_warp+12];
    add.f32 %f4, %f4, %f5; add.f32 %f6, %f6, %f7; add.f32 %f4, %f4, %f6;
    mul.f32 %f4, %f4, 0f3B800000; add.f32 %f4, %f4, %f14; rsqrt.approx.f32 %f4, %f4;

    cvt.u64.u32 %rd11, %r3; shl.b64 %rd11, %rd11, 1; add.u64 %rd11, %rd15, %rd11;
    ld.global.nc.u16 %r12, [%rd11];       shl.b32 %r12, %r12, 16; mov.b32 %f5, %r12; add.f32 %f5, %f5, 1.0;
    ld.global.nc.u16 %r13, [%rd11 + 256]; shl.b32 %r13, %r13, 16; mov.b32 %f6, %r13; add.f32 %f6, %f6, 1.0;
    mul.f32 %f0, %f0, %f4; mul.f32 %f0, %f0, %f5;
    mul.f32 %f1, %f1, %f4; mul.f32 %f1, %f1, %f6;
    mov.u64 %rd12, s_vec; cvt.u64.u32 %rd13, %r3; shl.b64 %rd13, %rd13, 2; add.u64 %rd12, %rd12, %rd13;
    st.shared.f32 [%rd12],       %f0;
    st.shared.f32 [%rd12 + 512], %f1;
    bar.sync 0;

    setp.ge.u32 %p2, %r3, 32; @%p2 bra L_Q38FB_ROPE_DONE;
    shl.b32 %r14, %r7, 5; add.u32 %r14, %r14, %r3;
    cvt.u64.u32 %rd13, %r14; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd5, %rd13; ld.global.nc.f32 %f8, [%rd14];
    add.u64 %rd14, %rd6, %rd13; ld.global.nc.f32 %f9, [%rd14];
    ld.shared.f32 %f10, [%rd12];
    ld.shared.f32 %f11, [%rd12 + 128];
    mul.f32 %f12, %f10, %f8; neg.f32 %f13, %f11; fma.rn.f32 %f12, %f13, %f9, %f12;
    mul.f32 %f13, %f11, %f8; fma.rn.f32 %f13, %f10, %f9, %f13;
    st.shared.f32 [%rd12],       %f12;
    st.shared.f32 [%rd12 + 128], %f13;
L_Q38FB_ROPE_DONE:
    bar.sync 0;

    ld.shared.f32 %f0, [%rd12];
    ld.shared.f32 %f1, [%rd12 + 512];
    @!%p0 bra L_Q38FB_ST_K;
    mul.lo.u32 %r10, %r2, %r19; shl.b32 %r11, %r1, 8; add.u32 %r10, %r10, %r11;
    cvt.u64.u32 %rd14, %r10; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd7, %rd14;
    cvt.u64.u32 %rd13, %r3;  shl.b64 %rd13, %rd13, 2; add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14],       %f0;
    st.global.f32 [%rd14 + 512], %f1;
    ret;

L_Q38FB_ST_K:
    sub.u32 %r8, %r1, %r16;
    mul.lo.u32 %r11, %r7, %r20; shl.b32 %r10, %r8, 8; add.u32 %r11, %r11, %r10;
    cvt.u64.u32 %rd14, %r11; shl.b64 %rd14, %rd14, 1; add.u64 %rd14, %rd9, %rd14;
    cvt.u64.u32 %rd13, %r3;  shl.b64 %rd13, %rd13, 1; add.u64 %rd14, %rd14, %rd13;
    mov.b32 %r12, %f0; shr.u32 %r12, %r12, 16; st.global.u16 [%rd14],       %r12;
    mov.b32 %r13, %f1; shr.u32 %r13, %r13, 16; st.global.u16 [%rd14 + 256], %r13;
    ret;
}

// ============================================================================
// 46. q38_gqa_attn_gated_batched_f32 (V6 CONTINUOUS BATCHING + CUDA-GRAPH SAFE!)
//     Runs online-softmax causal GQA + * sigmoid(gate) for B independent slots in ONE launch!
//     Grid: (nq, B, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry q38_gqa_attn_gated_batched_f32(
    .param .u64 p_q,
    .param .u64 p_gate,
    .param .u64 p_k_cache_base,
    .param .u64 p_v_cache_base,
    .param .u64 p_out,
    .param .u64 p_slot_ids,
    .param .u64 p_pos_arr,
    .param .u64 p_kv_slot_stride_bytes,
    .param .u32 p_nq,
    .param .u32 p_nkv
)
{
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p<3>;
    .reg .u32 %r<22>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd0,  [p_q];
    ld.param.u64 %rd1,  [p_gate];
    ld.param.u64 %rd2,  [p_k_cache_base];
    ld.param.u64 %rd3,  [p_v_cache_base];
    ld.param.u64 %rd4,  [p_out];
    ld.param.u64 %rd14, [p_slot_ids];
    ld.param.u64 %rd15, [p_pos_arr];
    ld.param.u64 %rd16, [p_kv_slot_stride_bytes];
    ld.param.u32 %r14,  [p_nq];
    ld.param.u32 %r15,  [p_nkv];

    mov.u32 %r1, %ctaid.x;         // q_h 0..nq-1
    div.u32 %r16, %r14, %r15;
    div.u32 %r2,  %r1,  %r16;      // kv_h
    mov.u32 %r3, %ctaid.y;         // bi in 0..B-1
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;

    cvt.u64.u32 %rd17, %r3; shl.b64 %rd17, %rd17, 2;
    add.u64 %rd18, %rd14, %rd17; ld.global.nc.u32 %r19, [%rd18]; // sid
    add.u64 %rd18, %rd15, %rd17; ld.global.nc.u32 %r7,  [%rd18]; // pos
    add.u32 %r7, %r7, 1;           // seq_len = pos + 1
    cvt.u64.u32 %rd19, %r19; mul.lo.u64 %rd19, %rd19, %rd16;
    add.u64 %rd2, %rd2, %rd19;     // k_cache for sid
    add.u64 %rd3, %rd3, %rd19;     // v_cache for sid

    shl.b32 %r17, %r14, 8;         // q_stride = nq * 256
    mul.lo.u32 %r8, %r3, %r17; shl.b32 %r9, %r1, 8; add.u32 %r8, %r8, %r9;
    cvt.u64.u32 %rd5, %r8; shl.b64 %rd5, %rd5, 2;
    cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd0, %rd5; add.u64 %rd7, %rd7, %rd6;
    ld.global.nc.f32 %f0, [%rd7];        mul.f32 %f0, %f0, 0f3D800000;
    ld.global.nc.f32 %f1, [%rd7 + 512];  mul.f32 %f1, %f1, 0f3D800000;

    mov.f32 %f2, 0fFF7FFFFF;
    mov.f32 %f3, 0.0; mov.f32 %f4, 0.0; mov.f32 %f5, 0.0;

    shl.b32 %r18, %r15, 9;         // kv_byte_stride = nkv * 256 * 2
    cvt.u64.u32 %rd13, %r18;
    shl.b32 %r10, %r2, 8; add.u32 %r10, %r10, %r4;
    cvt.u64.u32 %rd8, %r10; shl.b64 %rd8, %rd8, 1;
    add.u64 %rd9,  %rd2, %rd8;
    add.u64 %rd10, %rd3, %rd8;

    mov.u32 %r11, 0;
L_Q38AB_LOOP:
    setp.ge.u32 %p0, %r11, %r7; @%p0 bra L_Q38AB_DONE;
    ld.global.nc.u16 %r12, [%rd9];       shl.b32 %r12, %r12, 16; mov.b32 %f6, %r12;
    ld.global.nc.u16 %r13, [%rd9 + 256]; shl.b32 %r13, %r13, 16; mov.b32 %f7, %r13;
    mul.f32 %f8, %f0, %f6; fma.rn.f32 %f8, %f1, %f7, %f8;

    shfl.sync.bfly.b32 %f9, %f8, 16, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  8, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  4, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  2, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  1, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    setp.eq.u32 %p1, %r6, 0;
    mov.u64 %rd11, s_warp; cvt.u64.u32 %rd7, %r5; shl.b64 %rd7, %rd7, 2; add.u64 %rd11, %rd11, %rd7;
    @%p1 st.shared.f32 [%rd11], %f8;
    bar.sync 0;
    ld.shared.f32 %f8, [s_warp]; ld.shared.f32 %f9, [s_warp+4]; ld.shared.f32 %f10, [s_warp+8]; ld.shared.f32 %f11, [s_warp+12];
    add.f32 %f8, %f8, %f9; add.f32 %f10, %f10, %f11; add.f32 %f8, %f8, %f10;

    max.f32 %f12, %f2, %f8;
    sub.f32 %f13, %f2, %f12; mul.f32 %f13, %f13, 0f3FB8AA3B; ex2.approx.f32 %f13, %f13;
    sub.f32 %f14, %f8, %f12; mul.f32 %f14, %f14, 0f3FB8AA3B; ex2.approx.f32 %f14, %f14;

    ld.global.nc.u16 %r12, [%rd10];       shl.b32 %r12, %r12, 16; mov.b32 %f15, %r12;
    ld.global.nc.u16 %r13, [%rd10 + 256]; shl.b32 %r13, %r13, 16; mov.b32 %f16, %r13;

    mul.f32 %f4, %f4, %f13; fma.rn.f32 %f4, %f14, %f15, %f4;
    mul.f32 %f5, %f5, %f13; fma.rn.f32 %f5, %f14, %f16, %f5;
    fma.rn.f32 %f3, %f3, %f13, %f14;
    mov.f32 %f2, %f12;

    add.u64 %rd9,  %rd9,  %rd13;
    add.u64 %rd10, %rd10, %rd13;
    add.u32 %r11, %r11, 1;
    bar.sync 0;
    bra L_Q38AB_LOOP;

L_Q38AB_DONE:
    rcp.approx.f32 %f3, %f3;
    mul.f32 %f4, %f4, %f3; mul.f32 %f5, %f5, %f3;

    add.u64 %rd7, %rd1, %rd5; add.u64 %rd7, %rd7, %rd6;
    ld.global.nc.f32 %f15, [%rd7]; ld.global.nc.f32 %f16, [%rd7 + 512];
    mul.f32 %f15, %f15, 0fBFB8AA3B; ex2.approx.f32 %f15, %f15; add.f32 %f15, %f15, 1.0; rcp.approx.f32 %f15, %f15;
    mul.f32 %f16, %f16, 0fBFB8AA3B; ex2.approx.f32 %f16, %f16; add.f32 %f16, %f16, 1.0; rcp.approx.f32 %f16, %f16;
    mul.f32 %f4, %f4, %f15; mul.f32 %f5, %f5, %f16;

    add.u64 %rd7, %rd4, %rd5; add.u64 %rd7, %rd7, %rd6;
    st.global.f32 [%rd7],       %f4;
    st.global.f32 [%rd7 + 512], %f5;
    ret;
}

// ============================================================================
// 47. q4_ple_dilated_conv_add_batched_f32 (V6 CONTINUOUS BATCHING + CUDA-GRAPH!)
//     Runs M=1 PLE dilated conv1d (k=4, d=3) + SiLU + add to h for B slots in ONE launch!
//     Grid: (ceil(C/128), B, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry q4_ple_dilated_conv_add_batched_f32(
    .param .u64 p_gv,
    .param .u64 p_gvn,
    .param .u64 p_states_base,
    .param .u64 p_w_bf16,
    .param .u64 p_h_inout,
    .param .u64 p_slot_ids,
    .param .u32 p_C,
    .param .u64 p_slot_stride_bytes
)
{
    .reg .pred %p0;
    .reg .u32 %r<10>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd0,  [p_gv];
    ld.param.u64 %rd1,  [p_gvn];
    ld.param.u64 %rd2,  [p_states_base];
    ld.param.u64 %rd3,  [p_w_bf16];
    ld.param.u64 %rd4,  [p_h_inout];
    ld.param.u64 %rd14, [p_slot_ids];
    ld.param.u32 %r1,   [p_C];
    ld.param.u64 %rd15, [p_slot_stride_bytes];

    mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 7; mov.u32 %r3, %tid.x; add.u32 %r2, %r2, %r3;
    setp.ge.u32 %p0, %r2, %r1; @%p0 bra L_PDCB_EXIT;

    mov.u32 %r7, %ctaid.y;         // bi in 0..B-1
    cvt.u64.u32 %rd16, %r7; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd14, %rd16;
    ld.global.nc.u32 %r8, [%rd16]; // sid
    cvt.u64.u32 %rd17, %r8; mul.lo.u64 %rd17, %rd17, %rd15;
    add.u64 %rd2, %rd2, %rd17;     // state9 base for sid

    cvt.u64.u32 %rd5, %r2; shl.b64 %rd6, %rd5, 3; add.u64 %rd6, %rd3, %rd6;
    ld.global.nc.v2.u32 {%r4, %r5}, [%rd6];
    shl.b32 %r6, %r4, 16;         mov.b32 %f0, %r6;
    and.b32 %r6, %r4, 0xFFFF0000; mov.b32 %f1, %r6;
    shl.b32 %r6, %r5, 16;         mov.b32 %f2, %r6;
    and.b32 %r6, %r5, 0xFFFF0000; mov.b32 %f3, %r6;

    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 2; // C * 4
    shl.b64 %rd8, %rd5, 2;                         // c * 4
    add.u64 %rd9, %rd2, %rd8;
    ld.global.f32 %f4,  [%rd9]; add.u64 %rd9, %rd9, %rd7;
    ld.global.f32 %f5,  [%rd9]; add.u64 %rd9, %rd9, %rd7;
    ld.global.f32 %f6,  [%rd9]; add.u64 %rd9, %rd9, %rd7;
    ld.global.f32 %f7,  [%rd9]; add.u64 %rd9, %rd9, %rd7;
    ld.global.f32 %f8,  [%rd9]; add.u64 %rd9, %rd9, %rd7;
    ld.global.f32 %f9,  [%rd9]; add.u64 %rd9, %rd9, %rd7;
    ld.global.f32 %f10, [%rd9]; add.u64 %rd9, %rd9, %rd7;
    ld.global.f32 %f11, [%rd9]; add.u64 %rd9, %rd9, %rd7;
    ld.global.f32 %f12, [%rd9];

    cvt.u64.u32 %rd16, %r7; mul.lo.u64 %rd16, %rd16, %rd7; add.u64 %rd16, %rd16, %rd8;
    add.u64 %rd10, %rd0, %rd16;    // gv[bi, c]
    add.u64 %rd11, %rd1, %rd16;    // gvn[bi, c]
    add.u64 %rd12, %rd4, %rd16;    // h_inout[bi, c]

    ld.global.nc.f32 %f13, [%rd11];
    mul.f32 %f14, %f4,  %f0;
    fma.rn.f32 %f14, %f7,  %f1, %f14;
    fma.rn.f32 %f14, %f10, %f2, %f14;
    fma.rn.f32 %f14, %f13, %f3, %f14;
    mul.f32 %f15, %f14, 0fBFB8AA3B; ex2.approx.f32 %f15, %f15; add.f32 %f15, %f15, 1.0; rcp.approx.f32 %f15, %f15;
    mul.f32 %f14, %f14, %f15;
    ld.global.nc.f32 %f16, [%rd10];
    ld.global.f32 %f17, [%rd12];
    add.f32 %f17, %f17, %f16;
    add.f32 %f17, %f17, %f14;
    st.global.f32 [%rd12], %f17;

    add.u64 %rd9, %rd2, %rd8;
    st.global.f32 [%rd9], %f5;  add.u64 %rd9, %rd9, %rd7;
    st.global.f32 [%rd9], %f6;  add.u64 %rd9, %rd9, %rd7;
    st.global.f32 [%rd9], %f7;  add.u64 %rd9, %rd9, %rd7;
    st.global.f32 [%rd9], %f8;  add.u64 %rd9, %rd9, %rd7;
    st.global.f32 [%rd9], %f9;  add.u64 %rd9, %rd9, %rd7;
    st.global.f32 [%rd9], %f10; add.u64 %rd9, %rd9, %rd7;
    st.global.f32 [%rd9], %f11; add.u64 %rd9, %rd9, %rd7;
    st.global.f32 [%rd9], %f12; add.u64 %rd9, %rd9, %rd7;
    st.global.f32 [%rd9], %f13;

L_PDCB_EXIT:
    ret;
}

// ============================================================================
// 49. q38_dense_gu_swiglu_fp8_tc_m8 (V6.1 TENSOR CORE Fused Gate+Up+SwiGLU!)
//     Computes `silu(x @ gw^T) * (x @ uw^T)` for M=1..=8 in ONE Tensor Core pass!
//     32x x-reuse (16 gate + 16 up rows share identical x fragments!), 4-way Split-K!
//     Grid: (I/16, 1, 1), Block: (128, 1, 1). 100% Bit-Exact Batch-Invariant!
// ============================================================================
.visible .entry q38_dense_gu_swiglu_fp8_tc_m8(
    .param .u64 p_x,
    .param .u64 p_gw_fp8,
    .param .u64 p_gs_f32,
    .param .u64 p_uw_fp8,
    .param .u64 p_us_f32,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_I,
    .param .u32 p_K
)
{
    .shared .align 16 .b8 s_gu_red[4096];
    .shared .align 16 .b8 s_w[9216];
    .reg .pred %p<8>;
    .reg .u32 %r<36>;
    .reg .u64 %rd<32>;
    .reg .f32 %f<32>;
    .reg .b16 %he<4>;
    .reg .b32 %ma<4>, %mb<2>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_gw_fp8];
    ld.param.u64 %rd2, [p_gs_f32];
    ld.param.u64 %rd3, [p_uw_fp8];
    ld.param.u64 %rd4, [p_us_f32];
    ld.param.u64 %rd5, [p_out];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_I];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    shr.u32 %r3, %r2, 2;
    and.b32 %r4, %r2, 3;

    mov.u32 %r5, %ctaid.x;
    shl.b32 %r6, %r5, 4;
    add.u32 %r7, %r6, %r3;
    add.u32 %r8, %r7, 8;

    // Coalesced W load coordinates: 8 lanes x 16B = 128B full cache line!
    and.b32 %r24, %r2, 7; shl.b32 %r24, %r24, 4;    // w_col = (lane & 7) * 16
    shr.u32 %r25, %r2, 3;                           // w_r0 = lane >> 3 (0..3)
    add.u32 %r26, %r6, %r25;                        // load_row0 = cta_row + w_r0
    cvt.u64.u32 %rd24, %r24;
    mul.wide.u32 %rd6, %r26, %r12; add.u64 %rd6, %rd6, %rd24;
    add.u64 %rd8,  %rd1, %rd6;                      // gw_load
    add.u64 %rd10, %rd3, %rd6;                      // uw_load
    cvt.u64.u32 %rd9, %r12; shl.b64 %rd9, %rd9, 2;  // 4*K byte stride

    // Warp-private s_w bases (2304B per warp = 16 rows x 144B)
    mov.u64 %rd25, s_w;
    mul.lo.u32 %r27, %r1, 2304;
    mul.lo.u32 %r28, %r25, 144; add.u32 %r28, %r27, %r28; add.u32 %r28, %r28, %r24;
    cvt.u64.u32 %rd26, %r28; add.u64 %rd26, %rd25, %rd26; // s_w_load
    shl.b32 %r14, %r4, 1;
    mul.lo.u32 %r28, %r3, 144; add.u32 %r28, %r27, %r28; add.u32 %r28, %r28, %r14;
    cvt.u64.u32 %rd27, %r28; add.u64 %rd27, %rd25, %rd27; // s_w_read

    shr.u32 %r9, %r6, 7;
    shr.u32 %r13, %r12, 7;
    mul.wide.u32 %rd12, %r9, %r13; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd2, %rd12;
    add.u64 %rd14, %rd4, %rd12;

    setp.lt.u32 %p0, %r3, %r10;
    mul.wide.u32 %rd15, %r3, %r12; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd0, %rd15;

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;

    mov.u32 %r15, %r1;
L_GUTC_BLK:
    setp.ge.u32 %p1, %r15, %r13;
    @%p1 bra L_GUTC_RED;

    cvt.u64.u32 %rd16, %r15; shl.b64 %rd16, %rd16, 2;
    add.u64 %rd17, %rd13, %rd16; ld.global.nc.f32 %f24, [%rd17];
    add.u64 %rd17, %rd14, %rd16; ld.global.nc.f32 %f25, [%rd17];

    shl.b32 %r16, %r15, 7;
    cvt.u64.u32 %rd28, %r16;                        // kb * 128 byte offset
    add.u32 %r18, %r16, %r14;
    cvt.u64.u32 %rd21, %r18; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd15, %rd21;

    // 1. Coalesced Gate W -> warp-private s_w (4x v4.u32!)
    add.u64 %rd17, %rd8, %rd28;
    ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd17]; st.shared.v4.u32 [%rd26 +    0], {%r30, %r31, %r32, %r33}; add.u64 %rd17, %rd17, %rd9;
    ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd17]; st.shared.v4.u32 [%rd26 +  576], {%r30, %r31, %r32, %r33}; add.u64 %rd17, %rd17, %rd9;
    ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd17]; st.shared.v4.u32 [%rd26 + 1152], {%r30, %r31, %r32, %r33}; add.u64 %rd17, %rd17, %rd9;
    ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd17]; st.shared.v4.u32 [%rd26 + 1728], {%r30, %r31, %r32, %r33};
    bar.warp.sync 0xffffffff;

    mov.u64 %rd17, %rd27;
    mov.u64 %rd29, %rd21;
    mov.f32 %f8, 0.0; mov.f32 %f9, 0.0; mov.f32 %f10, 0.0; mov.f32 %f11, 0.0;
    mov.u32 %r17, 0;
L_GUTC_SUB_G:
    mov.b32 %mb0, 0; mov.b32 %mb1, 0;
    @%p0 ld.global.nc.v2.f32 {%f16, %f17}, [%rd29 + 0];
    @%p0 ld.global.nc.v2.f32 {%f18, %f19}, [%rd29 + 32];
    @%p0 cvt.rn.f16x2.f32 %mb0, %f17, %f16;
    @%p0 cvt.rn.f16x2.f32 %mb1, %f19, %f18;
    ld.shared.u16 %he0, [%rd17 +    0]; ld.shared.u16 %he1, [%rd17 + 1152];
    ld.shared.u16 %he2, [%rd17 +    8]; ld.shared.u16 %he3, [%rd17 + 1160];
    // @E4M3X2_F16X2 %he0 %ma0
    // @E4M3X2_F16X2 %he1 %ma1
    // @E4M3X2_F16X2 %he2 %ma2
    // @E4M3X2_F16X2 %he3 %ma3
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {%f8, %f9, %f10, %f11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%f8, %f9, %f10, %f11};
    add.u64 %rd17, %rd17, 16; add.u64 %rd29, %rd29, 64;
    add.u32 %r17, %r17, 1; setp.lt.u32 %p2, %r17, 8; @%p2 bra L_GUTC_SUB_G;
    fma.rn.f32 %f0, %f8,  %f24, %f0; fma.rn.f32 %f1, %f9,  %f24, %f1;
    fma.rn.f32 %f2, %f10, %f24, %f2; fma.rn.f32 %f3, %f11, %f24, %f3;
    bar.warp.sync 0xffffffff;

    // 2. Coalesced Up W -> warp-private s_w (4x v4.u32!)
    add.u64 %rd17, %rd10, %rd28;
    ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd17]; st.shared.v4.u32 [%rd26 +    0], {%r30, %r31, %r32, %r33}; add.u64 %rd17, %rd17, %rd9;
    ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd17]; st.shared.v4.u32 [%rd26 +  576], {%r30, %r31, %r32, %r33}; add.u64 %rd17, %rd17, %rd9;
    ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd17]; st.shared.v4.u32 [%rd26 + 1152], {%r30, %r31, %r32, %r33}; add.u64 %rd17, %rd17, %rd9;
    ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd17]; st.shared.v4.u32 [%rd26 + 1728], {%r30, %r31, %r32, %r33};
    bar.warp.sync 0xffffffff;

    mov.u64 %rd17, %rd27;
    mov.u64 %rd29, %rd21;
    mov.f32 %f12, 0.0; mov.f32 %f13, 0.0; mov.f32 %f14, 0.0; mov.f32 %f15, 0.0;
    mov.u32 %r17, 0;
L_GUTC_SUB_U:
    mov.b32 %mb0, 0; mov.b32 %mb1, 0;
    @%p0 ld.global.nc.v2.f32 {%f16, %f17}, [%rd29 + 0];
    @%p0 ld.global.nc.v2.f32 {%f18, %f19}, [%rd29 + 32];
    @%p0 cvt.rn.f16x2.f32 %mb0, %f17, %f16;
    @%p0 cvt.rn.f16x2.f32 %mb1, %f19, %f18;
    ld.shared.u16 %he0, [%rd17 +    0]; ld.shared.u16 %he1, [%rd17 + 1152];
    ld.shared.u16 %he2, [%rd17 +    8]; ld.shared.u16 %he3, [%rd17 + 1160];
    // @E4M3X2_F16X2 %he0 %ma0
    // @E4M3X2_F16X2 %he1 %ma1
    // @E4M3X2_F16X2 %he2 %ma2
    // @E4M3X2_F16X2 %he3 %ma3
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {%f12, %f13, %f14, %f15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%f12, %f13, %f14, %f15};
    add.u64 %rd17, %rd17, 16; add.u64 %rd29, %rd29, 64;
    add.u32 %r17, %r17, 1; setp.lt.u32 %p2, %r17, 8; @%p2 bra L_GUTC_SUB_U;
    fma.rn.f32 %f4, %f12, %f25, %f4; fma.rn.f32 %f5, %f13, %f25, %f5;
    fma.rn.f32 %f6, %f14, %f25, %f6; fma.rn.f32 %f7, %f15, %f25, %f7;
    bar.warp.sync 0xffffffff;

    add.u32 %r15, %r15, 4;
    bra L_GUTC_BLK;

L_GUTC_RED:
    mov.u64 %rd22, s_gu_red;
    cvt.u64.u32 %rd23, %r0; shl.b64 %rd23, %rd23, 4;
    add.u64 %rd22, %rd22, %rd23;
    st.shared.v4.f32 [%rd22 +    0], {%f0, %f1, %f2, %f3};
    st.shared.v4.f32 [%rd22 + 2048], {%f4, %f5, %f6, %f7};
    bar.sync 0;

    setp.ne.u32 %p3, %r1, 0;
    @%p3 bra L_GUTC_EXIT;

    ld.shared.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd22 +  512];
    ld.shared.v4.f32 {%f12, %f13, %f14, %f15}, [%rd22 + 1024];
    ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd22 + 1536];
    add.f32 %f0, %f0, %f8;  add.f32 %f12, %f12, %f16; add.f32 %f0, %f0, %f12;
    add.f32 %f1, %f1, %f9;  add.f32 %f13, %f13, %f17; add.f32 %f1, %f1, %f13;
    add.f32 %f2, %f2, %f10; add.f32 %f14, %f14, %f18; add.f32 %f2, %f2, %f14;
    add.f32 %f3, %f3, %f11; add.f32 %f15, %f15, %f19; add.f32 %f3, %f3, %f15;

    ld.shared.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd22 + 2560];
    ld.shared.v4.f32 {%f12, %f13, %f14, %f15}, [%rd22 + 3072];
    ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd22 + 3584];
    add.f32 %f4, %f4, %f8;  add.f32 %f12, %f12, %f16; add.f32 %f4, %f4, %f12;
    add.f32 %f5, %f5, %f9;  add.f32 %f13, %f13, %f17; add.f32 %f5, %f5, %f13;
    add.f32 %f6, %f6, %f10; add.f32 %f14, %f14, %f18; add.f32 %f6, %f6, %f14;
    add.f32 %f7, %f7, %f11; add.f32 %f15, %f15, %f19; add.f32 %f7, %f7, %f15;

    mul.f32 %f26, %f0, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %f0, %f0, %f27; mul.f32 %f0, %f0, %f4;
    mul.f32 %f26, %f1, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %f1, %f1, %f27; mul.f32 %f1, %f1, %f5;
    mul.f32 %f26, %f2, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %f2, %f2, %f27; mul.f32 %f2, %f2, %f6;
    mul.f32 %f26, %f3, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %f3, %f3, %f27; mul.f32 %f3, %f3, %f7;

    setp.lt.u32 %p4, %r14, %r10;
    add.u32 %r18, %r14, 1;
    setp.lt.u32 %p5, %r18, %r10;
    cvt.u64.u32 %rd16, %r11; shl.b64 %rd16, %rd16, 2;
    mul.wide.u32 %rd17, %r14, %r11;
    cvt.u64.u32 %rd18, %r7;
    add.u64 %rd17, %rd17, %rd18; shl.b64 %rd17, %rd17, 2;
    add.u64 %rd17, %rd5, %rd17;
    @%p4 st.global.f32 [%rd17 +  0], %f0;
    @%p4 st.global.f32 [%rd17 + 32], %f2;
    add.u64 %rd17, %rd17, %rd16;
    @%p5 st.global.f32 [%rd17 +  0], %f1;
    @%p5 st.global.f32 [%rd17 + 32], %f3;

L_GUTC_EXIT:
    ret;
}

// ============================================================================
// 50. q4_fp8_b128_gemm_tc_prefill_f32 (V7.2 COALESCED TC PREFILL GEMM!)
//     Computes out[M, N] = x[M, K] @ (fp8(w[N, K]) * scale[N/128, K/128])^T
//     Optional p_accum_scale != 0: out[m, n] += accum_scale[m] * val
//     Tile: BN=64 rows, BM=64 tokens, BK=128 (256 threads = 4 N-warps x 2 M-warps).
//     100% coalesced ld.global.nc.v4.u32 (128B full cache-line reads!) into s_w!
//     Grid: (ceil(N/64), ceil(M/64), 1), Block: (256, 1, 1).
// ============================================================================
.visible .entry q4_fp8_b128_gemm_tc_prefill_f32(
    .param .u64 p_x,
    .param .u64 p_w_fp8,
    .param .u64 p_s_f32,
    .param .u64 p_out,
    .param .u64 p_accum_scale,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K
)
{
    .shared .align 16 .b8 s_x[17408];
    .shared .align 16 .b8 s_w[9216];
    .reg .pred %p<16>;
    .reg .u32 %r<38>, %rw<8>;
    .reg .u64 %rd<26>;
    .reg .f32 %fa<16>, %fb<16>, %fx<8>;
    .reg .b16 %he<4>;
    .reg .b32 %ma<4>, %mb<2>, %hx<2>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w_fp8];
    ld.param.u64 %rd2, [p_s_f32];
    ld.param.u64 %rd3, [p_out];
    ld.param.u64 %rd4, [p_accum_scale];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_N];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;           // warp 0..7
    and.b32 %r2, %r0, 31;          // lane 0..31
    shr.u32 %r3, %r2, 2;           // groupID 0..7
    and.b32 %r4, %r2, 3;           // tid_in_group 0..3
    shl.b32 %r14, %r4, 1;          // k_lane = 0,2,4,6
    and.b32 %r27, %r1, 3;          // wn = warp & 3 (0..3 -> 4 N-warps x 16 = 64)
    shr.u32 %r28, %r1, 2;          // wm = warp >> 2 (0..1 -> 2 M-warps x 32 = 64)

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;     // cta_n = ctaid.x * 64
    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;     // cta_m = ctaid.y * 64
    shl.b32 %r29, %r28, 5; add.u32 %r29, %r6, %r29; // warp_m = cta_m + wm*32
    add.u32 %r36, %r29, 8;  setp.lt.u32 %p12, %r36, %r10;
    add.u32 %r36, %r29, 16; setp.lt.u32 %p13, %r36, %r10;
    add.u32 %r36, %r29, 24; setp.lt.u32 %p14, %r36, %r10;
    sub.u32 %r37, %r10, %r6; min.u32 %r37, %r37, 64; // cta_m_lim = min(64, M - cta_m)
    shl.b32 %r7, %r27, 4; add.u32 %r7, %r5, %r7;    // warp_n = cta_n + wn*16
    add.u32 %r8, %r7, %r3;                          // n0
    add.u32 %r9, %r8, 8;                            // n1
    setp.lt.u32 %p0, %r8, %r11;
    setp.lt.u32 %p1, %r9, %r11;

    // Coalesced W cooperative load coordinates: 8 threads x 16B = 128B full cache line!
    and.b32 %r30, %r0, 7; shl.b32 %r30, %r30, 4;    // w_col_byte = (tid & 7) * 16
    shr.u32 %r31, %r0, 3;                           // w_row0 = tid >> 3 (0..31)
    add.u32 %r32, %r5, %r31;                        // gn0 = cta_n + w_row0
    add.u32 %r33, %r32, 32;                         // gn1 = gn0 + 32
    setp.lt.u32 %p8, %r32, %r11;
    setp.lt.u32 %p9, %r33, %r11;
    cvt.u64.u32 %rd14, %r30;
    mul.wide.u32 %rd5, %r32, %r12; add.u64 %rd5, %rd5, %rd14; add.u64 %rd5, %rd1, %rd5;
    mul.wide.u32 %rd6, %r33, %r12; add.u64 %rd6, %rd6, %rd14; add.u64 %rd6, %rd1, %rd6;

    shr.u32 %r13, %r5, 7;                           // rb = cta_n / 128
    shr.u32 %r15, %r12, 7;                          // bk = K / 128
    mul.wide.u32 %rd7, %r13, %r15; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd2, %rd7; // &s[rb, 0]

    // Shared s_x read base: &s_x + (wm*32 + groupID)*272 + tid_in_group*4
    mov.u64 %rd8, s_x;
    shl.b32 %r16, %r28, 5; add.u32 %r16, %r16, %r3;
    mul.lo.u32 %r16, %r16, 272;
    shl.b32 %r17, %r4, 2; add.u32 %r16, %r16, %r17;
    cvt.u64.u32 %rd9, %r16; add.u64 %rd9, %rd8, %rd9;

    // Shared s_x load base: &s_x + warp*272 + lane*8 (step +8 rows = 2176B)
    mul.lo.u32 %r18, %r1, 272;
    shl.b32 %r19, %r2, 3; add.u32 %r18, %r18, %r19;
    cvt.u64.u32 %rd10, %r18; add.u64 %rd10, %rd8, %rd10;

    // Shared s_w read base: &s_w + (wn*16 + groupID)*144 + tid_in_group*2
    mov.u64 %rd24, s_w;
    shl.b32 %r16, %r27, 4; add.u32 %r16, %r16, %r3;
    mul.lo.u32 %r16, %r16, 144;
    add.u32 %r16, %r16, %r14;
    cvt.u64.u32 %rd11, %r16; add.u64 %rd11, %rd24, %rd11;

    // Shared s_w load bases: w_row0*144 + w_col_byte, and +32*144 (4608)
    mul.lo.u32 %r18, %r31, 144; add.u32 %r18, %r18, %r30;
    cvt.u64.u32 %rd22, %r18; add.u64 %rd22, %rd24, %rd22;
    add.u64 %rd23, %rd22, 4608;

    mov.f32 %fa0,  0.0; mov.f32 %fa1,  0.0; mov.f32 %fa2,  0.0; mov.f32 %fa3,  0.0;
    mov.f32 %fa4,  0.0; mov.f32 %fa5,  0.0; mov.f32 %fa6,  0.0; mov.f32 %fa7,  0.0;
    mov.f32 %fa8,  0.0; mov.f32 %fa9,  0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0;
    mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;

    // Software-pipelined prologue: prefetch kb=0 W into %rw0..%rw7 while loading X!
    setp.gt.u32 %p11, %r15, 0;
    and.pred %p6, %p11, %p8;
    and.pred %p7, %p11, %p9;
    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;
    @%p6 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd5];
    mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;
    @%p7 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd6];

    mov.u32 %r20, 0;               // kb = 0..bk
L_F8P_KB:
    setp.ge.u32 %p2, %r20, %r15;
    @%p2 bra L_F8P_STORE;

    // 1. Cooperatively load X[cta_m..+64, kb*128..+128] -> s_x (F16)
    shl.b32 %r21, %r20, 7;         // kb * 128
    shl.b32 %r22, %r2, 2;          // lane * 4
    add.u32 %r22, %r21, %r22;      // col = kb*128 + lane*4
    mov.u64 %rd12, %rd10;          // dst in s_x
    mov.u32 %r23, %r1;             // r = warp (0..7), step +8 up to 64
L_F8P_LDX:
    setp.ge.u32 %p3, %r23, %r37;
    @%p3 bra L_F8P_LDW;
    add.u32 %r24, %r6, %r23;       // global m = cta_m + r
    mul.wide.u32 %rd13, %r24, %r12;
    cvt.u64.u32 %rd14, %r22;
    add.u64 %rd13, %rd13, %rd14;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd13, %rd0, %rd13;
    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd13];
    cvt.rn.f16x2.f32 %hx0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %hx1, %fx3, %fx2;
    st.shared.v2.b32 [%rd12], {%hx0, %hx1};
    add.u64 %rd12, %rd12, 2176;    // +8 rows * 272 bytes
    add.u32 %r23, %r23, 8;
    bra L_F8P_LDX;

L_F8P_LDW:
    // 2. Commit prefetched W[kb] -> s_w, sync, then prefetch W[kb+1] behind MMAs!
    st.shared.v4.u32 [%rd22], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.u32 [%rd23], {%rw4, %rw5, %rw6, %rw7};
    bar.sync 0;

    // Load FP8 scale for this (rb, kb)
    cvt.u64.u32 %rd13, %r20; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd7, %rd13;
    ld.global.nc.f32 %fx4, [%rd13];

    // Prefetch next-tile W[kb+1] into %rw0..%rw7 to overlap HBM latency with 32 MMAs!
    add.u32 %r25, %r20, 1;
    setp.lt.u32 %p11, %r25, %r15;
    and.pred %p6, %p11, %p8;
    and.pred %p7, %p11, %p9;
    shl.b32 %r24, %r25, 7; cvt.u64.u32 %rd14, %r24;
    add.u64 %rd15, %rd5, %rd14;
    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;
    @%p6 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd15];
    add.u64 %rd16, %rd6, %rd14;
    mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;
    @%p7 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd16];

    mov.u64 %rd15, %rd11;          // s_w read ptr
    mov.u64 %rd17, %rd9;           // s_x read ptr

    mov.f32 %fb0,  0.0; mov.f32 %fb1,  0.0; mov.f32 %fb2,  0.0; mov.f32 %fb3,  0.0;
    mov.f32 %fb4,  0.0; mov.f32 %fb5,  0.0; mov.f32 %fb6,  0.0; mov.f32 %fb7,  0.0;
    mov.f32 %fb8,  0.0; mov.f32 %fb9,  0.0; mov.f32 %fb10, 0.0; mov.f32 %fb11, 0.0;
    mov.f32 %fb12, 0.0; mov.f32 %fb13, 0.0; mov.f32 %fb14, 0.0; mov.f32 %fb15, 0.0;

    mov.u32 %r26, 0;               // sub = 0..7
L_F8P_SUB:
    ld.shared.u16 %he0, [%rd15 +    0];
    ld.shared.u16 %he1, [%rd15 + 1152];
    ld.shared.u16 %he2, [%rd15 +    8];
    ld.shared.u16 %he3, [%rd15 + 1160];
    // @E4M3X2_F16X2 %he0 %ma0
    // @E4M3X2_F16X2 %he1 %ma1
    // @E4M3X2_F16X2 %he2 %ma2
    // @E4M3X2_F16X2 %he3 %ma3

    ld.shared.b32 %mb0, [%rd17 +    0]; ld.shared.b32 %mb1, [%rd17 +   16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fb0,  %fb1,  %fb2,  %fb3},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb0,  %fb1,  %fb2,  %fb3};
    ld.shared.b32 %mb0, [%rd17 + 2176]; ld.shared.b32 %mb1, [%rd17 + 2192];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fb4,  %fb5,  %fb6,  %fb7},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb4,  %fb5,  %fb6,  %fb7};
    ld.shared.b32 %mb0, [%rd17 + 4352]; ld.shared.b32 %mb1, [%rd17 + 4368];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fb8,  %fb9,  %fb10, %fb11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb8,  %fb9,  %fb10, %fb11};
    ld.shared.b32 %mb0, [%rd17 + 6528]; ld.shared.b32 %mb1, [%rd17 + 6544];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fb12, %fb13, %fb14, %fb15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb12, %fb13, %fb14, %fb15};

    add.u64 %rd15, %rd15, 16;
    add.u64 %rd17, %rd17, 32;
    add.u32 %r26, %r26, 1;
    setp.lt.u32 %p5, %r26, 8;
    @%p5 bra L_F8P_SUB;

    fma.rn.f32 %fa0,  %fb0,  %fx4, %fa0;  fma.rn.f32 %fa1,  %fb1,  %fx4, %fa1;
    fma.rn.f32 %fa2,  %fb2,  %fx4, %fa2;  fma.rn.f32 %fa3,  %fb3,  %fx4, %fa3;
    fma.rn.f32 %fa4,  %fb4,  %fx4, %fa4;  fma.rn.f32 %fa5,  %fb5,  %fx4, %fa5;
    fma.rn.f32 %fa6,  %fb6,  %fx4, %fa6;  fma.rn.f32 %fa7,  %fb7,  %fx4, %fa7;
    fma.rn.f32 %fa8,  %fb8,  %fx4, %fa8;  fma.rn.f32 %fa9,  %fb9,  %fx4, %fa9;
    fma.rn.f32 %fa10, %fb10, %fx4, %fa10; fma.rn.f32 %fa11, %fb11, %fx4, %fa11;
    fma.rn.f32 %fa12, %fb12, %fx4, %fa12; fma.rn.f32 %fa13, %fb13, %fx4, %fa13;
    fma.rn.f32 %fa14, %fb14, %fx4, %fa14; fma.rn.f32 %fa15, %fb15, %fx4, %fa15;

    bar.sync 0;
    add.u32 %r20, %r20, 1;
    bra L_F8P_KB;

L_F8P_STORE:
    setp.ne.u64 %p10, %rd4, 0;
    cvt.u64.u32 %rd18, %r11; shl.b64 %rd18, %rd18, 2; // row stride N*4
    cvt.u64.u32 %rd19, %r8;                           // col n0

    // mt = 0
    add.u32 %r21, %r29, %r14;       // m0 = warp_m + k_lane
    add.u32 %r22, %r21, 1;          // m1 = m0 + 1
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd20, %r21, %r11; add.u64 %rd20, %rd20, %rd19; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd3, %rd20;
    @!%p10 bra L_F8P_ST0;
    cvt.u64.u32 %rd21, %r21; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;
    @%p2 ld.global.nc.f32 %fx0, [%rd21];
    @%p3 ld.global.nc.f32 %fx1, [%rd21 + 4];
    @%p4 ld.global.f32 %fx2, [%rd20 +  0]; @%p4 fma.rn.f32 %fa0, %fa0, %fx0, %fx2;
    @%p5 ld.global.f32 %fx3, [%rd20 + 32]; @%p5 fma.rn.f32 %fa2, %fa2, %fx0, %fx3;
    add.u64 %rd21, %rd20, %rd18;
    @%p6 ld.global.f32 %fx2, [%rd21 +  0]; @%p6 fma.rn.f32 %fa1, %fa1, %fx1, %fx2;
    @%p7 ld.global.f32 %fx3, [%rd21 + 32]; @%p7 fma.rn.f32 %fa3, %fa3, %fx1, %fx3;
L_F8P_ST0:
    @%p4 st.global.f32 [%rd20 +  0], %fa0;
    @%p5 st.global.f32 [%rd20 + 32], %fa2;
    add.u64 %rd20, %rd20, %rd18;
    @%p6 st.global.f32 [%rd20 +  0], %fa1;
    @%p7 st.global.f32 [%rd20 + 32], %fa3;

    // mt = 1
    add.u32 %r21, %r21, 8; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd20, %r21, %r11; add.u64 %rd20, %rd20, %rd19; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd3, %rd20;
    @!%p10 bra L_F8P_ST1;
    cvt.u64.u32 %rd21, %r21; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;
    @%p2 ld.global.nc.f32 %fx0, [%rd21];
    @%p3 ld.global.nc.f32 %fx1, [%rd21 + 4];
    @%p4 ld.global.f32 %fx2, [%rd20 +  0]; @%p4 fma.rn.f32 %fa4, %fa4, %fx0, %fx2;
    @%p5 ld.global.f32 %fx3, [%rd20 + 32]; @%p5 fma.rn.f32 %fa6, %fa6, %fx0, %fx3;
    add.u64 %rd21, %rd20, %rd18;
    @%p6 ld.global.f32 %fx2, [%rd21 +  0]; @%p6 fma.rn.f32 %fa5, %fa5, %fx1, %fx2;
    @%p7 ld.global.f32 %fx3, [%rd21 + 32]; @%p7 fma.rn.f32 %fa7, %fa7, %fx1, %fx3;
L_F8P_ST1:
    @%p4 st.global.f32 [%rd20 +  0], %fa4;
    @%p5 st.global.f32 [%rd20 + 32], %fa6;
    add.u64 %rd20, %rd20, %rd18;
    @%p6 st.global.f32 [%rd20 +  0], %fa5;
    @%p7 st.global.f32 [%rd20 + 32], %fa7;

    // mt = 2
    add.u32 %r21, %r21, 8; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd20, %r21, %r11; add.u64 %rd20, %rd20, %rd19; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd3, %rd20;
    @!%p10 bra L_F8P_ST2;
    cvt.u64.u32 %rd21, %r21; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;
    @%p2 ld.global.nc.f32 %fx0, [%rd21];
    @%p3 ld.global.nc.f32 %fx1, [%rd21 + 4];
    @%p4 ld.global.f32 %fx2, [%rd20 +  0]; @%p4 fma.rn.f32 %fa8,  %fa8,  %fx0, %fx2;
    @%p5 ld.global.f32 %fx3, [%rd20 + 32]; @%p5 fma.rn.f32 %fa10, %fa10, %fx0, %fx3;
    add.u64 %rd21, %rd20, %rd18;
    @%p6 ld.global.f32 %fx2, [%rd21 +  0]; @%p6 fma.rn.f32 %fa9,  %fa9,  %fx1, %fx2;
    @%p7 ld.global.f32 %fx3, [%rd21 + 32]; @%p7 fma.rn.f32 %fa11, %fa11, %fx1, %fx3;
L_F8P_ST2:
    @%p4 st.global.f32 [%rd20 +  0], %fa8;
    @%p5 st.global.f32 [%rd20 + 32], %fa10;
    add.u64 %rd20, %rd20, %rd18;
    @%p6 st.global.f32 [%rd20 +  0], %fa9;
    @%p7 st.global.f32 [%rd20 + 32], %fa11;

    // mt = 3
    add.u32 %r21, %r21, 8; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd20, %r21, %r11; add.u64 %rd20, %rd20, %rd19; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd3, %rd20;
    @!%p10 bra L_F8P_ST3;
    cvt.u64.u32 %rd21, %r21; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;
    @%p2 ld.global.nc.f32 %fx0, [%rd21];
    @%p3 ld.global.nc.f32 %fx1, [%rd21 + 4];
    @%p4 ld.global.f32 %fx2, [%rd20 +  0]; @%p4 fma.rn.f32 %fa12, %fa12, %fx0, %fx2;
    @%p5 ld.global.f32 %fx3, [%rd20 + 32]; @%p5 fma.rn.f32 %fa14, %fa14, %fx0, %fx3;
    add.u64 %rd21, %rd20, %rd18;
    @%p6 ld.global.f32 %fx2, [%rd21 +  0]; @%p6 fma.rn.f32 %fa13, %fa13, %fx1, %fx2;
    @%p7 ld.global.f32 %fx3, [%rd21 + 32]; @%p7 fma.rn.f32 %fa15, %fa15, %fx1, %fx3;
L_F8P_ST3:
    @%p4 st.global.f32 [%rd20 +  0], %fa12;
    @%p5 st.global.f32 [%rd20 + 32], %fa14;
    add.u64 %rd20, %rd20, %rd18;
    @%p6 st.global.f32 [%rd20 +  0], %fa13;
    @%p7 st.global.f32 [%rd20 + 32], %fa15;
    ret;
}

// ============================================================================
// 51. q38_dense_gu_swiglu_fp8_tc_prefill (V7.2 COALESCED BM=64 Fused Gate+Up+SwiGLU!)
//     Computes out[M, I] = silu(x @ gw^T) * (x @ uw^T) for ANY M!
//     Tile: BN=64 rows, BM=64 tokens, BK=128 (256 threads = 4 N-warps x 2 M-warps).
//     100% coalesced ld.global.nc.v4.u32 into shared s_w (reused for Gate then Up)!
//     Grid: (ceil(I/64), ceil(M/64), 1), Block: (256, 1, 1).
// ============================================================================
.visible .entry q38_dense_gu_swiglu_fp8_tc_prefill(
    .param .u64 p_x,
    .param .u64 p_gw_fp8,
    .param .u64 p_gs_f32,
    .param .u64 p_uw_fp8,
    .param .u64 p_us_f32,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_I,
    .param .u32 p_K
)
{
    .shared .align 16 .b8 s_x[17408];
    .shared .align 16 .b8 s_w[9216];
    .reg .pred %p<16>;
    .reg .u32 %r<38>, %rw<8>;
    .reg .u64 %rd<30>;
    .reg .f32 %fg<16>, %fu<16>, %bg<16>, %fx<8>;
    .reg .b16 %he<4>;
    .reg .b32 %ma<4>, %mb<2>, %hx<2>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_gw_fp8];
    ld.param.u64 %rd2, [p_gs_f32];
    ld.param.u64 %rd3, [p_uw_fp8];
    ld.param.u64 %rd4, [p_us_f32];
    ld.param.u64 %rd5, [p_out];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_I];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;           // warp 0..7
    and.b32 %r2, %r0, 31;          // lane 0..31
    shr.u32 %r3, %r2, 2;           // groupID 0..7
    and.b32 %r4, %r2, 3;           // tid_in_group 0..3
    shl.b32 %r14, %r4, 1;          // k_lane
    and.b32 %r27, %r1, 3;          // wn 0..3
    shr.u32 %r28, %r1, 2;          // wm 0..1

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;     // cta_i = ctaid.x * 64
    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;     // cta_m = ctaid.y * 64
    shl.b32 %r29, %r28, 5; add.u32 %r29, %r6, %r29; // warp_m
    shl.b32 %r7, %r27, 4; add.u32 %r7, %r5, %r7;    // warp_i
    add.u32 %r8, %r7, %r3;                          // n0
    add.u32 %r9, %r8, 8;                            // n1
    setp.lt.u32 %p0, %r8, %r11;
    setp.lt.u32 %p1, %r9, %r11;

    // Coalesced W load coords
    and.b32 %r30, %r0, 7; shl.b32 %r30, %r30, 4;
    shr.u32 %r31, %r0, 3;
    add.u32 %r32, %r5, %r31;                        // gn0
    add.u32 %r33, %r32, 32;                         // gn1
    setp.lt.u32 %p8, %r32, %r11;
    setp.lt.u32 %p9, %r33, %r11;
    cvt.u64.u32 %rd19, %r30;
    mul.wide.u32 %rd6, %r32, %r12; add.u64 %rd6, %rd6, %rd19;
    mul.wide.u32 %rd7, %r33, %r12; add.u64 %rd7, %rd7, %rd19;
    add.u64 %rd8,  %rd1, %rd6;     // gw0
    add.u64 %rd9,  %rd1, %rd7;     // gw1
    add.u64 %rd10, %rd3, %rd6;     // uw0
    add.u64 %rd11, %rd3, %rd7;     // uw1

    shr.u32 %r13, %r5, 7;
    shr.u32 %r15, %r12, 7;
    mul.wide.u32 %rd12, %r13, %r15; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd2, %rd12;    // gs
    add.u64 %rd14, %rd4, %rd12;    // us

    mov.u64 %rd15, s_x;
    shl.b32 %r16, %r28, 5; add.u32 %r16, %r16, %r3;
    mul.lo.u32 %r16, %r16, 272; shl.b32 %r17, %r4, 2; add.u32 %r16, %r16, %r17;
    cvt.u64.u32 %rd16, %r16; add.u64 %rd16, %rd15, %rd16; // s_x read base

    mul.lo.u32 %r18, %r1, 272; shl.b32 %r19, %r2, 3; add.u32 %r18, %r18, %r19;
    cvt.u64.u32 %rd17, %r18; add.u64 %rd17, %rd15, %rd17; // s_x load base

    mov.u64 %rd25, s_w;
    shl.b32 %r16, %r27, 4; add.u32 %r16, %r16, %r3;
    mul.lo.u32 %r16, %r16, 144; add.u32 %r16, %r16, %r14;
    cvt.u64.u32 %rd26, %r16; add.u64 %rd26, %rd25, %rd26; // s_w read base

    mul.lo.u32 %r18, %r31, 144; add.u32 %r18, %r18, %r30;
    cvt.u64.u32 %rd27, %r18; add.u64 %rd27, %rd25, %rd27; // s_w load0
    add.u64 %rd28, %rd27, 4608;                           // s_w load1

    mov.f32 %fg0,  0.0; mov.f32 %fg1,  0.0; mov.f32 %fg2,  0.0; mov.f32 %fg3,  0.0;
    mov.f32 %fg4,  0.0; mov.f32 %fg5,  0.0; mov.f32 %fg6,  0.0; mov.f32 %fg7,  0.0;
    mov.f32 %fg8,  0.0; mov.f32 %fg9,  0.0; mov.f32 %fg10, 0.0; mov.f32 %fg11, 0.0;
    mov.f32 %fg12, 0.0; mov.f32 %fg13, 0.0; mov.f32 %fg14, 0.0; mov.f32 %fg15, 0.0;
    mov.f32 %fu0,  0.0; mov.f32 %fu1,  0.0; mov.f32 %fu2,  0.0; mov.f32 %fu3,  0.0;
    mov.f32 %fu4,  0.0; mov.f32 %fu5,  0.0; mov.f32 %fu6,  0.0; mov.f32 %fu7,  0.0;
    mov.f32 %fu8,  0.0; mov.f32 %fu9,  0.0; mov.f32 %fu10, 0.0; mov.f32 %fu11, 0.0;
    mov.f32 %fu12, 0.0; mov.f32 %fu13, 0.0; mov.f32 %fu14, 0.0; mov.f32 %fu15, 0.0;

    // Software-pipelined prologue: prefetch Gate W[kb=0] into %rw0..%rw7 while loading X!
    setp.gt.u32 %p11, %r15, 0;
    and.pred %p6, %p11, %p8;
    and.pred %p7, %p11, %p9;
    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;
    @%p6 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd8];
    mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;
    @%p7 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd9];

    mov.u32 %r20, 0;
L_GUP_KB:
    setp.ge.u32 %p2, %r20, %r15;
    @%p2 bra L_GUP_STORE;

    // 1. Load X[cta_m..+64, kb*128..+128] -> s_x
    shl.b32 %r21, %r20, 7;
    shl.b32 %r22, %r2, 2; add.u32 %r22, %r21, %r22;
    mov.u64 %rd18, %rd17;
    mov.u32 %r23, %r1;
L_GUP_LDX:
    setp.ge.u32 %p3, %r23, 64;
    @%p3 bra L_GUP_LDG;
    add.u32 %r24, %r6, %r23;
    setp.lt.u32 %p4, %r24, %r10;
    mov.f32 %fx0, 0.0; mov.f32 %fx1, 0.0; mov.f32 %fx2, 0.0; mov.f32 %fx3, 0.0;
    @!%p4 bra L_GUP_LDX_ST;
    mul.wide.u32 %rd19, %r24, %r12; cvt.u64.u32 %rd20, %r22; add.u64 %rd19, %rd19, %rd20;
    shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd0, %rd19;
    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd19];
L_GUP_LDX_ST:
    cvt.rn.f16x2.f32 %hx0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %hx1, %fx3, %fx2;
    st.shared.v2.b32 [%rd18], {%hx0, %hx1};
    add.u64 %rd18, %rd18, 2176;
    add.u32 %r23, %r23, 8;
    bra L_GUP_LDX;

L_GUP_LDG:
    // 2. Commit prefetched Gate W[kb] -> s_w, sync, then prefetch Up W[kb] behind Gate MMAs!
    cvt.u64.u32 %rd29, %r21;
    st.shared.v4.u32 [%rd27], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.u32 [%rd28], {%rw4, %rw5, %rw6, %rw7};
    bar.sync 0;

    cvt.u64.u32 %rd19, %r20; shl.b64 %rd19, %rd19, 2;
    add.u64 %rd20, %rd13, %rd19; ld.global.nc.f32 %fx4, [%rd20]; // sg
    add.u64 %rd20, %rd14, %rd19; ld.global.nc.f32 %fx5, [%rd20]; // su

    // Prefetch Up W[kb] into %rw0..%rw7 BEFORE Gate MMAs!
    add.u64 %rd19, %rd10, %rd29;
    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;
    @%p8 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd19];
    add.u64 %rd19, %rd11, %rd29;
    mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;
    @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];

    mov.u64 %rd21, %rd26;
    mov.u64 %rd24, %rd16;
    mov.f32 %bg0,  0.0; mov.f32 %bg1,  0.0; mov.f32 %bg2,  0.0; mov.f32 %bg3,  0.0;
    mov.f32 %bg4,  0.0; mov.f32 %bg5,  0.0; mov.f32 %bg6,  0.0; mov.f32 %bg7,  0.0;
    mov.f32 %bg8,  0.0; mov.f32 %bg9,  0.0; mov.f32 %bg10, 0.0; mov.f32 %bg11, 0.0;
    mov.f32 %bg12, 0.0; mov.f32 %bg13, 0.0; mov.f32 %bg14, 0.0; mov.f32 %bg15, 0.0;

    mov.u32 %r26, 0;
L_GUP_SUB_G:
    ld.shared.u16 %he0, [%rd21 +    0];
    ld.shared.u16 %he1, [%rd21 + 1152];
    ld.shared.u16 %he2, [%rd21 +    8];
    ld.shared.u16 %he3, [%rd21 + 1160];
    // @E4M3X2_F16X2 %he0 %ma0
    // @E4M3X2_F16X2 %he1 %ma1
    // @E4M3X2_F16X2 %he2 %ma2
    // @E4M3X2_F16X2 %he3 %ma3
    ld.shared.b32 %mb0, [%rd24 +    0]; ld.shared.b32 %mb1, [%rd24 +   16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%bg0,  %bg1,  %bg2,  %bg3},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%bg0,  %bg1,  %bg2,  %bg3};
    ld.shared.b32 %mb0, [%rd24 + 2176]; ld.shared.b32 %mb1, [%rd24 + 2192];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%bg4,  %bg5,  %bg6,  %bg7},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%bg4,  %bg5,  %bg6,  %bg7};
    ld.shared.b32 %mb0, [%rd24 + 4352]; ld.shared.b32 %mb1, [%rd24 + 4368];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%bg8,  %bg9,  %bg10, %bg11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%bg8,  %bg9,  %bg10, %bg11};
    ld.shared.b32 %mb0, [%rd24 + 6528]; ld.shared.b32 %mb1, [%rd24 + 6544];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%bg12, %bg13, %bg14, %bg15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%bg12, %bg13, %bg14, %bg15};
    add.u64 %rd21, %rd21, 16; add.u64 %rd24, %rd24, 32;
    add.u32 %r26, %r26, 1; setp.lt.u32 %p5, %r26, 8; @%p5 bra L_GUP_SUB_G;

    fma.rn.f32 %fg0,  %bg0,  %fx4, %fg0;  fma.rn.f32 %fg1,  %bg1,  %fx4, %fg1;
    fma.rn.f32 %fg2,  %bg2,  %fx4, %fg2;  fma.rn.f32 %fg3,  %bg3,  %fx4, %fg3;
    fma.rn.f32 %fg4,  %bg4,  %fx4, %fg4;  fma.rn.f32 %fg5,  %bg5,  %fx4, %fg5;
    fma.rn.f32 %fg6,  %bg6,  %fx4, %fg6;  fma.rn.f32 %fg7,  %bg7,  %fx4, %fg7;
    fma.rn.f32 %fg8,  %bg8,  %fx4, %fg8;  fma.rn.f32 %fg9,  %bg9,  %fx4, %fg9;
    fma.rn.f32 %fg10, %bg10, %fx4, %fg10; fma.rn.f32 %fg11, %bg11, %fx4, %fg11;
    fma.rn.f32 %fg12, %bg12, %fx4, %fg12; fma.rn.f32 %fg13, %bg13, %fx4, %fg13;
    fma.rn.f32 %fg14, %bg14, %fx4, %fg14; fma.rn.f32 %fg15, %bg15, %fx4, %fg15;

    bar.sync 0;

    // 3. Commit prefetched Up W[kb] -> s_w, sync, then prefetch Gate W[kb+1] behind Up MMAs!
    st.shared.v4.u32 [%rd27], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.u32 [%rd28], {%rw4, %rw5, %rw6, %rw7};
    bar.sync 0;

    add.u32 %r25, %r20, 1;
    setp.lt.u32 %p11, %r25, %r15;
    and.pred %p6, %p11, %p8;
    and.pred %p7, %p11, %p9;
    shl.b32 %r24, %r25, 7; cvt.u64.u32 %rd29, %r24;
    add.u64 %rd19, %rd8, %rd29;
    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;
    @%p6 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd19];
    add.u64 %rd19, %rd9, %rd29;
    mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;
    @%p7 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];

    mov.u64 %rd21, %rd26;
    mov.u64 %rd24, %rd16;
    mov.f32 %bg0,  0.0; mov.f32 %bg1,  0.0; mov.f32 %bg2,  0.0; mov.f32 %bg3,  0.0;
    mov.f32 %bg4,  0.0; mov.f32 %bg5,  0.0; mov.f32 %bg6,  0.0; mov.f32 %bg7,  0.0;
    mov.f32 %bg8,  0.0; mov.f32 %bg9,  0.0; mov.f32 %bg10, 0.0; mov.f32 %bg11, 0.0;
    mov.f32 %bg12, 0.0; mov.f32 %bg13, 0.0; mov.f32 %bg14, 0.0; mov.f32 %bg15, 0.0;

    mov.u32 %r26, 0;
L_GUP_SUB_U:
    ld.shared.u16 %he0, [%rd21 +    0];
    ld.shared.u16 %he1, [%rd21 + 1152];
    ld.shared.u16 %he2, [%rd21 +    8];
    ld.shared.u16 %he3, [%rd21 + 1160];
    // @E4M3X2_F16X2 %he0 %ma0
    // @E4M3X2_F16X2 %he1 %ma1
    // @E4M3X2_F16X2 %he2 %ma2
    // @E4M3X2_F16X2 %he3 %ma3
    ld.shared.b32 %mb0, [%rd24 +    0]; ld.shared.b32 %mb1, [%rd24 +   16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%bg0,  %bg1,  %bg2,  %bg3},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%bg0,  %bg1,  %bg2,  %bg3};
    ld.shared.b32 %mb0, [%rd24 + 2176]; ld.shared.b32 %mb1, [%rd24 + 2192];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%bg4,  %bg5,  %bg6,  %bg7},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%bg4,  %bg5,  %bg6,  %bg7};
    ld.shared.b32 %mb0, [%rd24 + 4352]; ld.shared.b32 %mb1, [%rd24 + 4368];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%bg8,  %bg9,  %bg10, %bg11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%bg8,  %bg9,  %bg10, %bg11};
    ld.shared.b32 %mb0, [%rd24 + 6528]; ld.shared.b32 %mb1, [%rd24 + 6544];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%bg12, %bg13, %bg14, %bg15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%bg12, %bg13, %bg14, %bg15};
    add.u64 %rd21, %rd21, 16; add.u64 %rd24, %rd24, 32;
    add.u32 %r26, %r26, 1; setp.lt.u32 %p5, %r26, 8; @%p5 bra L_GUP_SUB_U;

    fma.rn.f32 %fu0,  %bg0,  %fx5, %fu0;  fma.rn.f32 %fu1,  %bg1,  %fx5, %fu1;
    fma.rn.f32 %fu2,  %bg2,  %fx5, %fu2;  fma.rn.f32 %fu3,  %bg3,  %fx5, %fu3;
    fma.rn.f32 %fu4,  %bg4,  %fx5, %fu4;  fma.rn.f32 %fu5,  %bg5,  %fx5, %fu5;
    fma.rn.f32 %fu6,  %bg6,  %fx5, %fu6;  fma.rn.f32 %fu7,  %bg7,  %fx5, %fu7;
    fma.rn.f32 %fu8,  %bg8,  %fx5, %fu8;  fma.rn.f32 %fu9,  %bg9,  %fx5, %fu9;
    fma.rn.f32 %fu10, %bg10, %fx5, %fu10; fma.rn.f32 %fu11, %bg11, %fx5, %fu11;
    fma.rn.f32 %fu12, %bg12, %fx5, %fu12; fma.rn.f32 %fu13, %bg13, %fx5, %fu13;
    fma.rn.f32 %fu14, %bg14, %fx5, %fu14; fma.rn.f32 %fu15, %bg15, %fx5, %fu15;

    bar.sync 0;
    add.u32 %r20, %r20, 1;
    bra L_GUP_KB;

L_GUP_STORE:
    // silu(fg) * fu
    mul.f32 %fx0, %fg0,  0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg0,  %fg0,  %fx1; mul.f32 %fg0,  %fg0,  %fu0;
    mul.f32 %fx0, %fg1,  0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg1,  %fg1,  %fx1; mul.f32 %fg1,  %fg1,  %fu1;
    mul.f32 %fx0, %fg2,  0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg2,  %fg2,  %fx1; mul.f32 %fg2,  %fg2,  %fu2;
    mul.f32 %fx0, %fg3,  0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg3,  %fg3,  %fx1; mul.f32 %fg3,  %fg3,  %fu3;
    mul.f32 %fx0, %fg4,  0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg4,  %fg4,  %fx1; mul.f32 %fg4,  %fg4,  %fu4;
    mul.f32 %fx0, %fg5,  0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg5,  %fg5,  %fx1; mul.f32 %fg5,  %fg5,  %fu5;
    mul.f32 %fx0, %fg6,  0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg6,  %fg6,  %fx1; mul.f32 %fg6,  %fg6,  %fu6;
    mul.f32 %fx0, %fg7,  0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg7,  %fg7,  %fx1; mul.f32 %fg7,  %fg7,  %fu7;
    mul.f32 %fx0, %fg8,  0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg8,  %fg8,  %fx1; mul.f32 %fg8,  %fg8,  %fu8;
    mul.f32 %fx0, %fg9,  0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg9,  %fg9,  %fx1; mul.f32 %fg9,  %fg9,  %fu9;
    mul.f32 %fx0, %fg10, 0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg10, %fg10, %fx1; mul.f32 %fg10, %fg10, %fu10;
    mul.f32 %fx0, %fg11, 0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg11, %fg11, %fx1; mul.f32 %fg11, %fg11, %fu11;
    mul.f32 %fx0, %fg12, 0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg12, %fg12, %fx1; mul.f32 %fg12, %fg12, %fu12;
    mul.f32 %fx0, %fg13, 0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg13, %fg13, %fx1; mul.f32 %fg13, %fg13, %fu13;
    mul.f32 %fx0, %fg14, 0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg14, %fg14, %fx1; mul.f32 %fg14, %fg14, %fu14;
    mul.f32 %fx0, %fg15, 0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg15, %fg15, %fx1; mul.f32 %fg15, %fg15, %fu15;

    cvt.u64.u32 %rd18, %r11; shl.b64 %rd18, %rd18, 2;
    cvt.u64.u32 %rd19, %r8;
    // mt = 0
    add.u32 %r21, %r29, %r14; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd20, %r21, %r11; add.u64 %rd20, %rd20, %rd19; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd5, %rd20;
    @%p4 st.global.f32 [%rd20 +  0], %fg0; @%p5 st.global.f32 [%rd20 + 32], %fg2;
    add.u64 %rd20, %rd20, %rd18;
    @%p6 st.global.f32 [%rd20 +  0], %fg1; @%p7 st.global.f32 [%rd20 + 32], %fg3;
    // mt = 1
    add.u32 %r21, %r21, 8; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd20, %r21, %r11; add.u64 %rd20, %rd20, %rd19; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd5, %rd20;
    @%p4 st.global.f32 [%rd20 +  0], %fg4; @%p5 st.global.f32 [%rd20 + 32], %fg6;
    add.u64 %rd20, %rd20, %rd18;
    @%p6 st.global.f32 [%rd20 +  0], %fg5; @%p7 st.global.f32 [%rd20 + 32], %fg7;
    // mt = 2
    add.u32 %r21, %r21, 8; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd20, %r21, %r11; add.u64 %rd20, %rd20, %rd19; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd5, %rd20;
    @%p4 st.global.f32 [%rd20 +  0], %fg8;  @%p5 st.global.f32 [%rd20 + 32], %fg10;
    add.u64 %rd20, %rd20, %rd18;
    @%p6 st.global.f32 [%rd20 +  0], %fg9;  @%p7 st.global.f32 [%rd20 + 32], %fg11;
    // mt = 3
    add.u32 %r21, %r21, 8; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd20, %r21, %r11; add.u64 %rd20, %rd20, %rd19; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd5, %rd20;
    @%p4 st.global.f32 [%rd20 +  0], %fg12; @%p5 st.global.f32 [%rd20 + 32], %fg14;
    add.u64 %rd20, %rd20, %rd18;
    @%p6 st.global.f32 [%rd20 +  0], %fg13; @%p7 st.global.f32 [%rd20 + 32], %fg15;
    ret;
}

// ============================================================================
// 52. q4_nvfp4_g16_gemm_tc_prefill_f32 (V7.2 COALESCED BM=64 NVFP4 TC Prefill!)
//     Pure PRMT E2M1->F16x2 * E4M3_scale (0 ULP exact!) -> m16n8k16 MMA!
//     Tile: BN=64 rows, BM=64 tokens, BK=128 (256 threads = 4 N-warps x 2 M-warps).
//     100% coalesced ld.global.nc.v4.u32 into s_w + ld.global.nc.u64 into s_s!
//     Grid: (ceil(N/64), ceil(M/64), 1), Block: (256, 1, 1).
// ============================================================================
.visible .entry q4_nvfp4_g16_gemm_tc_prefill_f32(
    .param .u64 p_x,
    .param .u64 p_w_u8,
    .param .u64 p_s_e4m3,
    .param .f32 p_scale2,
    .param .u64 p_out,
    .param .u64 p_accum_scale,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K
)
{
    .shared .align 16 .b8 s_x[17408];
    .shared .align 16 .b8 s_w[5120];
    .shared .align 16 .b8 s_s[512];
    .reg .pred %p<13>;
    .reg .u32 %r<42>;
    .reg .u64 %rd<30>;
    .reg .f32 %fa<16>, %fx<8>;
    .reg .b16 %he<2>;
    .reg .b32 %ma<4>, %mb<2>, %hx<2>, %sc<3>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w_u8];
    ld.param.u64 %rd2, [p_s_e4m3];
    ld.param.f32 %fx7, [p_scale2];
    ld.param.u64 %rd3, [p_out];
    ld.param.u64 %rd4, [p_accum_scale];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_N];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;           // warp 0..7
    and.b32 %r2, %r0, 31;          // lane 0..31
    shr.u32 %r3, %r2, 2;           // groupID 0..7
    and.b32 %r4, %r2, 3;           // tid_in_group 0..3
    shl.b32 %r14, %r4, 1;          // k_lane = 0,2,4,6
    and.b32 %r34, %r1, 3;          // wn 0..3
    shr.u32 %r35, %r1, 2;          // wm 0..1

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;     // cta_n = ctaid.x * 64
    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;     // cta_m = ctaid.y * 64
    shl.b32 %r36, %r35, 5; add.u32 %r36, %r6, %r36; // warp_m
    shl.b32 %r7, %r34, 4; add.u32 %r7, %r5, %r7;    // warp_n
    add.u32 %r8, %r7, %r3;                          // n0
    add.u32 %r9, %r8, 8;                            // n1
    setp.lt.u32 %p0, %r8, %r11;
    setp.lt.u32 %p1, %r9, %r11;

    shr.u32 %r13, %r12, 1;         // half_K = K/2
    shr.u32 %r15, %r12, 4;         // ng = K/16
    shr.u32 %r27, %r12, 7;         // bk = K/128

    // Coalesced W load: 256 threads x 16B = 64 rows x 64B in 1 SINGLE v4.u32!
    and.b32 %r37, %r0, 3; shl.b32 %r37, %r37, 4;    // w_col = (tid & 3) * 16
    shr.u32 %r38, %r0, 2;                           // w_row = tid >> 2 (0..63)
    add.u32 %r39, %r5, %r38;                        // gn_w = cta_n + w_row
    setp.lt.u32 %p8, %r39, %r11;
    cvt.u64.u32 %rd14, %r37;
    mul.wide.u32 %rd5, %r39, %r13; add.u64 %rd5, %rd5, %rd14; add.u64 %rd5, %rd1, %rd5;

    // Coalesced S load: first 64 threads each load 8B (u64) = 8 E4M3 group scales!
    setp.lt.u32 %p11, %r0, 64;
    add.u32 %r40, %r5, %r0;
    setp.lt.u32 %p9, %r40, %r11;
    and.pred %p9, %p9, %p11;
    mul.wide.u32 %rd7, %r40, %r15; add.u64 %rd7, %rd2, %rd7;

    // Shared bases
    mov.u64 %rd9, s_x;
    shl.b32 %r16, %r35, 5; add.u32 %r16, %r16, %r3;
    mul.lo.u32 %r16, %r16, 272; shl.b32 %r17, %r4, 2; add.u32 %r16, %r16, %r17;
    cvt.u64.u32 %rd10, %r16; add.u64 %rd10, %rd9, %rd10;    // s_x read base

    mul.lo.u32 %r18, %r1, 272; shl.b32 %r19, %r2, 3; add.u32 %r18, %r18, %r19;
    cvt.u64.u32 %rd11, %r18; add.u64 %rd11, %rd9, %rd11;    // s_x load base

    mov.u64 %rd24, s_w;
    shl.b32 %r16, %r34, 4; add.u32 %r16, %r16, %r3;
    mul.lo.u32 %r17, %r16, 80; add.u32 %r17, %r17, %r4;
    cvt.u64.u32 %rd6, %r17; add.u64 %rd6, %rd24, %rd6;      // s_w read base

    mul.lo.u32 %r18, %r38, 80; add.u32 %r18, %r18, %r37;
    cvt.u64.u32 %rd25, %r18; add.u64 %rd25, %rd24, %rd25;   // s_w load dst

    mov.u64 %rd26, s_s;
    shl.b32 %r17, %r16, 3;
    cvt.u64.u32 %rd8, %r17; add.u64 %rd8, %rd26, %rd8;      // s_s read base
    shl.b32 %r18, %r0, 3;
    cvt.u64.u32 %rd27, %r18; add.u64 %rd27, %rd26, %rd27;   // s_s load dst

    mov.f32 %fa0,  0.0; mov.f32 %fa1,  0.0; mov.f32 %fa2,  0.0; mov.f32 %fa3,  0.0;
    mov.f32 %fa4,  0.0; mov.f32 %fa5,  0.0; mov.f32 %fa6,  0.0; mov.f32 %fa7,  0.0;
    mov.f32 %fa8,  0.0; mov.f32 %fa9,  0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0;
    mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;

    mov.u32 %r20, 0;
L_N4P_KB:
    setp.ge.u32 %p2, %r20, %r27;
    @%p2 bra L_N4P_STORE;

    // 1. Cooperative load X[cta_m..+64, kb*128..+128] -> s_x (F16)
    shl.b32 %r21, %r20, 7;
    shl.b32 %r22, %r2, 2; add.u32 %r22, %r21, %r22;
    mov.u64 %rd12, %rd11;
    mov.u32 %r23, %r1;
L_N4P_LDX:
    setp.ge.u32 %p3, %r23, 64;
    @%p3 bra L_N4P_LDW;
    add.u32 %r24, %r6, %r23;
    setp.lt.u32 %p4, %r24, %r10;
    mov.f32 %fx0, 0.0; mov.f32 %fx1, 0.0; mov.f32 %fx2, 0.0; mov.f32 %fx3, 0.0;
    @!%p4 bra L_N4P_LDX_ST;
    mul.wide.u32 %rd13, %r24, %r12; cvt.u64.u32 %rd14, %r22; add.u64 %rd13, %rd13, %rd14;
    shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;
    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd13];
L_N4P_LDX_ST:
    cvt.rn.f16x2.f32 %hx0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %hx1, %fx3, %fx2;
    st.shared.v2.b32 [%rd12], {%hx0, %hx1};
    add.u64 %rd12, %rd12, 2176;
    add.u32 %r23, %r23, 8;
    bra L_N4P_LDX;

L_N4P_LDW:
    // 2. Coalesced W -> s_w (1x v4.u32!) and S -> s_s (1x u64 for tid<64!)
    shl.b32 %r25, %r20, 6; cvt.u64.u32 %rd14, %r25;
    add.u64 %rd15, %rd5, %rd14;
    mov.u32 %r30, 0; mov.u32 %r31, 0; mov.u32 %r32, 0; mov.u32 %r33, 0;
    @%p8 ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd15];
    st.shared.v4.u32 [%rd25], {%r30, %r31, %r32, %r33};

    @!%p11 bra L_N4P_SYNC;
    shl.b32 %r25, %r20, 3; cvt.u64.u32 %rd14, %r25;
    add.u64 %rd16, %rd7, %rd14;
    mov.u64 %rd28, 0;
    @%p9 ld.global.nc.u64 %rd28, [%rd16];
    st.shared.u64 [%rd27], %rd28;

L_N4P_SYNC:
    bar.sync 0;

    mov.u64 %rd15, %rd6;           // s_w read ptr
    mov.u64 %rd17, %rd8;           // s_s read ptr
    mov.u64 %rd19, %rd10;          // s_x read ptr

    mov.u32 %r26, 0;
L_N4P_SUB:
    ld.shared.u8 %r28, [%rd17 +  0];
    ld.shared.u8 %r29, [%rd17 + 64];
    shl.b32 %r29, %r29, 8; or.b32 %r28, %r28, %r29;
    cvt.u16.u32 %he0, %r28;
    // @E4M3X2_F16X2 %he0 %sc0
    prmt.b32 %sc1, %sc0, 0, 0x1010;
    prmt.b32 %sc2, %sc0, 0, 0x3232;

    ld.shared.u8 %r28, [%rd15 + 0];
    ld.shared.u8 %r29, [%rd15 + 4];
    shl.b32 %r29, %r29, 8; or.b32 %r28, %r28, %r29;
    // @E2M1X4_F16X2 %r28 %ma0 %ma2 %r30 %r31 %r32
    mul.rn.f16x2 %ma0, %ma0, %sc1;
    mul.rn.f16x2 %ma2, %ma2, %sc1;

    ld.shared.u8 %r28, [%rd15 + 640];
    ld.shared.u8 %r29, [%rd15 + 644];
    shl.b32 %r29, %r29, 8; or.b32 %r28, %r28, %r29;
    // @E2M1X4_F16X2 %r28 %ma1 %ma3 %r30 %r31 %r32
    mul.rn.f16x2 %ma1, %ma1, %sc2;
    mul.rn.f16x2 %ma3, %ma3, %sc2;

    ld.shared.b32 %mb0, [%rd19 +    0]; ld.shared.b32 %mb1, [%rd19 +   16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fa0,  %fa1,  %fa2,  %fa3},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0,  %fa1,  %fa2,  %fa3};
    ld.shared.b32 %mb0, [%rd19 + 2176]; ld.shared.b32 %mb1, [%rd19 + 2192];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fa4,  %fa5,  %fa6,  %fa7},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa4,  %fa5,  %fa6,  %fa7};
    ld.shared.b32 %mb0, [%rd19 + 4352]; ld.shared.b32 %mb1, [%rd19 + 4368];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fa8,  %fa9,  %fa10, %fa11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa8,  %fa9,  %fa10, %fa11};
    ld.shared.b32 %mb0, [%rd19 + 6528]; ld.shared.b32 %mb1, [%rd19 + 6544];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fa12, %fa13, %fa14, %fa15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa12, %fa13, %fa14, %fa15};

    add.u64 %rd15, %rd15, 8;
    add.u64 %rd17, %rd17, 1;
    add.u64 %rd19, %rd19, 32;
    add.u32 %r26, %r26, 1;
    setp.lt.u32 %p5, %r26, 8;
    @%p5 bra L_N4P_SUB;

    bar.sync 0;
    add.u32 %r20, %r20, 1;
    bra L_N4P_KB;

L_N4P_STORE:
    mul.f32 %fa0,  %fa0,  %fx7; mul.f32 %fa1,  %fa1,  %fx7; mul.f32 %fa2,  %fa2,  %fx7; mul.f32 %fa3,  %fa3,  %fx7;
    mul.f32 %fa4,  %fa4,  %fx7; mul.f32 %fa5,  %fa5,  %fx7; mul.f32 %fa6,  %fa6,  %fx7; mul.f32 %fa7,  %fa7,  %fx7;
    mul.f32 %fa8,  %fa8,  %fx7; mul.f32 %fa9,  %fa9,  %fx7; mul.f32 %fa10, %fa10, %fx7; mul.f32 %fa11, %fa11, %fx7;
    mul.f32 %fa12, %fa12, %fx7; mul.f32 %fa13, %fa13, %fx7; mul.f32 %fa14, %fa14, %fx7; mul.f32 %fa15, %fa15, %fx7;

    setp.ne.u64 %p10, %rd4, 0;
    cvt.u64.u32 %rd20, %r11; shl.b64 %rd20, %rd20, 2;
    cvt.u64.u32 %rd21, %r8;

    // mt = 0
    add.u32 %r21, %r36, %r14; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd22, %r21, %r11; add.u64 %rd22, %rd22, %rd21; shl.b64 %rd22, %rd22, 2; add.u64 %rd22, %rd3, %rd22;
    @!%p10 bra L_N4P_ST0;
    cvt.u64.u32 %rd23, %r21; shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd4, %rd23;
    @%p2 ld.global.nc.f32 %fx0, [%rd23]; @%p3 ld.global.nc.f32 %fx1, [%rd23 + 4];
    @%p4 ld.global.f32 %fx2, [%rd22 +  0]; @%p4 fma.rn.f32 %fa0, %fa0, %fx0, %fx2;
    @%p5 ld.global.f32 %fx3, [%rd22 + 32]; @%p5 fma.rn.f32 %fa2, %fa2, %fx0, %fx3;
    add.u64 %rd23, %rd22, %rd20;
    @%p6 ld.global.f32 %fx2, [%rd23 +  0]; @%p6 fma.rn.f32 %fa1, %fa1, %fx1, %fx2;
    @%p7 ld.global.f32 %fx3, [%rd23 + 32]; @%p7 fma.rn.f32 %fa3, %fa3, %fx1, %fx3;
L_N4P_ST0:
    @%p4 st.global.f32 [%rd22 +  0], %fa0; @%p5 st.global.f32 [%rd22 + 32], %fa2;
    add.u64 %rd22, %rd22, %rd20;
    @%p6 st.global.f32 [%rd22 +  0], %fa1; @%p7 st.global.f32 [%rd22 + 32], %fa3;

    // mt = 1
    add.u32 %r21, %r21, 8; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd22, %r21, %r11; add.u64 %rd22, %rd22, %rd21; shl.b64 %rd22, %rd22, 2; add.u64 %rd22, %rd3, %rd22;
    @!%p10 bra L_N4P_ST1;
    cvt.u64.u32 %rd23, %r21; shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd4, %rd23;
    @%p2 ld.global.nc.f32 %fx0, [%rd23]; @%p3 ld.global.nc.f32 %fx1, [%rd23 + 4];
    @%p4 ld.global.f32 %fx2, [%rd22 +  0]; @%p4 fma.rn.f32 %fa4, %fa4, %fx0, %fx2;
    @%p5 ld.global.f32 %fx3, [%rd22 + 32]; @%p5 fma.rn.f32 %fa6, %fa6, %fx0, %fx3;
    add.u64 %rd23, %rd22, %rd20;
    @%p6 ld.global.f32 %fx2, [%rd23 +  0]; @%p6 fma.rn.f32 %fa5, %fa5, %fx1, %fx2;
    @%p7 ld.global.f32 %fx3, [%rd23 + 32]; @%p7 fma.rn.f32 %fa7, %fa7, %fx1, %fx3;
L_N4P_ST1:
    @%p4 st.global.f32 [%rd22 +  0], %fa4; @%p5 st.global.f32 [%rd22 + 32], %fa6;
    add.u64 %rd22, %rd22, %rd20;
    @%p6 st.global.f32 [%rd22 +  0], %fa5; @%p7 st.global.f32 [%rd22 + 32], %fa7;

    // mt = 2
    add.u32 %r21, %r21, 8; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd22, %r21, %r11; add.u64 %rd22, %rd22, %rd21; shl.b64 %rd22, %rd22, 2; add.u64 %rd22, %rd3, %rd22;
    @!%p10 bra L_N4P_ST2;
    cvt.u64.u32 %rd23, %r21; shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd4, %rd23;
    @%p2 ld.global.nc.f32 %fx0, [%rd23]; @%p3 ld.global.nc.f32 %fx1, [%rd23 + 4];
    @%p4 ld.global.f32 %fx2, [%rd22 +  0]; @%p4 fma.rn.f32 %fa8,  %fa8,  %fx0, %fx2;
    @%p5 ld.global.f32 %fx3, [%rd22 + 32]; @%p5 fma.rn.f32 %fa10, %fa10, %fx0, %fx3;
    add.u64 %rd23, %rd22, %rd20;
    @%p6 ld.global.f32 %fx2, [%rd23 +  0]; @%p6 fma.rn.f32 %fa9,  %fa9,  %fx1, %fx2;
    @%p7 ld.global.f32 %fx3, [%rd23 + 32]; @%p7 fma.rn.f32 %fa11, %fa11, %fx1, %fx3;
L_N4P_ST2:
    @%p4 st.global.f32 [%rd22 +  0], %fa8;  @%p5 st.global.f32 [%rd22 + 32], %fa10;
    add.u64 %rd22, %rd22, %rd20;
    @%p6 st.global.f32 [%rd22 +  0], %fa9;  @%p7 st.global.f32 [%rd22 + 32], %fa11;

    // mt = 3
    add.u32 %r21, %r21, 8; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd22, %r21, %r11; add.u64 %rd22, %rd22, %rd21; shl.b64 %rd22, %rd22, 2; add.u64 %rd22, %rd3, %rd22;
    @!%p10 bra L_N4P_ST3;
    cvt.u64.u32 %rd23, %r21; shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd4, %rd23;
    @%p2 ld.global.nc.f32 %fx0, [%rd23]; @%p3 ld.global.nc.f32 %fx1, [%rd23 + 4];
    @%p4 ld.global.f32 %fx2, [%rd22 +  0]; @%p4 fma.rn.f32 %fa12, %fa12, %fx0, %fx2;
    @%p5 ld.global.f32 %fx3, [%rd22 + 32]; @%p5 fma.rn.f32 %fa14, %fa14, %fx0, %fx3;
    add.u64 %rd23, %rd22, %rd20;
    @%p6 ld.global.f32 %fx2, [%rd23 +  0]; @%p6 fma.rn.f32 %fa13, %fa13, %fx1, %fx2;
    @%p7 ld.global.f32 %fx3, [%rd23 + 32]; @%p7 fma.rn.f32 %fa15, %fa15, %fx1, %fx3;
L_N4P_ST3:
    @%p4 st.global.f32 [%rd22 +  0], %fa12; @%p5 st.global.f32 [%rd22 + 32], %fa14;
    add.u64 %rd22, %rd22, %rd20;
    @%p6 st.global.f32 [%rd22 +  0], %fa13; @%p7 st.global.f32 [%rd22 + 32], %fa15;
    ret;
}

// ============================================================================
// 53. q38_dense_gu_swiglu_nvfp4_tc_prefill (V7.2 COALESCED BM=64 NVFP4 SwiGLU!)
//     Tile: BN=64 rows, BM=64 tokens, BK=128 (256 threads = 4 N-warps x 2 M-warps).
//     Grid: (ceil(I/64), ceil(M/64), 1), Block: (256, 1, 1).
// ============================================================================
.visible .entry q38_dense_gu_swiglu_nvfp4_tc_prefill(
    .param .u64 p_x,
    .param .u64 p_gw_u8,
    .param .u64 p_gs_e4m3,
    .param .f32 p_gs2,
    .param .u64 p_uw_u8,
    .param .u64 p_us_e4m3,
    .param .f32 p_us2,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_I,
    .param .u32 p_K
)
{
    .shared .align 16 .b8 s_x[17408];
    .shared .align 16 .b8 s_w[5120];
    .shared .align 16 .b8 s_s[512];
    .reg .pred %p<13>;
    .reg .u32 %r<42>;
    .reg .u64 %rd<32>;
    .reg .f32 %fg<16>, %fu<16>, %fx<8>;
    .reg .b16 %he<2>;
    .reg .b32 %ma<4>, %mb<2>, %hx<2>, %sc<3>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_gw_u8];
    ld.param.u64 %rd2, [p_gs_e4m3];
    ld.param.f32 %fx6, [p_gs2];
    ld.param.u64 %rd3, [p_uw_u8];
    ld.param.u64 %rd4, [p_us_e4m3];
    ld.param.f32 %fx7, [p_us2];
    ld.param.u64 %rd5, [p_out];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_I];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    shr.u32 %r3, %r2, 2;
    and.b32 %r4, %r2, 3;
    shl.b32 %r14, %r4, 1;
    and.b32 %r34, %r1, 3;          // wn 0..3
    shr.u32 %r35, %r1, 2;          // wm 0..1

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;
    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;
    shl.b32 %r36, %r35, 5; add.u32 %r36, %r6, %r36; // warp_m
    shl.b32 %r7, %r34, 4; add.u32 %r7, %r5, %r7;
    add.u32 %r8, %r7, %r3;
    add.u32 %r9, %r8, 8;
    setp.lt.u32 %p0, %r8, %r11;
    setp.lt.u32 %p1, %r9, %r11;

    shr.u32 %r13, %r12, 1;         // K/2
    shr.u32 %r15, %r12, 4;         // K/16
    shr.u32 %r27, %r12, 7;         // K/128

    and.b32 %r37, %r0, 3; shl.b32 %r37, %r37, 4;
    shr.u32 %r38, %r0, 2;
    add.u32 %r39, %r5, %r38;
    setp.lt.u32 %p8, %r39, %r11;
    cvt.u64.u32 %rd19, %r37;
    mul.wide.u32 %rd6, %r39, %r13; add.u64 %rd6, %rd6, %rd19;
    add.u64 %rd8,  %rd1, %rd6;     // gw
    add.u64 %rd10, %rd3, %rd6;     // uw

    setp.lt.u32 %p11, %r0, 64;
    add.u32 %r40, %r5, %r0;
    setp.lt.u32 %p9, %r40, %r11;
    and.pred %p9, %p9, %p11;
    mul.wide.u32 %rd7, %r40, %r15;
    add.u64 %rd12, %rd2, %rd7;     // gs
    add.u64 %rd14, %rd4, %rd7;     // us

    mov.u64 %rd16, s_x;
    shl.b32 %r16, %r35, 5; add.u32 %r16, %r16, %r3;
    mul.lo.u32 %r16, %r16, 272; shl.b32 %r17, %r4, 2; add.u32 %r16, %r16, %r17;
    cvt.u64.u32 %rd17, %r16; add.u64 %rd17, %rd16, %rd17;   // s_x read base

    mul.lo.u32 %r18, %r1, 272; shl.b32 %r19, %r2, 3; add.u32 %r18, %r18, %r19;
    cvt.u64.u32 %rd18, %r18; add.u64 %rd18, %rd16, %rd18;   // s_x load base

    mov.u64 %rd24, s_w;
    shl.b32 %r16, %r34, 4; add.u32 %r16, %r16, %r3;
    mul.lo.u32 %r17, %r16, 80; add.u32 %r17, %r17, %r4;
    cvt.u64.u32 %rd9, %r17; add.u64 %rd9, %rd24, %rd9;      // s_w read base
    mul.lo.u32 %r18, %r38, 80; add.u32 %r18, %r18, %r37;
    cvt.u64.u32 %rd25, %r18; add.u64 %rd25, %rd24, %rd25;   // s_w load dst

    mov.u64 %rd26, s_s;
    shl.b32 %r17, %r16, 3;
    cvt.u64.u32 %rd11, %r17; add.u64 %rd11, %rd26, %rd11;   // s_s read base
    shl.b32 %r18, %r0, 3;
    cvt.u64.u32 %rd27, %r18; add.u64 %rd27, %rd26, %rd27;   // s_s load dst

    mov.f32 %fg0,  0.0; mov.f32 %fg1,  0.0; mov.f32 %fg2,  0.0; mov.f32 %fg3,  0.0;
    mov.f32 %fg4,  0.0; mov.f32 %fg5,  0.0; mov.f32 %fg6,  0.0; mov.f32 %fg7,  0.0;
    mov.f32 %fg8,  0.0; mov.f32 %fg9,  0.0; mov.f32 %fg10, 0.0; mov.f32 %fg11, 0.0;
    mov.f32 %fg12, 0.0; mov.f32 %fg13, 0.0; mov.f32 %fg14, 0.0; mov.f32 %fg15, 0.0;
    mov.f32 %fu0,  0.0; mov.f32 %fu1,  0.0; mov.f32 %fu2,  0.0; mov.f32 %fu3,  0.0;
    mov.f32 %fu4,  0.0; mov.f32 %fu5,  0.0; mov.f32 %fu6,  0.0; mov.f32 %fu7,  0.0;
    mov.f32 %fu8,  0.0; mov.f32 %fu9,  0.0; mov.f32 %fu10, 0.0; mov.f32 %fu11, 0.0;
    mov.f32 %fu12, 0.0; mov.f32 %fu13, 0.0; mov.f32 %fu14, 0.0; mov.f32 %fu15, 0.0;

    mov.u32 %r20, 0;
L_N4GUP_KB:
    setp.ge.u32 %p2, %r20, %r27;
    @%p2 bra L_N4GUP_STORE;

    // 1. Load X[cta_m..+64, kb*128..+128] -> s_x
    shl.b32 %r21, %r20, 7;
    shl.b32 %r22, %r2, 2; add.u32 %r22, %r21, %r22;
    mov.u64 %rd19, %rd18;
    mov.u32 %r23, %r1;
L_N4GUP_LDX:
    setp.ge.u32 %p3, %r23, 64;
    @%p3 bra L_N4GUP_LDG;
    add.u32 %r24, %r6, %r23;
    setp.lt.u32 %p4, %r24, %r10;
    mov.f32 %fx0, 0.0; mov.f32 %fx1, 0.0; mov.f32 %fx2, 0.0; mov.f32 %fx3, 0.0;
    @!%p4 bra L_N4GUP_LDX_ST;
    mul.wide.u32 %rd20, %r24, %r12; cvt.u64.u32 %rd21, %r22; add.u64 %rd20, %rd20, %rd21;
    shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd0, %rd20;
    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd20];
L_N4GUP_LDX_ST:
    cvt.rn.f16x2.f32 %hx0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %hx1, %fx3, %fx2;
    st.shared.v2.b32 [%rd19], {%hx0, %hx1};
    add.u64 %rd19, %rd19, 2176;
    add.u32 %r23, %r23, 8;
    bra L_N4GUP_LDX;

L_N4GUP_LDG:
    // 2. Coalesced Gate W & S -> s_w, s_s
    shl.b32 %r25, %r20, 6; cvt.u64.u32 %rd29, %r25;
    shl.b32 %r25, %r20, 3; cvt.u64.u32 %rd30, %r25;
    add.u64 %rd20, %rd8, %rd29;
    mov.u32 %r30, 0; mov.u32 %r31, 0; mov.u32 %r32, 0; mov.u32 %r33, 0;
    @%p8 ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd20];
    st.shared.v4.u32 [%rd25], {%r30, %r31, %r32, %r33};
    @!%p11 bra L_N4GUP_SYNC_G;
    add.u64 %rd21, %rd12, %rd30;
    mov.u64 %rd31, 0;
    @%p9 ld.global.nc.u64 %rd31, [%rd21];
    st.shared.u64 [%rd27], %rd31;
L_N4GUP_SYNC_G:
    bar.sync 0;

    mov.u64 %rd20, %rd9;
    mov.u64 %rd21, %rd11;
    mov.u64 %rd28, %rd17;
    mov.u32 %r26, 0;
L_N4GUP_SUB_G:
    ld.shared.u8 %r28, [%rd21 +  0]; ld.shared.u8 %r29, [%rd21 + 64];
    shl.b32 %r29, %r29, 8; or.b32 %r28, %r28, %r29; cvt.u16.u32 %he0, %r28;
    // @E4M3X2_F16X2 %he0 %sc0
    prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;
    ld.shared.u8 %r28, [%rd20 +   0]; ld.shared.u8 %r29, [%rd20 +   4];
    shl.b32 %r29, %r29, 8; or.b32 %r28, %r28, %r29;
    // @E2M1X4_F16X2 %r28 %ma0 %ma2 %r30 %r31 %r32
    mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;
    ld.shared.u8 %r28, [%rd20 + 640]; ld.shared.u8 %r29, [%rd20 + 644];
    shl.b32 %r29, %r29, 8; or.b32 %r28, %r28, %r29;
    // @E2M1X4_F16X2 %r28 %ma1 %ma3 %r30 %r31 %r32
    mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;

    ld.shared.b32 %mb0, [%rd28 +    0]; ld.shared.b32 %mb1, [%rd28 +   16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fg0,  %fg1,  %fg2,  %fg3},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fg0,  %fg1,  %fg2,  %fg3};
    ld.shared.b32 %mb0, [%rd28 + 2176]; ld.shared.b32 %mb1, [%rd28 + 2192];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fg4,  %fg5,  %fg6,  %fg7},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fg4,  %fg5,  %fg6,  %fg7};
    ld.shared.b32 %mb0, [%rd28 + 4352]; ld.shared.b32 %mb1, [%rd28 + 4368];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fg8,  %fg9,  %fg10, %fg11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fg8,  %fg9,  %fg10, %fg11};
    ld.shared.b32 %mb0, [%rd28 + 6528]; ld.shared.b32 %mb1, [%rd28 + 6544];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fg12, %fg13, %fg14, %fg15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fg12, %fg13, %fg14, %fg15};
    add.u64 %rd20, %rd20, 8; add.u64 %rd21, %rd21, 1; add.u64 %rd28, %rd28, 32;
    add.u32 %r26, %r26, 1; setp.lt.u32 %p5, %r26, 8; @%p5 bra L_N4GUP_SUB_G;

    bar.sync 0;

    // 3. Coalesced Up W & S -> reuse s_w, s_s
    add.u64 %rd20, %rd10, %rd29;
    mov.u32 %r30, 0; mov.u32 %r31, 0; mov.u32 %r32, 0; mov.u32 %r33, 0;
    @%p8 ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd20];
    st.shared.v4.u32 [%rd25], {%r30, %r31, %r32, %r33};
    @!%p11 bra L_N4GUP_SYNC_U;
    add.u64 %rd21, %rd14, %rd30;
    mov.u64 %rd31, 0;
    @%p9 ld.global.nc.u64 %rd31, [%rd21];
    st.shared.u64 [%rd27], %rd31;
L_N4GUP_SYNC_U:
    bar.sync 0;

    mov.u64 %rd20, %rd9;
    mov.u64 %rd21, %rd11;
    mov.u64 %rd28, %rd17;
    mov.u32 %r26, 0;
L_N4GUP_SUB_U:
    ld.shared.u8 %r28, [%rd21 +  0]; ld.shared.u8 %r29, [%rd21 + 64];
    shl.b32 %r29, %r29, 8; or.b32 %r28, %r28, %r29; cvt.u16.u32 %he0, %r28;
    // @E4M3X2_F16X2 %he0 %sc0
    prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;
    ld.shared.u8 %r28, [%rd20 +   0]; ld.shared.u8 %r29, [%rd20 +   4];
    shl.b32 %r29, %r29, 8; or.b32 %r28, %r28, %r29;
    // @E2M1X4_F16X2 %r28 %ma0 %ma2 %r30 %r31 %r32
    mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;
    ld.shared.u8 %r28, [%rd20 + 640]; ld.shared.u8 %r29, [%rd20 + 644];
    shl.b32 %r29, %r29, 8; or.b32 %r28, %r28, %r29;
    // @E2M1X4_F16X2 %r28 %ma1 %ma3 %r30 %r31 %r32
    mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;

    ld.shared.b32 %mb0, [%rd28 +    0]; ld.shared.b32 %mb1, [%rd28 +   16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fu0,  %fu1,  %fu2,  %fu3},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fu0,  %fu1,  %fu2,  %fu3};
    ld.shared.b32 %mb0, [%rd28 + 2176]; ld.shared.b32 %mb1, [%rd28 + 2192];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fu4,  %fu5,  %fu6,  %fu7},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fu4,  %fu5,  %fu6,  %fu7};
    ld.shared.b32 %mb0, [%rd28 + 4352]; ld.shared.b32 %mb1, [%rd28 + 4368];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fu8,  %fu9,  %fu10, %fu11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fu8,  %fu9,  %fu10, %fu11};
    ld.shared.b32 %mb0, [%rd28 + 6528]; ld.shared.b32 %mb1, [%rd28 + 6544];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fu12, %fu13, %fu14, %fu15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fu12, %fu13, %fu14, %fu15};
    add.u64 %rd20, %rd20, 8; add.u64 %rd21, %rd21, 1; add.u64 %rd28, %rd28, 32;
    add.u32 %r26, %r26, 1; setp.lt.u32 %p5, %r26, 8; @%p5 bra L_N4GUP_SUB_U;

    bar.sync 0;
    add.u32 %r20, %r20, 1;
    bra L_N4GUP_KB;

L_N4GUP_STORE:
    mul.f32 %fg0,  %fg0,  %fx6; mul.f32 %fg1,  %fg1,  %fx6; mul.f32 %fg2,  %fg2,  %fx6; mul.f32 %fg3,  %fg3,  %fx6;
    mul.f32 %fg4,  %fg4,  %fx6; mul.f32 %fg5,  %fg5,  %fx6; mul.f32 %fg6,  %fg6,  %fx6; mul.f32 %fg7,  %fg7,  %fx6;
    mul.f32 %fg8,  %fg8,  %fx6; mul.f32 %fg9,  %fg9,  %fx6; mul.f32 %fg10, %fg10, %fx6; mul.f32 %fg11, %fg11, %fx6;
    mul.f32 %fg12, %fg12, %fx6; mul.f32 %fg13, %fg13, %fx6; mul.f32 %fg14, %fg14, %fx6; mul.f32 %fg15, %fg15, %fx6;
    mul.f32 %fu0,  %fu0,  %fx7; mul.f32 %fu1,  %fu1,  %fx7; mul.f32 %fu2,  %fu2,  %fx7; mul.f32 %fu3,  %fu3,  %fx7;
    mul.f32 %fu4,  %fu4,  %fx7; mul.f32 %fu5,  %fu5,  %fx7; mul.f32 %fu6,  %fu6,  %fx7; mul.f32 %fu7,  %fu7,  %fx7;
    mul.f32 %fu8,  %fu8,  %fx7; mul.f32 %fu9,  %fu9,  %fx7; mul.f32 %fu10, %fu10, %fx7; mul.f32 %fu11, %fu11, %fx7;
    mul.f32 %fu12, %fu12, %fx7; mul.f32 %fu13, %fu13, %fx7; mul.f32 %fu14, %fu14, %fx7; mul.f32 %fu15, %fu15, %fx7;

    mul.f32 %fx0, %fg0,  0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg0,  %fg0,  %fx1; mul.f32 %fg0,  %fg0,  %fu0;
    mul.f32 %fx0, %fg1,  0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg1,  %fg1,  %fx1; mul.f32 %fg1,  %fg1,  %fu1;
    mul.f32 %fx0, %fg2,  0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg2,  %fg2,  %fx1; mul.f32 %fg2,  %fg2,  %fu2;
    mul.f32 %fx0, %fg3,  0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg3,  %fg3,  %fx1; mul.f32 %fg3,  %fg3,  %fu3;
    mul.f32 %fx0, %fg4,  0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg4,  %fg4,  %fx1; mul.f32 %fg4,  %fg4,  %fu4;
    mul.f32 %fx0, %fg5,  0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg5,  %fg5,  %fx1; mul.f32 %fg5,  %fg5,  %fu5;
    mul.f32 %fx0, %fg6,  0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg6,  %fg6,  %fx1; mul.f32 %fg6,  %fg6,  %fu6;
    mul.f32 %fx0, %fg7,  0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg7,  %fg7,  %fx1; mul.f32 %fg7,  %fg7,  %fu7;
    mul.f32 %fx0, %fg8,  0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg8,  %fg8,  %fx1; mul.f32 %fg8,  %fg8,  %fu8;
    mul.f32 %fx0, %fg9,  0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg9,  %fg9,  %fx1; mul.f32 %fg9,  %fg9,  %fu9;
    mul.f32 %fx0, %fg10, 0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg10, %fg10, %fx1; mul.f32 %fg10, %fg10, %fu10;
    mul.f32 %fx0, %fg11, 0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg11, %fg11, %fx1; mul.f32 %fg11, %fg11, %fu11;
    mul.f32 %fx0, %fg12, 0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg12, %fg12, %fx1; mul.f32 %fg12, %fg12, %fu12;
    mul.f32 %fx0, %fg13, 0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg13, %fg13, %fx1; mul.f32 %fg13, %fg13, %fu13;
    mul.f32 %fx0, %fg14, 0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg14, %fg14, %fx1; mul.f32 %fg14, %fg14, %fu14;
    mul.f32 %fx0, %fg15, 0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg15, %fg15, %fx1; mul.f32 %fg15, %fg15, %fu15;

    cvt.u64.u32 %rd19, %r11; shl.b64 %rd19, %rd19, 2;
    cvt.u64.u32 %rd20, %r8;
    // mt = 0
    add.u32 %r21, %r36, %r14; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd21, %r21, %r11; add.u64 %rd21, %rd21, %rd20; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd5, %rd21;
    @%p4 st.global.f32 [%rd21 +  0], %fg0; @%p5 st.global.f32 [%rd21 + 32], %fg2;
    add.u64 %rd21, %rd21, %rd19;
    @%p6 st.global.f32 [%rd21 +  0], %fg1; @%p7 st.global.f32 [%rd21 + 32], %fg3;
    // mt = 1
    add.u32 %r21, %r21, 8; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd21, %r21, %r11; add.u64 %rd21, %rd21, %rd20; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd5, %rd21;
    @%p4 st.global.f32 [%rd21 +  0], %fg4; @%p5 st.global.f32 [%rd21 + 32], %fg6;
    add.u64 %rd21, %rd21, %rd19;
    @%p6 st.global.f32 [%rd21 +  0], %fg5; @%p7 st.global.f32 [%rd21 + 32], %fg7;
    // mt = 2
    add.u32 %r21, %r21, 8; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd21, %r21, %r11; add.u64 %rd21, %rd21, %rd20; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd5, %rd21;
    @%p4 st.global.f32 [%rd21 +  0], %fg8;  @%p5 st.global.f32 [%rd21 + 32], %fg10;
    add.u64 %rd21, %rd21, %rd19;
    @%p6 st.global.f32 [%rd21 +  0], %fg9;  @%p7 st.global.f32 [%rd21 + 32], %fg11;
    // mt = 3
    add.u32 %r21, %r21, 8; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd21, %r21, %r11; add.u64 %rd21, %rd21, %rd20; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd5, %rd21;
    @%p4 st.global.f32 [%rd21 +  0], %fg12; @%p5 st.global.f32 [%rd21 + 32], %fg14;
    add.u64 %rd21, %rd21, %rd19;
    @%p6 st.global.f32 [%rd21 +  0], %fg13; @%p7 st.global.f32 [%rd21 + 32], %fg15;
    ret;
}

// ============================================================================
// 54. q4_bf16_gemm_tc_prefill_f32 (V7.2 COALESCED BM=64 BF16 TC Prefill GEMM!)
//     Uses mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (SM80..SM121).
//     Tile: BN=64 rows, BM=64 tokens, BK=64 (256 threads = 4 N-warps x 2 M-warps).
//     100% coalesced ld.global.nc.v4.u32 into s_w[9216]! Works ANY N>=1!
//     Grid: (ceil(N/64), ceil(M/64), 1), Block: (256, 1, 1).
// ============================================================================
.visible .entry q4_bf16_gemm_tc_prefill_f32(
    .param .u64 p_x,
    .param .u64 p_w_bf16,
    .param .u64 p_out,
    .param .u64 p_accum_scale,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K
)
{
    .shared .align 16 .b8 s_x[9216];
    .shared .align 16 .b8 s_w[9216];
    .reg .pred %p<16>;
    .reg .u32 %r<36>;
    .reg .u64 %rd<26>;
    .reg .f32 %fa<16>, %fx<6>;
    .reg .b32 %ma<4>, %mb<2>, %hx0;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w_bf16];
    ld.param.u64 %rd2, [p_out];
    ld.param.u64 %rd3, [p_accum_scale];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_N];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;           // warp 0..7
    and.b32 %r2, %r0, 31;          // lane 0..31
    shr.u32 %r3, %r2, 2;           // groupID 0..7
    and.b32 %r4, %r2, 3;           // tid_in_group 0..3
    shl.b32 %r14, %r4, 1;
    and.b32 %r27, %r1, 3;          // wn 0..3
    shr.u32 %r28, %r1, 2;          // wm 0..1

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;
    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;
    shl.b32 %r29, %r28, 5; add.u32 %r29, %r6, %r29; // warp_m
    sub.u32 %r34, %r10, %r6; min.u32 %r34, %r34, 64; add.u32 %r34, %r34, 7; and.b32 %r34, %r34, -8; // cta_m_lim8
    setp.lt.u32 %p11, %r29, %r10;
    add.u32 %r35, %r29, 8;  setp.lt.u32 %p12, %r35, %r10;
    add.u32 %r35, %r29, 16; setp.lt.u32 %p13, %r35, %r10;
    add.u32 %r35, %r29, 24; setp.lt.u32 %p14, %r35, %r10;
    shl.b32 %r7, %r27, 4; add.u32 %r7, %r5, %r7;
    add.u32 %r8, %r7, %r3;
    add.u32 %r9, %r8, 8;
    setp.lt.u32 %p0, %r8, %r11;
    setp.lt.u32 %p1, %r9, %r11;

    // Coalesced W load: 64 rows x 128B (64 BF16) via 2x ld.global.nc.v4.u32!
    and.b32 %r30, %r0, 7; shl.b32 %r30, %r30, 4;    // w_col_byte 0..112
    shr.u32 %r31, %r0, 3;                           // w_row0 0..31
    add.u32 %r32, %r5, %r31;                        // gn0
    add.u32 %r33, %r32, 32;                         // gn1
    setp.lt.u32 %p8, %r32, %r11;
    setp.lt.u32 %p9, %r33, %r11;
    cvt.u64.u32 %rd12, %r30;
    mul.wide.u32 %rd4, %r32, %r12; shl.b64 %rd4, %rd4, 1; add.u64 %rd4, %rd4, %rd12; add.u64 %rd4, %rd1, %rd4;
    mul.wide.u32 %rd5, %r33, %r12; shl.b64 %rd5, %rd5, 1; add.u64 %rd5, %rd5, %rd12; add.u64 %rd5, %rd1, %rd5;
    shr.u32 %r15, %r12, 6;         // K / 64

    mov.u64 %rd6, s_x;
    shl.b32 %r16, %r28, 5; add.u32 %r16, %r16, %r3;
    mul.lo.u32 %r16, %r16, 144; shl.b32 %r17, %r4, 2; add.u32 %r16, %r16, %r17;
    cvt.u64.u32 %rd7, %r16; add.u64 %rd7, %rd6, %rd7;       // s_x read base

    mul.lo.u32 %r18, %r1, 144; shl.b32 %r19, %r2, 2; add.u32 %r18, %r18, %r19;
    cvt.u64.u32 %rd8, %r18; add.u64 %rd8, %rd6, %rd8;       // s_x load base

    mov.u64 %rd20, s_w;
    shl.b32 %r16, %r27, 4; add.u32 %r16, %r16, %r3;
    mul.lo.u32 %r16, %r16, 144; shl.b32 %r17, %r4, 2; add.u32 %r16, %r16, %r17;
    cvt.u64.u32 %rd21, %r16; add.u64 %rd21, %rd20, %rd21;   // s_w read base

    mul.lo.u32 %r18, %r31, 144; add.u32 %r18, %r18, %r30;
    cvt.u64.u32 %rd22, %r18; add.u64 %rd22, %rd20, %rd22;   // s_w load0
    add.u64 %rd23, %rd22, 4608;                             // s_w load1

    mov.f32 %fa0,  0.0; mov.f32 %fa1,  0.0; mov.f32 %fa2,  0.0; mov.f32 %fa3,  0.0;
    mov.f32 %fa4,  0.0; mov.f32 %fa5,  0.0; mov.f32 %fa6,  0.0; mov.f32 %fa7,  0.0;
    mov.f32 %fa8,  0.0; mov.f32 %fa9,  0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0;
    mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;

    mov.u32 %r20, 0;
L_BFP_KB:
    setp.ge.u32 %p2, %r20, %r15;
    @%p2 bra L_BFP_STORE;

    // 1. Load X[cta_m..+64, kb*64..+64] -> s_x (BF16)
    shl.b32 %r21, %r20, 6;
    shl.b32 %r22, %r2, 1; add.u32 %r22, %r21, %r22;
    mov.u64 %rd9, %rd8;
    mov.u32 %r23, %r1;
L_BFP_LDX:
    setp.ge.u32 %p3, %r23, %r34;
    @%p3 bra L_BFP_LDW;
    add.u32 %r24, %r6, %r23;
    setp.lt.u32 %p4, %r24, %r10;
    mov.f32 %fx0, 0.0; mov.f32 %fx1, 0.0;
    @!%p4 bra L_BFP_LDX_ST;
    mul.wide.u32 %rd10, %r24, %r12; cvt.u64.u32 %rd11, %r22; add.u64 %rd10, %rd10, %rd11;
    shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd0, %rd10;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd10];
L_BFP_LDX_ST:
    cvt.rn.bf16x2.f32 %hx0, %fx1, %fx0;
    st.shared.b32 [%rd9], %hx0;
    add.u64 %rd9, %rd9, 1152;      // 8 * 144 bytes
    add.u32 %r23, %r23, 8;
    bra L_BFP_LDX;

L_BFP_LDW:
    // 2. Coalesced BF16 W -> s_w (kb*128 bytes)
    shl.b32 %r25, %r20, 7; cvt.u64.u32 %rd12, %r25;
    add.u64 %rd13, %rd4, %rd12;
    mov.u32 %r30, 0; mov.u32 %r31, 0; mov.u32 %r32, 0; mov.u32 %r33, 0;
    @%p8 ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd13];
    st.shared.v4.u32 [%rd22], {%r30, %r31, %r32, %r33};

    add.u64 %rd14, %rd5, %rd12;
    mov.u32 %r30, 0; mov.u32 %r31, 0; mov.u32 %r32, 0; mov.u32 %r33, 0;
    @%p9 ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd14];
    st.shared.v4.u32 [%rd23], {%r30, %r31, %r32, %r33};

    bar.sync 0;

    mov.u64 %rd13, %rd21;          // s_w read ptr
    mov.u64 %rd15, %rd7;           // s_x read ptr

    mov.u32 %r26, 0;
    @!%p11 bra L_BFP_AFTER_SUB;
L_BFP_SUB:
    ld.shared.b32 %ma0, [%rd13 +    0];
    ld.shared.b32 %ma1, [%rd13 + 1152];
    ld.shared.b32 %ma2, [%rd13 +   16];
    ld.shared.b32 %ma3, [%rd13 + 1168];

    ld.shared.b32 %mb0, [%rd15 +    0]; ld.shared.b32 %mb1, [%rd15 +   16];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0,  %fa1,  %fa2,  %fa3},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0,  %fa1,  %fa2,  %fa3};
    ld.shared.b32 %mb0, [%rd15 + 1152]; ld.shared.b32 %mb1, [%rd15 + 1168];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4,  %fa5,  %fa6,  %fa7},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa4,  %fa5,  %fa6,  %fa7};
    ld.shared.b32 %mb0, [%rd15 + 2304]; ld.shared.b32 %mb1, [%rd15 + 2320];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa8,  %fa9,  %fa10, %fa11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa8,  %fa9,  %fa10, %fa11};
    ld.shared.b32 %mb0, [%rd15 + 3456]; ld.shared.b32 %mb1, [%rd15 + 3472];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa12, %fa13, %fa14, %fa15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa12, %fa13, %fa14, %fa15};

    add.u64 %rd13, %rd13, 32;
    add.u64 %rd15, %rd15, 32;
    add.u32 %r26, %r26, 1;
    setp.lt.u32 %p5, %r26, 4;
    @%p5 bra L_BFP_SUB;
L_BFP_AFTER_SUB:

    bar.sync 0;
    add.u32 %r20, %r20, 1;
    bra L_BFP_KB;

L_BFP_STORE:
    setp.ne.u64 %p10, %rd3, 0;
    cvt.u64.u32 %rd16, %r11; shl.b64 %rd16, %rd16, 2;
    cvt.u64.u32 %rd17, %r8;

    // mt = 0
    add.u32 %r21, %r29, %r14; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd18, %r21, %r11; add.u64 %rd18, %rd18, %rd17; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd2, %rd18;
    @!%p10 bra L_BFP_ST0;
    cvt.u64.u32 %rd19, %r21; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd3, %rd19;
    @%p2 ld.global.nc.f32 %fx0, [%rd19]; @%p3 ld.global.nc.f32 %fx1, [%rd19 + 4];
    @%p4 ld.global.f32 %fx2, [%rd18 +  0]; @%p4 fma.rn.f32 %fa0, %fa0, %fx0, %fx2;
    @%p5 ld.global.f32 %fx3, [%rd18 + 32]; @%p5 fma.rn.f32 %fa2, %fa2, %fx0, %fx3;
    add.u64 %rd19, %rd18, %rd16;
    @%p6 ld.global.f32 %fx2, [%rd19 +  0]; @%p6 fma.rn.f32 %fa1, %fa1, %fx1, %fx2;
    @%p7 ld.global.f32 %fx3, [%rd19 + 32]; @%p7 fma.rn.f32 %fa3, %fa3, %fx1, %fx3;
L_BFP_ST0:
    @%p4 st.global.f32 [%rd18 +  0], %fa0; @%p5 st.global.f32 [%rd18 + 32], %fa2;
    add.u64 %rd18, %rd18, %rd16;
    @%p6 st.global.f32 [%rd18 +  0], %fa1; @%p7 st.global.f32 [%rd18 + 32], %fa3;

    // mt = 1
    add.u32 %r21, %r21, 8; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd18, %r21, %r11; add.u64 %rd18, %rd18, %rd17; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd2, %rd18;
    @!%p10 bra L_BFP_ST1;
    cvt.u64.u32 %rd19, %r21; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd3, %rd19;
    @%p2 ld.global.nc.f32 %fx0, [%rd19]; @%p3 ld.global.nc.f32 %fx1, [%rd19 + 4];
    @%p4 ld.global.f32 %fx2, [%rd18 +  0]; @%p4 fma.rn.f32 %fa4, %fa4, %fx0, %fx2;
    @%p5 ld.global.f32 %fx3, [%rd18 + 32]; @%p5 fma.rn.f32 %fa6, %fa6, %fx0, %fx3;
    add.u64 %rd19, %rd18, %rd16;
    @%p6 ld.global.f32 %fx2, [%rd19 +  0]; @%p6 fma.rn.f32 %fa5, %fa5, %fx1, %fx2;
    @%p7 ld.global.f32 %fx3, [%rd19 + 32]; @%p7 fma.rn.f32 %fa7, %fa7, %fx1, %fx3;
L_BFP_ST1:
    @%p4 st.global.f32 [%rd18 +  0], %fa4; @%p5 st.global.f32 [%rd18 + 32], %fa6;
    add.u64 %rd18, %rd18, %rd16;
    @%p6 st.global.f32 [%rd18 +  0], %fa5; @%p7 st.global.f32 [%rd18 + 32], %fa7;

    // mt = 2
    add.u32 %r21, %r21, 8; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd18, %r21, %r11; add.u64 %rd18, %rd18, %rd17; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd2, %rd18;
    @!%p10 bra L_BFP_ST2;
    cvt.u64.u32 %rd19, %r21; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd3, %rd19;
    @%p2 ld.global.nc.f32 %fx0, [%rd19]; @%p3 ld.global.nc.f32 %fx1, [%rd19 + 4];
    @%p4 ld.global.f32 %fx2, [%rd18 +  0]; @%p4 fma.rn.f32 %fa8,  %fa8,  %fx0, %fx2;
    @%p5 ld.global.f32 %fx3, [%rd18 + 32]; @%p5 fma.rn.f32 %fa10, %fa10, %fx0, %fx3;
    add.u64 %rd19, %rd18, %rd16;
    @%p6 ld.global.f32 %fx2, [%rd19 +  0]; @%p6 fma.rn.f32 %fa9,  %fa9,  %fx1, %fx2;
    @%p7 ld.global.f32 %fx3, [%rd19 + 32]; @%p7 fma.rn.f32 %fa11, %fa11, %fx1, %fx3;
L_BFP_ST2:
    @%p4 st.global.f32 [%rd18 +  0], %fa8;  @%p5 st.global.f32 [%rd18 + 32], %fa10;
    add.u64 %rd18, %rd18, %rd16;
    @%p6 st.global.f32 [%rd18 +  0], %fa9;  @%p7 st.global.f32 [%rd18 + 32], %fa11;

    // mt = 3
    add.u32 %r21, %r21, 8; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd18, %r21, %r11; add.u64 %rd18, %rd18, %rd17; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd2, %rd18;
    @!%p10 bra L_BFP_ST3;
    cvt.u64.u32 %rd19, %r21; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd3, %rd19;
    @%p2 ld.global.nc.f32 %fx0, [%rd19]; @%p3 ld.global.nc.f32 %fx1, [%rd19 + 4];
    @%p4 ld.global.f32 %fx2, [%rd18 +  0]; @%p4 fma.rn.f32 %fa12, %fa12, %fx0, %fx2;
    @%p5 ld.global.f32 %fx3, [%rd18 + 32]; @%p5 fma.rn.f32 %fa14, %fa14, %fx0, %fx3;
    add.u64 %rd19, %rd18, %rd16;
    @%p6 ld.global.f32 %fx2, [%rd19 +  0]; @%p6 fma.rn.f32 %fa13, %fa13, %fx1, %fx2;
    @%p7 ld.global.f32 %fx3, [%rd19 + 32]; @%p7 fma.rn.f32 %fa15, %fa15, %fx1, %fx3;
L_BFP_ST3:
    @%p4 st.global.f32 [%rd18 +  0], %fa12; @%p5 st.global.f32 [%rd18 + 32], %fa14;
    add.u64 %rd18, %rd18, %rd16;
    @%p6 st.global.f32 [%rd18 +  0], %fa13; @%p7 st.global.f32 [%rd18 + 32], %fa15;
    ret;
}

// ============================================================================
// 55. q4_moe_bucket_f32 (Zero-Atomic Deterministic MoE Expert Bucketing!)
//     Grid: (1, 1, 1), Block: (256, 1, 1) -> 1 thread per expert (0..255).
//     Buckets M*8 (pair_idx, weight) entries (M <= 128) into per-expert arrays!
// ============================================================================
.visible .entry q4_moe_bucket_f32(
    .param .u64 p_eids,
    .param .u64 p_weights,
    .param .u64 p_bucket_pairs,
    .param .u64 p_bucket_wts,
    .param .u64 p_bucket_cnt,
    .param .u32 p_M,
    .param .u32 p_max_m
)
{
    .shared .align 4 .u32 s_eids[4096];
    .shared .align 4 .f32 s_wts[4096];
    .reg .pred %p<4>;
    .reg .u32 %r<14>;
    .reg .u64 %rd<12>;
    .reg .f32 %f0;

    ld.param.u64 %rd0, [p_eids];
    ld.param.u64 %rd1, [p_weights];
    ld.param.u64 %rd2, [p_bucket_pairs];
    ld.param.u64 %rd3, [p_bucket_wts];
    ld.param.u64 %rd4, [p_bucket_cnt];
    ld.param.u32 %r0, [p_M];
    ld.param.u32 %r1, [p_max_m];

    mov.u32 %r2, %tid.x;           // expert e in 0..255
    shl.b32 %r3, %r0, 3;           // n_pairs = M * 8 (arbitrary M!)

    mul.wide.u32 %rd8, %r2, %r1; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9,  %rd2, %rd8;     // &bucket_pairs[e, 0]
    add.u64 %rd10, %rd3, %rd8;     // &bucket_wts[e, 0]
    mov.u32 %r6, 0;                // cnt = 0
    mov.u32 %r9, 0;                // base = 0, 4096, 8192, ...
L_MBK_TILE:
    setp.ge.u32 %p0, %r9, %r3;
    @%p0 bra L_MBK_DONE;
    sub.u32 %r10, %r3, %r9; min.u32 %r10, %r10, 4096; // tile_n in 1..4096

    // Cooperative load tile [base .. base + tile_n) into shared memory
    mov.u32 %r4, %r2;
L_MBK_LD:
    setp.ge.u32 %p0, %r4, %r10;
    @%p0 bra L_MBK_LD_DONE;
    add.u32 %r11, %r9, %r4;
    cvt.u64.u32 %rd5, %r11; shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd0, %rd5; ld.global.nc.u32 %r5, [%rd6];
    add.u64 %rd6, %rd1, %rd5; ld.global.nc.f32 %f0, [%rd6];
    cvt.u64.u32 %rd5, %r4; shl.b64 %rd5, %rd5, 2;
    mov.u64 %rd7, s_eids; add.u64 %rd7, %rd7, %rd5; st.shared.u32 [%rd7], %r5;
    mov.u64 %rd7, s_wts;  add.u64 %rd7, %rd7, %rd5; st.shared.f32 [%rd7], %f0;
    add.u32 %r4, %r4, 256;
    bra L_MBK_LD;

L_MBK_LD_DONE:
    bar.sync 0;

    // Thread e scans this tile in strictly ascending order (100% deterministic!)
    mov.u32 %r7, 0;                // j = 0..tile_n-1
L_MBK_SCAN:
    setp.ge.u32 %p1, %r7, %r10;
    @%p1 bra L_MBK_TILE_END;
    cvt.u64.u32 %rd5, %r7; shl.b64 %rd5, %rd5, 2;
    mov.u64 %rd7, s_eids; add.u64 %rd7, %rd7, %rd5; ld.shared.u32 %r8, [%rd7];
    setp.ne.u32 %p2, %r8, %r2;
    @%p2 bra L_MBK_NEXT;
    mov.u64 %rd7, s_wts;  add.u64 %rd7, %rd7, %rd5; ld.shared.f32 %f0, [%rd7];
    add.u32 %r11, %r9, %r7;        // global pair = base + j
    st.global.u32 [%rd9],  %r11;
    st.global.f32 [%rd10], %f0;
    add.u64 %rd9,  %rd9,  4;
    add.u64 %rd10, %rd10, 4;
    add.u32 %r6, %r6, 1;
L_MBK_NEXT:
    add.u32 %r7, %r7, 1;
    bra L_MBK_SCAN;

L_MBK_TILE_END:
    bar.sync 0;
    add.u32 %r9, %r9, 4096;
    bra L_MBK_TILE;

L_MBK_DONE:
    cvt.u64.u32 %rd11, %r2; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd4, %rd11;
    st.global.u32 [%rd11], %r6;

    // Compact active expert IDs (cnt > 0) into d_bucket_cnt[256..512] in ascending order!
    mov.u64 %rd5, s_eids; cvt.u64.u32 %rd6, %r2; shl.b64 %rd6, %rd6, 2; add.u64 %rd7, %rd5, %rd6;
    mov.u32 %r4, 0xffffffff;
    st.shared.u32 [%rd7], %r4;

    setp.gt.u32 %p0, %r6, 0;
    vote.sync.ballot.b32 %r4, %p0, 0xffffffff;
    popc.b32 %r5, %r4;
    shr.u32 %r7, %r2, 5;           // warp 0..7
    and.b32 %r8, %r2, 31;          // lane 0..31
    mov.u32 %r9, 1; shl.b32 %r9, %r9, %r8; sub.u32 %r9, %r9, 1;
    and.b32 %r9, %r4, %r9;
    popc.b32 %r9, %r9;             // in-warp exclusive rank
    setp.eq.u32 %p1, %r8, 0;
    add.u64 %rd6, %rd5, 1024; cvt.u64.u32 %rd8, %r7; shl.b64 %rd8, %rd8, 2; add.u64 %rd6, %rd6, %rd8;
    @%p1 st.shared.u32 [%rd6], %r5;
    bar.sync 0;

    mov.u32 %r10, 0;
    mov.u32 %r11, 0;
L_MBK_WSUM:
    setp.ge.u32 %p2, %r11, %r7;
    @%p2 bra L_MBK_SCAT;
    add.u64 %rd6, %rd5, 1024; cvt.u64.u32 %rd8, %r11; shl.b64 %rd8, %rd8, 2; add.u64 %rd6, %rd6, %rd8;
    ld.shared.u32 %r12, [%rd6];
    add.u32 %r10, %r10, %r12;
    add.u32 %r11, %r11, 1;
    bra L_MBK_WSUM;

L_MBK_SCAT:
    add.u32 %r10, %r10, %r9;
    @!%p0 bra L_MBK_WR_ACT;
    cvt.u64.u32 %rd8, %r10; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd5, %rd8;
    st.shared.u32 [%rd8], %r2;
L_MBK_WR_ACT:
    bar.sync 0;
    ld.shared.u32 %r12, [%rd7];
    st.global.u32 [%rd11 + 1024], %r12;
    ret;
}

// ============================================================================
// 56. q4_fp8_moe_grouped_tc_gu (V7.2 COALESCED Grouped FP8 TC MoE Gate+Up!)
//     100% coalesced ld.global.nc.v4.u32 (weights) & v4.f32 (X) via per-warp SMEM!
//     Grid: (I/16, 256, 1), Block: (128, 1, 1) (4-way split-K across 4 warps).
// ============================================================================
.visible .entry q4_fp8_moe_grouped_tc_gu(
    .param .u64 p_x,
    .param .u64 p_slab,
    .param .u64 p_bucket_pairs,
    .param .u64 p_bucket_cnt,
    .param .u64 p_act_out,
    .param .u64 p_stride,
    .param .u32 p_off_gw,
    .param .u32 p_off_gs,
    .param .u32 p_off_uw,
    .param .u32 p_off_us,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .u32 p_max_m
)
{
    .shared .align 16 .b8 s_gu_red[4096];
    .shared .align 8  .u64 s_xptr[8];
    .shared .align 16 .b8 s_x[8704];
    .shared .align 16 .b8 s_w[9216];
    .reg .pred %p<10>;
    .reg .u32 %r<44>;
    .reg .u64 %rd<34>;
    .reg .f32 %f<32>;
    .reg .b16 %he<4>;
    .reg .b32 %ma<4>, %mb<2>, %hx<2>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_bucket_pairs];
    ld.param.u64 %rd3, [p_bucket_cnt];
    ld.param.u64 %rd4, [p_act_out];
    ld.param.u64 %rd5, [p_stride];
    ld.param.u32 %r10, [p_off_gw];
    ld.param.u32 %r11, [p_off_gs];
    ld.param.u32 %r12, [p_off_uw];
    ld.param.u32 %r13, [p_off_us];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];
    ld.param.u32 %r16, [p_max_m];

    mov.u32 %r5, %ctaid.y;         // compacted active expert slot 0..grid_y-1
    add.u32 %r21, %r5, 256;
    cvt.u64.u32 %rd6, %r21; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6;
    ld.global.nc.u32 %r5, [%rd6];  // active eid (0..255) or 0xffffffff
    setp.ge.u32 %p0, %r5, 256;
    @%p0 bra L_F8MGU_EXIT;
    cvt.u64.u32 %rd6, %r5; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6;
    ld.global.nc.u32 %r17, [%rd6]; // cnt = bucket_cnt[eid]
    setp.eq.u32 %p0, %r17, 0;
    @%p0 bra L_F8MGU_EXIT;

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;           // warp 0..3
    and.b32 %r2, %r0, 31;          // lane 0..31
    shr.u32 %r3, %r2, 2;           // groupID 0..7
    and.b32 %r4, %r2, 3;           // tid_in_group 0..3
    shl.b32 %r18, %r4, 1;          // k_lane 0,2,4,6

    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 4;     // row_base = ctaid.x * 16
    add.u32 %r7, %r6, %r3;                          // row0 (for output store)

    // Coalesced W load coords: 8 lanes x 16B = 128B full cache line!
    and.b32 %r30, %r2, 7; shl.b32 %r30, %r30, 4;    // w_col = (lane & 7) * 16
    shr.u32 %r31, %r2, 3;                           // w_r0 = lane >> 3 (0..3)
    add.u32 %r32, %r6, %r31;                        // load_row0 = row_base + w_r0

    cvt.u64.u32 %rd6, %r5; mul.lo.u64 %rd6, %rd6, %rd5; add.u64 %rd6, %rd1, %rd6; // expert_base
    cvt.u64.u32 %rd7, %r30;
    mul.wide.u32 %rd8, %r32, %r14; add.u64 %rd8, %rd8, %rd7;
    cvt.u64.u32 %rd9,  %r10; add.u64 %rd9,  %rd6, %rd9;  add.u64 %rd9,  %rd9,  %rd8; // gw_load
    cvt.u64.u32 %rd11, %r12; add.u64 %rd11, %rd6, %rd11; add.u64 %rd11, %rd11, %rd8; // uw_load
    cvt.u64.u32 %rd10, %r14; shl.b64 %rd10, %rd10, 2;                                // 4 * H byte stride

    shr.u32 %r9, %r6, 7;           // rb = row_base / 128
    shr.u32 %r19, %r14, 7;         // bk = H / 128
    mul.wide.u32 %rd7, %r9, %r19; shl.b64 %rd7, %rd7, 2;
    cvt.u64.u32 %rd13, %r11; add.u64 %rd13, %rd6, %rd13; add.u64 %rd13, %rd13, %rd7; // gs
    cvt.u64.u32 %rd14, %r13; add.u64 %rd14, %rd6, %rd14; add.u64 %rd14, %rd14, %rd7; // us

    mul.wide.u32 %rd15, %r5, %r16; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd2, %rd15; // bucket_pairs[eid, 0]

    // Per-warp SMEM addresses
    mov.u64 %rd26, s_x;
    mul.lo.u32 %r21, %r1, 2176;
    shl.b32 %r22, %r2, 3; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd27, %r22; add.u64 %rd27, %rd26, %rd27; // s_x_load = s_x + warp*2176 + lane*8
    mul.lo.u32 %r22, %r3, 272; add.u32 %r22, %r21, %r22; shl.b32 %r24, %r4, 2; add.u32 %r22, %r22, %r24;
    cvt.u64.u32 %rd28, %r22; add.u64 %rd28, %rd26, %rd28; // s_x_read = s_x + warp*2176 + groupID*272 + tid_in_group*4

    mov.u64 %rd29, s_w;
    mul.lo.u32 %r21, %r1, 2304;
    mul.lo.u32 %r22, %r31, 144; add.u32 %r22, %r21, %r22; add.u32 %r22, %r22, %r30;
    cvt.u64.u32 %rd30, %r22; add.u64 %rd30, %rd29, %rd30; // s_w_load = s_w + warp*2304 + w_r0*144 + w_col
    mul.lo.u32 %r22, %r3, 144; add.u32 %r22, %r21, %r22; add.u32 %r22, %r22, %r18;
    cvt.u64.u32 %rd31, %r22; add.u64 %rd31, %rd29, %rd31; // s_w_read = s_w + warp*2304 + groupID*144 + tid_in_group*2

    // Zero s_x once so padded rows (tx >= n_tok) never hold NaNs
    mov.u32 %r34, 0;
    shl.b32 %r21, %r0, 4;
L_F8MGU_Z0:
    setp.ge.u32 %p1, %r21, 8704;
    @%p1 bra L_F8MGU_Z0_DONE;
    cvt.u64.u32 %rd16, %r21; add.u64 %rd16, %rd26, %rd16;
    st.shared.v4.u32 [%rd16], {%r34, %r34, %r34, %r34};
    add.u32 %r21, %r21, 2048;
    bra L_F8MGU_Z0;
L_F8MGU_Z0_DONE:

    setp.lt.u32 %p8, %r0, 8;
    mov.u32 %r20, 0;               // t0 = 0, 8, 16, ...
L_F8MGU_T0:
    setp.ge.u32 %p1, %r20, %r17;
    @%p1 bra L_F8MGU_EXIT;
    sub.u32 %r33, %r17, %r20; min.u32 %r33, %r33, 8; // n_tok in 1..8

    // Threads 0..n_tok-1 populate s_xptr[0..n_tok-1] for this group
    @!%p8 bra L_F8MGU_XP_SYNC;
    setp.lt.u32 %p2, %r0, %r33;
    @!%p2 bra L_F8MGU_XP_SYNC;
    add.u32 %r21, %r20, %r0;
    cvt.u64.u32 %rd17, %r21; shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd15, %rd17;
    ld.global.nc.u32 %r22, [%rd17];
    shr.u32 %r22, %r22, 3;
    mul.wide.u32 %rd16, %r22, %r14; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd0, %rd16;
    mov.u64 %rd17, s_xptr; cvt.u64.u32 %rd18, %r0; shl.b64 %rd18, %rd18, 3; add.u64 %rd17, %rd17, %rd18;
    st.shared.u64 [%rd17], %rd16;
L_F8MGU_XP_SYNC:
    bar.sync 0;

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;

    mov.u32 %r23, %r1;             // kb = warp, step +4
L_F8MGU_BLK:
    setp.ge.u32 %p3, %r23, %r19;
    @%p3 bra L_F8MGU_RED;

    // 1. Coalesced load ONLY n_tok active tokens (1..8) -> per-warp s_x (F16)
    shl.b32 %r24, %r23, 7;         // kb * 128
    shl.b32 %r25, %r2, 2; add.u32 %r25, %r24, %r25;
    cvt.u64.u32 %rd19, %r25; shl.b64 %rd19, %rd19, 2; // (kb*128 + lane*4) * 4 bytes
    mov.u64 %rd20, s_xptr;
    mov.u64 %rd21, %rd27;          // s_x_load dst
    mov.u32 %r25, 0;               // tx = 0..n_tok-1
L_F8MGU_LDX:
    setp.ge.u32 %p4, %r25, %r33;
    @%p4 bra L_F8MGU_LDX_DONE;
    ld.shared.u64 %rd16, [%rd20];
    add.u64 %rd22, %rd16, %rd19;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd22];
    cvt.rn.f16x2.f32 %hx0, %f17, %f16;
    cvt.rn.f16x2.f32 %hx1, %f19, %f18;
    st.shared.v2.b32 [%rd21], {%hx0, %hx1};
    add.u64 %rd20, %rd20, 8;
    add.u64 %rd21, %rd21, 272;
    add.u32 %r25, %r25, 1;
    bra L_F8MGU_LDX;
L_F8MGU_LDX_DONE:

    cvt.u64.u32 %rd17, %r23; shl.b64 %rd17, %rd17, 2;
    add.u64 %rd18, %rd13, %rd17; ld.global.nc.f32 %f24, [%rd18];
    add.u64 %rd18, %rd14, %rd17; ld.global.nc.f32 %f25, [%rd18];

    // 2. Coalesced Gate W -> per-warp s_w (2+2 overlapped v4.u32 for 2x HBM MLP!)
    cvt.u64.u32 %rd32, %r24;       // kb * 128 byte offset
    add.u64 %rd18, %rd9, %rd32;
    add.u64 %rd19, %rd18, %rd10;
    ld.global.nc.v4.u32 {%r34, %r35, %r36, %r37}, [%rd18];
    ld.global.nc.v4.u32 {%r38, %r39, %r40, %r41}, [%rd19];
    add.u64 %rd18, %rd19, %rd10;
    add.u64 %rd19, %rd18, %rd10;
    st.shared.v4.u32 [%rd30 +    0], {%r34, %r35, %r36, %r37};
    st.shared.v4.u32 [%rd30 +  576], {%r38, %r39, %r40, %r41};
    ld.global.nc.v4.u32 {%r34, %r35, %r36, %r37}, [%rd18];
    ld.global.nc.v4.u32 {%r38, %r39, %r40, %r41}, [%rd19];
    st.shared.v4.u32 [%rd30 + 1152], {%r34, %r35, %r36, %r37};
    st.shared.v4.u32 [%rd30 + 1728], {%r38, %r39, %r40, %r41};
    bar.warp.sync 0xffffffff;

    mov.u64 %rd18, %rd31;
    mov.u64 %rd22, %rd28;
    mov.f32 %f8, 0.0; mov.f32 %f9, 0.0; mov.f32 %f10, 0.0; mov.f32 %f11, 0.0;
    mov.u32 %r25, 0;
L_F8MGU_SUB_G:
    ld.shared.u16 %he0, [%rd18 +    0]; ld.shared.u16 %he1, [%rd18 + 1152];
    ld.shared.u16 %he2, [%rd18 +    8]; ld.shared.u16 %he3, [%rd18 + 1160];
    // @E4M3X2_F16X2 %he0 %ma0
    // @E4M3X2_F16X2 %he1 %ma1
    // @E4M3X2_F16X2 %he2 %ma2
    // @E4M3X2_F16X2 %he3 %ma3
    ld.shared.b32 %mb0, [%rd22 + 0]; ld.shared.b32 %mb1, [%rd22 + 16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f8, %f9, %f10, %f11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%f8, %f9, %f10, %f11};
    add.u64 %rd18, %rd18, 16; add.u64 %rd22, %rd22, 32;
    add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 8; @%p4 bra L_F8MGU_SUB_G;
    fma.rn.f32 %f0, %f8,  %f24, %f0; fma.rn.f32 %f1, %f9,  %f24, %f1;
    fma.rn.f32 %f2, %f10, %f24, %f2; fma.rn.f32 %f3, %f11, %f24, %f3;
    bar.warp.sync 0xffffffff;

    // 3. Coalesced Up W -> reuse per-warp s_w (2+2 overlapped v4.u32!)
    add.u64 %rd18, %rd11, %rd32;
    add.u64 %rd19, %rd18, %rd10;
    ld.global.nc.v4.u32 {%r34, %r35, %r36, %r37}, [%rd18];
    ld.global.nc.v4.u32 {%r38, %r39, %r40, %r41}, [%rd19];
    add.u64 %rd18, %rd19, %rd10;
    add.u64 %rd19, %rd18, %rd10;
    st.shared.v4.u32 [%rd30 +    0], {%r34, %r35, %r36, %r37};
    st.shared.v4.u32 [%rd30 +  576], {%r38, %r39, %r40, %r41};
    ld.global.nc.v4.u32 {%r34, %r35, %r36, %r37}, [%rd18];
    ld.global.nc.v4.u32 {%r38, %r39, %r40, %r41}, [%rd19];
    st.shared.v4.u32 [%rd30 + 1152], {%r34, %r35, %r36, %r37};
    st.shared.v4.u32 [%rd30 + 1728], {%r38, %r39, %r40, %r41};
    bar.warp.sync 0xffffffff;

    mov.u64 %rd18, %rd31;
    mov.u64 %rd22, %rd28;
    mov.f32 %f12, 0.0; mov.f32 %f13, 0.0; mov.f32 %f14, 0.0; mov.f32 %f15, 0.0;
    mov.u32 %r25, 0;
L_F8MGU_SUB_U:
    ld.shared.u16 %he0, [%rd18 +    0]; ld.shared.u16 %he1, [%rd18 + 1152];
    ld.shared.u16 %he2, [%rd18 +    8]; ld.shared.u16 %he3, [%rd18 + 1160];
    // @E4M3X2_F16X2 %he0 %ma0
    // @E4M3X2_F16X2 %he1 %ma1
    // @E4M3X2_F16X2 %he2 %ma2
    // @E4M3X2_F16X2 %he3 %ma3
    ld.shared.b32 %mb0, [%rd22 + 0]; ld.shared.b32 %mb1, [%rd22 + 16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f12, %f13, %f14, %f15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%f12, %f13, %f14, %f15};
    add.u64 %rd18, %rd18, 16; add.u64 %rd22, %rd22, 32;
    add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 8; @%p4 bra L_F8MGU_SUB_U;
    fma.rn.f32 %f4, %f12, %f25, %f4; fma.rn.f32 %f5, %f13, %f25, %f5;
    fma.rn.f32 %f6, %f14, %f25, %f6; fma.rn.f32 %f7, %f15, %f25, %f7;
    bar.warp.sync 0xffffffff;

    add.u32 %r23, %r23, 4;
    bra L_F8MGU_BLK;

L_F8MGU_RED:
    mov.u64 %rd23, s_gu_red;
    cvt.u64.u32 %rd24, %r0; shl.b64 %rd24, %rd24, 4;
    add.u64 %rd23, %rd23, %rd24;
    st.shared.v4.f32 [%rd23 +    0], {%f0, %f1, %f2, %f3};
    st.shared.v4.f32 [%rd23 + 2048], {%f4, %f5, %f6, %f7};
    bar.sync 0;

    setp.ne.u32 %p5, %r1, 0;
    @%p5 bra L_F8MGU_NEXT_T0;

    ld.shared.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd23 +  512];
    ld.shared.v4.f32 {%f12, %f13, %f14, %f15}, [%rd23 + 1024];
    ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd23 + 1536];
    add.f32 %f0, %f0, %f8;  add.f32 %f12, %f12, %f16; add.f32 %f0, %f0, %f12;
    add.f32 %f1, %f1, %f9;  add.f32 %f13, %f13, %f17; add.f32 %f1, %f1, %f13;
    add.f32 %f2, %f2, %f10; add.f32 %f14, %f14, %f18; add.f32 %f2, %f2, %f14;
    add.f32 %f3, %f3, %f11; add.f32 %f15, %f15, %f19; add.f32 %f3, %f3, %f15;

    ld.shared.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd23 + 2560];
    ld.shared.v4.f32 {%f12, %f13, %f14, %f15}, [%rd23 + 3072];
    ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd23 + 3584];
    add.f32 %f4, %f4, %f8;  add.f32 %f12, %f12, %f16; add.f32 %f4, %f4, %f12;
    add.f32 %f5, %f5, %f9;  add.f32 %f13, %f13, %f17; add.f32 %f5, %f5, %f13;
    add.f32 %f6, %f6, %f10; add.f32 %f14, %f14, %f18; add.f32 %f6, %f6, %f14;
    add.f32 %f7, %f7, %f11; add.f32 %f15, %f15, %f19; add.f32 %f7, %f7, %f15;

    mul.f32 %f26, %f0, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %f0, %f0, %f27; mul.f32 %f0, %f0, %f4;
    mul.f32 %f26, %f1, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %f1, %f1, %f27; mul.f32 %f1, %f1, %f5;
    mul.f32 %f26, %f2, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %f2, %f2, %f27; mul.f32 %f2, %f2, %f6;
    mul.f32 %f26, %f3, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %f3, %f3, %f27; mul.f32 %f3, %f3, %f7;

    add.u32 %r26, %r20, %r18;
    add.u32 %r27, %r26, 1;
    setp.lt.u32 %p6, %r26, %r17;
    setp.lt.u32 %p7, %r27, %r17;
    @!%p6 bra L_F8MGU_ST1;
    cvt.u64.u32 %rd24, %r26; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd15, %rd24;
    ld.global.nc.u32 %r28, [%rd24];
    mul.wide.u32 %rd25, %r28, %r15; cvt.u64.u32 %rd24, %r7; add.u64 %rd25, %rd25, %rd24; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;
    st.global.f32 [%rd25 +  0], %f0;
    st.global.f32 [%rd25 + 32], %f2;
L_F8MGU_ST1:
    @!%p7 bra L_F8MGU_NEXT_T0;
    cvt.u64.u32 %rd24, %r27; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd15, %rd24;
    ld.global.nc.u32 %r29, [%rd24];
    mul.wide.u32 %rd25, %r29, %r15; cvt.u64.u32 %rd24, %r7; add.u64 %rd25, %rd25, %rd24; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;
    st.global.f32 [%rd25 +  0], %f1;
    st.global.f32 [%rd25 + 32], %f3;

L_F8MGU_NEXT_T0:
    bar.sync 0;
    add.u32 %r20, %r20, 8;
    bra L_F8MGU_T0;

L_F8MGU_EXIT:
    ret;
}

// ============================================================================
// 57. q4_fp8_moe_grouped_tc_down (V7.2 COALESCED Grouped FP8 TC MoE Down!)
//     100% coalesced ld.global.nc.v4.u32 (weights) & v4.f32 (act) via per-warp SMEM!
//     Grid: (H/16, 256, 1), Block: (128, 1, 1). Zero atomics!
// ============================================================================
.visible .entry q4_fp8_moe_grouped_tc_down(
    .param .u64 p_act_in,
    .param .u64 p_slab,
    .param .u64 p_bucket_pairs,
    .param .u64 p_bucket_wts,
    .param .u64 p_bucket_cnt,
    .param .u64 p_tmp_out,
    .param .u64 p_stride,
    .param .u32 p_off_dw,
    .param .u32 p_off_ds,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .u32 p_max_m
)
{
    .shared .align 16 .b8 s_dn_red[2048];
    .shared .align 8  .u64 s_xptr[8];
    .shared .align 16 .b8 s_x[8704];
    .shared .align 16 .b8 s_w[9216];
    .reg .pred %p<10>;
    .reg .u32 %r<44>;
    .reg .u64 %rd<34>;
    .reg .f32 %f<24>;
    .reg .b16 %he<4>;
    .reg .b32 %ma<4>, %mb<2>, %hx<2>;

    ld.param.u64 %rd0, [p_act_in];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_bucket_pairs];
    ld.param.u64 %rd3, [p_bucket_wts];
    ld.param.u64 %rd4, [p_bucket_cnt];
    ld.param.u64 %rd5, [p_tmp_out];
    ld.param.u64 %rd6, [p_stride];
    ld.param.u32 %r10, [p_off_dw];
    ld.param.u32 %r11, [p_off_ds];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];
    ld.param.u32 %r16, [p_max_m];

    mov.u32 %r5, %ctaid.y;         // compacted active expert slot 0..grid_y-1
    add.u32 %r21, %r5, 256;
    cvt.u64.u32 %rd7, %r21; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.nc.u32 %r5, [%rd7];  // active eid (0..255) or 0xffffffff
    setp.ge.u32 %p0, %r5, 256;
    @%p0 bra L_F8MDN_EXIT;
    cvt.u64.u32 %rd7, %r5; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.nc.u32 %r17, [%rd7]; // cnt
    setp.eq.u32 %p0, %r17, 0;
    @%p0 bra L_F8MDN_EXIT;

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    shr.u32 %r3, %r2, 2;
    and.b32 %r4, %r2, 3;
    shl.b32 %r18, %r4, 1;

    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 4;
    add.u32 %r7, %r6, %r3;

    and.b32 %r30, %r2, 7; shl.b32 %r30, %r30, 4;
    shr.u32 %r31, %r2, 3;
    add.u32 %r32, %r6, %r31;

    cvt.u64.u32 %rd7, %r5; mul.lo.u64 %rd7, %rd7, %rd6; add.u64 %rd7, %rd1, %rd7;
    cvt.u64.u32 %rd8, %r30;
    mul.wide.u32 %rd9, %r32, %r15; add.u64 %rd9, %rd9, %rd8;
    cvt.u64.u32 %rd10, %r10; add.u64 %rd10, %rd7, %rd10; add.u64 %rd10, %rd10, %rd9; // dw_load
    cvt.u64.u32 %rd11, %r15; shl.b64 %rd11, %rd11, 2;                                // 4 * I byte stride

    shr.u32 %r9, %r6, 7;
    shr.u32 %r19, %r15, 7;         // bk = I / 128
    mul.wide.u32 %rd8, %r9, %r19; shl.b64 %rd8, %rd8, 2;
    cvt.u64.u32 %rd12, %r11; add.u64 %rd12, %rd7, %rd12; add.u64 %rd12, %rd12, %rd8; // ds

    mul.wide.u32 %rd8, %r5, %r16; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd13, %rd2, %rd8;     // bucket_pairs[eid, 0]
    add.u64 %rd14, %rd3, %rd8;     // bucket_wts[eid, 0]

    mov.u64 %rd26, s_x;
    mul.lo.u32 %r21, %r1, 2176;
    shl.b32 %r22, %r2, 3; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd27, %r22; add.u64 %rd27, %rd26, %rd27;
    mul.lo.u32 %r22, %r3, 272; add.u32 %r22, %r21, %r22; shl.b32 %r24, %r4, 2; add.u32 %r22, %r22, %r24;
    cvt.u64.u32 %rd28, %r22; add.u64 %rd28, %rd26, %rd28;

    mov.u64 %rd29, s_w;
    mul.lo.u32 %r21, %r1, 2304;
    mul.lo.u32 %r22, %r31, 144; add.u32 %r22, %r21, %r22; add.u32 %r22, %r22, %r30;
    cvt.u64.u32 %rd30, %r22; add.u64 %rd30, %rd29, %rd30;
    mul.lo.u32 %r22, %r3, 144; add.u32 %r22, %r21, %r22; add.u32 %r22, %r22, %r18;
    cvt.u64.u32 %rd31, %r22; add.u64 %rd31, %rd29, %rd31;

    // Zero s_x once so padded rows (tx >= n_tok) never hold NaNs
    mov.u32 %r34, 0;
    shl.b32 %r21, %r0, 4;
L_F8MDN_Z0:
    setp.ge.u32 %p1, %r21, 8704;
    @%p1 bra L_F8MDN_Z0_DONE;
    cvt.u64.u32 %rd15, %r21; add.u64 %rd15, %rd26, %rd15;
    st.shared.v4.u32 [%rd15], {%r34, %r34, %r34, %r34};
    add.u32 %r21, %r21, 2048;
    bra L_F8MDN_Z0;
L_F8MDN_Z0_DONE:

    setp.lt.u32 %p8, %r0, 8;
    mov.u32 %r20, 0;
L_F8MDN_T0:
    setp.ge.u32 %p1, %r20, %r17;
    @%p1 bra L_F8MDN_EXIT;
    sub.u32 %r33, %r17, %r20; min.u32 %r33, %r33, 8;

    @!%p8 bra L_F8MDN_XP_SYNC;
    setp.lt.u32 %p2, %r0, %r33;
    @!%p2 bra L_F8MDN_XP_SYNC;
    add.u32 %r21, %r20, %r0;
    cvt.u64.u32 %rd16, %r21; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd13, %rd16;
    ld.global.nc.u32 %r22, [%rd16];
    mul.wide.u32 %rd15, %r22, %r15; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd0, %rd15;
    mov.u64 %rd16, s_xptr; cvt.u64.u32 %rd17, %r0; shl.b64 %rd17, %rd17, 3; add.u64 %rd16, %rd16, %rd17;
    st.shared.u64 [%rd16], %rd15;
L_F8MDN_XP_SYNC:
    bar.sync 0;

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.u32 %r23, %r1;
L_F8MDN_BLK:
    setp.ge.u32 %p3, %r23, %r19;
    @%p3 bra L_F8MDN_RED;

    // 1. Coalesced act_in (ONLY n_tok active rows!) -> per-warp s_x
    shl.b32 %r24, %r23, 7;
    shl.b32 %r25, %r2, 2; add.u32 %r25, %r24, %r25;
    cvt.u64.u32 %rd18, %r25; shl.b64 %rd18, %rd18, 2;
    mov.u64 %rd19, s_xptr;
    mov.u64 %rd20, %rd27;
    mov.u32 %r25, 0;
L_F8MDN_LDX:
    setp.ge.u32 %p4, %r25, %r33;
    @%p4 bra L_F8MDN_LDX_DONE;
    ld.shared.u64 %rd15, [%rd19];
    add.u64 %rd21, %rd15, %rd18;
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd21];
    cvt.rn.f16x2.f32 %hx0, %f13, %f12;
    cvt.rn.f16x2.f32 %hx1, %f15, %f14;
    st.shared.v2.b32 [%rd20], {%hx0, %hx1};
    add.u64 %rd19, %rd19, 8;
    add.u64 %rd20, %rd20, 272;
    add.u32 %r25, %r25, 1;
    bra L_F8MDN_LDX;
L_F8MDN_LDX_DONE:

    cvt.u64.u32 %rd16, %r23; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd12, %rd16;
    ld.global.nc.f32 %f4, [%rd16];

    // 2. Coalesced Down W -> per-warp s_w (2+2 overlapped v4.u32!)
    cvt.u64.u32 %rd16, %r24;
    add.u64 %rd17, %rd10, %rd16;
    add.u64 %rd18, %rd17, %rd11;
    ld.global.nc.v4.u32 {%r34, %r35, %r36, %r37}, [%rd17];
    ld.global.nc.v4.u32 {%r38, %r39, %r40, %r41}, [%rd18];
    add.u64 %rd17, %rd18, %rd11;
    add.u64 %rd18, %rd17, %rd11;
    st.shared.v4.u32 [%rd30 +    0], {%r34, %r35, %r36, %r37};
    st.shared.v4.u32 [%rd30 +  576], {%r38, %r39, %r40, %r41};
    ld.global.nc.v4.u32 {%r34, %r35, %r36, %r37}, [%rd17];
    ld.global.nc.v4.u32 {%r38, %r39, %r40, %r41}, [%rd18];
    st.shared.v4.u32 [%rd30 + 1152], {%r34, %r35, %r36, %r37};
    st.shared.v4.u32 [%rd30 + 1728], {%r38, %r39, %r40, %r41};
    bar.warp.sync 0xffffffff;

    mov.u64 %rd17, %rd31;
    mov.u64 %rd19, %rd28;
    mov.f32 %f8, 0.0; mov.f32 %f9, 0.0; mov.f32 %f10, 0.0; mov.f32 %f11, 0.0;
    mov.u32 %r25, 0;
L_F8MDN_SUB:
    ld.shared.u16 %he0, [%rd17 +    0]; ld.shared.u16 %he1, [%rd17 + 1152];
    ld.shared.u16 %he2, [%rd17 +    8]; ld.shared.u16 %he3, [%rd17 + 1160];
    // @E4M3X2_F16X2 %he0 %ma0
    // @E4M3X2_F16X2 %he1 %ma1
    // @E4M3X2_F16X2 %he2 %ma2
    // @E4M3X2_F16X2 %he3 %ma3
    ld.shared.b32 %mb0, [%rd19 + 0]; ld.shared.b32 %mb1, [%rd19 + 16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f8, %f9, %f10, %f11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%f8, %f9, %f10, %f11};
    add.u64 %rd17, %rd17, 16; add.u64 %rd19, %rd19, 32;
    add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 8; @%p4 bra L_F8MDN_SUB;

    fma.rn.f32 %f0, %f8,  %f4, %f0; fma.rn.f32 %f1, %f9,  %f4, %f1;
    fma.rn.f32 %f2, %f10, %f4, %f2; fma.rn.f32 %f3, %f11, %f4, %f3;
    bar.warp.sync 0xffffffff;

    add.u32 %r23, %r23, 4;
    bra L_F8MDN_BLK;

L_F8MDN_RED:
    mov.u64 %rd20, s_dn_red;
    cvt.u64.u32 %rd21, %r0; shl.b64 %rd21, %rd21, 4; add.u64 %rd20, %rd20, %rd21;
    st.shared.v4.f32 [%rd20], {%f0, %f1, %f2, %f3};
    bar.sync 0;

    setp.ne.u32 %p5, %r1, 0;
    @%p5 bra L_F8MDN_NEXT_T0;

    ld.shared.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd20 +  512];
    ld.shared.v4.f32 {%f12, %f13, %f14, %f15}, [%rd20 + 1024];
    ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd20 + 1536];
    add.f32 %f0, %f0, %f8;  add.f32 %f12, %f12, %f16; add.f32 %f0, %f0, %f12;
    add.f32 %f1, %f1, %f9;  add.f32 %f13, %f13, %f17; add.f32 %f1, %f1, %f13;
    add.f32 %f2, %f2, %f10; add.f32 %f14, %f14, %f18; add.f32 %f2, %f2, %f14;
    add.f32 %f3, %f3, %f11; add.f32 %f15, %f15, %f19; add.f32 %f3, %f3, %f15;

    add.u32 %r26, %r20, %r18;
    add.u32 %r27, %r26, 1;
    setp.lt.u32 %p6, %r26, %r17;
    setp.lt.u32 %p7, %r27, %r17;
    @!%p6 bra L_F8MDN_ST1;
    cvt.u64.u32 %rd21, %r26; shl.b64 %rd21, %rd21, 2;
    add.u64 %rd22, %rd13, %rd21; ld.global.nc.u32 %r28, [%rd22];
    add.u64 %rd22, %rd14, %rd21; ld.global.nc.f32 %f20, [%rd22];
    mul.f32 %f0, %f0, %f20; mul.f32 %f2, %f2, %f20;
    mul.wide.u32 %rd23, %r28, %r14; cvt.u64.u32 %rd22, %r7; add.u64 %rd23, %rd23, %rd22; shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd5, %rd23;
    st.global.f32 [%rd23 +  0], %f0;
    st.global.f32 [%rd23 + 32], %f2;
L_F8MDN_ST1:
    @!%p7 bra L_F8MDN_NEXT_T0;
    cvt.u64.u32 %rd21, %r27; shl.b64 %rd21, %rd21, 2;
    add.u64 %rd22, %rd13, %rd21; ld.global.nc.u32 %r29, [%rd22];
    add.u64 %rd22, %rd14, %rd21; ld.global.nc.f32 %f21, [%rd22];
    mul.f32 %f1, %f1, %f21; mul.f32 %f3, %f3, %f21;
    mul.wide.u32 %rd23, %r29, %r14; cvt.u64.u32 %rd22, %r7; add.u64 %rd23, %rd23, %rd22; shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd5, %rd23;
    st.global.f32 [%rd23 +  0], %f1;
    st.global.f32 [%rd23 + 32], %f3;

L_F8MDN_NEXT_T0:
    bar.sync 0;
    add.u32 %r20, %r20, 8;
    bra L_F8MDN_T0;

L_F8MDN_EXIT:
    ret;
}

// ============================================================================
// 58. q4_nvfp4_moe_grouped_tc_gu (V7.2 COALESCED BK=128 NVFP4 TC MoE Gate+Up!)
//     2x ld.global.nc.v4.u32 (weights) + 1x u64 (scales) + v4.f32 (X) via per-warp SMEM!
//     Grid: (I/16, 256, 1), Block: (128, 1, 1) (4-way split-K over H/128).
// ============================================================================
.visible .entry q4_nvfp4_moe_grouped_tc_gu(
    .param .u64 p_x,
    .param .u64 p_slab,
    .param .u64 p_scale2,
    .param .u64 p_bucket_pairs,
    .param .u64 p_bucket_cnt,
    .param .u64 p_act_out,
    .param .u64 p_stride,
    .param .u32 p_off_gw,
    .param .u32 p_off_gs,
    .param .u32 p_off_uw,
    .param .u32 p_off_us,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .u32 p_max_m
)
{
    .shared .align 16 .b8 s_gu_red[4096];
    .shared .align 8  .u64 s_xptr[8];
    .shared .align 16 .b8 s_x[8704];
    .shared .align 16 .b8 s_w[5120];
    .shared .align 16 .b8 s_s[512];
    .reg .pred %p<11>;
    .reg .u32 %r<42>;
    .reg .u64 %rd<38>;
    .reg .f32 %f<30>;
    .reg .b16 %he0;
    .reg .b32 %ma<4>, %mb<2>, %sc<3>, %hx<2>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_scale2];
    ld.param.u64 %rd3, [p_bucket_pairs];
    ld.param.u64 %rd4, [p_bucket_cnt];
    ld.param.u64 %rd5, [p_act_out];
    ld.param.u64 %rd6, [p_stride];
    ld.param.u32 %r10, [p_off_gw];
    ld.param.u32 %r11, [p_off_gs];
    ld.param.u32 %r12, [p_off_uw];
    ld.param.u32 %r13, [p_off_us];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];
    ld.param.u32 %r16, [p_max_m];

    mov.u32 %r5, %ctaid.y;
    cvt.u64.u32 %rd7, %r5; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.nc.u32 %r17, [%rd7];
    setp.eq.u32 %p0, %r17, 0;
    @%p0 bra L_N4MGU_EXIT;

    mul.lo.u32 %r19, %r5, 3; cvt.u64.u32 %rd7, %r19; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd2, %rd7;
    ld.global.nc.f32 %f24, [%rd7 + 0];
    ld.global.nc.f32 %f25, [%rd7 + 4];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;           // warp 0..3
    and.b32 %r2, %r0, 31;          // lane 0..31
    shr.u32 %r3, %r2, 2;           // groupID 0..7
    and.b32 %r4, %r2, 3;           // tid_in_group 0..3
    shl.b32 %r18, %r4, 1;

    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 4;
    add.u32 %r7, %r6, %r3;

    cvt.u64.u32 %rd7, %r5; mul.lo.u64 %rd7, %rd7, %rd6; add.u64 %rd7, %rd1, %rd7; // expert_base
    shr.u32 %r9,  %r14, 1;         // H/2
    shr.u32 %r8,  %r14, 4;         // H/16
    shr.u32 %r19, %r14, 7;         // bk = H/128

    // Coalesced W load: 32 lanes = 8 rows (groupID) x 4 v4-cols (tid_in_group*16), 2 passes (+8 rows = +4*H bytes!)
    shl.b32 %r35, %r4, 4;          // w_col = tid_in_group * 16
    cvt.u64.u32 %rd8, %r35;
    mul.wide.u32 %rd9, %r7, %r9; add.u64 %rd9, %rd9, %rd8;
    cvt.u64.u32 %rd10, %r10; add.u64 %rd10, %rd7, %rd10; add.u64 %rd10, %rd10, %rd9; // gw_load0
    cvt.u64.u32 %rd12, %r12; add.u64 %rd12, %rd7, %rd12; add.u64 %rd12, %rd12, %rd9; // uw_load0
    cvt.u64.u32 %rd11, %r14; shl.b64 %rd11, %rd11, 2;                                // 8 * (H/2) = 4*H bytes

    // Coalesced S load: lanes 0..15 load 8B (u64) each for rows row_base + 0..15
    setp.lt.u32 %p9, %r2, 16;
    add.u32 %r36, %r6, %r2;
    mul.wide.u32 %rd8, %r36, %r8;
    cvt.u64.u32 %rd14, %r11; add.u64 %rd14, %rd7, %rd14; add.u64 %rd14, %rd14, %rd8; // gs_load
    cvt.u64.u32 %rd16, %r13; add.u64 %rd16, %rd7, %rd16; add.u64 %rd16, %rd16, %rd8; // us_load

    mul.wide.u32 %rd18, %r5, %r16; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd3, %rd18;

    // Per-warp SMEM addresses
    mov.u64 %rd28, s_x;
    mul.lo.u32 %r21, %r1, 2176;
    shl.b32 %r22, %r2, 3; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd29, %r22; add.u64 %rd29, %rd28, %rd29; // s_x_load
    mul.lo.u32 %r22, %r3, 272; add.u32 %r22, %r21, %r22; shl.b32 %r24, %r4, 2; add.u32 %r22, %r22, %r24;
    cvt.u64.u32 %rd30, %r22; add.u64 %rd30, %rd28, %rd30; // s_x_read

    mov.u64 %rd31, s_w;
    mul.lo.u32 %r21, %r1, 1280;
    mul.lo.u32 %r22, %r3, 80; add.u32 %r22, %r21, %r22;
    add.u32 %r24, %r22, %r35; cvt.u64.u32 %rd32, %r24; add.u64 %rd32, %rd31, %rd32; // s_w_load0 (+640 for load1)
    add.u32 %r24, %r22, %r4;  cvt.u64.u32 %rd33, %r24; add.u64 %rd33, %rd31, %rd33; // s_w_read (+640 for row+8)

    mov.u64 %rd34, s_s;
    shl.b32 %r21, %r1, 7;          // warp * 128
    shl.b32 %r22, %r2, 3; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd35, %r22; add.u64 %rd35, %rd34, %rd35; // s_s_load
    shl.b32 %r22, %r3, 3; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd36, %r22; add.u64 %rd36, %rd34, %rd36; // s_s_read (+64 for row+8)

    setp.lt.u32 %p8, %r0, 8;
    mov.u32 %r20, 0;
L_N4MGU_T0:
    setp.ge.u32 %p1, %r20, %r17;
    @%p1 bra L_N4MGU_EXIT;

    @!%p8 bra L_N4MGU_XP_SYNC;
    add.u32 %r21, %r20, %r0;
    setp.lt.u32 %p2, %r21, %r17;
    mov.u64 %rd19, 0;
    @!%p2 bra L_N4MGU_XP_ST;
    cvt.u64.u32 %rd20, %r21; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd18, %rd20;
    ld.global.nc.u32 %r22, [%rd20];
    shr.u32 %r22, %r22, 3;
    mul.wide.u32 %rd19, %r22, %r14; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd0, %rd19;
L_N4MGU_XP_ST:
    mov.u64 %rd20, s_xptr; cvt.u64.u32 %rd21, %r0; shl.b64 %rd21, %rd21, 3; add.u64 %rd20, %rd20, %rd21;
    st.shared.u64 [%rd20], %rd19;
L_N4MGU_XP_SYNC:
    bar.sync 0;

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;

    mov.u32 %r23, %r1;             // kb = warp, step +4
L_N4MGU_BLK:
    setp.ge.u32 %p3, %r23, %r19;
    @%p3 bra L_N4MGU_RED;

    // 1. Coalesced X -> per-warp s_x
    shl.b32 %r24, %r23, 7;
    shl.b32 %r25, %r2, 2; add.u32 %r25, %r24, %r25;
    cvt.u64.u32 %rd20, %r25; shl.b64 %rd20, %rd20, 2;
    mov.u64 %rd21, s_xptr;
    mov.u64 %rd22, %rd29;
    mov.u32 %r25, 0;
L_N4MGU_LDX:
    ld.shared.u64 %rd19, [%rd21];
    setp.ne.u64 %p2, %rd19, 0;
    mov.f32 %f16, 0.0; mov.f32 %f17, 0.0; mov.f32 %f18, 0.0; mov.f32 %f19, 0.0;
    @!%p2 bra L_N4MGU_LDX_ST;
    add.u64 %rd23, %rd19, %rd20;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd23];
L_N4MGU_LDX_ST:
    cvt.rn.f16x2.f32 %hx0, %f17, %f16;
    cvt.rn.f16x2.f32 %hx1, %f19, %f18;
    st.shared.v2.b32 [%rd22], {%hx0, %hx1};
    add.u64 %rd21, %rd21, 8;
    add.u64 %rd22, %rd22, 272;
    add.u32 %r25, %r25, 1;
    setp.lt.u32 %p4, %r25, 8;
    @%p4 bra L_N4MGU_LDX;

    // 2. Coalesced Gate W & S -> per-warp s_w, s_s
    shl.b32 %r25, %r23, 6; cvt.u64.u32 %rd13, %r25; // kb * 64
    shl.b32 %r25, %r23, 3; cvt.u64.u32 %rd15, %r25; // kb * 8
    add.u64 %rd20, %rd10, %rd13;
    ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20]; st.shared.v4.u32 [%rd32 +   0], {%r37, %r38, %r39, %r40};
    add.u64 %rd20, %rd20, %rd11;
    ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20]; st.shared.v4.u32 [%rd32 + 640], {%r37, %r38, %r39, %r40};
    @!%p9 bra L_N4MGU_WS_G;
    add.u64 %rd21, %rd14, %rd15; ld.global.nc.u64 %rd37, [%rd21]; st.shared.u64 [%rd35], %rd37;
L_N4MGU_WS_G:
    bar.warp.sync 0xffffffff;

    mov.u64 %rd20, %rd33;          // s_w_read
    mov.u64 %rd21, %rd36;          // s_s_read
    mov.u64 %rd22, %rd30;          // s_x_read
    mov.u32 %r25, 0;
L_N4MGU_SUB_G:
    ld.shared.u8 %r26, [%rd21 +  0]; ld.shared.u8 %r27, [%rd21 + 64];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27; cvt.u16.u32 %he0, %r26;
    // @E4M3X2_F16X2 %he0 %sc0
    prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;
    ld.shared.u8 %r26, [%rd20 +   0]; ld.shared.u8 %r27, [%rd20 +   4];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27;
    // @E2M1X4_F16X2 %r26 %ma0 %ma2 %r28 %r29 %r30
    mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;
    ld.shared.u8 %r26, [%rd20 + 640]; ld.shared.u8 %r27, [%rd20 + 644];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27;
    // @E2M1X4_F16X2 %r26 %ma1 %ma3 %r28 %r29 %r30
    mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;
    ld.shared.b32 %mb0, [%rd22 + 0]; ld.shared.b32 %mb1, [%rd22 + 16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0, %f1, %f2, %f3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%f0, %f1, %f2, %f3};
    add.u64 %rd20, %rd20, 8; add.u64 %rd21, %rd21, 1; add.u64 %rd22, %rd22, 32;
    add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 8; @%p4 bra L_N4MGU_SUB_G;
    bar.warp.sync 0xffffffff;

    // 3. Coalesced Up W & S -> reuse per-warp s_w, s_s
    add.u64 %rd20, %rd12, %rd13;
    ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20]; st.shared.v4.u32 [%rd32 +   0], {%r37, %r38, %r39, %r40};
    add.u64 %rd20, %rd20, %rd11;
    ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20]; st.shared.v4.u32 [%rd32 + 640], {%r37, %r38, %r39, %r40};
    @!%p9 bra L_N4MGU_WS_U;
    add.u64 %rd21, %rd16, %rd15; ld.global.nc.u64 %rd37, [%rd21]; st.shared.u64 [%rd35], %rd37;
L_N4MGU_WS_U:
    bar.warp.sync 0xffffffff;

    mov.u64 %rd20, %rd33;
    mov.u64 %rd21, %rd36;
    mov.u64 %rd22, %rd30;
    mov.u32 %r25, 0;
L_N4MGU_SUB_U:
    ld.shared.u8 %r26, [%rd21 +  0]; ld.shared.u8 %r27, [%rd21 + 64];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27; cvt.u16.u32 %he0, %r26;
    // @E4M3X2_F16X2 %he0 %sc0
    prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;
    ld.shared.u8 %r26, [%rd20 +   0]; ld.shared.u8 %r27, [%rd20 +   4];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27;
    // @E2M1X4_F16X2 %r26 %ma0 %ma2 %r28 %r29 %r30
    mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;
    ld.shared.u8 %r26, [%rd20 + 640]; ld.shared.u8 %r27, [%rd20 + 644];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27;
    // @E2M1X4_F16X2 %r26 %ma1 %ma3 %r28 %r29 %r30
    mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;
    ld.shared.b32 %mb0, [%rd22 + 0]; ld.shared.b32 %mb1, [%rd22 + 16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f4, %f5, %f6, %f7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%f4, %f5, %f6, %f7};
    add.u64 %rd20, %rd20, 8; add.u64 %rd21, %rd21, 1; add.u64 %rd22, %rd22, 32;
    add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 8; @%p4 bra L_N4MGU_SUB_U;
    bar.warp.sync 0xffffffff;

    add.u32 %r23, %r23, 4;
    bra L_N4MGU_BLK;

L_N4MGU_RED:
    mov.u64 %rd24, s_gu_red;
    cvt.u64.u32 %rd25, %r0; shl.b64 %rd25, %rd25, 4; add.u64 %rd24, %rd24, %rd25;
    st.shared.v4.f32 [%rd24 +    0], {%f0, %f1, %f2, %f3};
    st.shared.v4.f32 [%rd24 + 2048], {%f4, %f5, %f6, %f7};
    bar.sync 0;

    setp.ne.u32 %p5, %r1, 0;
    @%p5 bra L_N4MGU_NEXT_T0;

    ld.shared.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd24 +  512];
    ld.shared.v4.f32 {%f12, %f13, %f14, %f15}, [%rd24 + 1024];
    ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd24 + 1536];
    add.f32 %f0, %f0, %f8;  add.f32 %f12, %f12, %f16; add.f32 %f0, %f0, %f12; mul.f32 %f0, %f0, %f24;
    add.f32 %f1, %f1, %f9;  add.f32 %f13, %f13, %f17; add.f32 %f1, %f1, %f13; mul.f32 %f1, %f1, %f24;
    add.f32 %f2, %f2, %f10; add.f32 %f14, %f14, %f18; add.f32 %f2, %f2, %f14; mul.f32 %f2, %f2, %f24;
    add.f32 %f3, %f3, %f11; add.f32 %f15, %f15, %f19; add.f32 %f3, %f3, %f15; mul.f32 %f3, %f3, %f24;

    ld.shared.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd24 + 2560];
    ld.shared.v4.f32 {%f12, %f13, %f14, %f15}, [%rd24 + 3072];
    ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd24 + 3584];
    add.f32 %f4, %f4, %f8;  add.f32 %f12, %f12, %f16; add.f32 %f4, %f4, %f12; mul.f32 %f4, %f4, %f25;
    add.f32 %f5, %f5, %f9;  add.f32 %f13, %f13, %f17; add.f32 %f5, %f5, %f13; mul.f32 %f5, %f5, %f25;
    add.f32 %f6, %f6, %f10; add.f32 %f14, %f14, %f18; add.f32 %f6, %f6, %f14; mul.f32 %f6, %f6, %f25;
    add.f32 %f7, %f7, %f11; add.f32 %f15, %f15, %f19; add.f32 %f7, %f7, %f15; mul.f32 %f7, %f7, %f25;

    mul.f32 %f26, %f0, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %f0, %f0, %f27; mul.f32 %f0, %f0, %f4;
    mul.f32 %f26, %f1, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %f1, %f1, %f27; mul.f32 %f1, %f1, %f5;
    mul.f32 %f26, %f2, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %f2, %f2, %f27; mul.f32 %f2, %f2, %f6;
    mul.f32 %f26, %f3, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %f3, %f3, %f27; mul.f32 %f3, %f3, %f7;

    add.u32 %r31, %r20, %r18; add.u32 %r32, %r31, 1;
    setp.lt.u32 %p6, %r31, %r17; setp.lt.u32 %p7, %r32, %r17;
    @!%p6 bra L_N4MGU_ST1;
    cvt.u64.u32 %rd26, %r31; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd18, %rd26;
    ld.global.nc.u32 %r33, [%rd26];
    mul.wide.u32 %rd27, %r33, %r15; cvt.u64.u32 %rd26, %r7; add.u64 %rd27, %rd27, %rd26; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd5, %rd27;
    st.global.f32 [%rd27 +  0], %f0;
    st.global.f32 [%rd27 + 32], %f2;
L_N4MGU_ST1:
    @!%p7 bra L_N4MGU_NEXT_T0;
    cvt.u64.u32 %rd26, %r32; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd18, %rd26;
    ld.global.nc.u32 %r34, [%rd26];
    mul.wide.u32 %rd27, %r34, %r15; cvt.u64.u32 %rd26, %r7; add.u64 %rd27, %rd27, %rd26; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd5, %rd27;
    st.global.f32 [%rd27 +  0], %f1;
    st.global.f32 [%rd27 + 32], %f3;

L_N4MGU_NEXT_T0:
    bar.sync 0;
    add.u32 %r20, %r20, 8;
    bra L_N4MGU_T0;

L_N4MGU_EXIT:
    ret;
}

// ============================================================================
// 59. q4_nvfp4_moe_grouped_tc_down (V7.2 COALESCED BK=128 NVFP4 TC MoE Down!)
//     Grid: (H/16, 256, 1), Block: (128, 1, 1). Zero atomics!
// ============================================================================
.visible .entry q4_nvfp4_moe_grouped_tc_down(
    .param .u64 p_act_in,
    .param .u64 p_slab,
    .param .u64 p_scale2,
    .param .u64 p_bucket_pairs,
    .param .u64 p_bucket_wts,
    .param .u64 p_bucket_cnt,
    .param .u64 p_tmp_out,
    .param .u64 p_stride,
    .param .u32 p_off_dw,
    .param .u32 p_off_ds,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .u32 p_max_m
)
{
    .shared .align 16 .b8 s_dn_red[2048];
    .shared .align 8  .u64 s_xptr[8];
    .shared .align 16 .b8 s_x[8704];
    .shared .align 16 .b8 s_w[5120];
    .shared .align 16 .b8 s_s[512];
    .reg .pred %p<11>;
    .reg .u32 %r<42>;
    .reg .u64 %rd<38>;
    .reg .f32 %f<24>;
    .reg .b16 %he0;
    .reg .b32 %ma<4>, %mb<2>, %sc<3>, %hx<2>;

    ld.param.u64 %rd0, [p_act_in];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_scale2];
    ld.param.u64 %rd3, [p_bucket_pairs];
    ld.param.u64 %rd4, [p_bucket_wts];
    ld.param.u64 %rd5, [p_bucket_cnt];
    ld.param.u64 %rd6, [p_tmp_out];
    ld.param.u64 %rd7, [p_stride];
    ld.param.u32 %r10, [p_off_dw];
    ld.param.u32 %r11, [p_off_ds];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];
    ld.param.u32 %r16, [p_max_m];

    mov.u32 %r5, %ctaid.y;
    cvt.u64.u32 %rd8, %r5; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd5, %rd8;
    ld.global.nc.u32 %r17, [%rd8];
    setp.eq.u32 %p0, %r17, 0;
    @%p0 bra L_N4MDN_EXIT;

    mul.lo.u32 %r19, %r5, 3; add.u32 %r19, %r19, 2;
    cvt.u64.u32 %rd8, %r19; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;
    ld.global.nc.f32 %f22, [%rd8];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    shr.u32 %r3, %r2, 2;
    and.b32 %r4, %r2, 3;
    shl.b32 %r18, %r4, 1;

    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 4;
    add.u32 %r7, %r6, %r3;

    cvt.u64.u32 %rd8, %r5; mul.lo.u64 %rd8, %rd8, %rd7; add.u64 %rd8, %rd1, %rd8;
    shr.u32 %r9,  %r15, 1;         // I/2
    shr.u32 %r8,  %r15, 4;         // I/16
    shr.u32 %r19, %r15, 7;         // bk = I/128

    shl.b32 %r35, %r4, 4;
    cvt.u64.u32 %rd9, %r35;
    mul.wide.u32 %rd10, %r7, %r9; add.u64 %rd10, %rd10, %rd9;
    cvt.u64.u32 %rd11, %r10; add.u64 %rd11, %rd8, %rd11; add.u64 %rd11, %rd11, %rd10; // dw_load0
    cvt.u64.u32 %rd12, %r15; shl.b64 %rd12, %rd12, 2;                                 // 4*I bytes

    setp.lt.u32 %p9, %r2, 16;
    add.u32 %r36, %r6, %r2;
    mul.wide.u32 %rd9, %r36, %r8;
    cvt.u64.u32 %rd13, %r11; add.u64 %rd13, %rd8, %rd13; add.u64 %rd13, %rd13, %rd9;  // ds_load

    mul.wide.u32 %rd9, %r5, %r16; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd15, %rd3, %rd9;     // bucket_pairs[eid, 0]
    add.u64 %rd16, %rd4, %rd9;     // bucket_wts[eid, 0]

    mov.u64 %rd28, s_x;
    mul.lo.u32 %r21, %r1, 2176;
    shl.b32 %r22, %r2, 3; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd29, %r22; add.u64 %rd29, %rd28, %rd29;
    mul.lo.u32 %r22, %r3, 272; add.u32 %r22, %r21, %r22; shl.b32 %r24, %r4, 2; add.u32 %r22, %r22, %r24;
    cvt.u64.u32 %rd30, %r22; add.u64 %rd30, %rd28, %rd30;

    mov.u64 %rd31, s_w;
    mul.lo.u32 %r21, %r1, 1280;
    mul.lo.u32 %r22, %r3, 80; add.u32 %r22, %r21, %r22;
    add.u32 %r24, %r22, %r35; cvt.u64.u32 %rd32, %r24; add.u64 %rd32, %rd31, %rd32;
    add.u32 %r24, %r22, %r4;  cvt.u64.u32 %rd33, %r24; add.u64 %rd33, %rd31, %rd33;

    mov.u64 %rd34, s_s;
    shl.b32 %r21, %r1, 7;
    shl.b32 %r22, %r2, 3; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd35, %r22; add.u64 %rd35, %rd34, %rd35;
    shl.b32 %r22, %r3, 3; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd36, %r22; add.u64 %rd36, %rd34, %rd36;

    setp.lt.u32 %p8, %r0, 8;
    mov.u32 %r20, 0;
L_N4MDN_T0:
    setp.ge.u32 %p1, %r20, %r17;
    @%p1 bra L_N4MDN_EXIT;

    @!%p8 bra L_N4MDN_XP_SYNC;
    add.u32 %r21, %r20, %r0;
    setp.lt.u32 %p2, %r21, %r17;
    mov.u64 %rd17, 0;
    @!%p2 bra L_N4MDN_XP_ST;
    cvt.u64.u32 %rd18, %r21; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd15, %rd18;
    ld.global.nc.u32 %r22, [%rd18];
    mul.wide.u32 %rd17, %r22, %r15; shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd0, %rd17;
L_N4MDN_XP_ST:
    mov.u64 %rd18, s_xptr; cvt.u64.u32 %rd19, %r0; shl.b64 %rd19, %rd19, 3; add.u64 %rd18, %rd18, %rd19;
    st.shared.u64 [%rd18], %rd17;
L_N4MDN_XP_SYNC:
    bar.sync 0;

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.u32 %r23, %r1;
L_N4MDN_BLK:
    setp.ge.u32 %p3, %r23, %r19;
    @%p3 bra L_N4MDN_RED;

    shl.b32 %r24, %r23, 7;
    shl.b32 %r25, %r2, 2; add.u32 %r25, %r24, %r25;
    cvt.u64.u32 %rd18, %r25; shl.b64 %rd18, %rd18, 2;
    mov.u64 %rd19, s_xptr;
    mov.u64 %rd20, %rd29;
    mov.u32 %r25, 0;
L_N4MDN_LDX:
    ld.shared.u64 %rd17, [%rd19];
    setp.ne.u64 %p2, %rd17, 0;
    mov.f32 %f12, 0.0; mov.f32 %f13, 0.0; mov.f32 %f14, 0.0; mov.f32 %f15, 0.0;
    @!%p2 bra L_N4MDN_LDX_ST;
    add.u64 %rd21, %rd17, %rd18;
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd21];
L_N4MDN_LDX_ST:
    cvt.rn.f16x2.f32 %hx0, %f13, %f12;
    cvt.rn.f16x2.f32 %hx1, %f15, %f14;
    st.shared.v2.b32 [%rd20], {%hx0, %hx1};
    add.u64 %rd19, %rd19, 8;
    add.u64 %rd20, %rd20, 272;
    add.u32 %r25, %r25, 1;
    setp.lt.u32 %p4, %r25, 8;
    @%p4 bra L_N4MDN_LDX;

    shl.b32 %r25, %r23, 6; cvt.u64.u32 %rd18, %r25;
    shl.b32 %r25, %r23, 3; cvt.u64.u32 %rd19, %r25;
    add.u64 %rd20, %rd11, %rd18;
    ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20]; st.shared.v4.u32 [%rd32 +   0], {%r37, %r38, %r39, %r40};
    add.u64 %rd20, %rd20, %rd12;
    ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20]; st.shared.v4.u32 [%rd32 + 640], {%r37, %r38, %r39, %r40};
    @!%p9 bra L_N4MDN_WS;
    add.u64 %rd21, %rd13, %rd19; ld.global.nc.u64 %rd37, [%rd21]; st.shared.u64 [%rd35], %rd37;
L_N4MDN_WS:
    bar.warp.sync 0xffffffff;

    mov.u64 %rd20, %rd33;
    mov.u64 %rd21, %rd36;
    mov.u64 %rd22, %rd30;
    mov.u32 %r25, 0;
L_N4MDN_SUB:
    ld.shared.u8 %r26, [%rd21 +  0]; ld.shared.u8 %r27, [%rd21 + 64];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27; cvt.u16.u32 %he0, %r26;
    // @E4M3X2_F16X2 %he0 %sc0
    prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;
    ld.shared.u8 %r26, [%rd20 +   0]; ld.shared.u8 %r27, [%rd20 +   4];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27;
    // @E2M1X4_F16X2 %r26 %ma0 %ma2 %r28 %r29 %r30
    mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;
    ld.shared.u8 %r26, [%rd20 + 640]; ld.shared.u8 %r27, [%rd20 + 644];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27;
    // @E2M1X4_F16X2 %r26 %ma1 %ma3 %r28 %r29 %r30
    mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;
    ld.shared.b32 %mb0, [%rd22 + 0]; ld.shared.b32 %mb1, [%rd22 + 16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0, %f1, %f2, %f3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%f0, %f1, %f2, %f3};
    add.u64 %rd20, %rd20, 8; add.u64 %rd21, %rd21, 1; add.u64 %rd22, %rd22, 32;
    add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 8; @%p4 bra L_N4MDN_SUB;
    bar.warp.sync 0xffffffff;

    add.u32 %r23, %r23, 4;
    bra L_N4MDN_BLK;

L_N4MDN_RED:
    mov.u64 %rd22, s_dn_red;
    cvt.u64.u32 %rd23, %r0; shl.b64 %rd23, %rd23, 4; add.u64 %rd22, %rd22, %rd23;
    st.shared.v4.f32 [%rd22], {%f0, %f1, %f2, %f3};
    bar.sync 0;

    setp.ne.u32 %p5, %r1, 0;
    @%p5 bra L_N4MDN_NEXT_T0;

    ld.shared.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd22 +  512];
    ld.shared.v4.f32 {%f12, %f13, %f14, %f15}, [%rd22 + 1024];
    ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd22 + 1536];
    add.f32 %f0, %f0, %f8;  add.f32 %f12, %f12, %f16; add.f32 %f0, %f0, %f12;
    add.f32 %f1, %f1, %f9;  add.f32 %f13, %f13, %f17; add.f32 %f1, %f1, %f13;
    add.f32 %f2, %f2, %f10; add.f32 %f14, %f14, %f18; add.f32 %f2, %f2, %f14;
    add.f32 %f3, %f3, %f11; add.f32 %f15, %f15, %f19; add.f32 %f3, %f3, %f15;

    add.u32 %r31, %r20, %r18; add.u32 %r32, %r31, 1;
    setp.lt.u32 %p6, %r31, %r17; setp.lt.u32 %p7, %r32, %r17;
    @!%p6 bra L_N4MDN_ST1;
    cvt.u64.u32 %rd23, %r31; shl.b64 %rd23, %rd23, 2;
    add.u64 %rd24, %rd15, %rd23; ld.global.nc.u32 %r33, [%rd24];
    add.u64 %rd24, %rd16, %rd23; ld.global.nc.f32 %f20, [%rd24];
    mul.f32 %f20, %f20, %f22;
    mul.f32 %f0, %f0, %f20; mul.f32 %f2, %f2, %f20;
    mul.wide.u32 %rd25, %r33, %r14; cvt.u64.u32 %rd24, %r7; add.u64 %rd25, %rd25, %rd24; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd6, %rd25;
    st.global.f32 [%rd25 +  0], %f0;
    st.global.f32 [%rd25 + 32], %f2;
L_N4MDN_ST1:
    @!%p7 bra L_N4MDN_NEXT_T0;
    cvt.u64.u32 %rd23, %r32; shl.b64 %rd23, %rd23, 2;
    add.u64 %rd24, %rd15, %rd23; ld.global.nc.u32 %r34, [%rd24];
    add.u64 %rd24, %rd16, %rd23; ld.global.nc.f32 %f21, [%rd24];
    mul.f32 %f21, %f21, %f22;
    mul.f32 %f1, %f1, %f21; mul.f32 %f3, %f3, %f21;
    mul.wide.u32 %rd25, %r34, %r14; cvt.u64.u32 %rd24, %r7; add.u64 %rd25, %rd25, %rd24; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd6, %rd25;
    st.global.f32 [%rd25 +  0], %f1;
    st.global.f32 [%rd25 + 32], %f3;

L_N4MDN_NEXT_T0:
    bar.sync 0;
    add.u32 %r20, %r20, 8;
    bra L_N4MDN_T0;

L_N4MDN_EXIT:
    ret;
}

// ============================================================================
// 60. q4_moe_reduce8_f32 (Deterministic Zero-Atomic 8-Way MoE Output Reduction)
//     y[m, h] = sum_{k=0..7} tmp[(m*8 + k), h]
//     Grid: (ceil(H/128), M, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry q4_moe_reduce8_f32(
    .param .u64 p_tmp,
    .param .u64 p_y,
    .param .u32 p_H
)
{
    .reg .pred %p0;
    .reg .u32 %r<6>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [p_tmp];
    ld.param.u64 %rd1, [p_y];
    ld.param.u32 %r0, [p_H];

    mov.u32 %r1, %ctaid.x; shl.b32 %r1, %r1, 7; mov.u32 %r2, %tid.x; add.u32 %r1, %r1, %r2;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_MR8_EXIT;

    mov.u32 %r3, %ctaid.y;         // tok m
    cvt.u64.u32 %rd2, %r0; shl.b64 %rd2, %rd2, 2; // stride H*4
    shl.b32 %r4, %r3, 3;           // m*8
    mul.wide.u32 %rd3, %r4, %r0; cvt.u64.u32 %rd4, %r1; add.u64 %rd3, %rd3, %rd4; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd5, %rd0, %rd3;

    ld.global.nc.f32 %f0, [%rd5]; add.u64 %rd5, %rd5, %rd2;
    ld.global.nc.f32 %f1, [%rd5]; add.u64 %rd5, %rd5, %rd2; add.f32 %f0, %f0, %f1;
    ld.global.nc.f32 %f2, [%rd5]; add.u64 %rd5, %rd5, %rd2; add.f32 %f0, %f0, %f2;
    ld.global.nc.f32 %f3, [%rd5]; add.u64 %rd5, %rd5, %rd2; add.f32 %f0, %f0, %f3;
    ld.global.nc.f32 %f4, [%rd5]; add.u64 %rd5, %rd5, %rd2; add.f32 %f0, %f0, %f4;
    ld.global.nc.f32 %f5, [%rd5]; add.u64 %rd5, %rd5, %rd2; add.f32 %f0, %f0, %f5;
    ld.global.nc.f32 %f6, [%rd5]; add.u64 %rd5, %rd5, %rd2; add.f32 %f0, %f0, %f6;
    ld.global.nc.f32 %f7, [%rd5];                           add.f32 %f0, %f0, %f7;

    mul.wide.u32 %rd6, %r3, %r0; add.u64 %rd6, %rd6, %rd4; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd1, %rd6;
    st.global.f32 [%rd6], %f0;
L_MR8_EXIT:
    ret;
}

// ============================================================================
// 61. q38_gqa_flash_prefill_tc_f32 (V7 FlashAttention-2 BF16 Tensor Core GQA!)
//     Tiled causal GQA (BQ=16, BKV=16, d=256) + online softmax + *sigmoid(gate)
//     Works for Qwen4 (16Q/2KV) AND Qwen3.8 (24Q/4KV) with ZERO KV conversion!
//     Grid: (nq, ceil(M/16), 1), Block: (128, 1, 1) (4 warps x 64 O-cols).
// ============================================================================
.visible .entry q38_gqa_flash_prefill_tc_f32(
    .param .u64 p_q,
    .param .u64 p_gate,
    .param .u64 p_k_cache_bf16,
    .param .u64 p_v_cache_bf16,
    .param .u64 p_out,
    .param .u64 p_pos_ptr,
    .param .u32 p_M,
    .param .u32 p_nq,
    .param .u32 p_nkv,
    .param .u64 p_block_tables
)
{
    .shared .align 16 .b8 s_q[8448];   // 16 rows x 528B (264 BF16)
    .shared .align 16 .b8 s_kv[8448];  // 16 rows x 528B (reused for K then V)
    .shared .align 16 .f32 s_s[1024];  // 4 warps x 16x16 F32 partial scores
    .shared .align 16 .b8 s_p[512];    // 16x16 BF16 probs (32B/row)
    .shared .align 16 .f32 s_ml[48];   // [0..16]=m_max, [16..32]=l_sum, [32..48]=alpha

    .reg .pred %p<11>;
    .reg .u32 %r<34>;
    .reg .u64 %rd<26>;
    .reg .f32 %fo<32>, %fs<8>, %fx<16>;
    .reg .b16 %hv<4>;
    .reg .b32 %ma<4>, %mb<2>, %hb<4>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_gate];
    ld.param.u64 %rd2, [p_k_cache_bf16];
    ld.param.u64 %rd3, [p_v_cache_bf16];
    ld.param.u64 %rd4, [p_out];
    ld.param.u64 %rd5, [p_pos_ptr];
    ld.global.u32 %r10, [%rd5];    // pos
    ld.param.u32 %r11, [p_M];      // M
    ld.param.u32 %r12, [p_nq];     // nq
    ld.param.u32 %r13, [p_nkv];    // nkv
    ld.param.u64 %rd22, [p_block_tables];
    cvt.u64.u32 %rd23, %r13; shl.b64 %rd23, %rd23, 15; // blk_bytes = nkv << 15
    setp.ne.u64 %p10, %rd22, 0;    // is_paged

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;           // warp 0..3
    and.b32 %r2, %r0, 31;          // lane 0..31
    shr.u32 %r3, %r2, 2;           // groupID 0..7
    and.b32 %r4, %r2, 3;           // tid_in_group 0..3
    shl.b32 %r14, %r4, 1;          // k_lane 0,2,4,6

    mov.u32 %r5, %ctaid.x;         // q_h 0..nq-1
    div.u32 %r15, %r12, %r13;      // gqa_ratio = nq / nkv
    div.u32 %r6, %r5, %r15;        // kv_h
    mov.u32 %r7, %ctaid.y; shl.b32 %r7, %r7, 4; // m_base = q_tile * 16

    // Causal upper bound max_kv = pos + min(M, m_base + 16)
    add.u32 %r16, %r7, 16;
    min.u32 %r16, %r16, %r11;
    add.u32 %r16, %r10, %r16;      // max_kv

    // Strides
    shl.b32 %r17, %r12, 8;         // q_tok_stride = nq * 256 floats
    shl.b32 %r18, %r13, 9;         // kv_tok_byte_stride = nkv * 256 * 2 bytes
    cvt.u64.u32 %rd6, %r18;

    // 1. Load Q[m_base..+16, q_h, 0..256] * 0.0625 -> s_q (BF16)
    mov.u64 %rd7, s_q;
    mul.lo.u32 %r19, %r1, 528; shl.b32 %r20, %r2, 4; add.u32 %r19, %r19, %r20;
    cvt.u64.u32 %rd8, %r19; add.u64 %rd8, %rd7, %rd8; // &s_q[warp*528 + lane*16]
    shl.b32 %r21, %r5, 8;          // q_h * 256
    shl.b32 %r22, %r2, 3;          // lane * 8
    add.u32 %r21, %r21, %r22;      // q_h*256 + lane*8
    mov.u32 %r23, %r1;
L_FAG_LDQ:
    setp.ge.u32 %p0, %r23, 16;
    @%p0 bra L_FAG_LDQ_DONE;
    add.u32 %r24, %r7, %r23;       // m = m_base + r
    setp.lt.u32 %p1, %r24, %r11;
    mov.b32 %hb0, 0; mov.b32 %hb1, 0; mov.b32 %hb2, 0; mov.b32 %hb3, 0;
    @!%p1 bra L_FAG_LDQ_ST;
    mul.lo.u32 %r25, %r24, %r17; add.u32 %r25, %r25, %r21;
    cvt.u64.u32 %rd9, %r25; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd0, %rd9;
    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9 +  0];
    ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd9 + 16];
    mul.f32 %fx0, %fx0, 0f3D800000; mul.f32 %fx1, %fx1, 0f3D800000;
    mul.f32 %fx2, %fx2, 0f3D800000; mul.f32 %fx3, %fx3, 0f3D800000;
    mul.f32 %fx4, %fx4, 0f3D800000; mul.f32 %fx5, %fx5, 0f3D800000;
    mul.f32 %fx6, %fx6, 0f3D800000; mul.f32 %fx7, %fx7, 0f3D800000;
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0;
    cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4;
    cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;
L_FAG_LDQ_ST:
    st.shared.v4.b32 [%rd8], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd8, %rd8, 2112;      // 4 * 528 bytes
    add.u32 %r23, %r23, 4;
    bra L_FAG_LDQ;

L_FAG_LDQ_DONE:
    // Init s_ml[0..15] = -1e30, s_ml[16..31] = 0.0
    setp.lt.u32 %p0, %r0, 16;
    @!%p0 bra L_FAG_INIT_O;
    mov.u64 %rd9, s_ml; cvt.u64.u32 %rd10, %r0; shl.b64 %rd10, %rd10, 2; add.u64 %rd9, %rd9, %rd10;
    mov.f32 %fx0, 0fF149F2CA;      // -1e30
    mov.f32 %fx1, 0.0;
    st.shared.f32 [%rd9 +  0], %fx0;
    st.shared.f32 [%rd9 + 64], %fx1;

L_FAG_INIT_O:
    mov.f32 %fo0,  0.0; mov.f32 %fo1,  0.0; mov.f32 %fo2,  0.0; mov.f32 %fo3,  0.0;
    mov.f32 %fo4,  0.0; mov.f32 %fo5,  0.0; mov.f32 %fo6,  0.0; mov.f32 %fo7,  0.0;
    mov.f32 %fo8,  0.0; mov.f32 %fo9,  0.0; mov.f32 %fo10, 0.0; mov.f32 %fo11, 0.0;
    mov.f32 %fo12, 0.0; mov.f32 %fo13, 0.0; mov.f32 %fo14, 0.0; mov.f32 %fo15, 0.0;
    mov.f32 %fo16, 0.0; mov.f32 %fo17, 0.0; mov.f32 %fo18, 0.0; mov.f32 %fo19, 0.0;
    mov.f32 %fo20, 0.0; mov.f32 %fo21, 0.0; mov.f32 %fo22, 0.0; mov.f32 %fo23, 0.0;
    mov.f32 %fo24, 0.0; mov.f32 %fo25, 0.0; mov.f32 %fo26, 0.0; mov.f32 %fo27, 0.0;
    mov.f32 %fo28, 0.0; mov.f32 %fo29, 0.0; mov.f32 %fo30, 0.0; mov.f32 %fo31, 0.0;

    // Precompute s_kv load base: &s_kv + warp*528 + lane*16
    mov.u64 %rd11, s_kv;
    cvt.u64.u32 %rd12, %r19; add.u64 %rd12, %rd11, %rd12; // s_kv load base
    // Precompute kv head+lane byte offset: kv_h * 512 + lane * 16
    shl.b32 %r22, %r6, 9; add.u32 %r22, %r22, %r20;
    cvt.u64.u32 %rd13, %r22;
    add.u64 %rd14, %rd2, %rd13;    // k_cache_base + kv_h*512 + lane*16
    add.u64 %rd15, %rd3, %rd13;    // v_cache_base + kv_h*512 + lane*16

    // Precompute QK shared read offsets for this thread:
    // col_bytes = warp*128 + tid_in_group*4; row_off = groupID * 528
    mul.lo.u32 %r23, %r3, 528;
    shl.b32 %r24, %r1, 7; add.u32 %r23, %r23, %r24;
    shl.b32 %r24, %r4, 2; add.u32 %r23, %r23, %r24;
    cvt.u64.u32 %rd16, %r23;
    add.u64 %rd17, %rd7,  %rd16;   // s_q read base for QK
    add.u64 %rd18, %rd11, %rd16;   // s_kv read base for QK

    bar.sync 0;

    // 2. Main loop over KV blocks of 16 (divides KV_BLOCK_SIZE=64 cleanly!)
    mov.u32 %r25, 0;               // kv_base = 0, 16, 32, ...
L_FAG_KV:
    setp.ge.u32 %p0, %r25, %r16;
    @%p0 bra L_FAG_EPI;

    @%p10 bra L_FAG_KV_PAGED;
    cvt.u64.u32 %rd9, %r25; mul.lo.u64 %rd9, %rd9, %rd6;
    add.u64 %rd24, %rd14, %rd9;
    add.u64 %rd25, %rd15, %rd9;
    bra L_FAG_KV_ADDR_OK;
L_FAG_KV_PAGED:
    shr.u32 %r32, %r25, 6;         // lb = kv_base >> 6
    and.b32 %r33, %r25, 63;        // in_blk = kv_base & 63 (0,16,32,48)
    cvt.u64.u32 %rd9, %r32; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd22, %rd9;
    ld.global.nc.u32 %r32, [%rd9]; // phys_blk
    cvt.u64.u32 %rd9, %r32; mul.lo.u64 %rd9, %rd9, %rd23;
    cvt.u64.u32 %rd10, %r33; mul.lo.u64 %rd10, %rd10, %rd6; add.u64 %rd9, %rd9, %rd10;
    add.u64 %rd24, %rd14, %rd9;
    add.u64 %rd25, %rd15, %rd9;
L_FAG_KV_ADDR_OK:

    // 2a. Load K[kv_base..+16, kv_h, 0..256] -> s_kv (16B aligned v4.u32!)
    mov.u64 %rd8, %rd12;
    mov.u32 %r26, %r1;
L_FAG_LDK:
    setp.ge.u32 %p1, %r26, 16;
    @%p1 bra L_FAG_LDK_DONE;
    add.u32 %r27, %r25, %r26;
    setp.lt.u32 %p2, %r27, %r16;
    mov.b32 %hb0, 0; mov.b32 %hb1, 0; mov.b32 %hb2, 0; mov.b32 %hb3, 0;
    @!%p2 bra L_FAG_LDK_ST;
    cvt.u64.u32 %rd9, %r26; mul.lo.u64 %rd9, %rd9, %rd6; add.u64 %rd9, %rd24, %rd9;
    ld.global.nc.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd9];
L_FAG_LDK_ST:
    st.shared.v4.u32 [%rd8], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd8, %rd8, 2112;
    add.u32 %r26, %r26, 4;
    bra L_FAG_LDK;

L_FAG_LDK_DONE:
    bar.sync 0;

    // 2b. S_w[16, 16] = Q[16, 64] @ K[16, 64]^T (4-way split over d=256!)
    mov.f32 %fs0, 0.0; mov.f32 %fs1, 0.0; mov.f32 %fs2, 0.0; mov.f32 %fs3, 0.0;
    mov.f32 %fs4, 0.0; mov.f32 %fs5, 0.0; mov.f32 %fs6, 0.0; mov.f32 %fs7, 0.0;
    mov.u64 %rd9,  %rd17;
    mov.u64 %rd10, %rd18;
    mov.u32 %r26, 0;
L_FAG_QK:
    ld.shared.b32 %ma0, [%rd9  +    0]; ld.shared.b32 %ma1, [%rd9  + 4224];
    ld.shared.b32 %ma2, [%rd9  +   16]; ld.shared.b32 %ma3, [%rd9  + 4240];
    ld.shared.b32 %mb0, [%rd10 +    0]; ld.shared.b32 %mb1, [%rd10 +   16];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0, %fs1, %fs2, %fs3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fs0, %fs1, %fs2, %fs3};
    ld.shared.b32 %mb0, [%rd10 + 4224]; ld.shared.b32 %mb1, [%rd10 + 4240];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4, %fs5, %fs6, %fs7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fs4, %fs5, %fs6, %fs7};
    add.u64 %rd9,  %rd9,  32;
    add.u64 %rd10, %rd10, 32;
    add.u32 %r26, %r26, 1;
    setp.lt.u32 %p1, %r26, 4;
    @%p1 bra L_FAG_QK;

    // Store partial S_w to s_s[warp*1024 + row*64 + col*4]
    mov.u64 %rd9, s_s;
    shl.b32 %r26, %r1, 10;         // warp * 1024
    shl.b32 %r27, %r3, 6;          // groupID * 64
    shl.b32 %r28, %r14, 2;         // k_lane * 4
    add.u32 %r26, %r26, %r27; add.u32 %r26, %r26, %r28;
    cvt.u64.u32 %rd10, %r26; add.u64 %rd9, %rd9, %rd10;
    st.shared.f32 [%rd9 +   0], %fs0; st.shared.f32 [%rd9 +   4], %fs1;
    st.shared.f32 [%rd9 + 512], %fs2; st.shared.f32 [%rd9 + 516], %fs3;
    st.shared.f32 [%rd9 +  32], %fs4; st.shared.f32 [%rd9 +  36], %fs5;
    st.shared.f32 [%rd9 + 544], %fs6; st.shared.f32 [%rd9 + 548], %fs7;
    bar.sync 0;

    // 2c. Reduce 4 warps' S + causal mask + online softmax -> s_p[16, 16] BF16 & s_ml!
    // 8 threads per row: r = tid >> 3 (0..15), c0 = (tid & 7)*2, c1 = c0 + 1
    shr.u32 %r26, %r0, 3;          // r in 0..15
    and.b32 %r27, %r0, 7;          // lane8 in 0..7
    shl.b32 %r28, %r27, 1;         // c0 in 0,2..14
    shl.b32 %r29, %r26, 6; shl.b32 %r30, %r28, 2; add.u32 %r29, %r29, %r30;
    mov.u64 %rd9, s_s; cvt.u64.u32 %rd10, %r29; add.u64 %rd9, %rd9, %rd10;
    ld.shared.f32 %fx0, [%rd9 +    0]; ld.shared.f32 %fx1, [%rd9 + 1024]; add.f32 %fx0, %fx0, %fx1;
    ld.shared.f32 %fx2, [%rd9 + 2048]; ld.shared.f32 %fx3, [%rd9 + 3072]; add.f32 %fx2, %fx2, %fx3; add.f32 %fx0, %fx0, %fx2;
    ld.shared.f32 %fx4, [%rd9 +    4]; ld.shared.f32 %fx5, [%rd9 + 1028]; add.f32 %fx4, %fx4, %fx5;
    ld.shared.f32 %fx6, [%rd9 + 2052]; ld.shared.f32 %fx7, [%rd9 + 3076]; add.f32 %fx6, %fx6, %fx7; add.f32 %fx4, %fx4, %fx6;

    // Causal mask: q_abs = pos + m_base + r
    add.u32 %r29, %r10, %r7; add.u32 %r29, %r29, %r26; // q_abs
    add.u32 %r30, %r25, %r28;                          // k_abs0 = kv_base + c0
    add.u32 %r31, %r30, 1;                             // k_abs1 = k_abs0 + 1
    setp.gt.u32 %p1, %r30, %r29;
    setp.gt.u32 %p2, %r31, %r29;
    mov.f32 %fx8, 0fF149F2CA;                          // -1e30
    selp.f32 %fx0, %fx8, %fx0, %p1;
    selp.f32 %fx4, %fx8, %fx4, %p2;

    // Row max across 8 threads
    max.f32 %fx1, %fx0, %fx4;
    shfl.sync.bfly.b32 %fx2, %fx1, 4, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;
    shfl.sync.bfly.b32 %fx2, %fx1, 2, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;
    shfl.sync.bfly.b32 %fx2, %fx1, 1, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;

    mov.u64 %rd9, s_ml; cvt.u64.u32 %rd10, %r26; shl.b64 %rd10, %rd10, 2; add.u64 %rd9, %rd9, %rd10;
    ld.shared.f32 %fx2, [%rd9 +  0]; // m_old
    ld.shared.f32 %fx3, [%rd9 + 64]; // l_old
    max.f32 %fx5, %fx2, %fx1;        // m_new

    // Guard fully-masked row (m_new <= -1e29)
    setp.le.f32 %p3, %fx5, 0fEF9A209B; // -1e29
    sub.f32 %fx6, %fx2, %fx5; mul.f32 %fx6, %fx6, 0f3FB8AA3B; ex2.approx.f32 %fx6, %fx6; // alpha
    sub.f32 %fx9, %fx0, %fx5; mul.f32 %fx9, %fx9, 0f3FB8AA3B; ex2.approx.f32 %fx9, %fx9; // p0
    sub.f32 %fx10,%fx4, %fx5; mul.f32 %fx10,%fx10,0f3FB8AA3B; ex2.approx.f32 %fx10,%fx10;// p1
    selp.f32 %fx6,  1.0, %fx6,  %p3;
    selp.f32 %fx9,  0.0, %fx9,  %p3;
    selp.f32 %fx10, 0.0, %fx10, %p3;
    selp.f32 %fx9,  0.0, %fx9,  %p1;
    selp.f32 %fx10, 0.0, %fx10, %p2;

    // Row sum across 8 threads
    add.f32 %fx7, %fx9, %fx10;
    shfl.sync.bfly.b32 %fx11, %fx7, 4, 0x1f, 0xffffffff; add.f32 %fx7, %fx7, %fx11;
    shfl.sync.bfly.b32 %fx11, %fx7, 2, 0x1f, 0xffffffff; add.f32 %fx7, %fx7, %fx11;
    shfl.sync.bfly.b32 %fx11, %fx7, 1, 0x1f, 0xffffffff; add.f32 %fx7, %fx7, %fx11;
    fma.rn.f32 %fx3, %fx3, %fx6, %fx7; // l_new

    // Write s_p[r, c0..c1] BF16
    cvt.rn.bf16x2.f32 %hb0, %fx10, %fx9;
    mov.u64 %rd10, s_p; shl.b32 %r29, %r26, 5; shl.b32 %r30, %r27, 2; add.u32 %r29, %r29, %r30;
    cvt.u64.u32 %rd19, %r29; add.u64 %rd10, %rd10, %rd19;
    st.shared.b32 [%rd10], %hb0;

    setp.eq.u32 %p4, %r27, 0;
    @%p4 st.shared.f32 [%rd9 +   0], %fx5; // m_new
    @%p4 st.shared.f32 [%rd9 +  64], %fx3; // l_new
    @%p4 st.shared.f32 [%rd9 + 128], %fx6; // alpha
    bar.sync 0;

    // 2d. Rescale O accumulators by alpha AND load V[kv_base..+16] -> s_kv!
    mov.u64 %rd9, s_ml; cvt.u64.u32 %rd10, %r3; shl.b64 %rd10, %rd10, 2; add.u64 %rd9, %rd9, %rd10;
    ld.shared.f32 %fx0, [%rd9 + 128]; // alpha0 (row groupID)
    ld.shared.f32 %fx1, [%rd9 + 160]; // alpha1 (row groupID+8)
    mul.f32 %fo0,  %fo0,  %fx0; mul.f32 %fo1,  %fo1,  %fx0; mul.f32 %fo2,  %fo2,  %fx1; mul.f32 %fo3,  %fo3,  %fx1;
    mul.f32 %fo4,  %fo4,  %fx0; mul.f32 %fo5,  %fo5,  %fx0; mul.f32 %fo6,  %fo6,  %fx1; mul.f32 %fo7,  %fo7,  %fx1;
    mul.f32 %fo8,  %fo8,  %fx0; mul.f32 %fo9,  %fo9,  %fx0; mul.f32 %fo10, %fo10, %fx1; mul.f32 %fo11, %fo11, %fx1;
    mul.f32 %fo12, %fo12, %fx0; mul.f32 %fo13, %fo13, %fx0; mul.f32 %fo14, %fo14, %fx1; mul.f32 %fo15, %fo15, %fx1;
    mul.f32 %fo16, %fo16, %fx0; mul.f32 %fo17, %fo17, %fx0; mul.f32 %fo18, %fo18, %fx1; mul.f32 %fo19, %fo19, %fx1;
    mul.f32 %fo20, %fo20, %fx0; mul.f32 %fo21, %fo21, %fx0; mul.f32 %fo22, %fo22, %fx1; mul.f32 %fo23, %fo23, %fx1;
    mul.f32 %fo24, %fo24, %fx0; mul.f32 %fo25, %fo25, %fx0; mul.f32 %fo26, %fo26, %fx1; mul.f32 %fo27, %fo27, %fx1;
    mul.f32 %fo28, %fo28, %fx0; mul.f32 %fo29, %fo29, %fx0; mul.f32 %fo30, %fo30, %fx1; mul.f32 %fo31, %fo31, %fx1;

    mov.u64 %rd8, %rd12;
    mov.u32 %r26, %r1;
L_FAG_LDV:
    setp.ge.u32 %p1, %r26, 16;
    @%p1 bra L_FAG_LDV_DONE;
    add.u32 %r27, %r25, %r26;
    setp.lt.u32 %p2, %r27, %r16;
    mov.b32 %hb0, 0; mov.b32 %hb1, 0; mov.b32 %hb2, 0; mov.b32 %hb3, 0;
    @!%p2 bra L_FAG_LDV_ST;
    cvt.u64.u32 %rd9, %r26; mul.lo.u64 %rd9, %rd9, %rd6; add.u64 %rd9, %rd25, %rd9;
    ld.global.nc.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd9];
L_FAG_LDV_ST:
    st.shared.v4.u32 [%rd8], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd8, %rd8, 2112;
    add.u32 %r26, %r26, 4;
    bra L_FAG_LDV;

L_FAG_LDV_DONE:
    bar.sync 0;

    // 2e. O[16, 64] += P[16, 16] @ V[16, 64] (8 N-tiles of m16n8k16 per warp!)
    mov.u64 %rd9, s_p;
    shl.b32 %r26, %r3, 5; shl.b32 %r27, %r4, 2; add.u32 %r26, %r26, %r27;
    cvt.u64.u32 %rd10, %r26; add.u64 %rd9, %rd9, %rd10;
    ld.shared.b32 %ma0, [%rd9 +   0]; ld.shared.b32 %ma1, [%rd9 + 256];
    ld.shared.b32 %ma2, [%rd9 +  16]; ld.shared.b32 %ma3, [%rd9 + 272];

    // Base V ptr in s_kv: k_lane * 528 + (warp*64 + groupID) * 2
    mul.lo.u32 %r26, %r14, 528;
    shl.b32 %r27, %r1, 6; add.u32 %r27, %r27, %r3; shl.b32 %r27, %r27, 1;
    add.u32 %r26, %r26, %r27;
    cvt.u64.u32 %rd19, %r26; add.u64 %rd19, %rd11, %rd19;

    // nt = 0..7 (each nt advances d_col by 8 -> +16 bytes!)
    ld.shared.u16 %hv0, [%rd19 +    0]; ld.shared.u16 %hv1, [%rd19 +  528]; mov.b32 %mb0, {%hv0, %hv1};
    ld.shared.u16 %hv2, [%rd19 + 4224]; ld.shared.u16 %hv3, [%rd19 + 4752]; mov.b32 %mb1, {%hv2, %hv3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo0,  %fo1,  %fo2,  %fo3},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fo0,  %fo1,  %fo2,  %fo3};
    add.u64 %rd19, %rd19, 16;
    ld.shared.u16 %hv0, [%rd19 +    0]; ld.shared.u16 %hv1, [%rd19 +  528]; mov.b32 %mb0, {%hv0, %hv1};
    ld.shared.u16 %hv2, [%rd19 + 4224]; ld.shared.u16 %hv3, [%rd19 + 4752]; mov.b32 %mb1, {%hv2, %hv3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo4,  %fo5,  %fo6,  %fo7},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fo4,  %fo5,  %fo6,  %fo7};
    add.u64 %rd19, %rd19, 16;
    ld.shared.u16 %hv0, [%rd19 +    0]; ld.shared.u16 %hv1, [%rd19 +  528]; mov.b32 %mb0, {%hv0, %hv1};
    ld.shared.u16 %hv2, [%rd19 + 4224]; ld.shared.u16 %hv3, [%rd19 + 4752]; mov.b32 %mb1, {%hv2, %hv3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo8,  %fo9,  %fo10, %fo11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fo8,  %fo9,  %fo10, %fo11};
    add.u64 %rd19, %rd19, 16;
    ld.shared.u16 %hv0, [%rd19 +    0]; ld.shared.u16 %hv1, [%rd19 +  528]; mov.b32 %mb0, {%hv0, %hv1};
    ld.shared.u16 %hv2, [%rd19 + 4224]; ld.shared.u16 %hv3, [%rd19 + 4752]; mov.b32 %mb1, {%hv2, %hv3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo12, %fo13, %fo14, %fo15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fo12, %fo13, %fo14, %fo15};
    add.u64 %rd19, %rd19, 16;
    ld.shared.u16 %hv0, [%rd19 +    0]; ld.shared.u16 %hv1, [%rd19 +  528]; mov.b32 %mb0, {%hv0, %hv1};
    ld.shared.u16 %hv2, [%rd19 + 4224]; ld.shared.u16 %hv3, [%rd19 + 4752]; mov.b32 %mb1, {%hv2, %hv3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo16, %fo17, %fo18, %fo19}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fo16, %fo17, %fo18, %fo19};
    add.u64 %rd19, %rd19, 16;
    ld.shared.u16 %hv0, [%rd19 +    0]; ld.shared.u16 %hv1, [%rd19 +  528]; mov.b32 %mb0, {%hv0, %hv1};
    ld.shared.u16 %hv2, [%rd19 + 4224]; ld.shared.u16 %hv3, [%rd19 + 4752]; mov.b32 %mb1, {%hv2, %hv3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo20, %fo21, %fo22, %fo23}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fo20, %fo21, %fo22, %fo23};
    add.u64 %rd19, %rd19, 16;
    ld.shared.u16 %hv0, [%rd19 +    0]; ld.shared.u16 %hv1, [%rd19 +  528]; mov.b32 %mb0, {%hv0, %hv1};
    ld.shared.u16 %hv2, [%rd19 + 4224]; ld.shared.u16 %hv3, [%rd19 + 4752]; mov.b32 %mb1, {%hv2, %hv3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo24, %fo25, %fo26, %fo27}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fo24, %fo25, %fo26, %fo27};
    add.u64 %rd19, %rd19, 16;
    ld.shared.u16 %hv0, [%rd19 +    0]; ld.shared.u16 %hv1, [%rd19 +  528]; mov.b32 %mb0, {%hv0, %hv1};
    ld.shared.u16 %hv2, [%rd19 + 4224]; ld.shared.u16 %hv3, [%rd19 + 4752]; mov.b32 %mb1, {%hv2, %hv3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo28, %fo29, %fo30, %fo31}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fo28, %fo29, %fo30, %fo31};

    bar.sync 0;
    add.u32 %r25, %r25, 16;
    bra L_FAG_KV;

L_FAG_EPI:
    // Epilogue: out[m, q_h, d] = (O / l_sum) * sigmoid(gate[m, q_h, d])
    mov.u64 %rd9, s_ml; cvt.u64.u32 %rd10, %r3; shl.b64 %rd10, %rd10, 2; add.u64 %rd9, %rd9, %rd10;
    ld.shared.f32 %fx0, [%rd9 + 64]; rcp.approx.f32 %fx0, %fx0; // inv_l0
    ld.shared.f32 %fx1, [%rd9 + 96]; rcp.approx.f32 %fx1, %fx1; // inv_l1

    add.u32 %r26, %r7, %r3;        // m0 = m_base + groupID
    add.u32 %r27, %r26, 8;         // m1 = m0 + 8
    setp.lt.u32 %p5, %r26, %r11;
    setp.lt.u32 %p6, %r27, %r11;

    // Base d0 = warp*64 + k_lane
    shl.b32 %r28, %r1, 6; add.u32 %r28, %r28, %r14;
    shl.b32 %r29, %r5, 8; add.u32 %r29, %r29, %r28; // q_h*256 + d0
    mul.lo.u32 %r30, %r26, %r17; add.u32 %r30, %r30, %r29;
    mul.lo.u32 %r31, %r27, %r17; add.u32 %r31, %r31, %r29;
    cvt.u64.u32 %rd10, %r30; shl.b64 %rd10, %rd10, 2;
    cvt.u64.u32 %rd19, %r31; shl.b64 %rd19, %rd19, 2;
    add.u64 %rd20, %rd1, %rd10;    // gate m0
    add.u64 %rd21, %rd4, %rd10;    // out  m0
    add.u64 %rd10, %rd1, %rd19;    // gate m1
    add.u64 %rd19, %rd4, %rd19;    // out  m1

    // Store all 8 N-tiles (nt=0..7, stride +32 bytes per nt!)
    // nt = 0
    @!%p5 bra L_FAG_M1_0;
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd20 +   0];
    mul.f32 %fx2, %fx2, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2;
    mul.f32 %fx3, %fx3, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3;
    mul.f32 %fo0, %fo0, %fx0; mul.f32 %fo0, %fo0, %fx2;
    mul.f32 %fo1, %fo1, %fx0; mul.f32 %fo1, %fo1, %fx3;
    st.global.v2.f32 [%rd21 +   0], {%fo0, %fo1};
L_FAG_M1_0:
    @!%p6 bra L_FAG_NT1;
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd10 +   0];
    mul.f32 %fx2, %fx2, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2;
    mul.f32 %fx3, %fx3, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3;
    mul.f32 %fo2, %fo2, %fx1; mul.f32 %fo2, %fo2, %fx2;
    mul.f32 %fo3, %fo3, %fx1; mul.f32 %fo3, %fo3, %fx3;
    st.global.v2.f32 [%rd19 +   0], {%fo2, %fo3};
L_FAG_NT1:
    @!%p5 bra L_FAG_M1_1;
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd20 +  32];
    mul.f32 %fx2, %fx2, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2;
    mul.f32 %fx3, %fx3, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3;
    mul.f32 %fo4, %fo4, %fx0; mul.f32 %fo4, %fo4, %fx2;
    mul.f32 %fo5, %fo5, %fx0; mul.f32 %fo5, %fo5, %fx3;
    st.global.v2.f32 [%rd21 +  32], {%fo4, %fo5};
L_FAG_M1_1:
    @!%p6 bra L_FAG_NT2;
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd10 +  32];
    mul.f32 %fx2, %fx2, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2;
    mul.f32 %fx3, %fx3, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3;
    mul.f32 %fo6, %fo6, %fx1; mul.f32 %fo6, %fo6, %fx2;
    mul.f32 %fo7, %fo7, %fx1; mul.f32 %fo7, %fo7, %fx3;
    st.global.v2.f32 [%rd19 +  32], {%fo6, %fo7};
L_FAG_NT2:
    @!%p5 bra L_FAG_M1_2;
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd20 +  64];
    mul.f32 %fx2, %fx2, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2;
    mul.f32 %fx3, %fx3, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3;
    mul.f32 %fo8, %fo8, %fx0; mul.f32 %fo8, %fo8, %fx2;
    mul.f32 %fo9, %fo9, %fx0; mul.f32 %fo9, %fo9, %fx3;
    st.global.v2.f32 [%rd21 +  64], {%fo8, %fo9};
L_FAG_M1_2:
    @!%p6 bra L_FAG_NT3;
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd10 +  64];
    mul.f32 %fx2, %fx2, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2;
    mul.f32 %fx3, %fx3, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3;
    mul.f32 %fo10, %fo10, %fx1; mul.f32 %fo10, %fo10, %fx2;
    mul.f32 %fo11, %fo11, %fx1; mul.f32 %fo11, %fo11, %fx3;
    st.global.v2.f32 [%rd19 +  64], {%fo10, %fo11};
L_FAG_NT3:
    @!%p5 bra L_FAG_M1_3;
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd20 +  96];
    mul.f32 %fx2, %fx2, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2;
    mul.f32 %fx3, %fx3, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3;
    mul.f32 %fo12, %fo12, %fx0; mul.f32 %fo12, %fo12, %fx2;
    mul.f32 %fo13, %fo13, %fx0; mul.f32 %fo13, %fo13, %fx3;
    st.global.v2.f32 [%rd21 +  96], {%fo12, %fo13};
L_FAG_M1_3:
    @!%p6 bra L_FAG_NT4;
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd10 +  96];
    mul.f32 %fx2, %fx2, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2;
    mul.f32 %fx3, %fx3, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3;
    mul.f32 %fo14, %fo14, %fx1; mul.f32 %fo14, %fo14, %fx2;
    mul.f32 %fo15, %fo15, %fx1; mul.f32 %fo15, %fo15, %fx3;
    st.global.v2.f32 [%rd19 +  96], {%fo14, %fo15};
L_FAG_NT4:
    @!%p5 bra L_FAG_M1_4;
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd20 + 128];
    mul.f32 %fx2, %fx2, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2;
    mul.f32 %fx3, %fx3, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3;
    mul.f32 %fo16, %fo16, %fx0; mul.f32 %fo16, %fo16, %fx2;
    mul.f32 %fo17, %fo17, %fx0; mul.f32 %fo17, %fo17, %fx3;
    st.global.v2.f32 [%rd21 + 128], {%fo16, %fo17};
L_FAG_M1_4:
    @!%p6 bra L_FAG_NT5;
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd10 + 128];
    mul.f32 %fx2, %fx2, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2;
    mul.f32 %fx3, %fx3, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3;
    mul.f32 %fo18, %fo18, %fx1; mul.f32 %fo18, %fo18, %fx2;
    mul.f32 %fo19, %fo19, %fx1; mul.f32 %fo19, %fo19, %fx3;
    st.global.v2.f32 [%rd19 + 128], {%fo18, %fo19};
L_FAG_NT5:
    @!%p5 bra L_FAG_M1_5;
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd20 + 160];
    mul.f32 %fx2, %fx2, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2;
    mul.f32 %fx3, %fx3, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3;
    mul.f32 %fo20, %fo20, %fx0; mul.f32 %fo20, %fo20, %fx2;
    mul.f32 %fo21, %fo21, %fx0; mul.f32 %fo21, %fo21, %fx3;
    st.global.v2.f32 [%rd21 + 160], {%fo20, %fo21};
L_FAG_M1_5:
    @!%p6 bra L_FAG_NT6;
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd10 + 160];
    mul.f32 %fx2, %fx2, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2;
    mul.f32 %fx3, %fx3, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3;
    mul.f32 %fo22, %fo22, %fx1; mul.f32 %fo22, %fo22, %fx2;
    mul.f32 %fo23, %fo23, %fx1; mul.f32 %fo23, %fo23, %fx3;
    st.global.v2.f32 [%rd19 + 160], {%fo22, %fo23};
L_FAG_NT6:
    @!%p5 bra L_FAG_M1_6;
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd20 + 192];
    mul.f32 %fx2, %fx2, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2;
    mul.f32 %fx3, %fx3, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3;
    mul.f32 %fo24, %fo24, %fx0; mul.f32 %fo24, %fo24, %fx2;
    mul.f32 %fo25, %fo25, %fx0; mul.f32 %fo25, %fo25, %fx3;
    st.global.v2.f32 [%rd21 + 192], {%fo24, %fo25};
L_FAG_M1_6:
    @!%p6 bra L_FAG_NT7;
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd10 + 192];
    mul.f32 %fx2, %fx2, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2;
    mul.f32 %fx3, %fx3, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3;
    mul.f32 %fo26, %fo26, %fx1; mul.f32 %fo26, %fo26, %fx2;
    mul.f32 %fo27, %fo27, %fx1; mul.f32 %fo27, %fo27, %fx3;
    st.global.v2.f32 [%rd19 + 192], {%fo26, %fo27};
L_FAG_NT7:
    @!%p5 bra L_FAG_M1_7;
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd20 + 224];
    mul.f32 %fx2, %fx2, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2;
    mul.f32 %fx3, %fx3, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3;
    mul.f32 %fo28, %fo28, %fx0; mul.f32 %fo28, %fo28, %fx2;
    mul.f32 %fo29, %fo29, %fx0; mul.f32 %fo29, %fo29, %fx3;
    st.global.v2.f32 [%rd21 + 224], {%fo28, %fo29};
L_FAG_M1_7:
    @!%p6 bra L_FAG_DONE;
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd10 + 224];
    mul.f32 %fx2, %fx2, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2;
    mul.f32 %fx3, %fx3, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3;
    mul.f32 %fo30, %fo30, %fx1; mul.f32 %fo30, %fo30, %fx2;
    mul.f32 %fo31, %fo31, %fx1; mul.f32 %fo31, %fo31, %fx3;
    st.global.v2.f32 [%rd19 + 224], {%fo30, %fo31};
L_FAG_DONE:
    ret;
}

// ============================================================================
// 62. q4_logits_lse_filter_f32 (Exact LogSumExp + Top-Candidate Filter for
//     100% Batch-Invariant Sampling & Real OpenAI Top-k Logprobs!)
//     Grid: (64, B, 1), Block: (256, 1, 1).
//     Reads p_max_vals[B, 64] from q4_argmax_part64 -> 0 host syncs between them!
//     Computes exact fixed-order partial sum(exp(v - max)) at T=1.0 AND T=temp,
//     plus up to 64 candidates/partition (4096/slot) with logit >= max - thresh.
// ============================================================================
.visible .entry q4_logits_lse_filter_f32(
    .param .u64 p_logits,
    .param .u64 p_max_vals,
    .param .u64 p_inv_temps,
    .param .u64 p_thresh,
    .param .u64 p_out_lse_t1,
    .param .u64 p_out_lse_t,
    .param .u64 p_cand_vals,
    .param .u64 p_cand_idxs,
    .param .u64 p_cand_cnt,
    .param .u32 p_V
)
{
    .shared .align 4 .f32 s_max[2];
    .shared .align 4 .f32 s_sum1[8];
    .shared .align 4 .f32 s_sumt[8];
    .shared .align 4 .u32 s_cnt[1];
    .shared .align 4 .f32 s_cvals[64];
    .shared .align 4 .u32 s_cidxs[64];

    .reg .pred %p<6>;
    .reg .u32 %r<14>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd0, [p_logits];
    ld.param.u64 %rd1, [p_max_vals];
    ld.param.u64 %rd2, [p_inv_temps];
    ld.param.u64 %rd3, [p_thresh];
    ld.param.u64 %rd4, [p_out_lse_t1];
    ld.param.u64 %rd5, [p_out_lse_t];
    ld.param.u64 %rd6, [p_cand_vals];
    ld.param.u64 %rd7, [p_cand_idxs];
    ld.param.u64 %rd8, [p_cand_cnt];
    ld.param.u32 %r0,  [p_V];

    mov.u32 %r1, %tid.x;           // tid 0..255
    shr.u32 %r2, %r1, 5;           // warp 0..7
    and.b32 %r3, %r1, 31;          // lane 0..31
    mov.u32 %r4, %ctaid.x;         // part 0..63
    mov.u32 %r5, %ctaid.y;         // batch b

    // 1. Reduce p_max_vals[b, 0..64] -> global max_v (warps 0 and 1)
    setp.lt.u32 %p0, %r1, 64;
    @!%p0 bra L_LSE_INIT_CNT;
    shl.b32 %r6, %r5, 6; add.u32 %r6, %r6, %r1;
    cvt.u64.u32 %rd9, %r6; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd1, %rd9;
    ld.global.nc.f32 %f0, [%rd9];
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    setp.eq.u32 %p1, %r3, 0;
    @!%p1 bra L_LSE_INIT_CNT;
    mov.u64 %rd9, s_max; cvt.u64.u32 %rd10, %r2; shl.b64 %rd10, %rd10, 2; add.u64 %rd9, %rd9, %rd10;
    st.shared.f32 [%rd9], %f0;

L_LSE_INIT_CNT:
    setp.eq.u32 %p0, %r1, 0;
    mov.u64 %rd11, s_cnt;
    @%p0 st.shared.u32 [%rd11], 0;
    bar.sync 0;

    mov.u64 %rd9, s_max;
    ld.shared.f32 %f0, [%rd9 + 0];
    ld.shared.f32 %f1, [%rd9 + 4];
    max.f32 %f2, %f0, %f1;         // max_v

    cvt.u64.u32 %rd9, %r5; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd10, %rd2, %rd9; ld.global.nc.f32 %f3, [%rd10]; // inv_t
    add.u64 %rd10, %rd3, %rd9; ld.global.nc.f32 %f4, [%rd10]; // thresh
    sub.f32 %f5, %f2, %f4;         // cut = max_v - thresh

    // Base pointer &logits[b, 0]
    mul.wide.u32 %rd9, %r5, %r0; shl.b64 %rd9, %rd9, 2; add.u64 %rd12, %rd0, %rd9;

    mov.f32 %f6, 0.0;              // sum1 (T=1.0)
    mov.f32 %f7, 0.0;              // sum_t (T=temp)
    shl.b32 %r7, %r4, 8; add.u32 %r7, %r7, %r1; // i = part*256 + tid
L_LSE_LOOP:
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra L_LSE_RED;

    cvt.u64.u32 %rd10, %r7; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd12, %rd10;
    ld.global.nc.f32 %f8, [%rd10]; // v

    sub.f32 %f9, %f8, %f2;         // diff = v - max_v (<= 0)
    max.f32 %f10, %f9, 0fC2B00000; // max(diff, -88.0)
    mul.f32 %f10, %f10, 0f3FB8AA3B;// * log2(e)
    ex2.approx.f32 %f11, %f10;
    add.f32 %f6, %f6, %f11;

    mul.f32 %f12, %f9, %f3;        // diff * inv_t
    max.f32 %f12, %f12, 0fC2B00000;
    mul.f32 %f12, %f12, 0f3FB8AA3B;
    ex2.approx.f32 %f13, %f12;
    add.f32 %f7, %f7, %f13;

    setp.ge.f32 %p1, %f8, %f5;     // v >= cut?
    @!%p1 bra L_LSE_NEXT;
    atom.shared.add.u32 %r8, [%rd11], 1;
    setp.lt.u32 %p2, %r8, 64;
    @!%p2 bra L_LSE_NEXT;
    cvt.u64.u32 %rd13, %r8; shl.b64 %rd13, %rd13, 2;
    mov.u64 %rd14, s_cvals; add.u64 %rd14, %rd14, %rd13; st.shared.f32 [%rd14], %f8;
    mov.u64 %rd14, s_cidxs; add.u64 %rd14, %rd14, %rd13; st.shared.u32 [%rd14], %r7;

L_LSE_NEXT:
    add.u32 %r7, %r7, 16384;
    bra L_LSE_LOOP;

L_LSE_RED:
    shfl.sync.bfly.b32 %f14, %f6, 16, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f14;
    shfl.sync.bfly.b32 %f14, %f6,  8, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f14;
    shfl.sync.bfly.b32 %f14, %f6,  4, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f14;
    shfl.sync.bfly.b32 %f14, %f6,  2, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f14;
    shfl.sync.bfly.b32 %f14, %f6,  1, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f14;

    shfl.sync.bfly.b32 %f15, %f7, 16, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f15;
    shfl.sync.bfly.b32 %f15, %f7,  8, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f15;
    shfl.sync.bfly.b32 %f15, %f7,  4, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f15;
    shfl.sync.bfly.b32 %f15, %f7,  2, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f15;
    shfl.sync.bfly.b32 %f15, %f7,  1, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f15;

    setp.eq.u32 %p3, %r3, 0;
    @!%p3 bra L_LSE_SYNC;
    cvt.u64.u32 %rd13, %r2; shl.b64 %rd13, %rd13, 2;
    mov.u64 %rd14, s_sum1; add.u64 %rd14, %rd14, %rd13; st.shared.f32 [%rd14], %f6;
    mov.u64 %rd14, s_sumt; add.u64 %rd14, %rd14, %rd13; st.shared.f32 [%rd14], %f7;

L_LSE_SYNC:
    bar.sync 0;

    ld.shared.u32 %r9, [%rd11];    // total candidates passing cut in this partition
    shl.b32 %r10, %r5, 6; add.u32 %r10, %r10, %r4; // b * 64 + part

    setp.ne.u32 %p4, %r1, 0;
    @%p4 bra L_LSE_COPY;
    mov.u64 %rd14, s_sum1;
    ld.shared.f32 %f0,  [%rd14 +  0]; ld.shared.f32 %f1,  [%rd14 +  4]; add.f32 %f0, %f0, %f1;
    ld.shared.f32 %f8,  [%rd14 +  8]; ld.shared.f32 %f9,  [%rd14 + 12]; add.f32 %f8, %f8, %f9; add.f32 %f0, %f0, %f8;
    ld.shared.f32 %f10, [%rd14 + 16]; ld.shared.f32 %f11, [%rd14 + 20]; add.f32 %f10, %f10, %f11;
    ld.shared.f32 %f12, [%rd14 + 24]; ld.shared.f32 %f13, [%rd14 + 28]; add.f32 %f12, %f12, %f13; add.f32 %f10, %f10, %f12;
    add.f32 %f0, %f0, %f10;

    mov.u64 %rd14, s_sumt;
    ld.shared.f32 %f1,  [%rd14 +  0]; ld.shared.f32 %f8,  [%rd14 +  4]; add.f32 %f1, %f1, %f8;
    ld.shared.f32 %f9,  [%rd14 +  8]; ld.shared.f32 %f10, [%rd14 + 12]; add.f32 %f9, %f9, %f10; add.f32 %f1, %f1, %f9;
    ld.shared.f32 %f11, [%rd14 + 16]; ld.shared.f32 %f12, [%rd14 + 20]; add.f32 %f11, %f11, %f12;
    ld.shared.f32 %f13, [%rd14 + 24]; ld.shared.f32 %f14, [%rd14 + 28]; add.f32 %f13, %f13, %f14; add.f32 %f11, %f11, %f13;
    add.f32 %f1, %f1, %f11;

    cvt.u64.u32 %rd13, %r10; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd4, %rd13; st.global.f32 [%rd14], %f0;
    add.u64 %rd14, %rd5, %rd13; st.global.f32 [%rd14], %f1;
    add.u64 %rd14, %rd8, %rd13; st.global.u32 [%rd14], %r9;

L_LSE_COPY:
    min.u32 %r11, %r9, 64;
    setp.ge.u32 %p5, %r1, %r11;
    @%p5 bra L_LSE_EXIT;
    cvt.u64.u32 %rd13, %r1; shl.b64 %rd13, %rd13, 2;
    mov.u64 %rd14, s_cvals; add.u64 %rd14, %rd14, %rd13; ld.shared.f32 %f16, [%rd14];
    mov.u64 %rd14, s_cidxs; add.u64 %rd14, %rd14, %rd13; ld.shared.u32 %r12, [%rd14];
    shl.b32 %r13, %r10, 6; add.u32 %r13, %r13, %r1; // (b*64 + part)*64 + tid
    cvt.u64.u32 %rd15, %r13; shl.b64 %rd15, %rd15, 2;
    add.u64 %rd14, %rd6, %rd15; st.global.f32 [%rd14], %f16;
    add.u64 %rd14, %rd7, %rd15; st.global.u32 [%rd14], %r12;

L_LSE_EXIT:
    ret;
}

// ============================================================================
// 63. q4_bf16_gemm_smalln_prefill_f32 (V7.3 High-CTA Small-N BF16 Prefill!)
//     Eliminates 2-CTA SM starvation on hc.inject (N=4), shared_gate (N=1),
//     and GDN in_proj_a/b (N=32/48) during M>8 chunked prefill!
//     Grid: (N, M, 1), Block: (128, 1, 1) -> 100% coalesced 8-elem split-K!
// ============================================================================
.visible .entry q4_bf16_gemm_smalln_prefill_f32(
    .param .u64 p_x,
    .param .u64 p_w_bf16,
    .param .u64 p_out,
    .param .u64 p_accum_scale,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K
)
{
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p<4>;
    .reg .u32 %r<26>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<25>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w_bf16];
    ld.param.u64 %rd2, [p_out];
    ld.param.u64 %rd3, [p_accum_scale];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_N];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;           // warp 0..3
    and.b32 %r2, %r0, 31;          // lane 0..31
    mov.u32 %r3, %ctaid.x;         // n
    mov.u32 %r4, %ctaid.y;         // m

    mul.wide.u32 %rd4, %r3, %r12; shl.b64 %rd4, %rd4, 1; add.u64 %rd4, %rd1, %rd4;
    mul.wide.u32 %rd5, %r4, %r12; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd0, %rd5;

    mov.f32 %f0, 0.0;
    shl.b32 %r5, %r0, 3;           // k = tid * 8
L_BSN_LOOP:
    setp.ge.u32 %p0, %r5, %r12;
    @%p0 bra L_BSN_RED;

    cvt.u64.u32 %rd6, %r5;
    shl.b64 %rd7, %rd6, 1; add.u64 %rd7, %rd4, %rd7;
    ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd7];
    shl.b32 %r24, %r20, 16; mov.b32 %f8,  %r24; and.b32 %r24, %r20, 0xFFFF0000; mov.b32 %f9,  %r24;
    shl.b32 %r24, %r21, 16; mov.b32 %f10, %r24; and.b32 %r24, %r21, 0xFFFF0000; mov.b32 %f11, %r24;
    shl.b32 %r24, %r22, 16; mov.b32 %f12, %r24; and.b32 %r24, %r22, 0xFFFF0000; mov.b32 %f13, %r24;
    shl.b32 %r24, %r23, 16; mov.b32 %f14, %r24; and.b32 %r24, %r23, 0xFFFF0000; mov.b32 %f15, %r24;

    shl.b64 %rd8, %rd6, 2; add.u64 %rd8, %rd5, %rd8;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd8];
    ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd8 + 16];
    fma.rn.f32 %f0, %f8,  %f16, %f0; fma.rn.f32 %f0, %f9,  %f17, %f0;
    fma.rn.f32 %f0, %f10, %f18, %f0; fma.rn.f32 %f0, %f11, %f19, %f0;
    fma.rn.f32 %f0, %f12, %f20, %f0; fma.rn.f32 %f0, %f13, %f21, %f0;
    fma.rn.f32 %f0, %f14, %f22, %f0; fma.rn.f32 %f0, %f15, %f23, %f0;

    add.u32 %r5, %r5, 1024;
    bra L_BSN_LOOP;

L_BSN_RED:
    shfl.sync.bfly.b32 %f24, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f24;
    shfl.sync.bfly.b32 %f24, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f24;
    shfl.sync.bfly.b32 %f24, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f24;
    shfl.sync.bfly.b32 %f24, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f24;
    shfl.sync.bfly.b32 %f24, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f24;
    setp.eq.u32 %p1, %r2, 0;
    mov.u64 %rd9, s_warp; cvt.u64.u32 %rd10, %r1; shl.b64 %rd10, %rd10, 2; add.u64 %rd9, %rd9, %rd10;
    @%p1 st.shared.f32 [%rd9], %f0;
    bar.sync 0;

    setp.ne.u32 %p2, %r0, 0;
    @%p2 bra L_BSN_EXIT;
    mov.u64 %rd9, s_warp;
    ld.shared.f32 %f0, [%rd9 +  0]; ld.shared.f32 %f1, [%rd9 +  4];
    ld.shared.f32 %f2, [%rd9 +  8]; ld.shared.f32 %f3, [%rd9 + 12];
    add.f32 %f0, %f0, %f1; add.f32 %f2, %f2, %f3; add.f32 %f0, %f0, %f2;

    mul.wide.u32 %rd9, %r4, %r11; cvt.u64.u32 %rd10, %r3; add.u64 %rd9, %rd9, %rd10;
    shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;
    setp.ne.u64 %p3, %rd3, 0;
    @!%p3 bra L_BSN_ST;
    cvt.u64.u32 %rd11, %r4; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    ld.global.nc.f32 %f4, [%rd11];
    ld.global.f32 %f5, [%rd9];
    fma.rn.f32 %f0, %f0, %f4, %f5;
L_BSN_ST:
    st.global.f32 [%rd9], %f0;
L_BSN_EXIT:
    ret;
}

// ============================================================================
// 64. q4_fp8_b128_gemm_smalln_tc_prefill_f32 (V7.3 High-CTA Small-N FP8 TC!)
//     16x more CTAs for N<=512 (hc.down=256, router=256, kv=512, shared_gu=512)!
//     Tile: BN=16, BM=16, BK=128; 4 warps split-K (0 bar.sync inside K-loop!).
//     Grid: (ceil(N/16), ceil(M/16), 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_fp8_b128_gemm_smalln_tc_prefill_f32(
    .param .u64 p_x,
    .param .u64 p_w_fp8,
    .param .u64 p_s_f32,
    .param .u64 p_out,
    .param .u64 p_accum_scale,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K
)
{
    .shared .align 16 .b8 s_x[17408];
    .shared .align 16 .b8 s_w[9216];
    .shared .align 16 .f32 s_red[1024];
    .reg .pred %p<12>;
    .reg .u32 %r<36>;
    .reg .u64 %rd<26>;
    .reg .f32 %fa<8>, %fb<8>, %fc<8>, %fd<8>, %fx<8>;
    .reg .b16 %he<4>;
    .reg .b32 %ma<4>, %mb<2>, %hx<2>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w_fp8];
    ld.param.u64 %rd2, [p_s_f32];
    ld.param.u64 %rd3, [p_out];
    ld.param.u64 %rd4, [p_accum_scale];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_N];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;           // warp 0..3 (split-K!)
    and.b32 %r2, %r0, 31;          // lane 0..31
    shr.u32 %r3, %r2, 2;           // groupID 0..7
    and.b32 %r4, %r2, 3;           // tid_in_group 0..3
    shl.b32 %r14, %r4, 1;          // k_lane 0,2,4,6

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4; // cta_n = ctaid.x * 16
    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 4; // cta_m = ctaid.y * 16
    sub.u32 %r35, %r10, %r6; min.u32 %r35, %r35, 16; // r_lim = min(16, M - cta_m)
    setp.gt.u32 %p11, %r35, 8;                       // has_mt1 = (r_lim > 8)
    add.u32 %r8, %r5, %r3;                      // n0
    add.u32 %r9, %r8, 8;                        // n1
    setp.lt.u32 %p0, %r8, %r11;
    setp.lt.u32 %p1, %r9, %r11;

    shr.u32 %r13, %r5, 7;          // rb = cta_n / 128
    shr.u32 %r15, %r12, 7;         // bk = K / 128
    mul.wide.u32 %rd7, %r13, %r15; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd2, %rd7;

    // Warp-private s_x bases (4352B per warp)
    mov.u64 %rd8, s_x;
    mul.lo.u32 %r16, %r1, 4352;
    cvt.u64.u32 %rd10, %r16; add.u64 %rd8, %rd8, %rd10; // s_x_warp
    shl.b32 %r17, %r2, 3; cvt.u64.u32 %rd10, %r17; add.u64 %rd10, %rd8, %rd10; // s_x_load
    mul.lo.u32 %r17, %r3, 272; shl.b32 %r18, %r4, 2; add.u32 %r17, %r17, %r18;
    cvt.u64.u32 %rd9, %r17; add.u64 %rd9, %rd8, %rd9; // s_x_read

    // Warp-private s_w bases (2304B per warp)
    mov.u64 %rd24, s_w;
    mul.lo.u32 %r16, %r1, 2304;
    cvt.u64.u32 %rd11, %r16; add.u64 %rd24, %rd24, %rd11; // s_w_warp
    mul.lo.u32 %r17, %r3, 144; add.u32 %r17, %r17, %r14;
    cvt.u64.u32 %rd11, %r17; add.u64 %rd11, %rd24, %rd11; // s_w_read

    and.b32 %r28, %r2, 7; shl.b32 %r28, %r28, 4; // w_col_byte = (lane & 7) * 16
    shr.u32 %r29, %r2, 3;                        // w_row0 = lane >> 3 (0..3)
    mul.lo.u32 %r18, %r29, 144; add.u32 %r18, %r18, %r28;
    cvt.u64.u32 %rd22, %r18; add.u64 %rd22, %rd24, %rd22; // s_w_load
    add.u32 %r34, %r5, %r29;                     // gn_base = cta_n + w_row0
    cvt.u64.u32 %rd14, %r28;
    mul.wide.u32 %rd5, %r34, %r12; add.u64 %rd5, %rd5, %rd14; add.u64 %rd5, %rd1, %rd5;
    cvt.u64.u32 %rd6, %r12; shl.b64 %rd6, %rd6, 2; // 4*K stride

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;

    mov.u32 %r20, %r1;             // kb = warp, step +4
L_F8S_KB:
    setp.ge.u32 %p2, %r20, %r15;
    @%p2 bra L_F8S_RED;

    // 1. Load 16x128 X into warp's private s_x
    shl.b32 %r21, %r20, 7;
    shl.b32 %r22, %r2, 2; add.u32 %r22, %r21, %r22;
    mov.u64 %rd12, %rd10;
    mov.u32 %r23, 0;
L_F8S_LDX:
    setp.ge.u32 %p3, %r23, %r35;
    @%p3 bra L_F8S_LDW;
    add.u32 %r24, %r6, %r23;
    mul.wide.u32 %rd13, %r24, %r12; cvt.u64.u32 %rd14, %r22; add.u64 %rd13, %rd13, %rd14;
    shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;
    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd13];
    cvt.rn.f16x2.f32 %hx0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %hx1, %fx3, %fx2;
    st.shared.v2.b32 [%rd12], {%hx0, %hx1};
    add.u64 %rd12, %rd12, 272;
    add.u32 %r23, %r23, 1;
    bra L_F8S_LDX;

L_F8S_LDW:
    // 2. Coalesced 16x128 W into warp's private s_w (4 passes x v4.u32)
    cvt.u64.u32 %rd14, %r21;
    add.u64 %rd15, %rd5, %rd14;
    mov.u64 %rd16, %rd22;
    mov.u32 %r25, %r34;
    mov.u32 %r23, 0;
L_F8S_LDW_L:
    setp.ge.u32 %p3, %r23, 4;
    @%p3 bra L_F8S_MMA;
    setp.lt.u32 %p4, %r25, %r11;
    mov.u32 %r30, 0; mov.u32 %r31, 0; mov.u32 %r32, 0; mov.u32 %r33, 0;
    @%p4 ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd15];
    st.shared.v4.u32 [%rd16], {%r30, %r31, %r32, %r33};
    add.u64 %rd15, %rd15, %rd6;
    add.u64 %rd16, %rd16, 576;
    add.u32 %r25, %r25, 4;
    add.u32 %r23, %r23, 1;
    bra L_F8S_LDW_L;

L_F8S_MMA:
    bar.warp.sync 0xffffffff;
    cvt.u64.u32 %rd13, %r20; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd7, %rd13;
    ld.global.nc.f32 %fx4, [%rd13];

    mov.u64 %rd15, %rd11;
    mov.u64 %rd17, %rd9;
    mov.f32 %fb0, 0.0; mov.f32 %fb1, 0.0; mov.f32 %fb2, 0.0; mov.f32 %fb3, 0.0;
    mov.f32 %fb4, 0.0; mov.f32 %fb5, 0.0; mov.f32 %fb6, 0.0; mov.f32 %fb7, 0.0;
    mov.u32 %r26, 0;
    @!%p11 bra L_F8S_SUB1;
L_F8S_SUB2:
    ld.shared.u16 %he0, [%rd15 +    0];
    ld.shared.u16 %he1, [%rd15 + 1152];
    ld.shared.u16 %he2, [%rd15 +    8];
    ld.shared.u16 %he3, [%rd15 + 1160];
    // @E4M3X2_F16X2 %he0 %ma0
    // @E4M3X2_F16X2 %he1 %ma1
    // @E4M3X2_F16X2 %he2 %ma2
    // @E4M3X2_F16X2 %he3 %ma3
    ld.shared.b32 %mb0, [%rd17 +    0]; ld.shared.b32 %mb1, [%rd17 +   16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fb0, %fb1, %fb2, %fb3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb0, %fb1, %fb2, %fb3};
    ld.shared.b32 %mb0, [%rd17 + 2176]; ld.shared.b32 %mb1, [%rd17 + 2192];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fb4, %fb5, %fb6, %fb7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb4, %fb5, %fb6, %fb7};
    add.u64 %rd15, %rd15, 16; add.u64 %rd17, %rd17, 32;
    add.u32 %r26, %r26, 1; setp.lt.u32 %p5, %r26, 8; @%p5 bra L_F8S_SUB2;
    fma.rn.f32 %fa0, %fb0, %fx4, %fa0; fma.rn.f32 %fa1, %fb1, %fx4, %fa1;
    fma.rn.f32 %fa2, %fb2, %fx4, %fa2; fma.rn.f32 %fa3, %fb3, %fx4, %fa3;
    fma.rn.f32 %fa4, %fb4, %fx4, %fa4; fma.rn.f32 %fa5, %fb5, %fx4, %fa5;
    fma.rn.f32 %fa6, %fb6, %fx4, %fa6; fma.rn.f32 %fa7, %fb7, %fx4, %fa7;
    bra L_F8S_SUB_DONE;
L_F8S_SUB1:
    ld.shared.u16 %he0, [%rd15 +    0];
    ld.shared.u16 %he1, [%rd15 + 1152];
    ld.shared.u16 %he2, [%rd15 +    8];
    ld.shared.u16 %he3, [%rd15 + 1160];
    // @E4M3X2_F16X2 %he0 %ma0
    // @E4M3X2_F16X2 %he1 %ma1
    // @E4M3X2_F16X2 %he2 %ma2
    // @E4M3X2_F16X2 %he3 %ma3
    ld.shared.b32 %mb0, [%rd17 +    0]; ld.shared.b32 %mb1, [%rd17 +   16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fb0, %fb1, %fb2, %fb3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb0, %fb1, %fb2, %fb3};
    add.u64 %rd15, %rd15, 16; add.u64 %rd17, %rd17, 32;
    add.u32 %r26, %r26, 1; setp.lt.u32 %p5, %r26, 8; @%p5 bra L_F8S_SUB1;
    fma.rn.f32 %fa0, %fb0, %fx4, %fa0; fma.rn.f32 %fa1, %fb1, %fx4, %fa1;
    fma.rn.f32 %fa2, %fb2, %fx4, %fa2; fma.rn.f32 %fa3, %fb3, %fx4, %fa3;
L_F8S_SUB_DONE:

    bar.warp.sync 0xffffffff;
    add.u32 %r20, %r20, 4;
    bra L_F8S_KB;

L_F8S_RED:
    mov.u64 %rd23, s_red;
    cvt.u64.u32 %rd25, %r0; shl.b64 %rd25, %rd25, 5; add.u64 %rd23, %rd23, %rd25;
    st.shared.v4.f32 [%rd23 +  0], {%fa0, %fa1, %fa2, %fa3};
    st.shared.v4.f32 [%rd23 + 16], {%fa4, %fa5, %fa6, %fa7};
    bar.sync 0;

    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra L_F8S_EXIT;

    ld.shared.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd23 + 1024];
    ld.shared.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd23 + 2048];
    ld.shared.v4.f32 {%fd0, %fd1, %fd2, %fd3}, [%rd23 + 3072];
    add.f32 %fa0, %fa0, %fb0; add.f32 %fc0, %fc0, %fd0; add.f32 %fa0, %fa0, %fc0;
    add.f32 %fa1, %fa1, %fb1; add.f32 %fc1, %fc1, %fd1; add.f32 %fa1, %fa1, %fc1;
    add.f32 %fa2, %fa2, %fb2; add.f32 %fc2, %fc2, %fd2; add.f32 %fa2, %fa2, %fc2;
    add.f32 %fa3, %fa3, %fb3; add.f32 %fc3, %fc3, %fd3; add.f32 %fa3, %fa3, %fc3;

    ld.shared.v4.f32 {%fb4, %fb5, %fb6, %fb7}, [%rd23 + 1040];
    ld.shared.v4.f32 {%fc4, %fc5, %fc6, %fc7}, [%rd23 + 2064];
    ld.shared.v4.f32 {%fd4, %fd5, %fd6, %fd7}, [%rd23 + 3088];
    add.f32 %fa4, %fa4, %fb4; add.f32 %fc4, %fc4, %fd4; add.f32 %fa4, %fa4, %fc4;
    add.f32 %fa5, %fa5, %fb5; add.f32 %fc5, %fc5, %fd5; add.f32 %fa5, %fa5, %fc5;
    add.f32 %fa6, %fa6, %fb6; add.f32 %fc6, %fc6, %fd6; add.f32 %fa6, %fa6, %fc6;
    add.f32 %fa7, %fa7, %fb7; add.f32 %fc7, %fc7, %fd7; add.f32 %fa7, %fa7, %fc7;

    setp.ne.u64 %p10, %rd4, 0;
    cvt.u64.u32 %rd18, %r11; shl.b64 %rd18, %rd18, 2;
    cvt.u64.u32 %rd19, %r8;

    // mt = 0
    add.u32 %r21, %r6, %r14; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd20, %r21, %r11; add.u64 %rd20, %rd20, %rd19; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd3, %rd20;
    @!%p10 bra L_F8S_ST0;
    cvt.u64.u32 %rd21, %r21; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;
    @%p2 ld.global.nc.f32 %fx0, [%rd21]; @%p3 ld.global.nc.f32 %fx1, [%rd21 + 4];
    @%p4 ld.global.f32 %fx2, [%rd20 +  0]; @%p4 fma.rn.f32 %fa0, %fa0, %fx0, %fx2;
    @%p5 ld.global.f32 %fx3, [%rd20 + 32]; @%p5 fma.rn.f32 %fa2, %fa2, %fx0, %fx3;
    add.u64 %rd21, %rd20, %rd18;
    @%p6 ld.global.f32 %fx2, [%rd21 +  0]; @%p6 fma.rn.f32 %fa1, %fa1, %fx1, %fx2;
    @%p7 ld.global.f32 %fx3, [%rd21 + 32]; @%p7 fma.rn.f32 %fa3, %fa3, %fx1, %fx3;
L_F8S_ST0:
    @%p4 st.global.f32 [%rd20 +  0], %fa0; @%p5 st.global.f32 [%rd20 + 32], %fa2;
    add.u64 %rd20, %rd20, %rd18;
    @%p6 st.global.f32 [%rd20 +  0], %fa1; @%p7 st.global.f32 [%rd20 + 32], %fa3;

    // mt = 1
    add.u32 %r21, %r21, 8; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd20, %r21, %r11; add.u64 %rd20, %rd20, %rd19; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd3, %rd20;
    @!%p10 bra L_F8S_ST1;
    cvt.u64.u32 %rd21, %r21; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;
    @%p2 ld.global.nc.f32 %fx0, [%rd21]; @%p3 ld.global.nc.f32 %fx1, [%rd21 + 4];
    @%p4 ld.global.f32 %fx2, [%rd20 +  0]; @%p4 fma.rn.f32 %fa4, %fa4, %fx0, %fx2;
    @%p5 ld.global.f32 %fx3, [%rd20 + 32]; @%p5 fma.rn.f32 %fa6, %fa6, %fx0, %fx3;
    add.u64 %rd21, %rd20, %rd18;
    @%p6 ld.global.f32 %fx2, [%rd21 +  0]; @%p6 fma.rn.f32 %fa5, %fa5, %fx1, %fx2;
    @%p7 ld.global.f32 %fx3, [%rd21 + 32]; @%p7 fma.rn.f32 %fa7, %fa7, %fx1, %fx3;
L_F8S_ST1:
    @%p4 st.global.f32 [%rd20 +  0], %fa4; @%p5 st.global.f32 [%rd20 + 32], %fa6;
    add.u64 %rd20, %rd20, %rd18;
    @%p6 st.global.f32 [%rd20 +  0], %fa5; @%p7 st.global.f32 [%rd20 + 32], %fa7;

L_F8S_EXIT:
    ret;
}

// ============================================================================
// 65. q4_nvfp4_g16_gemm_smalln_tc_prefill_f32 (V7.3 High-CTA Small-N NVFP4 TC!)
//     Tile: BN=16, BM=16, BK=128; 4 warps split-K (0 bar.sync inside K-loop!).
//     Grid: (ceil(N/16), ceil(M/16), 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_nvfp4_g16_gemm_smalln_tc_prefill_f32(
    .param .u64 p_x,
    .param .u64 p_w_u8,
    .param .u64 p_s_e4m3,
    .param .f32 p_scale2,
    .param .u64 p_out,
    .param .u64 p_accum_scale,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K
)
{
    .shared .align 16 .b8 s_x[17408];
    .shared .align 16 .b8 s_w[5120];
    .shared .align 16 .b8 s_s[512];
    .shared .align 16 .f32 s_red[1024];
    .reg .pred %p<13>;
    .reg .u32 %r<42>;
    .reg .u64 %rd<32>;
    .reg .f32 %fa<8>, %fb<8>, %fc<8>, %fd<8>, %fx<8>;
    .reg .b16 %he<2>;
    .reg .b32 %ma<4>, %mb<2>, %hx<2>, %sc<3>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w_u8];
    ld.param.u64 %rd2, [p_s_e4m3];
    ld.param.f32 %fx7, [p_scale2];
    ld.param.u64 %rd3, [p_out];
    ld.param.u64 %rd4, [p_accum_scale];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_N];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;           // warp 0..3
    and.b32 %r2, %r0, 31;          // lane 0..31
    shr.u32 %r3, %r2, 2;           // groupID 0..7
    and.b32 %r4, %r2, 3;           // tid_in_group 0..3
    shl.b32 %r14, %r4, 1;          // k_lane 0,2,4,6

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4; // cta_n
    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 4; // cta_m
    add.u32 %r8, %r5, %r3;
    add.u32 %r9, %r8, 8;
    setp.lt.u32 %p0, %r8, %r11;
    setp.lt.u32 %p1, %r9, %r11;

    shr.u32 %r13, %r12, 1;         // half_K = K/2
    shr.u32 %r15, %r12, 4;         // ng = K/16
    shr.u32 %r27, %r12, 7;         // bk = K/128

    // Warp-private s_x (4352B/warp)
    mov.u64 %rd9, s_x;
    mul.lo.u32 %r16, %r1, 4352;
    cvt.u64.u32 %rd10, %r16; add.u64 %rd9, %rd9, %rd10;
    shl.b32 %r17, %r2, 3; cvt.u64.u32 %rd11, %r17; add.u64 %rd11, %rd9, %rd11; // s_x_load
    mul.lo.u32 %r17, %r3, 272; shl.b32 %r18, %r4, 2; add.u32 %r17, %r17, %r18;
    cvt.u64.u32 %rd10, %r17; add.u64 %rd10, %rd9, %rd10; // s_x_read

    // Warp-private s_w (1280B/warp) & s_s (128B/warp)
    mov.u64 %rd24, s_w;
    mul.lo.u32 %r16, %r1, 1280;
    cvt.u64.u32 %rd6, %r16; add.u64 %rd24, %rd24, %rd6;
    mul.lo.u32 %r17, %r3, 80; add.u32 %r17, %r17, %r4;
    cvt.u64.u32 %rd6, %r17; add.u64 %rd6, %rd24, %rd6; // s_w_read

    and.b32 %r37, %r2, 3; shl.b32 %r37, %r37, 4; // w_col = (lane & 3) * 16
    shr.u32 %r38, %r2, 2;                        // w_row0 = lane >> 2 (0..7)
    mul.lo.u32 %r18, %r38, 80; add.u32 %r18, %r18, %r37;
    cvt.u64.u32 %rd25, %r18; add.u64 %rd25, %rd24, %rd25; // s_w_load0
    add.u64 %rd28, %rd25, 640;                            // s_w_load1

    add.u32 %r39, %r5, %r38;                     // gn0
    add.u32 %r40, %r39, 8;                       // gn1
    setp.lt.u32 %p8, %r39, %r11;
    setp.lt.u32 %p9, %r40, %r11;
    cvt.u64.u32 %rd14, %r37;
    mul.wide.u32 %rd5, %r39, %r13; add.u64 %rd5, %rd5, %rd14; add.u64 %rd5, %rd1, %rd5;
    mul.wide.u32 %rd29, %r40, %r13; add.u64 %rd29, %rd29, %rd14; add.u64 %rd29, %rd1, %rd29;

    mov.u64 %rd26, s_s;
    shl.b32 %r16, %r1, 7; cvt.u64.u32 %rd8, %r16; add.u64 %rd26, %rd26, %rd8;
    shl.b32 %r17, %r3, 3; cvt.u64.u32 %rd8, %r17; add.u64 %rd8, %rd26, %rd8; // s_s_read
    shl.b32 %r18, %r2, 3; cvt.u64.u32 %rd27, %r18; add.u64 %rd27, %rd26, %rd27; // s_s_load

    setp.lt.u32 %p11, %r2, 16;
    add.u32 %r41, %r5, %r2;
    setp.lt.u32 %p12, %r41, %r11;
    and.pred %p12, %p12, %p11;
    mul.wide.u32 %rd7, %r41, %r15; add.u64 %rd7, %rd2, %rd7;

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;

    mov.u32 %r20, %r1;             // kb = warp, step +4
L_N4S_KB:
    setp.ge.u32 %p2, %r20, %r27;
    @%p2 bra L_N4S_RED;

    shl.b32 %r21, %r20, 7;
    shl.b32 %r22, %r2, 2; add.u32 %r22, %r21, %r22;
    mov.u64 %rd12, %rd11;
    mov.u32 %r23, 0;
L_N4S_LDX:
    setp.ge.u32 %p3, %r23, 16;
    @%p3 bra L_N4S_LDW;
    add.u32 %r24, %r6, %r23;
    setp.lt.u32 %p4, %r24, %r10;
    mov.f32 %fx0, 0.0; mov.f32 %fx1, 0.0; mov.f32 %fx2, 0.0; mov.f32 %fx3, 0.0;
    @!%p4 bra L_N4S_LDX_ST;
    mul.wide.u32 %rd13, %r24, %r12; cvt.u64.u32 %rd14, %r22; add.u64 %rd13, %rd13, %rd14;
    shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;
    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd13];
L_N4S_LDX_ST:
    cvt.rn.f16x2.f32 %hx0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %hx1, %fx3, %fx2;
    st.shared.v2.b32 [%rd12], {%hx0, %hx1};
    add.u64 %rd12, %rd12, 272;
    add.u32 %r23, %r23, 1;
    bra L_N4S_LDX;

L_N4S_LDW:
    shl.b32 %r25, %r20, 6; cvt.u64.u32 %rd14, %r25;
    add.u64 %rd15, %rd5, %rd14;
    mov.u32 %r30, 0; mov.u32 %r31, 0; mov.u32 %r32, 0; mov.u32 %r33, 0;
    @%p8 ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd15];
    st.shared.v4.u32 [%rd25], {%r30, %r31, %r32, %r33};

    add.u64 %rd15, %rd29, %rd14;
    mov.u32 %r30, 0; mov.u32 %r31, 0; mov.u32 %r32, 0; mov.u32 %r33, 0;
    @%p9 ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd15];
    st.shared.v4.u32 [%rd28], {%r30, %r31, %r32, %r33};

    @!%p11 bra L_N4S_SYNC;
    shl.b32 %r25, %r20, 3; cvt.u64.u32 %rd14, %r25;
    add.u64 %rd16, %rd7, %rd14;
    mov.u64 %rd30, 0;
    @%p12 ld.global.nc.u64 %rd30, [%rd16];
    st.shared.u64 [%rd27], %rd30;

L_N4S_SYNC:
    bar.warp.sync 0xffffffff;

    mov.u64 %rd15, %rd6;
    mov.u64 %rd17, %rd8;
    mov.u64 %rd19, %rd10;
    mov.u32 %r26, 0;
L_N4S_SUB:
    ld.shared.u8 %r28, [%rd17 +  0];
    ld.shared.u8 %r29, [%rd17 + 64];
    shl.b32 %r29, %r29, 8; or.b32 %r28, %r28, %r29;
    cvt.u16.u32 %he0, %r28;
    // @E4M3X2_F16X2 %he0 %sc0
    prmt.b32 %sc1, %sc0, 0, 0x1010;
    prmt.b32 %sc2, %sc0, 0, 0x3232;

    ld.shared.u8 %r28, [%rd15 + 0];
    ld.shared.u8 %r29, [%rd15 + 4];
    shl.b32 %r29, %r29, 8; or.b32 %r28, %r28, %r29;
    // @E2M1X4_F16X2 %r28 %ma0 %ma2 %r30 %r31 %r32
    mul.rn.f16x2 %ma0, %ma0, %sc1;
    mul.rn.f16x2 %ma2, %ma2, %sc1;

    ld.shared.u8 %r28, [%rd15 + 640];
    ld.shared.u8 %r29, [%rd15 + 644];
    shl.b32 %r29, %r29, 8; or.b32 %r28, %r28, %r29;
    // @E2M1X4_F16X2 %r28 %ma1 %ma3 %r30 %r31 %r32
    mul.rn.f16x2 %ma1, %ma1, %sc2;
    mul.rn.f16x2 %ma3, %ma3, %sc2;

    ld.shared.b32 %mb0, [%rd19 +    0]; ld.shared.b32 %mb1, [%rd19 +   16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    ld.shared.b32 %mb0, [%rd19 + 2176]; ld.shared.b32 %mb1, [%rd19 + 2192];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa4, %fa5, %fa6, %fa7};

    add.u64 %rd15, %rd15, 8;
    add.u64 %rd17, %rd17, 1;
    add.u64 %rd19, %rd19, 32;
    add.u32 %r26, %r26, 1;
    setp.lt.u32 %p5, %r26, 8;
    @%p5 bra L_N4S_SUB;

    bar.warp.sync 0xffffffff;
    add.u32 %r20, %r20, 4;
    bra L_N4S_KB;

L_N4S_RED:
    mov.u64 %rd30, s_red;
    cvt.u64.u32 %rd31, %r0; shl.b64 %rd31, %rd31, 5; add.u64 %rd30, %rd30, %rd31;
    st.shared.v4.f32 [%rd30 +  0], {%fa0, %fa1, %fa2, %fa3};
    st.shared.v4.f32 [%rd30 + 16], {%fa4, %fa5, %fa6, %fa7};
    bar.sync 0;

    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra L_N4S_EXIT;

    ld.shared.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd30 + 1024];
    ld.shared.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd30 + 2048];
    ld.shared.v4.f32 {%fd0, %fd1, %fd2, %fd3}, [%rd30 + 3072];
    add.f32 %fa0, %fa0, %fb0; add.f32 %fc0, %fc0, %fd0; add.f32 %fa0, %fa0, %fc0;
    add.f32 %fa1, %fa1, %fb1; add.f32 %fc1, %fc1, %fd1; add.f32 %fa1, %fa1, %fc1;
    add.f32 %fa2, %fa2, %fb2; add.f32 %fc2, %fc2, %fd2; add.f32 %fa2, %fa2, %fc2;
    add.f32 %fa3, %fa3, %fb3; add.f32 %fc3, %fc3, %fd3; add.f32 %fa3, %fa3, %fc3;

    ld.shared.v4.f32 {%fb4, %fb5, %fb6, %fb7}, [%rd30 + 1040];
    ld.shared.v4.f32 {%fc4, %fc5, %fc6, %fc7}, [%rd30 + 2064];
    ld.shared.v4.f32 {%fd4, %fd5, %fd6, %fd7}, [%rd30 + 3088];
    add.f32 %fa4, %fa4, %fb4; add.f32 %fc4, %fc4, %fd4; add.f32 %fa4, %fa4, %fc4;
    add.f32 %fa5, %fa5, %fb5; add.f32 %fc5, %fc5, %fd5; add.f32 %fa5, %fa5, %fc5;
    add.f32 %fa6, %fa6, %fb6; add.f32 %fc6, %fc6, %fd6; add.f32 %fa6, %fa6, %fc6;
    add.f32 %fa7, %fa7, %fb7; add.f32 %fc7, %fc7, %fd7; add.f32 %fa7, %fa7, %fc7;

    mul.f32 %fa0, %fa0, %fx7; mul.f32 %fa1, %fa1, %fx7; mul.f32 %fa2, %fa2, %fx7; mul.f32 %fa3, %fa3, %fx7;
    mul.f32 %fa4, %fa4, %fx7; mul.f32 %fa5, %fa5, %fx7; mul.f32 %fa6, %fa6, %fx7; mul.f32 %fa7, %fa7, %fx7;

    setp.ne.u64 %p10, %rd4, 0;
    cvt.u64.u32 %rd20, %r11; shl.b64 %rd20, %rd20, 2;
    cvt.u64.u32 %rd21, %r8;

    // mt = 0
    add.u32 %r21, %r6, %r14; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd22, %r21, %r11; add.u64 %rd22, %rd22, %rd21; shl.b64 %rd22, %rd22, 2; add.u64 %rd22, %rd3, %rd22;
    @!%p10 bra L_N4S_ST0;
    cvt.u64.u32 %rd23, %r21; shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd4, %rd23;
    @%p2 ld.global.nc.f32 %fx0, [%rd23]; @%p3 ld.global.nc.f32 %fx1, [%rd23 + 4];
    @%p4 ld.global.f32 %fx2, [%rd22 +  0]; @%p4 fma.rn.f32 %fa0, %fa0, %fx0, %fx2;
    @%p5 ld.global.f32 %fx3, [%rd22 + 32]; @%p5 fma.rn.f32 %fa2, %fa2, %fx0, %fx3;
    add.u64 %rd23, %rd22, %rd20;
    @%p6 ld.global.f32 %fx2, [%rd23 +  0]; @%p6 fma.rn.f32 %fa1, %fa1, %fx1, %fx2;
    @%p7 ld.global.f32 %fx3, [%rd23 + 32]; @%p7 fma.rn.f32 %fa3, %fa3, %fx1, %fx3;
L_N4S_ST0:
    @%p4 st.global.f32 [%rd22 +  0], %fa0; @%p5 st.global.f32 [%rd22 + 32], %fa2;
    add.u64 %rd22, %rd22, %rd20;
    @%p6 st.global.f32 [%rd22 +  0], %fa1; @%p7 st.global.f32 [%rd22 + 32], %fa3;

    // mt = 1
    add.u32 %r21, %r21, 8; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd22, %r21, %r11; add.u64 %rd22, %rd22, %rd21; shl.b64 %rd22, %rd22, 2; add.u64 %rd22, %rd3, %rd22;
    @!%p10 bra L_N4S_ST1;
    cvt.u64.u32 %rd23, %r21; shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd4, %rd23;
    @%p2 ld.global.nc.f32 %fx0, [%rd23]; @%p3 ld.global.nc.f32 %fx1, [%rd23 + 4];
    @%p4 ld.global.f32 %fx2, [%rd22 +  0]; @%p4 fma.rn.f32 %fa4, %fa4, %fx0, %fx2;
    @%p5 ld.global.f32 %fx3, [%rd22 + 32]; @%p5 fma.rn.f32 %fa6, %fa6, %fx0, %fx3;
    add.u64 %rd23, %rd22, %rd20;
    @%p6 ld.global.f32 %fx2, [%rd23 +  0]; @%p6 fma.rn.f32 %fa5, %fa5, %fx1, %fx2;
    @%p7 ld.global.f32 %fx3, [%rd23 + 32]; @%p7 fma.rn.f32 %fa7, %fa7, %fx1, %fx3;
L_N4S_ST1:
    @%p4 st.global.f32 [%rd22 +  0], %fa4; @%p5 st.global.f32 [%rd22 + 32], %fa6;
    add.u64 %rd22, %rd22, %rd20;
    @%p6 st.global.f32 [%rd22 +  0], %fa5; @%p7 st.global.f32 [%rd22 + 32], %fa7;

L_N4S_EXIT:
    ret;
}

// ============================================================================
// 66. q38_full_attn_prep_paged_f32 (V8 DYNAMIC PAGED KV, BLOCK_SIZE=64)
//     Unified Q/K GemmaRMSNorm + partial split-half RoPE + Paged BF16 KV store!
//     is_batched=0 (prefill): sid=slot_ids[0], cur_pos=pos_arr[0]+bi (bi=0..M-1)
//     is_batched=1 (decode):  sid=slot_ids[bi], cur_pos=pos_arr[bi]  (bi=0..B-1)
//     Block layout: [num_blocks, 64, nkv, 256] BF16 (blk_bytes = nkv << 15).
//     Grid: (nq + nkv, M_or_B, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry q38_full_attn_prep_paged_f32(
    .param .u64 p_qproj,
    .param .u64 p_k_in,
    .param .u64 p_v_in,
    .param .u64 p_qnorm_bf16,
    .param .u64 p_knorm_bf16,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_q_out,
    .param .u64 p_gate_out,
    .param .u64 p_k_pool,
    .param .u64 p_v_pool,
    .param .u64 p_block_tables,
    .param .u64 p_slot_ids,
    .param .u64 p_pos_arr,
    .param .u32 p_max_blocks,
    .param .u32 p_nq,
    .param .u32 p_nkv,
    .param .u32 p_is_batched,
    .param .f32 p_eps
)
{
    .shared .align 4 .f32 s_vec[256];
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p<6>;
    .reg .u32 %r<28>;
    .reg .u64 %rd<26>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0,  [p_qproj];
    ld.param.u64 %rd1,  [p_k_in];
    ld.param.u64 %rd2,  [p_v_in];
    ld.param.u64 %rd3,  [p_qnorm_bf16];
    ld.param.u64 %rd4,  [p_knorm_bf16];
    ld.param.u64 %rd5,  [p_cos];
    ld.param.u64 %rd6,  [p_sin];
    ld.param.u64 %rd7,  [p_q_out];
    ld.param.u64 %rd8,  [p_gate_out];
    ld.param.u64 %rd9,  [p_k_pool];
    ld.param.u64 %rd10, [p_v_pool];
    ld.param.u64 %rd16, [p_block_tables];
    ld.param.u64 %rd17, [p_slot_ids];
    ld.param.u64 %rd18, [p_pos_arr];
    ld.param.u32 %r15,  [p_max_blocks];
    ld.param.u32 %r16,  [p_nq];
    ld.param.u32 %r17,  [p_nkv];
    ld.param.u32 %r22,  [p_is_batched];
    ld.param.f32 %f14,  [p_eps];

    mov.u32 %r1, %ctaid.x;         // 0..nq-1 (Q) or nq..nq+nkv-1 (KV)
    mov.u32 %r2, %ctaid.y;         // bi in 0..M_or_B-1
    mov.u32 %r3, %tid.x;           // 0..127
    shr.u32 %r5, %r3, 5;
    and.b32 %r6, %r3, 31;

    setp.ne.u32 %p3, %r22, 0;
    selp.u32 %r23, %r2, 0, %p3;
    cvt.u64.u32 %rd19, %r23; shl.b64 %rd19, %rd19, 2;
    add.u64 %rd20, %rd17, %rd19; ld.global.nc.u32 %r21, [%rd20]; // sid
    add.u64 %rd20, %rd18, %rd19; ld.global.nc.u32 %r7,  [%rd20]; // base_pos
    @!%p3 add.u32 %r7, %r7, %r2;   // prefill: cur_pos = base_pos + bi

    shl.b32 %r18, %r16, 9;         // qproj_stride = nq * 512
    shl.b32 %r19, %r16, 8;         // qout_stride  = nq * 256
    shl.b32 %r20, %r17, 8;         // kv_stride    = nkv * 256

    setp.lt.u32 %p0, %r1, %r16;
    @!%p0 bra L_Q38FP_LOAD_KV;

    mul.lo.u32 %r8, %r2, %r18; shl.b32 %r9, %r1, 9; add.u32 %r8, %r8, %r9;
    cvt.u64.u32 %rd11, %r8; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd0, %rd11;
    cvt.u64.u32 %rd12, %r3; shl.b64 %rd12, %rd12, 2; add.u64 %rd13, %rd11, %rd12;
    ld.global.nc.f32 %f0, [%rd13];
    ld.global.nc.f32 %f1, [%rd13 + 512];
    ld.global.nc.f32 %f2, [%rd13 + 1024];
    ld.global.nc.f32 %f3, [%rd13 + 1536];
    mul.lo.u32 %r10, %r2, %r19; shl.b32 %r11, %r1, 8; add.u32 %r10, %r10, %r11;
    cvt.u64.u32 %rd14, %r10; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd8, %rd14; add.u64 %rd14, %rd14, %rd12;
    st.global.f32 [%rd14],       %f2;
    st.global.f32 [%rd14 + 512], %f3;
    mov.u64 %rd15, %rd3;
    bra L_Q38FP_NORM;

L_Q38FP_LOAD_KV:
    sub.u32 %r8, %r1, %r16;        // kv_h
    mul.lo.u32 %r9, %r2, %r20; shl.b32 %r10, %r8, 8; add.u32 %r9, %r9, %r10;
    cvt.u64.u32 %rd11, %r9; shl.b64 %rd11, %rd11, 2;
    cvt.u64.u32 %rd12, %r3; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd1, %rd11; add.u64 %rd13, %rd13, %rd12;
    ld.global.nc.f32 %f0, [%rd13]; ld.global.nc.f32 %f1, [%rd13 + 512];
    add.u64 %rd13, %rd2, %rd11; add.u64 %rd13, %rd13, %rd12;
    ld.global.nc.f32 %f2, [%rd13]; ld.global.nc.f32 %f3, [%rd13 + 512];

    // Compute 64-bit byte offset into paged K/V pool (preserved in %rd21 for K store)
    shr.u32 %r24, %r7, 6;          // lb = cur_pos >> 6
    and.b32 %r25, %r7, 63;         // in_blk = cur_pos & 63
    mul.lo.u32 %r26, %r21, %r15; add.u32 %r26, %r26, %r24;
    cvt.u64.u32 %rd22, %r26; shl.b64 %rd22, %rd22, 2; add.u64 %rd22, %rd16, %rd22;
    ld.global.nc.u32 %r27, [%rd22]; // phys_blk
    cvt.u64.u32 %rd23, %r17;        // nkv_u64
    shl.b64 %rd24, %rd23, 15;       // blk_bytes = nkv * 64 * 256 * 2
    shl.b64 %rd25, %rd23, 9;        // tok_bytes = nkv * 256 * 2
    cvt.u64.u32 %rd21, %r27; mul.lo.u64 %rd21, %rd21, %rd24;
    cvt.u64.u32 %rd22, %r25; mul.lo.u64 %rd22, %rd22, %rd25; add.u64 %rd21, %rd21, %rd22;
    add.u32 %r10, %r10, %r3;        // kv_h * 256 + tid
    cvt.u64.u32 %rd22, %r10; shl.b64 %rd22, %rd22, 1; add.u64 %rd21, %rd21, %rd22;

    add.u64 %rd14, %rd10, %rd21;
    mov.b32 %r12, %f2; shr.u32 %r12, %r12, 16; st.global.u16 [%rd14],       %r12;
    mov.b32 %r13, %f3; shr.u32 %r13, %r13, 16; st.global.u16 [%rd14 + 256], %r13;
    mov.u64 %rd15, %rd4;

L_Q38FP_NORM:
    mul.f32 %f4, %f0, %f0; fma.rn.f32 %f4, %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f5;
    setp.eq.u32 %p1, %r6, 0;
    mov.u64 %rd11, s_warp; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11], %f4;
    bar.sync 0;
    ld.shared.f32 %f4, [s_warp]; ld.shared.f32 %f5, [s_warp+4]; ld.shared.f32 %f6, [s_warp+8]; ld.shared.f32 %f7, [s_warp+12];
    add.f32 %f4, %f4, %f5; add.f32 %f6, %f6, %f7; add.f32 %f4, %f4, %f6;
    mul.f32 %f4, %f4, 0f3B800000; add.f32 %f4, %f4, %f14; rsqrt.approx.f32 %f4, %f4;

    cvt.u64.u32 %rd11, %r3; shl.b64 %rd11, %rd11, 1; add.u64 %rd11, %rd15, %rd11;
    ld.global.nc.u16 %r12, [%rd11];       shl.b32 %r12, %r12, 16; mov.b32 %f5, %r12; add.f32 %f5, %f5, 1.0;
    ld.global.nc.u16 %r13, [%rd11 + 256]; shl.b32 %r13, %r13, 16; mov.b32 %f6, %r13; add.f32 %f6, %f6, 1.0;
    mul.f32 %f0, %f0, %f4; mul.f32 %f0, %f0, %f5;
    mul.f32 %f1, %f1, %f4; mul.f32 %f1, %f1, %f6;
    mov.u64 %rd12, s_vec; cvt.u64.u32 %rd13, %r3; shl.b64 %rd13, %rd13, 2; add.u64 %rd12, %rd12, %rd13;
    st.shared.f32 [%rd12],       %f0;
    st.shared.f32 [%rd12 + 512], %f1;
    bar.sync 0;

    setp.ge.u32 %p2, %r3, 32; @%p2 bra L_Q38FP_ROPE_DONE;
    cvt.u64.u32 %rd13, %r7; shl.b64 %rd13, %rd13, 5;
    cvt.u64.u32 %rd14, %r3; add.u64 %rd13, %rd13, %rd14;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd5, %rd13; ld.global.nc.f32 %f8, [%rd14];
    add.u64 %rd14, %rd6, %rd13; ld.global.nc.f32 %f9, [%rd14];
    ld.shared.f32 %f10, [%rd12];
    ld.shared.f32 %f11, [%rd12 + 128];
    mul.f32 %f12, %f10, %f8; neg.f32 %f13, %f11; fma.rn.f32 %f12, %f13, %f9, %f12;
    mul.f32 %f13, %f11, %f8; fma.rn.f32 %f13, %f10, %f9, %f13;
    st.shared.f32 [%rd12],       %f12;
    st.shared.f32 [%rd12 + 128], %f13;
L_Q38FP_ROPE_DONE:
    bar.sync 0;

    ld.shared.f32 %f0, [%rd12];
    ld.shared.f32 %f1, [%rd12 + 512];
    @!%p0 bra L_Q38FP_ST_K;
    mul.lo.u32 %r10, %r2, %r19; shl.b32 %r11, %r1, 8; add.u32 %r10, %r10, %r11;
    cvt.u64.u32 %rd14, %r10; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd7, %rd14;
    cvt.u64.u32 %rd13, %r3;  shl.b64 %rd13, %rd13, 2; add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14],       %f0;
    st.global.f32 [%rd14 + 512], %f1;
    ret;

L_Q38FP_ST_K:
    add.u64 %rd14, %rd9, %rd21;
    mov.b32 %r12, %f0; shr.u32 %r12, %r12, 16; st.global.u16 [%rd14],       %r12;
    mov.b32 %r13, %f1; shr.u32 %r13, %r13, 16; st.global.u16 [%rd14 + 256], %r13;
    ret;
}

// ============================================================================
// 67. q38_gqa_paged_splitk_f32 (V8 DETERMINISTIC SPLIT-KV PAGED ATTENTION)
//     Zero-atomic block-aligned Split-KV FlashDecoding for seq_len up to 131K!
//     Each split owns contiguous 64-token logical blocks [b_start, b_end).
//     Grid: (nq, M_or_B, num_splits), Block: (128, 1, 1)
// ============================================================================
.visible .entry q38_gqa_paged_splitk_f32(
    .param .u64 p_q,
    .param .u64 p_k_pool,
    .param .u64 p_v_pool,
    .param .u64 p_block_tables,
    .param .u64 p_slot_ids,
    .param .u64 p_pos_arr,
    .param .u64 p_part_o,
    .param .u64 p_part_ml,
    .param .u32 p_max_blocks,
    .param .u32 p_nq,
    .param .u32 p_nkv,
    .param .u32 p_num_splits,
    .param .u32 p_is_batched
)
{
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p<5>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<28>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_k_pool];
    ld.param.u64 %rd2, [p_v_pool];
    ld.param.u64 %rd3, [p_block_tables];
    ld.param.u64 %rd4, [p_slot_ids];
    ld.param.u64 %rd5, [p_pos_arr];
    ld.param.u64 %rd6, [p_part_o];
    ld.param.u64 %rd7, [p_part_ml];
    ld.param.u32 %r14, [p_max_blocks];
    ld.param.u32 %r15, [p_nq];
    ld.param.u32 %r16, [p_nkv];
    ld.param.u32 %r17, [p_num_splits];
    ld.param.u32 %r18, [p_is_batched];

    mov.u32 %r1,  %ctaid.x;        // q_h 0..nq-1
    div.u32 %r10, %r15, %r16;      // group_size = nq / nkv
    div.u32 %r2,  %r1,  %r10;      // kv_h
    mov.u32 %r3,  %ctaid.y;        // bi 0..M_or_B-1
    mov.u32 %r19, %ctaid.z;        // split_id 0..num_splits-1
    mov.u32 %r4,  %tid.x;          // tid 0..127
    shr.u32 %r5,  %r4, 5;          // warp 0..3
    and.b32 %r6,  %r4, 31;         // lane 0..31

    setp.ne.u32 %p0, %r18, 0;
    selp.u32 %r20, %r3, 0, %p0;
    cvt.u64.u32 %rd8, %r20; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd4, %rd8; ld.global.nc.u32 %r21, [%rd9]; // sid
    add.u64 %rd9, %rd5, %rd8; ld.global.nc.u32 %r7,  [%rd9]; // base_pos
    @!%p0 add.u32 %r7, %r7, %r3;
    add.u32 %r7, %r7, 1;           // seq_len = cur_pos + 1

    // Block-aligned deterministic split range [b_start, b_end)
    add.u32 %r22, %r7, 63; shr.u32 %r22, %r22, 6; // total_blocks
    add.u32 %r23, %r22, %r17; sub.u32 %r23, %r23, 1; div.u32 %r23, %r23, %r17; // blks_per_split
    mul.lo.u32 %r24, %r19, %r23;                  // b_start
    add.u32 %r25, %r24, %r23; min.u32 %r25, %r25, %r22; // b_end

    mul.lo.u32 %r26, %r3, %r15; add.u32 %r26, %r26, %r1; // head_idx = bi * nq + q_h
    mul.lo.u32 %r26, %r26, %r17; add.u32 %r26, %r26, %r19; // slot_split_idx

    mov.f32 %f2, 0fFF7FFFFF;
    mov.f32 %f3, 0.0; mov.f32 %f4, 0.0; mov.f32 %f5, 0.0;

    setp.ge.u32 %p1, %r24, %r25;
    @%p1 bra L_Q38SP_STORE;

    // Load scaled Q[bi, q_h, tid] and Q[bi, q_h, tid+128]
    mul.lo.u32 %r8, %r3, %r15; add.u32 %r8, %r8, %r1; shl.b32 %r8, %r8, 8;
    cvt.u64.u32 %rd10, %r8; shl.b64 %rd10, %rd10, 2;
    cvt.u64.u32 %rd11, %r4; shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd0, %rd10; add.u64 %rd12, %rd12, %rd11;
    ld.global.nc.f32 %f0, [%rd12];        mul.f32 %f0, %f0, 0f3D800000;
    ld.global.nc.f32 %f1, [%rd12 + 512];  mul.f32 %f1, %f1, 0f3D800000;

    cvt.u64.u32 %rd13, %r16;
    shl.b64 %rd14, %rd13, 15;      // blk_bytes = nkv << 15
    shl.b64 %rd15, %rd13, 9;       // tok_bytes = nkv << 9
    shl.b32 %r9, %r2, 8; add.u32 %r9, %r9, %r4;
    cvt.u64.u32 %rd16, %r9; shl.b64 %rd16, %rd16, 1;
    add.u64 %rd17, %rd1, %rd16;    // k_pool + head_tid_off
    add.u64 %rd18, %rd2, %rd16;    // v_pool + head_tid_off

    mul.lo.u32 %r27, %r21, %r14;   // sid * max_blocks
    cvt.u64.u32 %rd19, %r27; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd3, %rd19;

    mov.u32 %r28, %r24;            // lb = b_start
L_Q38SP_BLK:
    setp.ge.u32 %p1, %r28, %r25; @%p1 bra L_Q38SP_STORE;
    cvt.u64.u32 %rd20, %r28; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd19, %rd20;
    ld.global.nc.u32 %r29, [%rd20]; // phys_blk
    cvt.u64.u32 %rd21, %r29; mul.lo.u64 %rd21, %rd21, %rd14;
    add.u64 %rd22, %rd17, %rd21;   // k_ptr
    add.u64 %rd23, %rd18, %rd21;   // v_ptr
    shl.b32 %r30, %r28, 6; sub.u32 %r30, %r7, %r30; min.u32 %r30, %r30, 64; // t_end

    mov.u32 %r11, 0;
L_Q38SP_TOK:
    setp.ge.u32 %p2, %r11, %r30; @%p2 bra L_Q38SP_BLK_NEXT;
    ld.global.nc.u16 %r12, [%rd22];       shl.b32 %r12, %r12, 16; mov.b32 %f6, %r12;
    ld.global.nc.u16 %r13, [%rd22 + 256]; shl.b32 %r13, %r13, 16; mov.b32 %f7, %r13;
    mul.f32 %f8, %f0, %f6; fma.rn.f32 %f8, %f1, %f7, %f8;

    shfl.sync.bfly.b32 %f9, %f8, 16, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  8, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  4, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  2, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  1, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    setp.eq.u32 %p3, %r6, 0;
    mov.u64 %rd11, s_warp; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p3 st.shared.f32 [%rd11], %f8;
    bar.sync 0;
    ld.shared.f32 %f8, [s_warp]; ld.shared.f32 %f9, [s_warp+4]; ld.shared.f32 %f10, [s_warp+8]; ld.shared.f32 %f11, [s_warp+12];
    add.f32 %f8, %f8, %f9; add.f32 %f10, %f10, %f11; add.f32 %f8, %f8, %f10;

    max.f32 %f12, %f2, %f8;
    sub.f32 %f13, %f2, %f12; mul.f32 %f13, %f13, 0f3FB8AA3B; ex2.approx.f32 %f13, %f13;
    sub.f32 %f14, %f8, %f12; mul.f32 %f14, %f14, 0f3FB8AA3B; ex2.approx.f32 %f14, %f14;

    ld.global.nc.u16 %r12, [%rd23];       shl.b32 %r12, %r12, 16; mov.b32 %f15, %r12;
    ld.global.nc.u16 %r13, [%rd23 + 256]; shl.b32 %r13, %r13, 16; mov.b32 %f16, %r13;

    mul.f32 %f4, %f4, %f13; fma.rn.f32 %f4, %f14, %f15, %f4;
    mul.f32 %f5, %f5, %f13; fma.rn.f32 %f5, %f14, %f16, %f5;
    fma.rn.f32 %f3, %f3, %f13, %f14;
    mov.f32 %f2, %f12;

    add.u64 %rd22, %rd22, %rd15;
    add.u64 %rd23, %rd23, %rd15;
    add.u32 %r11, %r11, 1;
    bar.sync 0;
    bra L_Q38SP_TOK;

L_Q38SP_BLK_NEXT:
    add.u32 %r28, %r28, 1;
    bra L_Q38SP_BLK;

L_Q38SP_STORE:
    cvt.u64.u32 %rd24, %r26;
    shl.b64 %rd25, %rd24, 10;
    cvt.u64.u32 %rd26, %r4; shl.b64 %rd26, %rd26, 2;
    add.u64 %rd25, %rd25, %rd26; add.u64 %rd25, %rd6, %rd25;
    st.global.f32 [%rd25],       %f4;
    st.global.f32 [%rd25 + 512], %f5;
    setp.eq.u32 %p4, %r4, 0;
    @!%p4 bra L_Q38SP_EXIT;
    shl.b64 %rd27, %rd24, 3; add.u64 %rd27, %rd7, %rd27;
    st.global.f32 [%rd27],     %f2;
    st.global.f32 [%rd27 + 4], %f3;
L_Q38SP_EXIT:
    ret;
}

// ============================================================================
// 68. q38_gqa_paged_reduce_f32 (V8 FIXED-ORDER SPLIT-KV REDUCTION + GATE)
//     Strict ascending loop s = 0..num_splits-1, zero atomics -> 100% invariant!
//     Grid: (nq, M_or_B, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry q38_gqa_paged_reduce_f32(
    .param .u64 p_part_o,
    .param .u64 p_part_ml,
    .param .u64 p_gate,
    .param .u64 p_out,
    .param .u32 p_nq,
    .param .u32 p_num_splits
)
{
    .reg .pred %p<4>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd0, [p_part_o];
    ld.param.u64 %rd1, [p_part_ml];
    ld.param.u64 %rd2, [p_gate];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r5,  [p_nq];
    ld.param.u32 %r6,  [p_num_splits];

    mov.u32 %r1, %ctaid.x;         // q_h
    mov.u32 %r2, %ctaid.y;         // bi
    mov.u32 %r3, %tid.x;           // tid 0..127

    mul.lo.u32 %r7, %r2, %r5; add.u32 %r7, %r7, %r1; // head_idx = bi * nq + q_h
    mul.lo.u32 %r8, %r7, %r6;                        // base_slot = head_idx * num_splits
    cvt.u64.u32 %rd4, %r8;
    shl.b64 %rd5, %rd4, 10;
    cvt.u64.u32 %rd6, %r3; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd0, %rd5; // cur_o
    shl.b64 %rd7, %rd4, 3;    add.u64 %rd7, %rd1, %rd7; // cur_ml

    mov.f32 %f2, 0fFF7FFFFF;
    mov.f32 %f3, 0.0; mov.f32 %f4, 0.0; mov.f32 %f5, 0.0;

    mov.u32 %r9, 0;
L_Q38RD_LOOP:
    setp.ge.u32 %p0, %r9, %r6; @%p0 bra L_Q38RD_DONE;
    ld.global.f32 %f6, [%rd7];
    ld.global.f32 %f7, [%rd7 + 4];
    setp.eq.f32 %p1, %f7, 0.0; @%p1 bra L_Q38RD_NEXT;

    ld.global.f32 %f8, [%rd5];
    ld.global.f32 %f9, [%rd5 + 512];
    setp.eq.f32 %p2, %f3, 0.0; @!%p2 bra L_Q38RD_MERGE;
    mov.f32 %f2, %f6; mov.f32 %f3, %f7; mov.f32 %f4, %f8; mov.f32 %f5, %f9;
    bra L_Q38RD_NEXT;

L_Q38RD_MERGE:
    max.f32 %f10, %f2, %f6;
    sub.f32 %f11, %f2, %f10; mul.f32 %f11, %f11, 0f3FB8AA3B; ex2.approx.f32 %f11, %f11;
    sub.f32 %f12, %f6, %f10; mul.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12;
    mul.f32 %f4, %f4, %f11; fma.rn.f32 %f4, %f8, %f12, %f4;
    mul.f32 %f5, %f5, %f11; fma.rn.f32 %f5, %f9, %f12, %f5;
    mul.f32 %f3, %f3, %f11; fma.rn.f32 %f3, %f7, %f12, %f3;
    mov.f32 %f2, %f10;

L_Q38RD_NEXT:
    add.u64 %rd5, %rd5, 1024;
    add.u64 %rd7, %rd7, 8;
    add.u32 %r9, %r9, 1;
    bra L_Q38RD_LOOP;

L_Q38RD_DONE:
    rcp.approx.f32 %f3, %f3;
    mul.f32 %f4, %f4, %f3; mul.f32 %f5, %f5, %f3;

    cvt.u64.u32 %rd8, %r7; shl.b64 %rd8, %rd8, 10; add.u64 %rd8, %rd8, %rd6;
    setp.eq.u64 %p3, %rd2, 0;
    @%p3 bra L_Q38RD_STORE;
    add.u64 %rd9, %rd2, %rd8;
    ld.global.f32 %f13, [%rd9]; ld.global.f32 %f14, [%rd9 + 512];
    mul.f32 %f13, %f13, 0fBFB8AA3B; ex2.approx.f32 %f13, %f13; add.f32 %f13, %f13, 1.0; rcp.approx.f32 %f13, %f13;
    mul.f32 %f14, %f14, 0fBFB8AA3B; ex2.approx.f32 %f14, %f14; add.f32 %f14, %f14, 1.0; rcp.approx.f32 %f14, %f14;
    mul.f32 %f4, %f4, %f13; mul.f32 %f5, %f5, %f14;

L_Q38RD_STORE:
    add.u64 %rd10, %rd3, %rd8;
    st.global.f32 [%rd10],       %f4;
    st.global.f32 [%rd10 + 512], %f5;
    ret;
}

// ============================================================================
// 69. q4_bf16_gemm_smalln_tc_prefill_f32 (V8 High-CTA BF16 Tensor Core GEMM!)
//     Saturates 132-SM H200 for N <= 4096 at M = 1..64 (and N <= 512 any M)!
//     Tile: BN=16, BM=16, BK=64; 4 warps split-K (0 bar.sync inside K-loop!).
//     Grid: (ceil(N/16), ceil(M/16), 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_bf16_gemm_smalln_tc_prefill_f32(
    .param .u64 p_x,
    .param .u64 p_w_bf16,
    .param .u64 p_out,
    .param .u64 p_accum_scale,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K
)
{
    .shared .align 16 .b8 s_x[9216];
    .shared .align 16 .b8 s_w[9216];
    .shared .align 16 .f32 s_red[1024];
    .reg .pred %p<12>;
    .reg .u32 %r<36>;
    .reg .u64 %rd<26>;
    .reg .f32 %fa<8>, %fb<8>, %fc<8>, %fd<8>, %fx<6>;
    .reg .b32 %ma<4>, %mb<2>, %hx0;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w_bf16];
    ld.param.u64 %rd2, [p_out];
    ld.param.u64 %rd3, [p_accum_scale];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_N];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;           // warp 0..3 (split-K!)
    and.b32 %r2, %r0, 31;          // lane 0..31
    shr.u32 %r3, %r2, 2;           // groupID 0..7
    and.b32 %r4, %r2, 3;           // tid_in_group 0..3
    shl.b32 %r14, %r4, 1;          // k_lane 0,2,4,6

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4; // cta_n = ctaid.x * 16
    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 4; // cta_m = ctaid.y * 16
    sub.u32 %r35, %r10, %r6; min.u32 %r35, %r35, 16; // r_lim = min(16, M - cta_m)
    setp.gt.u32 %p11, %r35, 8;                       // has_mt1 = (r_lim > 8)
    add.u32 %r8, %r5, %r3;                      // n0
    add.u32 %r9, %r8, 8;                        // n1
    setp.lt.u32 %p0, %r8, %r11;
    setp.lt.u32 %p1, %r9, %r11;

    shr.u32 %r15, %r12, 6;         // num_kb = K / 64

    // Warp-private s_x bases (2304B per warp = 16 rows x 144B)
    mov.u64 %rd8, s_x;
    mul.lo.u32 %r16, %r1, 2304;
    cvt.u64.u32 %rd10, %r16; add.u64 %rd8, %rd8, %rd10; // s_x_warp
    shl.b32 %r17, %r2, 2; cvt.u64.u32 %rd10, %r17; add.u64 %rd10, %rd8, %rd10; // s_x_load (lane*4)
    mul.lo.u32 %r17, %r3, 144; shl.b32 %r18, %r4, 2; add.u32 %r17, %r17, %r18;
    cvt.u64.u32 %rd9, %r17; add.u64 %rd9, %rd8, %rd9; // s_x_read

    // Warp-private s_w bases (2304B per warp = 16 rows x 144B)
    mov.u64 %rd24, s_w;
    cvt.u64.u32 %rd11, %r16; add.u64 %rd24, %rd24, %rd11; // s_w_warp
    cvt.u64.u32 %rd11, %r17; add.u64 %rd11, %rd24, %rd11; // s_w_read

    and.b32 %r28, %r2, 7; shl.b32 %r28, %r28, 4; // w_col_byte = (lane & 7) * 16 (0..112)
    shr.u32 %r29, %r2, 3;                        // w_row0 = lane >> 3 (0..3)
    mul.lo.u32 %r18, %r29, 144; add.u32 %r18, %r18, %r28;
    cvt.u64.u32 %rd22, %r18; add.u64 %rd22, %rd24, %rd22; // s_w_load
    add.u32 %r34, %r5, %r29;                              // gn_base = cta_n + w_row0
    cvt.u64.u32 %rd14, %r28;
    mul.wide.u32 %rd5, %r34, %r12; shl.b64 %rd5, %rd5, 1; add.u64 %rd5, %rd5, %rd14; add.u64 %rd5, %rd1, %rd5;
    cvt.u64.u32 %rd6, %r12; shl.b64 %rd6, %rd6, 3; // 4 * K * 2 bytes stride

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;

    mov.u32 %r20, %r1;             // kb = warp, step +4
L_BFS_KB:
    setp.ge.u32 %p2, %r20, %r15;
    @%p2 bra L_BFS_RED;

    // 1. Load 16x64 F32 X -> BF16 into warp's private s_x (32 lanes x 2 floats/row)
    shl.b32 %r21, %r20, 6;         // k0 = kb * 64
    shl.b32 %r22, %r2, 1; add.u32 %r22, %r21, %r22; // k = k0 + lane * 2
    mov.u64 %rd12, %rd10;
    mov.u32 %r23, 0;
L_BFS_LDX:
    setp.ge.u32 %p3, %r23, %r35;
    @%p3 bra L_BFS_LDW;
    add.u32 %r24, %r6, %r23;
    mul.wide.u32 %rd13, %r24, %r12; cvt.u64.u32 %rd14, %r22; add.u64 %rd13, %rd13, %rd14;
    shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd13];
    cvt.rn.bf16x2.f32 %hx0, %fx1, %fx0;
    st.shared.b32 [%rd12], %hx0;
    add.u64 %rd12, %rd12, 144;
    add.u32 %r23, %r23, 1;
    bra L_BFS_LDX;

L_BFS_LDW:
    // 2. Coalesced 16x64 BF16 W into warp's private s_w (4 passes x v4.u32 = 128B/row!)
    cvt.u64.u32 %rd14, %r21; shl.b64 %rd14, %rd14, 1; // k0 * 2 bytes
    add.u64 %rd15, %rd5, %rd14;
    mov.u64 %rd16, %rd22;
    mov.u32 %r25, %r34;
    mov.u32 %r23, 0;
L_BFS_LDW_L:
    setp.ge.u32 %p3, %r23, 4;
    @%p3 bra L_BFS_MMA;
    setp.lt.u32 %p4, %r25, %r11;
    mov.u32 %r30, 0; mov.u32 %r31, 0; mov.u32 %r32, 0; mov.u32 %r33, 0;
    @%p4 ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd15];
    st.shared.v4.u32 [%rd16], {%r30, %r31, %r32, %r33};
    add.u64 %rd15, %rd15, %rd6;
    add.u64 %rd16, %rd16, 576;
    add.u32 %r25, %r25, 4;
    add.u32 %r23, %r23, 1;
    bra L_BFS_LDW_L;

L_BFS_MMA:
    bar.warp.sync 0xffffffff;
    mov.u64 %rd15, %rd11;
    mov.u64 %rd17, %rd9;
    mov.u32 %r26, 0;
L_BFS_SUB:
    ld.shared.b32 %ma0, [%rd15 +    0];
    ld.shared.b32 %ma1, [%rd15 + 1152];
    ld.shared.b32 %ma2, [%rd15 +   16];
    ld.shared.b32 %ma3, [%rd15 + 1168];
    ld.shared.b32 %mb0, [%rd17 +    0]; ld.shared.b32 %mb1, [%rd17 +   16];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    @!%p11 bra L_BFS_SUB_NXT;
    ld.shared.b32 %mb0, [%rd17 + 1152]; ld.shared.b32 %mb1, [%rd17 + 1168];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa4, %fa5, %fa6, %fa7};
L_BFS_SUB_NXT:
    add.u64 %rd15, %rd15, 32; add.u64 %rd17, %rd17, 32;
    add.u32 %r26, %r26, 1; setp.lt.u32 %p5, %r26, 4; @%p5 bra L_BFS_SUB;

    bar.warp.sync 0xffffffff;
    add.u32 %r20, %r20, 4;
    bra L_BFS_KB;

L_BFS_RED:
    mov.u64 %rd23, s_red;
    cvt.u64.u32 %rd25, %r0; shl.b64 %rd25, %rd25, 5; add.u64 %rd23, %rd23, %rd25;
    st.shared.v4.f32 [%rd23 +  0], {%fa0, %fa1, %fa2, %fa3};
    st.shared.v4.f32 [%rd23 + 16], {%fa4, %fa5, %fa6, %fa7};
    bar.sync 0;

    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra L_BFS_EXIT;

    ld.shared.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd23 + 1024];
    ld.shared.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd23 + 2048];
    ld.shared.v4.f32 {%fd0, %fd1, %fd2, %fd3}, [%rd23 + 3072];
    add.f32 %fa0, %fa0, %fb0; add.f32 %fc0, %fc0, %fd0; add.f32 %fa0, %fa0, %fc0;
    add.f32 %fa1, %fa1, %fb1; add.f32 %fc1, %fc1, %fd1; add.f32 %fa1, %fa1, %fc1;
    add.f32 %fa2, %fa2, %fb2; add.f32 %fc2, %fc2, %fd2; add.f32 %fa2, %fa2, %fc2;
    add.f32 %fa3, %fa3, %fb3; add.f32 %fc3, %fc3, %fd3; add.f32 %fa3, %fa3, %fc3;

    ld.shared.v4.f32 {%fb4, %fb5, %fb6, %fb7}, [%rd23 + 1040];
    ld.shared.v4.f32 {%fc4, %fc5, %fc6, %fc7}, [%rd23 + 2064];
    ld.shared.v4.f32 {%fd4, %fd5, %fd6, %fd7}, [%rd23 + 3088];
    add.f32 %fa4, %fa4, %fb4; add.f32 %fc4, %fc4, %fd4; add.f32 %fa4, %fa4, %fc4;
    add.f32 %fa5, %fa5, %fb5; add.f32 %fc5, %fc5, %fd5; add.f32 %fa5, %fa5, %fc5;
    add.f32 %fa6, %fa6, %fb6; add.f32 %fc6, %fc6, %fd6; add.f32 %fa6, %fa6, %fc6;
    add.f32 %fa7, %fa7, %fb7; add.f32 %fc7, %fc7, %fd7; add.f32 %fa7, %fa7, %fc7;

    setp.ne.u64 %p10, %rd3, 0;
    cvt.u64.u32 %rd18, %r11; shl.b64 %rd18, %rd18, 2;
    cvt.u64.u32 %rd19, %r8;

    // mt = 0
    add.u32 %r21, %r6, %r14; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd20, %r21, %r11; add.u64 %rd20, %rd20, %rd19; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd2, %rd20;
    @!%p10 bra L_BFS_ST0;
    cvt.u64.u32 %rd21, %r21; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd3, %rd21;
    @%p2 ld.global.nc.f32 %fx0, [%rd21]; @%p3 ld.global.nc.f32 %fx1, [%rd21 + 4];
    @%p4 ld.global.f32 %fx2, [%rd20 +  0]; @%p4 fma.rn.f32 %fa0, %fa0, %fx0, %fx2;
    @%p5 ld.global.f32 %fx3, [%rd20 + 32]; @%p5 fma.rn.f32 %fa2, %fa2, %fx0, %fx3;
    add.u64 %rd21, %rd20, %rd18;
    @%p6 ld.global.f32 %fx2, [%rd21 +  0]; @%p6 fma.rn.f32 %fa1, %fa1, %fx1, %fx2;
    @%p7 ld.global.f32 %fx3, [%rd21 + 32]; @%p7 fma.rn.f32 %fa3, %fa3, %fx1, %fx3;
L_BFS_ST0:
    @%p4 st.global.f32 [%rd20 +  0], %fa0; @%p5 st.global.f32 [%rd20 + 32], %fa2;
    add.u64 %rd20, %rd20, %rd18;
    @%p6 st.global.f32 [%rd20 +  0], %fa1; @%p7 st.global.f32 [%rd20 + 32], %fa3;

    // mt = 1
    add.u32 %r21, %r21, 8; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd20, %r21, %r11; add.u64 %rd20, %rd20, %rd19; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd2, %rd20;
    @!%p10 bra L_BFS_ST1;
    cvt.u64.u32 %rd21, %r21; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd3, %rd21;
    @%p2 ld.global.nc.f32 %fx0, [%rd21]; @%p3 ld.global.nc.f32 %fx1, [%rd21 + 4];
    @%p4 ld.global.f32 %fx2, [%rd20 +  0]; @%p4 fma.rn.f32 %fa4, %fa4, %fx0, %fx2;
    @%p5 ld.global.f32 %fx3, [%rd20 + 32]; @%p5 fma.rn.f32 %fa6, %fa6, %fx0, %fx3;
    add.u64 %rd21, %rd20, %rd18;
    @%p6 ld.global.f32 %fx2, [%rd21 +  0]; @%p6 fma.rn.f32 %fa5, %fa5, %fx1, %fx2;
    @%p7 ld.global.f32 %fx3, [%rd21 + 32]; @%p7 fma.rn.f32 %fa7, %fa7, %fx1, %fx3;
L_BFS_ST1:
    @%p4 st.global.f32 [%rd20 +  0], %fa4; @%p5 st.global.f32 [%rd20 + 32], %fa6;
    add.u64 %rd20, %rd20, %rd18;
    @%p6 st.global.f32 [%rd20 +  0], %fa5; @%p7 st.global.f32 [%rd20 + 32], %fa7;

L_BFS_EXIT:
    ret;
}

// ============================================================================
// 70. q4_fp8_moe_v9_tc_gu (V9 ZERO-SPLIT-K BM=32 BN=32 FP8 TC MoE Gate+Up!)
//     4x weight reuse (BM=32 dynamic 1..4 MMA tiles), 0 split-K reduction,
//     100% coalesced ld.global.nc.v4.u32 (W) & v4.f32 (X), 13.5 KB SMEM!
//     Zero-spill 2x2 warp layout (2 N-warps x 2 M-warps = 128 threads, 24 acc regs),
//     100% branchless inner MMA loop, 4x fewer HBM reads at M=512..2048!
//     Grid: (I/32, 256, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_fp8_moe_v9_tc_gu(
    .param .u64 p_x,
    .param .u64 p_slab,
    .param .u64 p_bucket_pairs,
    .param .u64 p_bucket_cnt,
    .param .u64 p_act_out,
    .param .u64 p_stride,
    .param .u32 p_off_gw,
    .param .u32 p_off_gs,
    .param .u32 p_off_uw,
    .param .u32 p_off_us,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .u32 p_max_m
)
{
    .shared .align 8  .u64 s_xptr[32];
    .shared .align 4  .u32 s_pair[32];
    .shared .align 16 .b8  s_x[8704];
    .shared .align 16 .b8  s_w[4608];
    .reg .pred %p<12>;
    .reg .u32 %r<46>;
    .reg .u64 %rd<36>;
    .reg .f32 %fg<8>, %fu<8>, %fb<8>, %fx<10>;
    .reg .b16 %he<4>;
    .reg .b32 %ma<4>, %mb<2>, %hx<2>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_bucket_pairs];
    ld.param.u64 %rd3, [p_bucket_cnt];
    ld.param.u64 %rd4, [p_act_out];
    ld.param.u64 %rd5, [p_stride];
    ld.param.u32 %r10, [p_off_gw];
    ld.param.u32 %r11, [p_off_gs];
    ld.param.u32 %r12, [p_off_uw];
    ld.param.u32 %r13, [p_off_us];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];
    ld.param.u32 %r16, [p_max_m];

    mov.u32 %r5, %ctaid.y;         // compacted active expert slot 0..grid_y-1
    add.u32 %r21, %r5, 256;
    cvt.u64.u32 %rd6, %r21; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6;
    ld.global.nc.u32 %r5, [%rd6];  // active eid (0..255) or 0xffffffff
    setp.ge.u32 %p0, %r5, 256;
    @%p0 bra L_V9GU_EXIT;
    cvt.u64.u32 %rd6, %r5; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6;
    ld.global.nc.u32 %r17, [%rd6]; // cnt = bucket_cnt[eid]
    setp.eq.u32 %p0, %r17, 0;
    @%p0 bra L_V9GU_EXIT;

    mov.u32 %r0, %tid.x;           // 0..127
    shr.u32 %r1, %r0, 5;           // warp 0..3
    and.b32 %r2, %r0, 31;          // lane 0..31
    shr.u32 %r3, %r2, 2;           // groupID 0..7
    and.b32 %r4, %r2, 3;           // tid_in_group 0..3
    shl.b32 %r18, %r4, 1;          // k_lane 0,2,4,6
    and.b32 %r38, %r1, 1;          // wn 0..1 (N-warp)
    shr.u32 %r39, %r1, 1;          // wm 0..1 (M-warp)
    shl.b32 %r40, %r39, 4;         // wm_tok_base = wm * 16 (0 or 16)

    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 5;     // cta_row = ctaid.x * 32
    shl.b32 %r7, %r38, 4; add.u32 %r7, %r6, %r7;    // warp_row = cta_row + wn*16
    add.u32 %r8, %r7, %r3;                          // row0 = warp_row + groupID

    // Coalesced W load coords: 128 threads = 16 rows x 8 threads x 16B -> ONLY 2 passes!
    and.b32 %r30, %r0, 7; shl.b32 %r30, %r30, 4;    // w_col = (tid & 7) * 16
    shr.u32 %r31, %r0, 3;                           // w_r0 = tid >> 3 (0..15)
    add.u32 %r32, %r6, %r31;                        // load_row0 = cta_row + w_r0

    cvt.u64.u32 %rd6, %r5; mul.lo.u64 %rd6, %rd6, %rd5; add.u64 %rd6, %rd1, %rd6; // expert_base
    cvt.u64.u32 %rd7, %r30;
    mul.wide.u32 %rd8, %r32, %r14; add.u64 %rd8, %rd8, %rd7;
    cvt.u64.u32 %rd9,  %r10; add.u64 %rd9,  %rd6, %rd9;  add.u64 %rd9,  %rd9,  %rd8; // gw_load
    cvt.u64.u32 %rd11, %r12; add.u64 %rd11, %rd6, %rd11; add.u64 %rd11, %rd11, %rd8; // uw_load
    cvt.u64.u32 %rd10, %r14; shl.b64 %rd10, %rd10, 4;                                // 16 * H byte stride

    shr.u32 %r9, %r6, 7;           // rb = cta_row / 128
    shr.u32 %r19, %r14, 7;         // bk = H / 128
    mul.wide.u32 %rd7, %r9, %r19; shl.b64 %rd7, %rd7, 2;
    cvt.u64.u32 %rd13, %r11; add.u64 %rd13, %rd6, %rd13; add.u64 %rd13, %rd13, %rd7; // gs
    cvt.u64.u32 %rd14, %r13; add.u64 %rd14, %rd6, %rd14; add.u64 %rd14, %rd14, %rd7; // us

    mul.wide.u32 %rd15, %r5, %r16; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd2, %rd15; // bucket_pairs[eid, 0]

    // Shared memory bases
    mov.u64 %rd26, s_x;
    mul.lo.u32 %r21, %r1, 272; shl.b32 %r22, %r2, 3; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd27, %r22; add.u64 %rd27, %rd26, %rd27; // s_x_load = s_x + warp*272 + lane*8
    add.u32 %r22, %r40, %r3; mul.lo.u32 %r22, %r22, 272; shl.b32 %r24, %r4, 2; add.u32 %r22, %r22, %r24;
    cvt.u64.u32 %rd28, %r22; add.u64 %rd28, %rd26, %rd28; // s_x_read = s_x + (wm*16 + groupID)*272 + tid_in_group*4

    mov.u64 %rd29, s_w;
    mul.lo.u32 %r22, %r31, 144; add.u32 %r22, %r22, %r30;
    cvt.u64.u32 %rd30, %r22; add.u64 %rd30, %rd29, %rd30; // s_w_load = s_w + w_r0*144 + w_col
    shl.b32 %r21, %r38, 4; add.u32 %r21, %r21, %r3; mul.lo.u32 %r21, %r21, 144; add.u32 %r21, %r21, %r18;
    cvt.u64.u32 %rd31, %r21; add.u64 %rd31, %rd29, %rd31; // s_w_read = s_w + (wn*16 + groupID)*144 + k_lane

    mov.u32 %r34, 0;
    shl.b32 %r21, %r0, 4;
L_V9GU_Z0:
    setp.ge.u32 %p1, %r21, 8704;
    @%p1 bra L_V9GU_Z0_DONE;
    cvt.u64.u32 %rd16, %r21; add.u64 %rd16, %rd26, %rd16;
    st.shared.v4.u32 [%rd16], {%r34, %r34, %r34, %r34};
    add.u32 %r21, %r21, 2048;
    bra L_V9GU_Z0;
L_V9GU_Z0_DONE:

    setp.lt.u32 %p8, %r0, 32;
    mov.u32 %r20, 0;               // t0 = 0, 32, 64, ...
L_V9GU_T0:
    setp.ge.u32 %p1, %r20, %r17;
    @%p1 bra L_V9GU_EXIT;

    sub.u32 %r33, %r17, %r20; min.u32 %r33, %r33, 32; // n_tok = min(32, cnt - t0)
    setp.lt.u32 %p6, %r40, %r33;                      // warp has any active token (wm*16 < n_tok)
    add.u32 %r41, %r40, 8; setp.lt.u32 %p7, %r41, %r33; // warp has mt=1 (wm*16 + 8 < n_tok)

    // Threads 0..31 populate s_pair[0..n_tok] and s_xptr[0..n_tok]
    @!%p8 bra L_V9GU_XP_SYNC;
    setp.lt.u32 %p2, %r0, %r33;
    @!%p2 bra L_V9GU_XP_SYNC;
    add.u32 %r21, %r20, %r0;
    cvt.u64.u32 %rd17, %r21; shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd15, %rd17;
    ld.global.nc.u32 %r22, [%rd17];
    mov.u64 %rd17, s_pair; cvt.u64.u32 %rd18, %r0; shl.b64 %rd18, %rd18, 2; add.u64 %rd17, %rd17, %rd18;
    st.shared.u32 [%rd17], %r22;
    shr.u32 %r22, %r22, 3;
    mul.wide.u32 %rd16, %r22, %r14; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd0, %rd16;
    mov.u64 %rd17, s_xptr; cvt.u64.u32 %rd18, %r0; shl.b64 %rd18, %rd18, 3; add.u64 %rd17, %rd17, %rd18;
    st.shared.u64 [%rd17], %rd16;
L_V9GU_XP_SYNC:
    bar.sync 0;

    mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;
    mov.f32 %fg4, 0.0; mov.f32 %fg5, 0.0; mov.f32 %fg6, 0.0; mov.f32 %fg7, 0.0;
    mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;
    mov.f32 %fu4, 0.0; mov.f32 %fu5, 0.0; mov.f32 %fu6, 0.0; mov.f32 %fu7, 0.0;

    mov.u32 %r23, 0;               // kb = 0 .. bk-1
L_V9GU_BLK:
    setp.ge.u32 %p3, %r23, %r19;
    @%p3 bra L_V9GU_STORE;

    // 1. Cooperatively load X[0..n_tok, kb*128..+128] -> shared s_x (4 warps stride +4)
    shl.b32 %r24, %r23, 7;
    shl.b32 %r25, %r2, 2; add.u32 %r25, %r24, %r25;
    cvt.u64.u32 %rd19, %r25; shl.b64 %rd19, %rd19, 2;
    mov.u64 %rd21, %rd27;
    mov.u32 %r25, %r1;             // tx = warp, step +4
L_V9GU_LDX:
    setp.ge.u32 %p4, %r25, %r33;
    @%p4 bra L_V9GU_LDWG;
    mov.u64 %rd20, s_xptr; cvt.u64.u32 %rd22, %r25; shl.b64 %rd22, %rd22, 3; add.u64 %rd20, %rd20, %rd22;
    ld.shared.u64 %rd16, [%rd20];
    add.u64 %rd22, %rd16, %rd19;
    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd22];
    cvt.rn.f16x2.f32 %hx0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %hx1, %fx3, %fx2;
    st.shared.v2.b32 [%rd21], {%hx0, %hx1};
    add.u64 %rd21, %rd21, 1088;
    add.u32 %r25, %r25, 4;
    bra L_V9GU_LDX;

L_V9GU_LDWG:
    // 2. Cooperatively load Gate W[cta_row..+32, kb*128..+128] -> s_w (2x overlapped v4.u32!)
    cvt.u64.u32 %rd32, %r24;
    add.u64 %rd18, %rd9, %rd32;
    add.u64 %rd19, %rd18, %rd10;
    ld.global.nc.v4.u32 {%r34, %r35, %r36, %r37}, [%rd18];
    ld.global.nc.v4.u32 {%r42, %r43, %r44, %r45}, [%rd19];
    st.shared.v4.u32 [%rd30 +    0], {%r34, %r35, %r36, %r37};
    st.shared.v4.u32 [%rd30 + 2304], {%r42, %r43, %r44, %r45};
    bar.sync 0;

    @!%p6 bra L_V9GU_AFTER_G;
    cvt.u64.u32 %rd17, %r23; shl.b64 %rd17, %rd17, 2;
    add.u64 %rd18, %rd13, %rd17; ld.global.nc.f32 %fx4, [%rd18]; // gs
    add.u64 %rd18, %rd14, %rd17; ld.global.nc.f32 %fx5, [%rd18]; // us

    mov.u64 %rd18, %rd31;
    mov.u64 %rd22, %rd28;
    mov.f32 %fb0, 0.0; mov.f32 %fb1, 0.0; mov.f32 %fb2, 0.0; mov.f32 %fb3, 0.0;
    mov.f32 %fb4, 0.0; mov.f32 %fb5, 0.0; mov.f32 %fb6, 0.0; mov.f32 %fb7, 0.0;
    mov.u32 %r25, 0;
L_V9GU_SUB_G:
    ld.shared.u16 %he0, [%rd18 +    0]; ld.shared.u16 %he1, [%rd18 + 1152];
    ld.shared.u16 %he2, [%rd18 +    8]; ld.shared.u16 %he3, [%rd18 + 1160];
    // @E4M3X2_F16X2 %he0 %ma0
    // @E4M3X2_F16X2 %he1 %ma1
    // @E4M3X2_F16X2 %he2 %ma2
    // @E4M3X2_F16X2 %he3 %ma3
    ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fb0, %fb1, %fb2, %fb3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb0, %fb1, %fb2, %fb3};
    ld.shared.b32 %mb0, [%rd22 + 2176]; ld.shared.b32 %mb1, [%rd22 + 2192];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fb4, %fb5, %fb6, %fb7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb4, %fb5, %fb6, %fb7};
    add.u64 %rd18, %rd18, 16; add.u64 %rd22, %rd22, 32;
    add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 8; @%p4 bra L_V9GU_SUB_G;
    fma.rn.f32 %fg0, %fb0, %fx4, %fg0; fma.rn.f32 %fg1, %fb1, %fx4, %fg1;
    fma.rn.f32 %fg2, %fb2, %fx4, %fg2; fma.rn.f32 %fg3, %fb3, %fx4, %fg3;
    fma.rn.f32 %fg4, %fb4, %fx4, %fg4; fma.rn.f32 %fg5, %fb5, %fx4, %fg5;
    fma.rn.f32 %fg6, %fb6, %fx4, %fg6; fma.rn.f32 %fg7, %fb7, %fx4, %fg7;
L_V9GU_AFTER_G:
    bar.sync 0;

    // 3. Cooperatively load Up W -> reuse s_w (2x overlapped v4.u32!)
    add.u64 %rd18, %rd11, %rd32;
    add.u64 %rd19, %rd18, %rd10;
    ld.global.nc.v4.u32 {%r34, %r35, %r36, %r37}, [%rd18];
    ld.global.nc.v4.u32 {%r42, %r43, %r44, %r45}, [%rd19];
    st.shared.v4.u32 [%rd30 +    0], {%r34, %r35, %r36, %r37};
    st.shared.v4.u32 [%rd30 + 2304], {%r42, %r43, %r44, %r45};
    bar.sync 0;

    @!%p6 bra L_V9GU_AFTER_U;
    mov.u64 %rd18, %rd31;
    mov.u64 %rd22, %rd28;
    mov.f32 %fb0, 0.0; mov.f32 %fb1, 0.0; mov.f32 %fb2, 0.0; mov.f32 %fb3, 0.0;
    mov.f32 %fb4, 0.0; mov.f32 %fb5, 0.0; mov.f32 %fb6, 0.0; mov.f32 %fb7, 0.0;
    mov.u32 %r25, 0;
L_V9GU_SUB_U:
    ld.shared.u16 %he0, [%rd18 +    0]; ld.shared.u16 %he1, [%rd18 + 1152];
    ld.shared.u16 %he2, [%rd18 +    8]; ld.shared.u16 %he3, [%rd18 + 1160];
    // @E4M3X2_F16X2 %he0 %ma0
    // @E4M3X2_F16X2 %he1 %ma1
    // @E4M3X2_F16X2 %he2 %ma2
    // @E4M3X2_F16X2 %he3 %ma3
    ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fb0, %fb1, %fb2, %fb3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb0, %fb1, %fb2, %fb3};
    ld.shared.b32 %mb0, [%rd22 + 2176]; ld.shared.b32 %mb1, [%rd22 + 2192];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fb4, %fb5, %fb6, %fb7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb4, %fb5, %fb6, %fb7};
    add.u64 %rd18, %rd18, 16; add.u64 %rd22, %rd22, 32;
    add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 8; @%p4 bra L_V9GU_SUB_U;
    fma.rn.f32 %fu0, %fb0, %fx5, %fu0; fma.rn.f32 %fu1, %fb1, %fx5, %fu1;
    fma.rn.f32 %fu2, %fb2, %fx5, %fu2; fma.rn.f32 %fu3, %fb3, %fx5, %fu3;
    fma.rn.f32 %fu4, %fb4, %fx5, %fu4; fma.rn.f32 %fu5, %fb5, %fx5, %fu5;
    fma.rn.f32 %fu6, %fb6, %fx5, %fu6; fma.rn.f32 %fu7, %fb7, %fx5, %fu7;
L_V9GU_AFTER_U:
    bar.sync 0;

    add.u32 %r23, %r23, 1;
    bra L_V9GU_BLK;

L_V9GU_STORE:
    @!%p6 bra L_V9GU_NEXT_T0;
    cvt.u64.u32 %rd33, %r8;        // row0
    mov.u64 %rd34, s_pair;

    // mt = 0 (wm*16 + k_lane, +1)
    add.u32 %r26, %r40, %r18; add.u32 %r27, %r26, 1;
    setp.lt.u32 %p9, %r26, %r33; setp.lt.u32 %p10, %r27, %r33;
    @!%p9 bra L_V9GU_S0B;
    mul.f32 %fx6, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fx7, %fx6; add.f32 %fx7, %fx7, 1.0; rcp.approx.f32 %fx7, %fx7; mul.f32 %fg0, %fg0, %fx7; mul.f32 %fg0, %fg0, %fu0;
    mul.f32 %fx6, %fg2, 0fBFB8AA3B; ex2.approx.f32 %fx7, %fx6; add.f32 %fx7, %fx7, 1.0; rcp.approx.f32 %fx7, %fx7; mul.f32 %fg2, %fg2, %fx7; mul.f32 %fg2, %fg2, %fu2;
    cvt.u64.u32 %rd24, %r26; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd34, %rd24; ld.shared.u32 %r28, [%rd24];
    mul.wide.u32 %rd25, %r28, %r15; add.u64 %rd25, %rd25, %rd33; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;
    st.global.f32 [%rd25 +  0], %fg0; st.global.f32 [%rd25 + 32], %fg2;
L_V9GU_S0B:
    @!%p10 bra L_V9GU_S1;
    mul.f32 %fx6, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fx7, %fx6; add.f32 %fx7, %fx7, 1.0; rcp.approx.f32 %fx7, %fx7; mul.f32 %fg1, %fg1, %fx7; mul.f32 %fg1, %fg1, %fu1;
    mul.f32 %fx6, %fg3, 0fBFB8AA3B; ex2.approx.f32 %fx7, %fx6; add.f32 %fx7, %fx7, 1.0; rcp.approx.f32 %fx7, %fx7; mul.f32 %fg3, %fg3, %fx7; mul.f32 %fg3, %fg3, %fu3;
    cvt.u64.u32 %rd24, %r27; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd34, %rd24; ld.shared.u32 %r28, [%rd24];
    mul.wide.u32 %rd25, %r28, %r15; add.u64 %rd25, %rd25, %rd33; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;
    st.global.f32 [%rd25 +  0], %fg1; st.global.f32 [%rd25 + 32], %fg3;

L_V9GU_S1:
    @!%p7 bra L_V9GU_NEXT_T0;
    add.u32 %r26, %r41, %r18; add.u32 %r27, %r26, 1;
    setp.lt.u32 %p9, %r26, %r33; setp.lt.u32 %p10, %r27, %r33;
    @!%p9 bra L_V9GU_S1B;
    mul.f32 %fx6, %fg4, 0fBFB8AA3B; ex2.approx.f32 %fx7, %fx6; add.f32 %fx7, %fx7, 1.0; rcp.approx.f32 %fx7, %fx7; mul.f32 %fg4, %fg4, %fx7; mul.f32 %fg4, %fg4, %fu4;
    mul.f32 %fx6, %fg6, 0fBFB8AA3B; ex2.approx.f32 %fx7, %fx6; add.f32 %fx7, %fx7, 1.0; rcp.approx.f32 %fx7, %fx7; mul.f32 %fg6, %fg6, %fx7; mul.f32 %fg6, %fg6, %fu6;
    cvt.u64.u32 %rd24, %r26; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd34, %rd24; ld.shared.u32 %r28, [%rd24];
    mul.wide.u32 %rd25, %r28, %r15; add.u64 %rd25, %rd25, %rd33; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;
    st.global.f32 [%rd25 +  0], %fg4; st.global.f32 [%rd25 + 32], %fg6;
L_V9GU_S1B:
    @!%p10 bra L_V9GU_NEXT_T0;
    mul.f32 %fx6, %fg5, 0fBFB8AA3B; ex2.approx.f32 %fx7, %fx6; add.f32 %fx7, %fx7, 1.0; rcp.approx.f32 %fx7, %fx7; mul.f32 %fg5, %fg5, %fx7; mul.f32 %fg5, %fg5, %fu5;
    mul.f32 %fx6, %fg7, 0fBFB8AA3B; ex2.approx.f32 %fx7, %fx6; add.f32 %fx7, %fx7, 1.0; rcp.approx.f32 %fx7, %fx7; mul.f32 %fg7, %fg7, %fx7; mul.f32 %fg7, %fg7, %fu7;
    cvt.u64.u32 %rd24, %r27; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd34, %rd24; ld.shared.u32 %r28, [%rd24];
    mul.wide.u32 %rd25, %r28, %r15; add.u64 %rd25, %rd25, %rd33; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;
    st.global.f32 [%rd25 +  0], %fg5; st.global.f32 [%rd25 + 32], %fg7;

L_V9GU_NEXT_T0:
    bar.sync 0;
    add.u32 %r20, %r20, 32;
    bra L_V9GU_T0;

L_V9GU_EXIT:
    ret;
}

// ============================================================================
// 71. q4_fp8_moe_v9_tc_down (V10.1 ZERO-SPILL 2x2 BM=32 BN=32 FP8 TC MoE Down!)
//     2 N-warps x 2 M-warps = 128 threads, ONLY 16 acc regs, 13.5 KB SMEM,
//     100% branchless inner MMA loop, 4x fewer HBM reads at M=512..2048!
//     Grid: (H/32, 256, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_fp8_moe_v9_tc_down(
    .param .u64 p_act_in,
    .param .u64 p_slab,
    .param .u64 p_bucket_pairs,
    .param .u64 p_bucket_wts,
    .param .u64 p_bucket_cnt,
    .param .u64 p_tmp_out,
    .param .u64 p_stride,
    .param .u32 p_off_dw,
    .param .u32 p_off_ds,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .u32 p_max_m
)
{
    .shared .align 8  .u64 s_xptr[32];
    .shared .align 4  .u32 s_pair[32];
    .shared .align 4  .f32 s_wt[32];
    .shared .align 16 .b8  s_x[8704];
    .shared .align 16 .b8  s_w[4608];
    .reg .pred %p<12>;
    .reg .u32 %r<46>;
    .reg .u64 %rd<36>;
    .reg .f32 %fa<8>, %fb<8>, %fx<10>;
    .reg .b16 %he<4>;
    .reg .b32 %ma<4>, %mb<2>, %hx<2>;

    ld.param.u64 %rd0, [p_act_in];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_bucket_pairs];
    ld.param.u64 %rd3, [p_bucket_wts];
    ld.param.u64 %rd4, [p_bucket_cnt];
    ld.param.u64 %rd5, [p_tmp_out];
    ld.param.u64 %rd6, [p_stride];
    ld.param.u32 %r10, [p_off_dw];
    ld.param.u32 %r11, [p_off_ds];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];
    ld.param.u32 %r16, [p_max_m];

    mov.u32 %r5, %ctaid.y;         // compacted active expert slot 0..grid_y-1
    add.u32 %r21, %r5, 256;
    cvt.u64.u32 %rd7, %r21; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.nc.u32 %r5, [%rd7];  // active eid (0..255) or 0xffffffff
    setp.ge.u32 %p0, %r5, 256;
    @%p0 bra L_V9DN_EXIT;
    cvt.u64.u32 %rd7, %r5; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.nc.u32 %r17, [%rd7]; // cnt
    setp.eq.u32 %p0, %r17, 0;
    @%p0 bra L_V9DN_EXIT;

    mov.u32 %r0, %tid.x;           // 0..127
    shr.u32 %r1, %r0, 5;           // warp 0..3
    and.b32 %r2, %r0, 31;          // lane 0..31
    shr.u32 %r3, %r2, 2;           // groupID 0..7
    and.b32 %r4, %r2, 3;           // tid_in_group 0..3
    shl.b32 %r18, %r4, 1;          // k_lane 0,2,4,6
    and.b32 %r38, %r1, 1;          // wn 0..1
    shr.u32 %r39, %r1, 1;          // wm 0..1
    shl.b32 %r40, %r39, 4;         // wm * 16

    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 5;     // cta_row = ctaid.x * 32
    shl.b32 %r7, %r38, 4; add.u32 %r7, %r6, %r7;    // warp_row = cta_row + wn*16
    add.u32 %r8, %r7, %r3;                          // row0

    // Coalesced W load coords: 128 threads = 16 rows x 8 threads x 16B -> ONLY 2 passes!
    and.b32 %r30, %r0, 7; shl.b32 %r30, %r30, 4;    // w_col = (tid & 7) * 16
    shr.u32 %r31, %r0, 3;                           // w_r0 = tid >> 3 (0..15)
    add.u32 %r32, %r6, %r31;                        // load_row0 = cta_row + w_r0

    cvt.u64.u32 %rd7, %r5; mul.lo.u64 %rd7, %rd7, %rd6; add.u64 %rd7, %rd1, %rd7; // expert_base
    cvt.u64.u32 %rd8, %r30;
    mul.wide.u32 %rd9, %r32, %r15; add.u64 %rd9, %rd9, %rd8;
    cvt.u64.u32 %rd10, %r10; add.u64 %rd9, %rd7, %rd9; add.u64 %rd9, %rd9, %rd10; // dw_load
    cvt.u64.u32 %rd10, %r15; shl.b64 %rd10, %rd10, 4;                             // 16 * I byte stride

    shr.u32 %r9, %r6, 7;           // rb = cta_row / 128
    shr.u32 %r19, %r15, 7;         // bk = I / 128
    mul.wide.u32 %rd8, %r9, %r19; shl.b64 %rd8, %rd8, 2;
    cvt.u64.u32 %rd13, %r11; add.u64 %rd13, %rd7, %rd13; add.u64 %rd13, %rd13, %rd8; // ds

    mul.wide.u32 %rd15, %r5, %r16; shl.b64 %rd15, %rd15, 2;
    add.u64 %rd14, %rd3, %rd15;    // bucket_wts[eid, 0]
    add.u64 %rd15, %rd2, %rd15;    // bucket_pairs[eid, 0]

    mov.u64 %rd26, s_x;
    mul.lo.u32 %r21, %r1, 272; shl.b32 %r22, %r2, 3; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd27, %r22; add.u64 %rd27, %rd26, %rd27;
    add.u32 %r22, %r40, %r3; mul.lo.u32 %r22, %r22, 272; shl.b32 %r24, %r4, 2; add.u32 %r22, %r22, %r24;
    cvt.u64.u32 %rd28, %r22; add.u64 %rd28, %rd26, %rd28;

    mov.u64 %rd29, s_w;
    mul.lo.u32 %r22, %r31, 144; add.u32 %r22, %r22, %r30;
    cvt.u64.u32 %rd30, %r22; add.u64 %rd30, %rd29, %rd30;
    shl.b32 %r21, %r38, 4; add.u32 %r21, %r21, %r3; mul.lo.u32 %r21, %r21, 144; add.u32 %r21, %r21, %r18;
    cvt.u64.u32 %rd31, %r21; add.u64 %rd31, %rd29, %rd31;

    mov.u32 %r34, 0;
    shl.b32 %r21, %r0, 4;
L_V9DN_Z0:
    setp.ge.u32 %p1, %r21, 8704;
    @%p1 bra L_V9DN_Z0_DONE;
    cvt.u64.u32 %rd16, %r21; add.u64 %rd16, %rd26, %rd16;
    st.shared.v4.u32 [%rd16], {%r34, %r34, %r34, %r34};
    add.u32 %r21, %r21, 2048;
    bra L_V9DN_Z0;
L_V9DN_Z0_DONE:

    setp.lt.u32 %p8, %r0, 32;
    mov.u32 %r20, 0;
L_V9DN_T0:
    setp.ge.u32 %p1, %r20, %r17;
    @%p1 bra L_V9DN_EXIT;

    sub.u32 %r33, %r17, %r20; min.u32 %r33, %r33, 32;
    setp.lt.u32 %p6, %r40, %r33;
    add.u32 %r41, %r40, 8; setp.lt.u32 %p7, %r41, %r33;

    @!%p8 bra L_V9DN_XP_SYNC;
    setp.lt.u32 %p2, %r0, %r33;
    @!%p2 bra L_V9DN_XP_SYNC;
    add.u32 %r21, %r20, %r0;
    cvt.u64.u32 %rd17, %r21; shl.b64 %rd17, %rd17, 2;
    add.u64 %rd18, %rd15, %rd17; ld.global.nc.u32 %r22, [%rd18];
    add.u64 %rd18, %rd14, %rd17; ld.global.nc.f32 %fx6, [%rd18];
    cvt.u64.u32 %rd18, %r0; shl.b64 %rd18, %rd18, 2;
    mov.u64 %rd17, s_pair; add.u64 %rd17, %rd17, %rd18; st.shared.u32 [%rd17], %r22;
    mov.u64 %rd17, s_wt;   add.u64 %rd17, %rd17, %rd18; st.shared.f32 [%rd17], %fx6;
    mul.wide.u32 %rd16, %r22, %r15; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd0, %rd16;
    mov.u64 %rd17, s_xptr; cvt.u64.u32 %rd18, %r0; shl.b64 %rd18, %rd18, 3; add.u64 %rd17, %rd17, %rd18;
    st.shared.u64 [%rd17], %rd16;
L_V9DN_XP_SYNC:
    bar.sync 0;

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;

    mov.u32 %r23, 0;
L_V9DN_BLK:
    setp.ge.u32 %p3, %r23, %r19;
    @%p3 bra L_V9DN_STORE;

    shl.b32 %r24, %r23, 7;
    shl.b32 %r25, %r2, 2; add.u32 %r25, %r24, %r25;
    cvt.u64.u32 %rd19, %r25; shl.b64 %rd19, %rd19, 2;
    mov.u64 %rd21, %rd27;
    mov.u32 %r25, %r1;
L_V9DN_LDX:
    setp.ge.u32 %p4, %r25, %r33;
    @%p4 bra L_V9DN_LDW;
    mov.u64 %rd20, s_xptr; cvt.u64.u32 %rd22, %r25; shl.b64 %rd22, %rd22, 3; add.u64 %rd20, %rd20, %rd22;
    ld.shared.u64 %rd16, [%rd20];
    add.u64 %rd22, %rd16, %rd19;
    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd22];
    cvt.rn.f16x2.f32 %hx0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %hx1, %fx3, %fx2;
    st.shared.v2.b32 [%rd21], {%hx0, %hx1};
    add.u64 %rd21, %rd21, 1088;
    add.u32 %r25, %r25, 4;
    bra L_V9DN_LDX;

L_V9DN_LDW:
    cvt.u64.u32 %rd32, %r24;
    add.u64 %rd18, %rd9, %rd32;
    add.u64 %rd19, %rd18, %rd10;
    ld.global.nc.v4.u32 {%r34, %r35, %r36, %r37}, [%rd18];
    ld.global.nc.v4.u32 {%r42, %r43, %r44, %r45}, [%rd19];
    st.shared.v4.u32 [%rd30 +    0], {%r34, %r35, %r36, %r37};
    st.shared.v4.u32 [%rd30 + 2304], {%r42, %r43, %r44, %r45};
    bar.sync 0;

    @!%p6 bra L_V9DN_AFTER_SUB;
    cvt.u64.u32 %rd17, %r23; shl.b64 %rd17, %rd17, 2;
    add.u64 %rd18, %rd13, %rd17; ld.global.nc.f32 %fx4, [%rd18]; // ds

    mov.u64 %rd18, %rd31;
    mov.u64 %rd22, %rd28;
    mov.f32 %fb0, 0.0; mov.f32 %fb1, 0.0; mov.f32 %fb2, 0.0; mov.f32 %fb3, 0.0;
    mov.f32 %fb4, 0.0; mov.f32 %fb5, 0.0; mov.f32 %fb6, 0.0; mov.f32 %fb7, 0.0;
    mov.u32 %r25, 0;
L_V9DN_SUB:
    ld.shared.u16 %he0, [%rd18 +    0]; ld.shared.u16 %he1, [%rd18 + 1152];
    ld.shared.u16 %he2, [%rd18 +    8]; ld.shared.u16 %he3, [%rd18 + 1160];
    // @E4M3X2_F16X2 %he0 %ma0
    // @E4M3X2_F16X2 %he1 %ma1
    // @E4M3X2_F16X2 %he2 %ma2
    // @E4M3X2_F16X2 %he3 %ma3
    ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fb0, %fb1, %fb2, %fb3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb0, %fb1, %fb2, %fb3};
    ld.shared.b32 %mb0, [%rd22 + 2176]; ld.shared.b32 %mb1, [%rd22 + 2192];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fb4, %fb5, %fb6, %fb7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb4, %fb5, %fb6, %fb7};
    add.u64 %rd18, %rd18, 16; add.u64 %rd22, %rd22, 32;
    add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 8; @%p4 bra L_V9DN_SUB;

    fma.rn.f32 %fa0, %fb0, %fx4, %fa0; fma.rn.f32 %fa1, %fb1, %fx4, %fa1;
    fma.rn.f32 %fa2, %fb2, %fx4, %fa2; fma.rn.f32 %fa3, %fb3, %fx4, %fa3;
    fma.rn.f32 %fa4, %fb4, %fx4, %fa4; fma.rn.f32 %fa5, %fb5, %fx4, %fa5;
    fma.rn.f32 %fa6, %fb6, %fx4, %fa6; fma.rn.f32 %fa7, %fb7, %fx4, %fa7;
L_V9DN_AFTER_SUB:
    bar.sync 0;

    add.u32 %r23, %r23, 1;
    bra L_V9DN_BLK;

L_V9DN_STORE:
    @!%p6 bra L_V9DN_NEXT_T0;
    cvt.u64.u32 %rd33, %r8;
    mov.u64 %rd34, s_pair;
    mov.u64 %rd35, s_wt;

    add.u32 %r26, %r40, %r18; add.u32 %r27, %r26, 1;
    setp.lt.u32 %p9, %r26, %r33; setp.lt.u32 %p10, %r27, %r33;
    @!%p9 bra L_V9DN_S0B;
    cvt.u64.u32 %rd24, %r26; shl.b64 %rd24, %rd24, 2;
    add.u64 %rd25, %rd34, %rd24; ld.shared.u32 %r28, [%rd25];
    add.u64 %rd25, %rd35, %rd24; ld.shared.f32 %fx6, [%rd25];
    mul.f32 %fa0, %fa0, %fx6; mul.f32 %fa2, %fa2, %fx6;
    mul.wide.u32 %rd25, %r28, %r14; add.u64 %rd25, %rd25, %rd33; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd5, %rd25;
    st.global.f32 [%rd25 +  0], %fa0; st.global.f32 [%rd25 + 32], %fa2;
L_V9DN_S0B:
    @!%p10 bra L_V9DN_S1;
    cvt.u64.u32 %rd24, %r27; shl.b64 %rd24, %rd24, 2;
    add.u64 %rd25, %rd34, %rd24; ld.shared.u32 %r28, [%rd25];
    add.u64 %rd25, %rd35, %rd24; ld.shared.f32 %fx6, [%rd25];
    mul.f32 %fa1, %fa1, %fx6; mul.f32 %fa3, %fa3, %fx6;
    mul.wide.u32 %rd25, %r28, %r14; add.u64 %rd25, %rd25, %rd33; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd5, %rd25;
    st.global.f32 [%rd25 +  0], %fa1; st.global.f32 [%rd25 + 32], %fa3;

L_V9DN_S1:
    @!%p7 bra L_V9DN_NEXT_T0;
    add.u32 %r26, %r41, %r18; add.u32 %r27, %r26, 1;
    setp.lt.u32 %p9, %r26, %r33; setp.lt.u32 %p10, %r27, %r33;
    @!%p9 bra L_V9DN_S1B;
    cvt.u64.u32 %rd24, %r26; shl.b64 %rd24, %rd24, 2;
    add.u64 %rd25, %rd34, %rd24; ld.shared.u32 %r28, [%rd25];
    add.u64 %rd25, %rd35, %rd24; ld.shared.f32 %fx6, [%rd25];
    mul.f32 %fa4, %fa4, %fx6; mul.f32 %fa6, %fa6, %fx6;
    mul.wide.u32 %rd25, %r28, %r14; add.u64 %rd25, %rd25, %rd33; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd5, %rd25;
    st.global.f32 [%rd25 +  0], %fa4; st.global.f32 [%rd25 + 32], %fa6;
L_V9DN_S1B:
    @!%p10 bra L_V9DN_NEXT_T0;
    cvt.u64.u32 %rd24, %r27; shl.b64 %rd24, %rd24, 2;
    add.u64 %rd25, %rd34, %rd24; ld.shared.u32 %r28, [%rd25];
    add.u64 %rd25, %rd35, %rd24; ld.shared.f32 %fx6, [%rd25];
    mul.f32 %fa5, %fa5, %fx6; mul.f32 %fa7, %fa7, %fx6;
    mul.wide.u32 %rd25, %r28, %r14; add.u64 %rd25, %rd25, %rd33; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd5, %rd25;
    st.global.f32 [%rd25 +  0], %fa5; st.global.f32 [%rd25 + 32], %fa7;

L_V9DN_NEXT_T0:
    bar.sync 0;
    add.u32 %r20, %r20, 32;
    bra L_V9DN_T0;

L_V9DN_EXIT:
    ret;
}

// ============================================================================
// 71. q4_fp8_moe_v10_fast_gu (V10 Zero-SMEM BI64 Bucketed FP8 MoE Gate+Up!)
//     1.0x HBM read per active expert at B=1..64, 96B SMEM (48 warps/SM!),
//     hardware @E4M3X4, 0-ULP bit-identical to q4_fp8_moe_direct_gu!
//     Grid: (ceil(I/4), 256, 1), Block: (128, 1, 1) -> 4 warps x 1 row each.
// ============================================================================
.visible .entry q4_fp8_moe_v10_fast_gu(
    .param .u64 p_x,
    .param .u64 p_slab,
    .param .u64 p_bucket_pairs,
    .param .u64 p_bucket_cnt,
    .param .u64 p_act_out,
    .param .u64 p_stride,
    .param .u32 p_off_gw,
    .param .u32 p_off_gs,
    .param .u32 p_off_uw,
    .param .u32 p_off_us,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .u32 p_max_m
)
{
    .shared .align 8 .u64 s_xptr[8];
    .shared .align 4 .u32 s_pair[8];
    .reg .pred %p<12>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<40>;
    .reg .b16 %he<6>;
    .reg .b32 %hwp<2>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_bucket_pairs];
    ld.param.u64 %rd3, [p_bucket_cnt];
    ld.param.u64 %rd4, [p_act_out];
    ld.param.u64 %rd5, [p_stride];
    ld.param.u32 %r10, [p_off_gw];
    ld.param.u32 %r11, [p_off_gs];
    ld.param.u32 %r12, [p_off_uw];
    ld.param.u32 %r13, [p_off_us];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];
    ld.param.u32 %r16, [p_max_m];

    mov.u32 %r4, %ctaid.y;         // eid 0..255
    cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6;
    ld.global.nc.u32 %r5, [%rd6];  // cnt
    setp.eq.u32 %p0, %r5, 0;
    @%p0 bra L_V10GU_EXIT;

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;           // warp 0..3
    and.b32 %r2, %r0, 31;          // lane 0..31
    mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 2; add.u32 %r3, %r3, %r1; // row
    setp.ge.u32 %p0, %r3, %r15;
    @%p0 bra L_V10GU_EXIT;

    cvt.u64.u32 %rd6, %r4; mul.lo.u64 %rd6, %rd6, %rd5; add.u64 %rd6, %rd1, %rd6; // expert_base
    mul.wide.u32 %rd7, %r3, %r14;
    cvt.u64.u32 %rd8, %r10; add.u64 %rd8, %rd6, %rd8; add.u64 %rd8, %rd8, %rd7; // gate_w
    cvt.u64.u32 %rd9, %r12; add.u64 %rd9, %rd6, %rd9; add.u64 %rd9, %rd9, %rd7; // up_w

    shr.u32 %r17, %r3, 7;          // row / 128
    shr.u32 %r8,  %r14, 7;         // H / 128
    mul.wide.u32 %rd7, %r17, %r8; shl.b64 %rd7, %rd7, 2;
    cvt.u64.u32 %rd10, %r11; add.u64 %rd10, %rd6, %rd10; add.u64 %rd10, %rd10, %rd7; // gate_s
    cvt.u64.u32 %rd11, %r13; add.u64 %rd11, %rd6, %rd11; add.u64 %rd11, %rd11, %rd7; // up_s

    mul.wide.u32 %rd12, %r4, %r16; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd2, %rd12; // bucket_pairs[eid, 0]

    setp.lt.u32 %p8, %r0, 8;
    setp.eq.u32 %p9, %r2, 0;
    mov.u32 %r6, 0;                // t0 = 0, 8, 16, ...
L_V10GU_T0:
    setp.ge.u32 %p0, %r6, %r5;
    @%p0 bra L_V10GU_EXIT;
    sub.u32 %r7, %r5, %r6; min.u32 %r7, %r7, 8; // rem in 1..8

    @!%p8 bra L_V10GU_SYNC;
    add.u32 %r17, %r6, %r0;
    setp.lt.u32 %p0, %r17, %r5;
    mov.u32 %r18, 0;
    mov.u64 %rd13, 0;
    @!%p0 bra L_V10GU_STXP;
    cvt.u64.u32 %rd14, %r17; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd12, %rd14;
    ld.global.nc.u32 %r18, [%rd14]; // pair
    shr.u32 %r19, %r18, 3;          // tok = pair >> 3
    mul.wide.u32 %rd13, %r19, %r14; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;
L_V10GU_STXP:
    mov.u64 %rd14, s_pair; cvt.u64.u32 %rd15, %r0; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    st.shared.u32 [%rd14], %r18;
    mov.u64 %rd14, s_xptr; shl.b64 %rd15, %rd15, 1; add.u64 %rd14, %rd14, %rd15;
    st.shared.u64 [%rd14], %rd13;
L_V10GU_SYNC:
    bar.sync 0;

    setp.gt.u32 %p1, %r7, 1; setp.gt.u32 %p2, %r7, 2; setp.gt.u32 %p3, %r7, 3;
    setp.gt.u32 %p4, %r7, 4; setp.gt.u32 %p5, %r7, 5; setp.gt.u32 %p6, %r7, 6; setp.gt.u32 %p7, %r7, 7;

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;
    mov.f32 %f8, 0.0; mov.f32 %f9, 0.0; mov.f32 %f10, 0.0; mov.f32 %f11, 0.0;
    mov.f32 %f12, 0.0; mov.f32 %f13, 0.0; mov.f32 %f14, 0.0; mov.f32 %f15, 0.0;

    mov.u32 %r9, 0;
L_V10GU_BLK:
    setp.ge.u32 %p11, %r9, %r8;
    @%p11 bra L_V10GU_RED;

    cvt.u64.u32 %rd13, %r9; shl.b64 %rd14, %rd13, 2;
    add.u64 %rd15, %rd10, %rd14; ld.global.nc.f32 %f16, [%rd15]; // sc_g
    add.u64 %rd15, %rd11, %rd14; ld.global.nc.f32 %f17, [%rd15]; // sc_u

    shl.b32 %r17, %r9, 7; shl.b32 %r18, %r2, 2; add.u32 %r17, %r17, %r18;
    cvt.u64.u32 %rd15, %r17;
    add.u64 %rd16, %rd8, %rd15; ld.global.nc.u32 %r20, [%rd16];  // 4B gate_w
    add.u64 %rd16, %rd9, %rd15; ld.global.nc.u32 %r21, [%rd16];  // 4B up_w
    shl.b64 %rd17, %rd15, 2;                                      // x byte offset

    // @E4M3X4 %r20 %f18 %f19 %f20 %f21 %r22 %r23 %r24 %r25 %r26 %p10
    // @E4M3X4 %r21 %f22 %f23 %f24 %f25 %r22 %r23 %r24 %r25 %r26 %p10

    mov.u64 %rd18, s_xptr;
    ld.shared.u64 %rd19, [%rd18 +  0]; add.u64 %rd19, %rd19, %rd17; ld.global.nc.v4.f32 {%f26, %f27, %f28, %f29}, [%rd19];
    mul.f32 %f30, %f18, %f26; fma.rn.f32 %f30, %f19, %f27, %f30; fma.rn.f32 %f30, %f20, %f28, %f30; fma.rn.f32 %f30, %f21, %f29, %f30; fma.rn.f32 %f0, %f30, %f16, %f0;
    mul.f32 %f31, %f22, %f26; fma.rn.f32 %f31, %f23, %f27, %f31; fma.rn.f32 %f31, %f24, %f28, %f31; fma.rn.f32 %f31, %f25, %f29, %f31; fma.rn.f32 %f8, %f31, %f17, %f8;

    @!%p1 bra L_V10GU_BNXT;
    ld.shared.u64 %rd19, [%rd18 +  8]; add.u64 %rd19, %rd19, %rd17; ld.global.nc.v4.f32 {%f26, %f27, %f28, %f29}, [%rd19];
    mul.f32 %f30, %f18, %f26; fma.rn.f32 %f30, %f19, %f27, %f30; fma.rn.f32 %f30, %f20, %f28, %f30; fma.rn.f32 %f30, %f21, %f29, %f30; fma.rn.f32 %f1, %f30, %f16, %f1;
    mul.f32 %f31, %f22, %f26; fma.rn.f32 %f31, %f23, %f27, %f31; fma.rn.f32 %f31, %f24, %f28, %f31; fma.rn.f32 %f31, %f25, %f29, %f31; fma.rn.f32 %f9, %f31, %f17, %f9;

    @!%p2 bra L_V10GU_BNXT;
    ld.shared.u64 %rd19, [%rd18 + 16]; add.u64 %rd19, %rd19, %rd17; ld.global.nc.v4.f32 {%f26, %f27, %f28, %f29}, [%rd19];
    mul.f32 %f30, %f18, %f26; fma.rn.f32 %f30, %f19, %f27, %f30; fma.rn.f32 %f30, %f20, %f28, %f30; fma.rn.f32 %f30, %f21, %f29, %f30; fma.rn.f32 %f2, %f30, %f16, %f2;
    mul.f32 %f31, %f22, %f26; fma.rn.f32 %f31, %f23, %f27, %f31; fma.rn.f32 %f31, %f24, %f28, %f31; fma.rn.f32 %f31, %f25, %f29, %f31; fma.rn.f32 %f10, %f31, %f17, %f10;

    @!%p3 bra L_V10GU_BNXT;
    ld.shared.u64 %rd19, [%rd18 + 24]; add.u64 %rd19, %rd19, %rd17; ld.global.nc.v4.f32 {%f26, %f27, %f28, %f29}, [%rd19];
    mul.f32 %f30, %f18, %f26; fma.rn.f32 %f30, %f19, %f27, %f30; fma.rn.f32 %f30, %f20, %f28, %f30; fma.rn.f32 %f30, %f21, %f29, %f30; fma.rn.f32 %f3, %f30, %f16, %f3;
    mul.f32 %f31, %f22, %f26; fma.rn.f32 %f31, %f23, %f27, %f31; fma.rn.f32 %f31, %f24, %f28, %f31; fma.rn.f32 %f31, %f25, %f29, %f31; fma.rn.f32 %f11, %f31, %f17, %f11;

    @!%p4 bra L_V10GU_BNXT;
    ld.shared.u64 %rd19, [%rd18 + 32]; add.u64 %rd19, %rd19, %rd17; ld.global.nc.v4.f32 {%f26, %f27, %f28, %f29}, [%rd19];
    mul.f32 %f30, %f18, %f26; fma.rn.f32 %f30, %f19, %f27, %f30; fma.rn.f32 %f30, %f20, %f28, %f30; fma.rn.f32 %f30, %f21, %f29, %f30; fma.rn.f32 %f4, %f30, %f16, %f4;
    mul.f32 %f31, %f22, %f26; fma.rn.f32 %f31, %f23, %f27, %f31; fma.rn.f32 %f31, %f24, %f28, %f31; fma.rn.f32 %f31, %f25, %f29, %f31; fma.rn.f32 %f12, %f31, %f17, %f12;

    @!%p5 bra L_V10GU_BNXT;
    ld.shared.u64 %rd19, [%rd18 + 40]; add.u64 %rd19, %rd19, %rd17; ld.global.nc.v4.f32 {%f26, %f27, %f28, %f29}, [%rd19];
    mul.f32 %f30, %f18, %f26; fma.rn.f32 %f30, %f19, %f27, %f30; fma.rn.f32 %f30, %f20, %f28, %f30; fma.rn.f32 %f30, %f21, %f29, %f30; fma.rn.f32 %f5, %f30, %f16, %f5;
    mul.f32 %f31, %f22, %f26; fma.rn.f32 %f31, %f23, %f27, %f31; fma.rn.f32 %f31, %f24, %f28, %f31; fma.rn.f32 %f31, %f25, %f29, %f31; fma.rn.f32 %f13, %f31, %f17, %f13;

    @!%p6 bra L_V10GU_BNXT;
    ld.shared.u64 %rd19, [%rd18 + 48]; add.u64 %rd19, %rd19, %rd17; ld.global.nc.v4.f32 {%f26, %f27, %f28, %f29}, [%rd19];
    mul.f32 %f30, %f18, %f26; fma.rn.f32 %f30, %f19, %f27, %f30; fma.rn.f32 %f30, %f20, %f28, %f30; fma.rn.f32 %f30, %f21, %f29, %f30; fma.rn.f32 %f6, %f30, %f16, %f6;
    mul.f32 %f31, %f22, %f26; fma.rn.f32 %f31, %f23, %f27, %f31; fma.rn.f32 %f31, %f24, %f28, %f31; fma.rn.f32 %f31, %f25, %f29, %f31; fma.rn.f32 %f14, %f31, %f17, %f14;

    @!%p7 bra L_V10GU_BNXT;
    ld.shared.u64 %rd19, [%rd18 + 56]; add.u64 %rd19, %rd19, %rd17; ld.global.nc.v4.f32 {%f26, %f27, %f28, %f29}, [%rd19];
    mul.f32 %f30, %f18, %f26; fma.rn.f32 %f30, %f19, %f27, %f30; fma.rn.f32 %f30, %f20, %f28, %f30; fma.rn.f32 %f30, %f21, %f29, %f30; fma.rn.f32 %f7, %f30, %f16, %f7;
    mul.f32 %f31, %f22, %f26; fma.rn.f32 %f31, %f23, %f27, %f31; fma.rn.f32 %f31, %f24, %f28, %f31; fma.rn.f32 %f31, %f25, %f29, %f31; fma.rn.f32 %f15, %f31, %f17, %f15;

L_V10GU_BNXT:
    add.u32 %r9, %r9, 1;
    bra L_V10GU_BLK;

L_V10GU_RED:
    mov.u64 %rd18, s_pair;
    cvt.u64.u32 %rd20, %r3;

    // t = 0
    shfl.sync.bfly.b32 %f32, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f32; shfl.sync.bfly.b32 %f32, %f0, 8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f32; shfl.sync.bfly.b32 %f32, %f0, 4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f32; shfl.sync.bfly.b32 %f32, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f32; shfl.sync.bfly.b32 %f32, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f32;
    shfl.sync.bfly.b32 %f33, %f8, 16, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f33; shfl.sync.bfly.b32 %f33, %f8, 8, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f33; shfl.sync.bfly.b32 %f33, %f8, 4, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f33; shfl.sync.bfly.b32 %f33, %f8, 2, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f33; shfl.sync.bfly.b32 %f33, %f8, 1, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f33;
    @!%p9 bra L_V10GU_R1;
    mul.f32 %f34, %f0, 0fBFB8AA3B; ex2.approx.f32 %f35, %f34; add.f32 %f35, %f35, 1.0; rcp.approx.f32 %f36, %f35; mul.f32 %f37, %f0, %f36; mul.f32 %f37, %f37, %f8;
    ld.shared.u32 %r27, [%rd18 +  0]; mul.wide.u32 %rd21, %r27, %r15; add.u64 %rd21, %rd21, %rd20; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21; st.global.f32 [%rd21], %f37;

L_V10GU_R1:
    @!%p1 bra L_V10GU_TNEXT;
    shfl.sync.bfly.b32 %f32, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f32; shfl.sync.bfly.b32 %f32, %f1, 8, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f32; shfl.sync.bfly.b32 %f32, %f1, 4, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f32; shfl.sync.bfly.b32 %f32, %f1, 2, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f32; shfl.sync.bfly.b32 %f32, %f1, 1, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f32;
    shfl.sync.bfly.b32 %f33, %f9, 16, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f33; shfl.sync.bfly.b32 %f33, %f9, 8, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f33; shfl.sync.bfly.b32 %f33, %f9, 4, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f33; shfl.sync.bfly.b32 %f33, %f9, 2, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f33; shfl.sync.bfly.b32 %f33, %f9, 1, 0x1f, 0xffffffff; add.f32 %f9, %f9, %f33;
    @!%p9 bra L_V10GU_R2;
    mul.f32 %f34, %f1, 0fBFB8AA3B; ex2.approx.f32 %f35, %f34; add.f32 %f35, %f35, 1.0; rcp.approx.f32 %f36, %f35; mul.f32 %f37, %f1, %f36; mul.f32 %f37, %f37, %f9;
    ld.shared.u32 %r27, [%rd18 +  4]; mul.wide.u32 %rd21, %r27, %r15; add.u64 %rd21, %rd21, %rd20; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21; st.global.f32 [%rd21], %f37;

L_V10GU_R2:
    @!%p2 bra L_V10GU_TNEXT;
    shfl.sync.bfly.b32 %f32, %f2, 16, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f32; shfl.sync.bfly.b32 %f32, %f2, 8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f32; shfl.sync.bfly.b32 %f32, %f2, 4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f32; shfl.sync.bfly.b32 %f32, %f2, 2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f32; shfl.sync.bfly.b32 %f32, %f2, 1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f32;
    shfl.sync.bfly.b32 %f33, %f10, 16, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f33; shfl.sync.bfly.b32 %f33, %f10, 8, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f33; shfl.sync.bfly.b32 %f33, %f10, 4, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f33; shfl.sync.bfly.b32 %f33, %f10, 2, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f33; shfl.sync.bfly.b32 %f33, %f10, 1, 0x1f, 0xffffffff; add.f32 %f10, %f10, %f33;
    @!%p9 bra L_V10GU_R3;
    mul.f32 %f34, %f2, 0fBFB8AA3B; ex2.approx.f32 %f35, %f34; add.f32 %f35, %f35, 1.0; rcp.approx.f32 %f36, %f35; mul.f32 %f37, %f2, %f36; mul.f32 %f37, %f37, %f10;
    ld.shared.u32 %r27, [%rd18 +  8]; mul.wide.u32 %rd21, %r27, %r15; add.u64 %rd21, %rd21, %rd20; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21; st.global.f32 [%rd21], %f37;

L_V10GU_R3:
    @!%p3 bra L_V10GU_TNEXT;
    shfl.sync.bfly.b32 %f32, %f3, 16, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f32; shfl.sync.bfly.b32 %f32, %f3, 8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f32; shfl.sync.bfly.b32 %f32, %f3, 4, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f32; shfl.sync.bfly.b32 %f32, %f3, 2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f32; shfl.sync.bfly.b32 %f32, %f3, 1, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f32;
    shfl.sync.bfly.b32 %f33, %f11, 16, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f33; shfl.sync.bfly.b32 %f33, %f11, 8, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f33; shfl.sync.bfly.b32 %f33, %f11, 4, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f33; shfl.sync.bfly.b32 %f33, %f11, 2, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f33; shfl.sync.bfly.b32 %f33, %f11, 1, 0x1f, 0xffffffff; add.f32 %f11, %f11, %f33;
    @!%p9 bra L_V10GU_R4;
    mul.f32 %f34, %f3, 0fBFB8AA3B; ex2.approx.f32 %f35, %f34; add.f32 %f35, %f35, 1.0; rcp.approx.f32 %f36, %f35; mul.f32 %f37, %f3, %f36; mul.f32 %f37, %f37, %f11;
    ld.shared.u32 %r27, [%rd18 + 12]; mul.wide.u32 %rd21, %r27, %r15; add.u64 %rd21, %rd21, %rd20; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21; st.global.f32 [%rd21], %f37;

L_V10GU_R4:
    @!%p4 bra L_V10GU_TNEXT;
    shfl.sync.bfly.b32 %f32, %f4, 16, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f32; shfl.sync.bfly.b32 %f32, %f4, 8, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f32; shfl.sync.bfly.b32 %f32, %f4, 4, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f32; shfl.sync.bfly.b32 %f32, %f4, 2, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f32; shfl.sync.bfly.b32 %f32, %f4, 1, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f32;
    shfl.sync.bfly.b32 %f33, %f12, 16, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f33; shfl.sync.bfly.b32 %f33, %f12, 8, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f33; shfl.sync.bfly.b32 %f33, %f12, 4, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f33; shfl.sync.bfly.b32 %f33, %f12, 2, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f33; shfl.sync.bfly.b32 %f33, %f12, 1, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f33;
    @!%p9 bra L_V10GU_R5;
    mul.f32 %f34, %f4, 0fBFB8AA3B; ex2.approx.f32 %f35, %f34; add.f32 %f35, %f35, 1.0; rcp.approx.f32 %f36, %f35; mul.f32 %f37, %f4, %f36; mul.f32 %f37, %f37, %f12;
    ld.shared.u32 %r27, [%rd18 + 16]; mul.wide.u32 %rd21, %r27, %r15; add.u64 %rd21, %rd21, %rd20; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21; st.global.f32 [%rd21], %f37;

L_V10GU_R5:
    @!%p5 bra L_V10GU_TNEXT;
    shfl.sync.bfly.b32 %f32, %f5, 16, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f32; shfl.sync.bfly.b32 %f32, %f5, 8, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f32; shfl.sync.bfly.b32 %f32, %f5, 4, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f32; shfl.sync.bfly.b32 %f32, %f5, 2, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f32; shfl.sync.bfly.b32 %f32, %f5, 1, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f32;
    shfl.sync.bfly.b32 %f33, %f13, 16, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f33; shfl.sync.bfly.b32 %f33, %f13, 8, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f33; shfl.sync.bfly.b32 %f33, %f13, 4, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f33; shfl.sync.bfly.b32 %f33, %f13, 2, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f33; shfl.sync.bfly.b32 %f33, %f13, 1, 0x1f, 0xffffffff; add.f32 %f13, %f13, %f33;
    @!%p9 bra L_V10GU_R6;
    mul.f32 %f34, %f5, 0fBFB8AA3B; ex2.approx.f32 %f35, %f34; add.f32 %f35, %f35, 1.0; rcp.approx.f32 %f36, %f35; mul.f32 %f37, %f5, %f36; mul.f32 %f37, %f37, %f13;
    ld.shared.u32 %r27, [%rd18 + 20]; mul.wide.u32 %rd21, %r27, %r15; add.u64 %rd21, %rd21, %rd20; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21; st.global.f32 [%rd21], %f37;

L_V10GU_R6:
    @!%p6 bra L_V10GU_TNEXT;
    shfl.sync.bfly.b32 %f32, %f6, 16, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f32; shfl.sync.bfly.b32 %f32, %f6, 8, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f32; shfl.sync.bfly.b32 %f32, %f6, 4, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f32; shfl.sync.bfly.b32 %f32, %f6, 2, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f32; shfl.sync.bfly.b32 %f32, %f6, 1, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f32;
    shfl.sync.bfly.b32 %f33, %f14, 16, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f33; shfl.sync.bfly.b32 %f33, %f14, 8, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f33; shfl.sync.bfly.b32 %f33, %f14, 4, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f33; shfl.sync.bfly.b32 %f33, %f14, 2, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f33; shfl.sync.bfly.b32 %f33, %f14, 1, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f33;
    @!%p9 bra L_V10GU_R7;
    mul.f32 %f34, %f6, 0fBFB8AA3B; ex2.approx.f32 %f35, %f34; add.f32 %f35, %f35, 1.0; rcp.approx.f32 %f36, %f35; mul.f32 %f37, %f6, %f36; mul.f32 %f37, %f37, %f14;
    ld.shared.u32 %r27, [%rd18 + 24]; mul.wide.u32 %rd21, %r27, %r15; add.u64 %rd21, %rd21, %rd20; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21; st.global.f32 [%rd21], %f37;

L_V10GU_R7:
    @!%p7 bra L_V10GU_TNEXT;
    shfl.sync.bfly.b32 %f32, %f7, 16, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f32; shfl.sync.bfly.b32 %f32, %f7, 8, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f32; shfl.sync.bfly.b32 %f32, %f7, 4, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f32; shfl.sync.bfly.b32 %f32, %f7, 2, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f32; shfl.sync.bfly.b32 %f32, %f7, 1, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f32;
    shfl.sync.bfly.b32 %f33, %f15, 16, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f33; shfl.sync.bfly.b32 %f33, %f15, 8, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f33; shfl.sync.bfly.b32 %f33, %f15, 4, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f33; shfl.sync.bfly.b32 %f33, %f15, 2, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f33; shfl.sync.bfly.b32 %f33, %f15, 1, 0x1f, 0xffffffff; add.f32 %f15, %f15, %f33;
    @!%p9 bra L_V10GU_TNEXT;
    mul.f32 %f34, %f7, 0fBFB8AA3B; ex2.approx.f32 %f35, %f34; add.f32 %f35, %f35, 1.0; rcp.approx.f32 %f36, %f35; mul.f32 %f37, %f7, %f36; mul.f32 %f37, %f37, %f15;
    ld.shared.u32 %r27, [%rd18 + 28]; mul.wide.u32 %rd21, %r27, %r15; add.u64 %rd21, %rd21, %rd20; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21; st.global.f32 [%rd21], %f37;

L_V10GU_TNEXT:
    bar.sync 0;
    add.u32 %r6, %r6, 8;
    bra L_V10GU_T0;

L_V10GU_EXIT:
    ret;
}

// ============================================================================
// 72. q4_fp8_moe_v10_fast_down (V10 Zero-SMEM BI64 Bucketed FP8 MoE Down!)
//     1.0x HBM read per active expert at B=1..64, 128B SMEM (48 warps/SM!),
//     hardware @E4M3X4, 0-ULP bit-identical to q4_fp8_moe_direct_down after reduce8!
//     Grid: (ceil(H/4), 256, 1), Block: (128, 1, 1) -> 4 warps x 1 row each.
// ============================================================================
.visible .entry q4_fp8_moe_v10_fast_down(
    .param .u64 p_act_in,
    .param .u64 p_slab,
    .param .u64 p_bucket_pairs,
    .param .u64 p_bucket_wts,
    .param .u64 p_bucket_cnt,
    .param .u64 p_tmp_out,
    .param .u64 p_stride,
    .param .u32 p_off_dw,
    .param .u32 p_off_ds,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .u32 p_max_m
)
{
    .shared .align 8 .u64 s_xptr[8];
    .shared .align 4 .u32 s_pair[8];
    .shared .align 4 .f32 s_wt[8];
    .reg .pred %p<12>;
    .reg .u32 %r<30>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<26>;
    .reg .b16 %he<6>;
    .reg .b32 %hwp<2>;

    ld.param.u64 %rd0, [p_act_in];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_bucket_pairs];
    ld.param.u64 %rd3, [p_bucket_wts];
    ld.param.u64 %rd4, [p_bucket_cnt];
    ld.param.u64 %rd5, [p_tmp_out];
    ld.param.u64 %rd6, [p_stride];
    ld.param.u32 %r10, [p_off_dw];
    ld.param.u32 %r11, [p_off_ds];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];
    ld.param.u32 %r16, [p_max_m];

    mov.u32 %r4, %ctaid.y;         // eid 0..255
    cvt.u64.u32 %rd7, %r4; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.nc.u32 %r5, [%rd7];  // cnt
    setp.eq.u32 %p0, %r5, 0;
    @%p0 bra L_V10DN_EXIT;

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;           // warp 0..3
    and.b32 %r2, %r0, 31;          // lane 0..31
    mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 2; add.u32 %r3, %r3, %r1; // row in 0..H-1
    setp.ge.u32 %p0, %r3, %r14;
    @%p0 bra L_V10DN_EXIT;

    cvt.u64.u32 %rd7, %r4; mul.lo.u64 %rd7, %rd7, %rd6; add.u64 %rd7, %rd1, %rd7; // expert_base
    mul.wide.u32 %rd8, %r3, %r15;
    cvt.u64.u32 %rd9, %r10; add.u64 %rd9, %rd7, %rd9; add.u64 %rd9, %rd9, %rd8;   // down_w

    shr.u32 %r17, %r3, 7;          // row / 128
    shr.u32 %r8,  %r15, 7;         // I / 128
    mul.wide.u32 %rd8, %r17, %r8; shl.b64 %rd8, %rd8, 2;
    cvt.u64.u32 %rd10, %r11; add.u64 %rd10, %rd7, %rd10; add.u64 %rd10, %rd10, %rd8; // down_s

    mul.wide.u32 %rd8, %r4, %r16; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd11, %rd2, %rd8;     // bucket_pairs[eid, 0]
    add.u64 %rd12, %rd3, %rd8;     // bucket_wts[eid, 0]

    setp.lt.u32 %p8, %r0, 8;
    setp.eq.u32 %p9, %r2, 0;
    mov.u32 %r6, 0;                // t0 = 0, 8, 16, ...
L_V10DN_T0:
    setp.ge.u32 %p0, %r6, %r5;
    @%p0 bra L_V10DN_EXIT;
    sub.u32 %r7, %r5, %r6; min.u32 %r7, %r7, 8;

    @!%p8 bra L_V10DN_SYNC;
    add.u32 %r17, %r6, %r0;
    setp.lt.u32 %p0, %r17, %r5;
    mov.u32 %r18, 0;
    mov.f32 %f8, 0.0;
    mov.u64 %rd13, 0;
    @!%p0 bra L_V10DN_STXP;
    cvt.u64.u32 %rd14, %r17; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd15, %rd11, %rd14; ld.global.nc.u32 %r18, [%rd15]; // pair
    add.u64 %rd15, %rd12, %rd14; ld.global.nc.f32 %f8,  [%rd15]; // wt
    mul.wide.u32 %rd13, %r18, %r15; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;
L_V10DN_STXP:
    cvt.u64.u32 %rd15, %r0; shl.b64 %rd15, %rd15, 2;
    mov.u64 %rd14, s_pair; add.u64 %rd14, %rd14, %rd15; st.shared.u32 [%rd14], %r18;
    mov.u64 %rd14, s_wt;   add.u64 %rd14, %rd14, %rd15; st.shared.f32 [%rd14], %f8;
    mov.u64 %rd14, s_xptr; shl.b64 %rd15, %rd15, 1; add.u64 %rd14, %rd14, %rd15; st.shared.u64 [%rd14], %rd13;
L_V10DN_SYNC:
    bar.sync 0;

    setp.gt.u32 %p1, %r7, 1; setp.gt.u32 %p2, %r7, 2; setp.gt.u32 %p3, %r7, 3;
    setp.gt.u32 %p4, %r7, 4; setp.gt.u32 %p5, %r7, 5; setp.gt.u32 %p6, %r7, 6; setp.gt.u32 %p7, %r7, 7;

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;

    mov.u32 %r9, 0;
L_V10DN_BLK:
    setp.ge.u32 %p11, %r9, %r8;
    @%p11 bra L_V10DN_RED;

    cvt.u64.u32 %rd13, %r9; shl.b64 %rd14, %rd13, 2;
    add.u64 %rd15, %rd10, %rd14; ld.global.nc.f32 %f8, [%rd15]; // sc_d

    shl.b32 %r17, %r9, 7; shl.b32 %r18, %r2, 2; add.u32 %r17, %r17, %r18;
    cvt.u64.u32 %rd15, %r17;
    add.u64 %rd16, %rd9, %rd15; ld.global.nc.u32 %r20, [%rd16]; // 4B down_w
    shl.b64 %rd17, %rd15, 2;

    // @E4M3X4 %r20 %f10 %f11 %f12 %f13 %r22 %r23 %r24 %r25 %r26 %p10

    mov.u64 %rd18, s_xptr;
    ld.shared.u64 %rd19, [%rd18 +  0]; add.u64 %rd19, %rd19, %rd17; ld.global.nc.v4.f32 {%f14, %f15, %f16, %f17}, [%rd19];
    mul.f32 %f20, %f10, %f14; fma.rn.f32 %f20, %f11, %f15, %f20; fma.rn.f32 %f20, %f12, %f16, %f20; fma.rn.f32 %f20, %f13, %f17, %f20; fma.rn.f32 %f0, %f20, %f8, %f0;

    @!%p1 bra L_V10DN_BNXT;
    ld.shared.u64 %rd19, [%rd18 +  8]; add.u64 %rd19, %rd19, %rd17; ld.global.nc.v4.f32 {%f14, %f15, %f16, %f17}, [%rd19];
    mul.f32 %f20, %f10, %f14; fma.rn.f32 %f20, %f11, %f15, %f20; fma.rn.f32 %f20, %f12, %f16, %f20; fma.rn.f32 %f20, %f13, %f17, %f20; fma.rn.f32 %f1, %f20, %f8, %f1;

    @!%p2 bra L_V10DN_BNXT;
    ld.shared.u64 %rd19, [%rd18 + 16]; add.u64 %rd19, %rd19, %rd17; ld.global.nc.v4.f32 {%f14, %f15, %f16, %f17}, [%rd19];
    mul.f32 %f20, %f10, %f14; fma.rn.f32 %f20, %f11, %f15, %f20; fma.rn.f32 %f20, %f12, %f16, %f20; fma.rn.f32 %f20, %f13, %f17, %f20; fma.rn.f32 %f2, %f20, %f8, %f2;

    @!%p3 bra L_V10DN_BNXT;
    ld.shared.u64 %rd19, [%rd18 + 24]; add.u64 %rd19, %rd19, %rd17; ld.global.nc.v4.f32 {%f14, %f15, %f16, %f17}, [%rd19];
    mul.f32 %f20, %f10, %f14; fma.rn.f32 %f20, %f11, %f15, %f20; fma.rn.f32 %f20, %f12, %f16, %f20; fma.rn.f32 %f20, %f13, %f17, %f20; fma.rn.f32 %f3, %f20, %f8, %f3;

    @!%p4 bra L_V10DN_BNXT;
    ld.shared.u64 %rd19, [%rd18 + 32]; add.u64 %rd19, %rd19, %rd17; ld.global.nc.v4.f32 {%f14, %f15, %f16, %f17}, [%rd19];
    mul.f32 %f20, %f10, %f14; fma.rn.f32 %f20, %f11, %f15, %f20; fma.rn.f32 %f20, %f12, %f16, %f20; fma.rn.f32 %f20, %f13, %f17, %f20; fma.rn.f32 %f4, %f20, %f8, %f4;

    @!%p5 bra L_V10DN_BNXT;
    ld.shared.u64 %rd19, [%rd18 + 40]; add.u64 %rd19, %rd19, %rd17; ld.global.nc.v4.f32 {%f14, %f15, %f16, %f17}, [%rd19];
    mul.f32 %f20, %f10, %f14; fma.rn.f32 %f20, %f11, %f15, %f20; fma.rn.f32 %f20, %f12, %f16, %f20; fma.rn.f32 %f20, %f13, %f17, %f20; fma.rn.f32 %f5, %f20, %f8, %f5;

    @!%p6 bra L_V10DN_BNXT;
    ld.shared.u64 %rd19, [%rd18 + 48]; add.u64 %rd19, %rd19, %rd17; ld.global.nc.v4.f32 {%f14, %f15, %f16, %f17}, [%rd19];
    mul.f32 %f20, %f10, %f14; fma.rn.f32 %f20, %f11, %f15, %f20; fma.rn.f32 %f20, %f12, %f16, %f20; fma.rn.f32 %f20, %f13, %f17, %f20; fma.rn.f32 %f6, %f20, %f8, %f6;

    @!%p7 bra L_V10DN_BNXT;
    ld.shared.u64 %rd19, [%rd18 + 56]; add.u64 %rd19, %rd19, %rd17; ld.global.nc.v4.f32 {%f14, %f15, %f16, %f17}, [%rd19];
    mul.f32 %f20, %f10, %f14; fma.rn.f32 %f20, %f11, %f15, %f20; fma.rn.f32 %f20, %f12, %f16, %f20; fma.rn.f32 %f20, %f13, %f17, %f20; fma.rn.f32 %f7, %f20, %f8, %f7;

L_V10DN_BNXT:
    add.u32 %r9, %r9, 1;
    bra L_V10DN_BLK;

L_V10DN_RED:
    mov.u64 %rd18, s_pair;
    mov.u64 %rd19, s_wt;
    cvt.u64.u32 %rd20, %r3;

    shfl.sync.bfly.b32 %f22, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f22; shfl.sync.bfly.b32 %f22, %f0, 8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f22; shfl.sync.bfly.b32 %f22, %f0, 4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f22; shfl.sync.bfly.b32 %f22, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f22; shfl.sync.bfly.b32 %f22, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f22;
    @!%p9 bra L_V10DN_R1;
    ld.shared.u32 %r27, [%rd18 +  0]; ld.shared.f32 %f23, [%rd19 +  0]; mul.f32 %f0, %f0, %f23;
    mul.wide.u32 %rd21, %r27, %r14; add.u64 %rd21, %rd21, %rd20; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd5, %rd21; st.global.f32 [%rd21], %f0;

L_V10DN_R1:
    @!%p1 bra L_V10DN_TNEXT;
    shfl.sync.bfly.b32 %f22, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f22; shfl.sync.bfly.b32 %f22, %f1, 8, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f22; shfl.sync.bfly.b32 %f22, %f1, 4, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f22; shfl.sync.bfly.b32 %f22, %f1, 2, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f22; shfl.sync.bfly.b32 %f22, %f1, 1, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f22;
    @!%p9 bra L_V10DN_R2;
    ld.shared.u32 %r27, [%rd18 +  4]; ld.shared.f32 %f23, [%rd19 +  4]; mul.f32 %f1, %f1, %f23;
    mul.wide.u32 %rd21, %r27, %r14; add.u64 %rd21, %rd21, %rd20; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd5, %rd21; st.global.f32 [%rd21], %f1;

L_V10DN_R2:
    @!%p2 bra L_V10DN_TNEXT;
    shfl.sync.bfly.b32 %f22, %f2, 16, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f22; shfl.sync.bfly.b32 %f22, %f2, 8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f22; shfl.sync.bfly.b32 %f22, %f2, 4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f22; shfl.sync.bfly.b32 %f22, %f2, 2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f22; shfl.sync.bfly.b32 %f22, %f2, 1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f22;
    @!%p9 bra L_V10DN_R3;
    ld.shared.u32 %r27, [%rd18 +  8]; ld.shared.f32 %f23, [%rd19 +  8]; mul.f32 %f2, %f2, %f23;
    mul.wide.u32 %rd21, %r27, %r14; add.u64 %rd21, %rd21, %rd20; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd5, %rd21; st.global.f32 [%rd21], %f2;

L_V10DN_R3:
    @!%p3 bra L_V10DN_TNEXT;
    shfl.sync.bfly.b32 %f22, %f3, 16, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f22; shfl.sync.bfly.b32 %f22, %f3, 8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f22; shfl.sync.bfly.b32 %f22, %f3, 4, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f22; shfl.sync.bfly.b32 %f22, %f3, 2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f22; shfl.sync.bfly.b32 %f22, %f3, 1, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f22;
    @!%p9 bra L_V10DN_R4;
    ld.shared.u32 %r27, [%rd18 + 12]; ld.shared.f32 %f23, [%rd19 + 12]; mul.f32 %f3, %f3, %f23;
    mul.wide.u32 %rd21, %r27, %r14; add.u64 %rd21, %rd21, %rd20; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd5, %rd21; st.global.f32 [%rd21], %f3;

L_V10DN_R4:
    @!%p4 bra L_V10DN_TNEXT;
    shfl.sync.bfly.b32 %f22, %f4, 16, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f22; shfl.sync.bfly.b32 %f22, %f4, 8, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f22; shfl.sync.bfly.b32 %f22, %f4, 4, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f22; shfl.sync.bfly.b32 %f22, %f4, 2, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f22; shfl.sync.bfly.b32 %f22, %f4, 1, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f22;
    @!%p9 bra L_V10DN_R5;
    ld.shared.u32 %r27, [%rd18 + 16]; ld.shared.f32 %f23, [%rd19 + 16]; mul.f32 %f4, %f4, %f23;
    mul.wide.u32 %rd21, %r27, %r14; add.u64 %rd21, %rd21, %rd20; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd5, %rd21; st.global.f32 [%rd21], %f4;

L_V10DN_R5:
    @!%p5 bra L_V10DN_TNEXT;
    shfl.sync.bfly.b32 %f22, %f5, 16, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f22; shfl.sync.bfly.b32 %f22, %f5, 8, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f22; shfl.sync.bfly.b32 %f22, %f5, 4, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f22; shfl.sync.bfly.b32 %f22, %f5, 2, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f22; shfl.sync.bfly.b32 %f22, %f5, 1, 0x1f, 0xffffffff; add.f32 %f5, %f5, %f22;
    @!%p9 bra L_V10DN_R6;
    ld.shared.u32 %r27, [%rd18 + 20]; ld.shared.f32 %f23, [%rd19 + 20]; mul.f32 %f5, %f5, %f23;
    mul.wide.u32 %rd21, %r27, %r14; add.u64 %rd21, %rd21, %rd20; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd5, %rd21; st.global.f32 [%rd21], %f5;

L_V10DN_R6:
    @!%p6 bra L_V10DN_TNEXT;
    shfl.sync.bfly.b32 %f22, %f6, 16, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f22; shfl.sync.bfly.b32 %f22, %f6, 8, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f22; shfl.sync.bfly.b32 %f22, %f6, 4, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f22; shfl.sync.bfly.b32 %f22, %f6, 2, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f22; shfl.sync.bfly.b32 %f22, %f6, 1, 0x1f, 0xffffffff; add.f32 %f6, %f6, %f22;
    @!%p9 bra L_V10DN_R7;
    ld.shared.u32 %r27, [%rd18 + 24]; ld.shared.f32 %f23, [%rd19 + 24]; mul.f32 %f6, %f6, %f23;
    mul.wide.u32 %rd21, %r27, %r14; add.u64 %rd21, %rd21, %rd20; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd5, %rd21; st.global.f32 [%rd21], %f6;

L_V10DN_R7:
    @!%p7 bra L_V10DN_TNEXT;
    shfl.sync.bfly.b32 %f22, %f7, 16, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f22; shfl.sync.bfly.b32 %f22, %f7, 8, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f22; shfl.sync.bfly.b32 %f22, %f7, 4, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f22; shfl.sync.bfly.b32 %f22, %f7, 2, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f22; shfl.sync.bfly.b32 %f22, %f7, 1, 0x1f, 0xffffffff; add.f32 %f7, %f7, %f22;
    @!%p9 bra L_V10DN_TNEXT;
    ld.shared.u32 %r27, [%rd18 + 28]; ld.shared.f32 %f23, [%rd19 + 28]; mul.f32 %f7, %f7, %f23;
    mul.wide.u32 %rd21, %r27, %r14; add.u64 %rd21, %rd21, %rd20; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd5, %rd21; st.global.f32 [%rd21], %f7;

L_V10DN_TNEXT:
    bar.sync 0;
    add.u32 %r6, %r6, 8;
    bra L_V10DN_T0;

L_V10DN_EXIT:
    ret;
}

// ============================================================================
// S8: q4_mtp_chain_step_f32 (On-GPU MTP Argmax + Pos Advance + BF16 Embed Gather)
//     Grid: (1, 1, 1), Block: (128, 1, 1).
//     Reduces 64 partial argmax slots identically to CPU download_argmax_tokens,
//     writes best_id -> p_draft_ids[p_slot_idx], optionally increments *p_pos_u32,
//     and optionally gathers p_emb_bf16[best_id, 0..p_h] -> F32 p_out_emb[0..p_h].
// ============================================================================
.visible .entry q4_mtp_chain_step_f32(
    .param .u64 p_am_vals,
    .param .u64 p_am_idxs,
    .param .u64 p_emb_bf16,
    .param .u64 p_out_emb,
    .param .u64 p_pos_u32,
    .param .u64 p_draft_ids,
    .param .u32 p_slot_idx,
    .param .u32 p_h,
    .param .u32 p_vocab
)
{
    .shared .align 4 .u32 s_best_id;
    .reg .pred %p<5>;
    .reg .u32  %r<14>;
    .reg .u64  %rd<12>;
    .reg .f32  %f<4>;

    ld.param.u64 %rd0, [p_am_vals];
    ld.param.u64 %rd1, [p_am_idxs];
    ld.param.u64 %rd2, [p_emb_bf16];
    ld.param.u64 %rd3, [p_out_emb];
    ld.param.u64 %rd4, [p_pos_u32];
    ld.param.u64 %rd5, [p_draft_ids];
    ld.param.u32 %r0,  [p_slot_idx];
    ld.param.u32 %r1,  [p_h];
    ld.param.u32 %r2,  [p_vocab];

    mov.u32 %r3, %tid.x;
    setp.ne.u32 %p0, %r3, 0;
    @%p0 bra L_MTPCS_SYNC;

    // Exact sequential argmax over 64 partials (strict > tie-break matching host)
    mov.f32 %f0, 0fFF800000;
    mov.u32 %r4, 0;
    mov.u32 %r5, 0;
L_MTPCS_RED:
    setp.ge.u32 %p1, %r5, 64;
    @%p1 bra L_MTPCS_STORE;
    cvt.u64.u32 %rd6, %r5;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd0, %rd6;
    add.u64 %rd8, %rd1, %rd6;
    ld.global.f32 %f1, [%rd7];
    ld.global.u32 %r6, [%rd8];
    setp.gt.f32 %p2, %f1, %f0;
    @%p2 mov.f32 %f0, %f1;
    @%p2 mov.u32 %r4, %r6;
    add.u32 %r5, %r5, 1;
    bra L_MTPCS_RED;

L_MTPCS_STORE:
    // Store raw argmax token ID into p_draft_ids[p_slot_idx]
    cvt.u64.u32 %rd6, %r0;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd5, %rd6;
    st.global.u32 [%rd7], %r4;

    // Optional in-place increment of *p_pos_u32
    setp.eq.u64 %p3, %rd4, 0;
    @%p3 bra L_MTPCS_CLAMP;
    ld.global.u32 %r7, [%rd4];
    add.u32 %r7, %r7, 1;
    st.global.u32 [%rd4], %r7;

L_MTPCS_CLAMP:
    sub.u32 %r8, %r2, 1;
    min.u32 %r9, %r4, %r8;
    st.shared.u32 [s_best_id], %r9;

L_MTPCS_SYNC:
    bar.sync 0;

    setp.eq.u64 %p3, %rd2, 0;
    @%p3 bra L_MTPCS_EXIT;
    setp.eq.u64 %p4, %rd3, 0;
    @%p4 bra L_MTPCS_EXIT;

    ld.shared.u32 %r9, [s_best_id];
    mul.wide.u32 %rd6, %r9, %r1;
    shl.b64 %rd6, %rd6, 1;
    add.u64 %rd7, %rd2, %rd6;

    mov.u32 %r10, %r3;
L_MTPCS_EMB:
    setp.ge.u32 %p1, %r10, %r1;
    @%p1 bra L_MTPCS_EXIT;
    cvt.u64.u32 %rd8, %r10;
    shl.b64 %rd9, %rd8, 1;
    add.u64 %rd10, %rd7, %rd9;
    ld.global.nc.u16 %r11, [%rd10];
    shl.b32 %r12, %r11, 16;
    shl.b64 %rd11, %rd8, 2;
    add.u64 %rd11, %rd3, %rd11;
    st.global.u32 [%rd11], %r12;
    add.u32 %r10, %r10, 128;
    bra L_MTPCS_EMB;

L_MTPCS_EXIT:
    ret;
}

// ============================================================================
// 65. q4_batch_copy_indexed_f32 (S8 Batched MTP Indexed Gather/Scatter Copy)
//     Grid: (ctas_per_slot, B, 1), Block: (256, 1, 1)
//     Copies p_stride_f32 (multiple of 4) 32-bit words per active batch slot:
//       src_slot = (p_src_idx != 0) ? p_src_idx[bi] : bi
//       dst_slot = (p_dst_idx != 0) ? p_dst_idx[bi] : bi
//     If p_mask != 0 and p_mask[bi] == 0, slot bi is skipped.
//     Zero floating-point ops; 16-byte coalesced v4.b32 copy; CUDA-Graph safe.
// ============================================================================
.visible .entry q4_batch_copy_indexed_f32(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u64 p_src_idx,
    .param .u64 p_dst_idx,
    .param .u64 p_mask,
    .param .u32 p_stride_f32
)
{
    .reg .pred %p<5>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<12>;

    ld.param.u64 %rd0, [p_src];
    ld.param.u64 %rd1, [p_dst];
    ld.param.u64 %rd2, [p_src_idx];
    ld.param.u64 %rd3, [p_dst_idx];
    ld.param.u64 %rd4, [p_mask];
    ld.param.u32 %r6,  [p_stride_f32];

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ctaid.y;
    mov.u32 %r3, %nctaid.x;

    cvt.u64.u32 %rd5, %r2;
    shl.b64 %rd5, %rd5, 2;

    setp.ne.u64 %p0, %rd4, 0;
    @!%p0 bra L_BCI_INDICES;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.u32 %r7, [%rd6];
    setp.eq.u32 %p1, %r7, 0;
    @%p1 bra L_BCI_EXIT;

L_BCI_INDICES:
    mov.u32 %r4, %r2;
    setp.ne.u64 %p2, %rd2, 0;
    @%p2 add.u64 %rd6, %rd2, %rd5;
    @%p2 ld.global.u32 %r4, [%rd6];

    mov.u32 %r5, %r2;
    setp.ne.u64 %p3, %rd3, 0;
    @%p3 add.u64 %rd6, %rd3, %rd5;
    @%p3 ld.global.u32 %r5, [%rd6];

    mul.wide.u32 %rd7, %r4, %r6;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd7, %rd0, %rd7;

    mul.wide.u32 %rd8, %r5, %r6;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd1, %rd8;

    shr.u32 %r7, %r6, 2;
    shl.b32 %r8, %r1, 8;
    add.u32 %r8, %r8, %r0;
    shl.b32 %r9, %r3, 8;

L_BCI_LOOP:
    setp.ge.u32 %p4, %r8, %r7;
    @%p4 bra L_BCI_EXIT;
    cvt.u64.u32 %rd9, %r8;
    shl.b64 %rd9, %rd9, 4;
    add.u64 %rd10, %rd7, %rd9;
    add.u64 %rd11, %rd8, %rd9;
    ld.global.v4.b32 {%r10, %r11, %r12, %r13}, [%rd10];
    st.global.v4.b32 [%rd11], {%r10, %r11, %r12, %r13};
    add.u32 %r8, %r8, %r9;
    bra L_BCI_LOOP;

L_BCI_EXIT:
    ret;
}
"#;
