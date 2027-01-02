//! Svila Tiered KV Decode Block Cache & Exact Parallel Top-512 PTX Kernels (`ptx_svila.rs`).
//!
//! Strictly additive PTX 8.0 (`sm_80+`) module (leaves all frozen PTX modules byte-for-byte
//! unchanged; covered by `scripts/check_ptxas_all.py` across `sm_80..sm_120a`).
//!
//! Hardened from prototype `svila.ptx`:
//! - Replaced 16-byte `ld.global.v4.f32` score loads in `svila_sel_hist`, `svila_sel_count`,
//!   and `svila_sel_compact` with per-element bounds-guarded scalar `ld.global.f32` loads so
//!   arbitrary `stride` (including `stride % 4 != 0` tail prefill tiles) and arbitrary `rV`
//!   never trigger `CUDA_ERROR_MISALIGNED_ADDRESS` or out-of-bounds tail reads.
//! - Formally verified in `proofs/svila_tiered_kv_safety.lean`.

pub const PTX_SVILA_SRC: &str = r#"// Svila decode-time block cache. Five kernels, no floating-point arithmetic: they only move bytes and ids.
.version 8.0
.target sm_80
.address_size 64

// ---------------------------------------------------------------------------------------------
// svila_begin: one CTA per layer (64 threads, supports m <= 64 rows across B >= 1 slots).
// Advances the step clock, clears the miss list, and drops cache entries for the exact physical
// 4-token block `phys_b4 = (bt[sid * max_blocks + (pos >> 6)] << 4) | ((pos >> 2) & 15)`
// written by every row `tid < m` (covers multi-user B > 1 and speculative rollback cleanly;
// formally proved in `proofs/svila_batched_chunked_rope_safety.lean`).
// ---------------------------------------------------------------------------------------------
.visible .entry svila_begin(
    .param .u64 p_ctl, .param .u64 p_map, .param .u64 p_stride, .param .u64 p_pos,
    .param .u64 p_sids, .param .u64 p_bt, .param .u32 p_max_blocks, .param .u32 p_m, .param .u32 p_nb4)
{
    .reg .u32 %r<20>;
    .reg .u64 %rd<16>;
    .reg .pred %p<6>;
    ld.param.u64 %rd0, [p_ctl];
    ld.param.u64 %rd1, [p_map];
    ld.param.u64 %rd2, [p_stride];
    ld.param.u64 %rd3, [p_pos];
    ld.param.u64 %rd4, [p_sids];
    ld.param.u64 %rd5, [p_bt];
    ld.param.u32 %r0, [p_max_blocks];
    ld.param.u32 %r1, [p_m];
    ld.param.u32 %r2, [p_nb4];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    setp.ne.u32 %p0, %r4, 0;
    @%p0 bra L_INV;
    mul.wide.u32 %rd6, %r3, 32;
    add.u64 %rd6, %rd0, %rd6;
    ld.global.u32 %r5, [%rd6];
    add.u32 %r5, %r5, 1;
    st.global.u32 [%rd6], %r5;
    mov.u32 %r6, 0;
    st.global.u32 [%rd6+4], %r6;
    ld.global.u32 %r7, [%rd6+24];
    add.u32 %r7, %r7, 1;
    st.global.u32 [%rd6+24], %r7;
L_INV:
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra L_END;
    mul.wide.u32 %rd7, %r4, 4;
    add.u64 %rd8, %rd3, %rd7;
    ld.global.u32 %r8, [%rd8];           // pos[row]
    add.u64 %rd9, %rd4, %rd7;
    ld.global.u32 %r9, [%rd9];           // sid[row]
    shr.u32 %r10, %r8, 2;                // logical_b4 = pos >> 2
    shr.u32 %r11, %r10, 4;               // logical_page = pos >> 6
    setp.ge.u32 %p2, %r11, %r0;
    @%p2 bra L_END;
    mul.lo.u32 %r12, %r9, %r0;
    add.u32 %r12, %r12, %r11;
    mul.wide.u32 %rd10, %r12, 4;
    add.u64 %rd10, %rd5, %rd10;
    ld.global.u32 %r13, [%rd10];         // phys_page
    shl.b32 %r14, %r13, 4;
    and.b32 %r15, %r10, 15;
    or.b32 %r14, %r14, %r15;             // phys_b4
    setp.ge.u32 %p3, %r14, %r2;
    @%p3 bra L_END;
    cvt.u64.u32 %rd11, %r3;
    mul.lo.u64 %rd11, %rd11, %rd2;
    add.u64 %rd11, %rd1, %rd11;
    mul.wide.u32 %rd12, %r14, 4;
    add.u64 %rd11, %rd11, %rd12;
    mov.u32 %r16, 0;
    st.global.u32 [%rd11], %r16;
L_END:
    ret;
}

// ---------------------------------------------------------------------------------------------
// svila_probe: one CTA per query row (m <= 64 across B >= 1 slots), one thread per selected
// block. Translates logical block id to physical 4-token block id `phys_b4` via `bt[sid]`:
// hits refresh their stamp; the first thread seeing a missing `phys_b4` claims it and appends
// `phys_b4` to `p_miss`. Shared prefix pages deduplicate automatically across slots.
// ---------------------------------------------------------------------------------------------
.visible .entry svila_probe(
    .param .u64 p_topk, .param .u64 p_map, .param .u64 p_stamp, .param .u64 p_miss,
    .param .u64 p_ctl, .param .u64 p_pos, .param .u64 p_sids, .param .u64 p_bt,
    .param .u32 p_max_blocks, .param .u32 p_nb4)
{
    .reg .u32 %r<24>;
    .reg .u64 %rd<20>;
    .reg .pred %p<8>;
    ld.param.u64 %rd0, [p_topk];
    ld.param.u64 %rd1, [p_map];
    ld.param.u64 %rd2, [p_stamp];
    ld.param.u64 %rd3, [p_miss];
    ld.param.u64 %rd4, [p_ctl];
    ld.param.u64 %rd5, [p_pos];
    ld.param.u64 %rd12, [p_sids];
    ld.param.u64 %rd13, [p_bt];
    ld.param.u32 %r12, [p_max_blocks];
    ld.param.u32 %r13, [p_nb4];
    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd6, %r0, 4;
    add.u64 %rd14, %rd5, %rd6;
    ld.global.u32 %r2, [%rd14];          // pos[row]
    add.u32 %r2, %r2, 1;
    shr.u32 %r2, %r2, 2;
    min.u32 %r2, %r2, 512;
    setp.ge.u32 %p0, %r1, %r2;
    @%p0 bra L_END;
    add.u64 %rd15, %rd12, %rd6;
    ld.global.u32 %r14, [%rd15];         // sid[row]
    shl.b32 %r3, %r0, 9;
    add.u32 %r3, %r3, %r1;
    mul.wide.u32 %rd7, %r3, 4;
    add.u64 %rd7, %rd0, %rd7;
    ld.global.u32 %r4, [%rd7];           // logical_b4
    shr.u32 %r15, %r4, 4;                // logical_page
    setp.ge.u32 %p4, %r15, %r12;
    @%p4 bra L_END;
    mul.lo.u32 %r16, %r14, %r12;
    add.u32 %r16, %r16, %r15;
    mul.wide.u32 %rd16, %r16, 4;
    add.u64 %rd16, %rd13, %rd16;
    ld.global.u32 %r17, [%rd16];         // phys_page
    shl.b32 %r18, %r17, 4;
    and.b32 %r19, %r4, 15;
    or.b32 %r4, %r18, %r19;              // phys_b4
    setp.ge.u32 %p5, %r4, %r13;
    @%p5 bra L_END;
    mul.wide.u32 %rd8, %r4, 4;
    add.u64 %rd8, %rd1, %rd8;
    ld.global.u32 %r5, [%rd8];
    setp.eq.u32 %p1, %r5, 0;
    @%p1 bra L_MISS;
    setp.eq.u32 %p2, %r5, 0xffffffff;
    @%p2 bra L_END;
    sub.u32 %r5, %r5, 1;
    mul.wide.u32 %rd9, %r5, 4;
    add.u64 %rd9, %rd2, %rd9;
    ld.global.u32 %r6, [%rd4];
    st.global.u32 [%rd9], %r6;
    bra L_END;
L_MISS:
    mov.u32 %r7, 0;
    mov.u32 %r8, 0xffffffff;
    atom.global.cas.b32 %r9, [%rd8], %r7, %r8;
    setp.ne.u32 %p3, %r9, 0;
    @%p3 bra L_END;
    mov.u32 %r10, 1;
    atom.global.add.u32 %r11, [%rd4+4], %r10;
    mul.wide.u32 %rd10, %r11, 4;
    add.u64 %rd10, %rd3, %rd10;
    st.global.u32 [%rd10], %r4;
L_END:
    ret;
}

// ---------------------------------------------------------------------------------------------
// svila_assign: one CTA, 512 threads. Walks a clock hand over the slots and hands the n-th free
// slot to the n-th miss. A slot is free when it was not used for `age` steps; a second lap accepts
// any slot that this step does not use. Slots used in this step are never taken.
// ---------------------------------------------------------------------------------------------
.visible .entry svila_assign(
    .param .u64 p_map, .param .u64 p_owner, .param .u64 p_stamp, .param .u64 p_miss, .param .u64 p_slot, .param .u64 p_ctl,
    .param .u32 p_slots, .param .u32 p_age)
{
    .shared .align 4 .b8 s_cnt[64];
    .reg .u32 %r<48>;
    .reg .u64 %rd<24>;
    .reg .pred %p<12>;
    ld.param.u64 %rd0, [p_map];
    ld.param.u64 %rd1, [p_owner];
    ld.param.u64 %rd2, [p_stamp];
    ld.param.u64 %rd3, [p_miss];
    ld.param.u64 %rd4, [p_slot];
    ld.param.u64 %rd5, [p_ctl];
    ld.param.u32 %r0, [p_slots];
    ld.param.u32 %r1, [p_age];
    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, 1;
    shl.b32 %r5, %r5, %r4;
    sub.u32 %r5, %r5, 1;                 // lanes below me
    ld.global.u32 %r10, [%rd5];          // now
    ld.global.u32 %r11, [%rd5+4];        // misses
    ld.global.u32 %r17, [%rd5+8];        // clock hand
    setp.eq.u32 %p0, %r11, 0;
    @%p0 bra L_EXIT;
    mov.u32 %r13, 0;                     // served
    mov.u32 %r14, 0;                     // slots walked in this lap
    mov.u32 %r16, 0;                     // lap
    mov.u64 %rd6, s_cnt;
    mul.wide.u32 %rd7, %r3, 4;
    add.u64 %rd7, %rd6, %rd7;
L_LOOP:
    add.u32 %r20, %r17, %r2;
    setp.ge.u32 %p1, %r20, %r0;
    @%p1 sub.u32 %r20, %r20, %r0;
    mul.wide.u32 %rd8, %r20, 4;
    add.u64 %rd9, %rd2, %rd8;
    ld.volatile.global.u32 %r21, [%rd9];
    sub.u32 %r22, %r10, %r21;
    setp.gt.u32 %p2, %r22, %r1;
    vote.sync.ballot.b32 %r23, %p2, 0xffffffff;
    popc.b32 %r24, %r23;
    and.b32 %r25, %r23, %r5;
    popc.b32 %r25, %r25;
    setp.eq.u32 %p3, %r4, 0;
    @%p3 st.shared.u32 [%rd7], %r24;
    bar.sync 0;
    mov.u32 %r26, %r25;                  // rank of this slot among the free ones
    mov.u32 %r27, 0;                     // free slots in this window
    ld.shared.u32 %r28, [%rd6+0];
    add.u32 %r27, %r27, %r28;
    setp.gt.u32 %p3, %r3, 0;
    @%p3 add.u32 %r26, %r26, %r28;
    ld.shared.u32 %r28, [%rd6+4];
    add.u32 %r27, %r27, %r28;
    setp.gt.u32 %p3, %r3, 1;
    @%p3 add.u32 %r26, %r26, %r28;
    ld.shared.u32 %r28, [%rd6+8];
    add.u32 %r27, %r27, %r28;
    setp.gt.u32 %p3, %r3, 2;
    @%p3 add.u32 %r26, %r26, %r28;
    ld.shared.u32 %r28, [%rd6+12];
    add.u32 %r27, %r27, %r28;
    setp.gt.u32 %p3, %r3, 3;
    @%p3 add.u32 %r26, %r26, %r28;
    ld.shared.u32 %r28, [%rd6+16];
    add.u32 %r27, %r27, %r28;
    setp.gt.u32 %p3, %r3, 4;
    @%p3 add.u32 %r26, %r26, %r28;
    ld.shared.u32 %r28, [%rd6+20];
    add.u32 %r27, %r27, %r28;
    setp.gt.u32 %p3, %r3, 5;
    @%p3 add.u32 %r26, %r26, %r28;
    ld.shared.u32 %r28, [%rd6+24];
    add.u32 %r27, %r27, %r28;
    setp.gt.u32 %p3, %r3, 6;
    @%p3 add.u32 %r26, %r26, %r28;
    ld.shared.u32 %r28, [%rd6+28];
    add.u32 %r27, %r27, %r28;
    setp.gt.u32 %p3, %r3, 7;
    @%p3 add.u32 %r26, %r26, %r28;
    ld.shared.u32 %r28, [%rd6+32];
    add.u32 %r27, %r27, %r28;
    setp.gt.u32 %p3, %r3, 8;
    @%p3 add.u32 %r26, %r26, %r28;
    ld.shared.u32 %r28, [%rd6+36];
    add.u32 %r27, %r27, %r28;
    setp.gt.u32 %p3, %r3, 9;
    @%p3 add.u32 %r26, %r26, %r28;
    ld.shared.u32 %r28, [%rd6+40];
    add.u32 %r27, %r27, %r28;
    setp.gt.u32 %p3, %r3, 10;
    @%p3 add.u32 %r26, %r26, %r28;
    ld.shared.u32 %r28, [%rd6+44];
    add.u32 %r27, %r27, %r28;
    setp.gt.u32 %p3, %r3, 11;
    @%p3 add.u32 %r26, %r26, %r28;
    ld.shared.u32 %r28, [%rd6+48];
    add.u32 %r27, %r27, %r28;
    setp.gt.u32 %p3, %r3, 12;
    @%p3 add.u32 %r26, %r26, %r28;
    ld.shared.u32 %r28, [%rd6+52];
    add.u32 %r27, %r27, %r28;
    setp.gt.u32 %p3, %r3, 13;
    @%p3 add.u32 %r26, %r26, %r28;
    ld.shared.u32 %r28, [%rd6+56];
    add.u32 %r27, %r27, %r28;
    setp.gt.u32 %p3, %r3, 14;
    @%p3 add.u32 %r26, %r26, %r28;
    ld.shared.u32 %r28, [%rd6+60];
    add.u32 %r27, %r27, %r28;
    setp.gt.u32 %p3, %r3, 15;
    @%p3 add.u32 %r26, %r26, %r28;
    add.u32 %r29, %r13, %r26;
    setp.lt.u32 %p4, %r29, %r11;
    and.pred %p4, %p4, %p2;
    @!%p4 bra L_SKIP;
    add.u64 %rd10, %rd1, %rd8;
    ld.global.u32 %r30, [%rd10];
    add.u32 %r31, %r20, 1;
    setp.eq.u32 %p5, %r30, 0xffffffff;
    @%p5 bra L_NOOLD;
    mul.wide.u32 %rd11, %r30, 4;
    add.u64 %rd11, %rd0, %rd11;
    ld.volatile.global.u32 %r32, [%rd11];
    setp.eq.u32 %p6, %r32, %r31;
    mov.u32 %r33, 0;
    @%p6 st.global.u32 [%rd11], %r33;
L_NOOLD:
    mul.wide.u32 %rd12, %r29, 4;
    add.u64 %rd13, %rd3, %rd12;
    ld.global.u32 %r34, [%rd13];
    st.global.u32 [%rd10], %r34;
    mul.wide.u32 %rd14, %r34, 4;
    add.u64 %rd14, %rd0, %rd14;
    st.global.u32 [%rd14], %r31;
    st.global.u32 [%rd9], %r10;
    add.u64 %rd15, %rd4, %rd12;
    st.global.u32 [%rd15], %r20;
L_SKIP:
    bar.sync 0;
    add.u32 %r13, %r13, %r27;
    add.u32 %r14, %r14, 512;
    add.u32 %r17, %r17, 512;
    setp.ge.u32 %p7, %r17, %r0;
    @%p7 sub.u32 %r17, %r17, %r0;
    setp.ge.u32 %p8, %r13, %r11;
    @%p8 bra L_DONE;
    setp.lt.u32 %p9, %r14, %r0;
    @%p9 bra L_LOOP;
    add.u32 %r16, %r16, 1;
    mov.u32 %r14, 0;
    mov.u32 %r1, 0;
    setp.lt.u32 %p10, %r16, 3;
    @%p10 bra L_LOOP;
    setp.eq.u32 %p11, %r2, 0;
    mov.u32 %r35, 1;
    @%p11 st.global.u32 [%rd5+12], %r35;
L_DONE:
    setp.eq.u32 %p11, %r2, 0;
    @!%p11 bra L_EXIT;
    st.global.u32 [%rd5+8], %r17;
    ld.global.u32 %r36, [%rd5+16];
    add.u32 %r36, %r36, %r11;
    st.global.u32 [%rd5+16], %r36;
L_EXIT:
    ret;
}

// ---------------------------------------------------------------------------------------------
// svila_copy: one CTA per possible miss. `p_miss[cta]` already stores the physical 4-token
// block id `phys_b4 = (phys_page << 4) | sub_b4`, so copies one 4-token block (4 KiB of K and V
// plus 64 B of scales) directly from host memory to its VRAM cache slot across any batch size B.
// ---------------------------------------------------------------------------------------------
.visible .entry svila_copy(
    .param .u64 p_miss, .param .u64 p_slot, .param .u64 p_ctl,
    .param .u64 p_hk, .param .u64 p_hv, .param .u64 p_hks, .param .u64 p_hvs,
    .param .u64 p_gk, .param .u64 p_gv, .param .u64 p_gks, .param .u64 p_gvs)
{
    .reg .u32 %r<24>;
    .reg .u64 %rd<32>;
    .reg .pred %p<4>;
    ld.param.u64 %rd0, [p_ctl];
    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    ld.global.u32 %r2, [%rd0+4];
    setp.ge.u32 %p0, %r0, %r2;
    @%p0 bra L_END;
    ld.param.u64 %rd1, [p_miss];
    ld.param.u64 %rd2, [p_slot];
    ld.param.u64 %rd4, [p_hk];
    ld.param.u64 %rd5, [p_hv];
    ld.param.u64 %rd6, [p_hks];
    ld.param.u64 %rd7, [p_hvs];
    ld.param.u64 %rd8, [p_gk];
    ld.param.u64 %rd9, [p_gv];
    ld.param.u64 %rd10, [p_gks];
    ld.param.u64 %rd11, [p_gvs];
    mul.wide.u32 %rd12, %r0, 4;
    add.u64 %rd13, %rd1, %rd12;
    ld.global.u32 %r6, [%rd13];          // phys_b4
    add.u64 %rd13, %rd2, %rd12;
    ld.global.u32 %r4, [%rd13];          // cache slot
    shl.b32 %r8, %r1, 4;
    cvt.u64.u32 %rd15, %r8;
    mul.wide.u32 %rd16, %r6, 2048;
    add.u64 %rd16, %rd16, %rd15;
    mul.wide.u32 %rd17, %r4, 2048;
    add.u64 %rd17, %rd17, %rd15;
    add.u64 %rd18, %rd4, %rd16;
    add.u64 %rd19, %rd5, %rd16;
    add.u64 %rd20, %rd8, %rd17;
    add.u64 %rd21, %rd9, %rd17;
    ld.global.v4.u32 {%r10, %r11, %r12, %r13}, [%rd18];
    ld.global.v4.u32 {%r14, %r15, %r16, %r17}, [%rd19];
    st.global.v4.u32 [%rd20], {%r10, %r11, %r12, %r13};
    st.global.v4.u32 [%rd21], {%r14, %r15, %r16, %r17};
    setp.ge.u32 %p1, %r1, 2;
    @%p1 bra L_END;
    mul.wide.u32 %rd22, %r6, 32;
    add.u64 %rd22, %rd22, %rd15;
    mul.wide.u32 %rd23, %r4, 32;
    add.u64 %rd23, %rd23, %rd15;
    add.u64 %rd24, %rd6, %rd22;
    add.u64 %rd25, %rd7, %rd22;
    add.u64 %rd26, %rd10, %rd23;
    add.u64 %rd27, %rd11, %rd23;
    ld.global.v4.u32 {%r10, %r11, %r12, %r13}, [%rd24];
    ld.global.v4.u32 {%r14, %r15, %r16, %r17}, [%rd25];
    st.global.v4.u32 [%rd26], {%r10, %r11, %r12, %r13};
    st.global.v4.u32 [%rd27], {%r14, %r15, %r16, %r17};
L_END:
    ret;
}

// ---------------------------------------------------------------------------------------------
// svila_remap: one CTA per query row (m <= 64 across B >= 1 slots). Rewrites logical block ids
// via `phys_b4 -> cache_slot` into virtual ids `v0 + slot` in exact order, and refreshes the
// 0-3 tail tokens of row `r` into slot `sid`'s dedicated tail page `((hot_pages + sid) << 6) | (tok & 63)`.
// ---------------------------------------------------------------------------------------------
.visible .entry svila_remap(
    .param .u64 p_topk, .param .u64 p_map, .param .u64 p_out, .param .u64 p_pos,
    .param .u64 p_sids, .param .u64 p_bt, .param .u32 p_max_blocks,
    .param .u64 p_hk, .param .u64 p_hv, .param .u64 p_hks, .param .u64 p_hvs,
    .param .u64 p_gk, .param .u64 p_gv, .param .u64 p_gks, .param .u64 p_gvs,
    .param .u32 p_v0, .param .u32 p_hot_pages)
{
    .reg .u32 %r<40>;
    .reg .u64 %rd<44>;
    .reg .pred %p<6>;
    ld.param.u64 %rd0, [p_topk];
    ld.param.u64 %rd1, [p_map];
    ld.param.u64 %rd2, [p_out];
    ld.param.u64 %rd3, [p_pos];
    ld.param.u64 %rd32, [p_sids];
    ld.param.u64 %rd9, [p_bt];
    ld.param.u32 %r32, [p_max_blocks];
    ld.param.u32 %r0, [p_v0];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd4, %r1, 4;
    add.u64 %rd33, %rd3, %rd4;
    ld.global.u32 %r3, [%rd33];          // pos[row]
    add.u64 %rd34, %rd32, %rd4;
    ld.global.u32 %r33, [%rd34];         // sid[row]
    mul.lo.u32 %r34, %r33, %r32;         // sid * max_blocks
    add.u32 %r3, %r3, 1;                 // tokens visible to this row
    shr.u32 %r4, %r3, 2;
    min.u32 %r4, %r4, 512;
    setp.ge.u32 %p0, %r2, %r4;
    @%p0 bra L_TAIL;
    shl.b32 %r5, %r1, 9;
    add.u32 %r5, %r5, %r2;
    mul.wide.u32 %rd5, %r5, 4;
    add.u64 %rd6, %rd0, %rd5;
    ld.global.u32 %r6, [%rd6];           // logical_b4
    shr.u32 %r35, %r6, 4;                // logical_page
    add.u32 %r36, %r34, %r35;
    mul.wide.u32 %rd35, %r36, 4;
    add.u64 %rd35, %rd9, %rd35;
    ld.global.u32 %r37, [%rd35];         // phys_page
    shl.b32 %r37, %r37, 4;
    and.b32 %r38, %r6, 15;
    or.b32 %r6, %r37, %r38;              // phys_b4
    mul.wide.u32 %rd7, %r6, 4;
    add.u64 %rd7, %rd1, %rd7;
    ld.global.u32 %r7, [%rd7];
    add.u32 %r7, %r7, %r0;
    sub.u32 %r7, %r7, 1;
    add.u64 %rd8, %rd2, %rd5;
    st.global.u32 [%rd8], %r7;
L_TAIL:
    and.b32 %r8, %r3, 3;
    shr.u32 %r9, %r2, 5;                 // tail row
    and.b32 %r10, %r2, 31;               // 16-byte column
    setp.ge.u32 %p1, %r9, %r8;
    @%p1 bra L_END;
    ld.param.u64 %rd10, [p_hk];
    ld.param.u64 %rd11, [p_hv];
    ld.param.u64 %rd12, [p_hks];
    ld.param.u64 %rd13, [p_hvs];
    ld.param.u64 %rd14, [p_gk];
    ld.param.u64 %rd15, [p_gv];
    ld.param.u64 %rd16, [p_gks];
    ld.param.u64 %rd17, [p_gvs];
    ld.param.u32 %r11, [p_hot_pages];
    sub.u32 %r12, %r3, %r8;
    add.u32 %r12, %r12, %r9;             // absolute token
    shr.u32 %r13, %r12, 6;               // logical_page
    add.u32 %r36, %r34, %r13;            // sid * max_blocks + logical_page
    mul.wide.u32 %rd18, %r36, 4;
    add.u64 %rd18, %rd9, %rd18;
    ld.global.u32 %r14, [%rd18];         // phys_page
    shl.b32 %r14, %r14, 6;
    and.b32 %r15, %r12, 63;
    or.b32 %r14, %r14, %r15;             // host row
    add.u32 %r16, %r11, %r33;            // hot_pages + sid
    shl.b32 %r16, %r16, 6;
    or.b32 %r16, %r16, %r15;             // per-slot tail cache row
    shl.b32 %r17, %r10, 4;
    cvt.u64.u32 %rd19, %r17;
    mul.wide.u32 %rd20, %r14, 512;
    add.u64 %rd20, %rd20, %rd19;
    mul.wide.u32 %rd21, %r16, 512;
    add.u64 %rd21, %rd21, %rd19;
    add.u64 %rd22, %rd10, %rd20;
    add.u64 %rd23, %rd11, %rd20;
    add.u64 %rd24, %rd14, %rd21;
    add.u64 %rd25, %rd15, %rd21;
    ld.global.v4.u32 {%r20, %r21, %r22, %r23}, [%rd22];
    ld.global.v4.u32 {%r24, %r25, %r26, %r27}, [%rd23];
    st.global.v4.u32 [%rd24], {%r20, %r21, %r22, %r23};
    st.global.v4.u32 [%rd25], {%r24, %r25, %r26, %r27};
    setp.ne.u32 %p2, %r10, 0;
    @%p2 bra L_END;
    mul.wide.u32 %rd26, %r14, 8;
    mul.wide.u32 %rd27, %r16, 8;
    add.u64 %rd28, %rd12, %rd26;
    add.u64 %rd29, %rd13, %rd26;
    add.u64 %rd30, %rd16, %rd27;
    add.u64 %rd31, %rd17, %rd27;
    ld.global.v2.u32 {%r20, %r21}, [%rd28];
    ld.global.v2.u32 {%r22, %r23}, [%rd29];
    st.global.v2.u32 [%rd30], {%r20, %r21};
    st.global.v2.u32 [%rd31], {%r22, %r23};
L_END:
    ret;
}

// =============================================================================================
// Exact parallel top-k over the block index. Cocoon's selector is one thread group that reads all
// scores five times, which is ideal up to ~48K blocks and dominates the step beyond that. These
// kernels first cut the field down with a monotone histogram: every block in a bin above the cut is
// kept, and the bins above the cut hold at least 512 blocks, so no winner (ties included) can be
// lost. Cocoon's own selector then picks the exact 512 out of the few survivors.
// =============================================================================================
.visible .entry svila_sel_hist(
    .param .u64 p_sc, .param .u64 p_pos, .param .u64 p_hist, .param .u64 p_thr,
    .param .u32 p_stride, .param .u32 p_off, .param .u32 p_bat)
{
    .shared .align 4 .b8 s_h[1024];
    .reg .u32 %r<64>, %rM, %rG, %rT, %rW, %rL, %rS, %rO, %rB, %rV, %rP;
    .reg .u64 %rd<40>, %rdPos, %rdThr;
    .reg .f32 %f<16>, %fT, %fLo, %fSc, %fTh;
    .reg .pred %p<16>;
    mov.u32 %rG, %ctaid.x;
    mov.u32 %rM, %ctaid.y;
    mov.u32 %rT, %tid.x;
    shr.u32 %rW, %rT, 5;
    and.b32 %rL, %rT, 31;
    ld.param.u64 %rd0, [p_sc];
    ld.param.u64 %rdPos, [p_pos];
    ld.param.u64 %rd1, [p_hist];
    ld.param.u64 %rdThr, [p_thr];
    ld.param.u32 %rS, [p_stride];
    ld.param.u32 %rO, [p_off];
    ld.param.u32 %rB, [p_bat];
    setp.ne.u32 %p0, %rB, 0;
    mov.u32 %r5, 0;
    @%p0 mov.u32 %r5, %rM;
    mul.wide.u32 %rd20, %r5, 4;
    add.u64 %rd20, %rdPos, %rd20;
    ld.global.u32 %rP, [%rd20];
    @!%p0 add.u32 %rP, %rP, %rO;
    @!%p0 add.u32 %rP, %rP, %rM;
    add.u32 %rV, %rP, 1;
    shr.u32 %rV, %rV, 2;
    min.u32 %rV, %rV, %rS;               // visible blocks
    setp.le.u32 %p2, %rV, 512;
    @%p2 bra L_END;
    shl.b32 %r12, %rG, 10;
    setp.ge.u32 %p2, %r12, %rV;
    @%p2 bra L_END;
    mov.u64 %rd2, s_h;
    mul.wide.u32 %rd3, %rT, 4;
    add.u64 %rd3, %rd2, %rd3;
    mov.u32 %r13, 0;
    st.shared.u32 [%rd3], %r13;
    bar.sync 0;
    ld.global.f32 %fTh, [%rdThr];
    mul.rn.f32 %fLo, %fTh, 0f3F000000;    // bins cover [0.5, 2.0] x last threshold
    mul.rn.f32 %fSc, %fTh, 0f3FC00000;
    mov.f32 %fT, 0f43800000;
    div.rn.f32 %fSc, %fT, %fSc;
    shl.b32 %r10, %rG, 10;
    shl.b32 %r11, %rT, 2;
    add.u32 %r10, %r10, %r11;            // first of my four blocks
    mul.wide.u32 %rd21, %rM, %rS;
    cvt.u64.u32 %rd22, %r10;
    add.u64 %rd21, %rd21, %rd22;
    shl.b64 %rd21, %rd21, 2;
    add.u64 %rd21, %rd0, %rd21;
    mov.f32 %f0, 0fBF800000;
    mov.f32 %f1, %f0;
    mov.f32 %f2, %f0;
    mov.f32 %f3, %f0;
    setp.lt.u32 %p1, %r10, %rV;
    @%p1 ld.global.f32 %f0, [%rd21+0];
    add.u32 %r14, %r10, 1;
    setp.lt.u32 %p1, %r14, %rV;
    @%p1 ld.global.f32 %f1, [%rd21+4];
    add.u32 %r14, %r10, 2;
    setp.lt.u32 %p1, %r14, %rV;
    @%p1 ld.global.f32 %f2, [%rd21+8];
    add.u32 %r14, %r10, 3;
    setp.lt.u32 %p1, %r14, %rV;
    @%p1 ld.global.f32 %f3, [%rd21+12];
    add.u32 %r14, %r10, 0;
    setp.lt.u32 %p3, %r14, %rV;
    sub.rn.f32 %fT, %f0, %fLo;
    mul.rn.f32 %fT, %fT, %fSc;
    max.f32 %fT, %fT, 0f00000000;
    min.f32 %fT, %fT, 0f437F0000;
    cvt.rzi.u32.f32 %r15, %fT;
    mul.wide.u32 %rd4, %r15, 4;
    add.u64 %rd4, %rd2, %rd4;
    mov.u32 %r16, 1;
    @%p3 atom.shared.add.u32 %r17, [%rd4], %r16;
    add.u32 %r14, %r10, 1;
    setp.lt.u32 %p3, %r14, %rV;
    sub.rn.f32 %fT, %f1, %fLo;
    mul.rn.f32 %fT, %fT, %fSc;
    max.f32 %fT, %fT, 0f00000000;
    min.f32 %fT, %fT, 0f437F0000;
    cvt.rzi.u32.f32 %r15, %fT;
    mul.wide.u32 %rd4, %r15, 4;
    add.u64 %rd4, %rd2, %rd4;
    mov.u32 %r16, 1;
    @%p3 atom.shared.add.u32 %r17, [%rd4], %r16;
    add.u32 %r14, %r10, 2;
    setp.lt.u32 %p3, %r14, %rV;
    sub.rn.f32 %fT, %f2, %fLo;
    mul.rn.f32 %fT, %fT, %fSc;
    max.f32 %fT, %fT, 0f00000000;
    min.f32 %fT, %fT, 0f437F0000;
    cvt.rzi.u32.f32 %r15, %fT;
    mul.wide.u32 %rd4, %r15, 4;
    add.u64 %rd4, %rd2, %rd4;
    mov.u32 %r16, 1;
    @%p3 atom.shared.add.u32 %r17, [%rd4], %r16;
    add.u32 %r14, %r10, 3;
    setp.lt.u32 %p3, %r14, %rV;
    sub.rn.f32 %fT, %f3, %fLo;
    mul.rn.f32 %fT, %fT, %fSc;
    max.f32 %fT, %fT, 0f00000000;
    min.f32 %fT, %fT, 0f437F0000;
    cvt.rzi.u32.f32 %r15, %fT;
    mul.wide.u32 %rd4, %r15, 4;
    add.u64 %rd4, %rd2, %rd4;
    mov.u32 %r16, 1;
    @%p3 atom.shared.add.u32 %r17, [%rd4], %r16;
    bar.sync 0;
    ld.shared.u32 %r18, [%rd3];
    setp.eq.u32 %p4, %r18, 0;
    @%p4 bra L_END;
    shl.b32 %r19, %rM, 8;
    add.u32 %r19, %r19, %rT;
    mul.wide.u32 %rd5, %r19, 4;
    add.u64 %rd5, %rd1, %rd5;
    atom.global.add.u32 %r20, [%rd5], %r18;
L_END:
    ret;
}

.visible .entry svila_sel_cut(.param .u64 p_hist, .param .u64 p_cut)
{
    .shared .align 4 .b8 s_w[32];
    .reg .u32 %r<64>, %rM, %rG, %rT, %rW, %rL, %rS, %rO, %rB, %rV, %rP;
    .reg .u64 %rd<40>, %rdPos, %rdThr;
    .reg .f32 %f<16>, %fT, %fLo, %fSc, %fTh;
    .reg .pred %p<16>;
    mov.u32 %rG, %ctaid.x;
    mov.u32 %rM, %ctaid.y;
    mov.u32 %rT, %tid.x;
    shr.u32 %rW, %rT, 5;
    and.b32 %rL, %rT, 31;
    ld.param.u64 %rd0, [p_hist];
    ld.param.u64 %rd1, [p_cut];
    mov.u32 %r1, 255;
    sub.u32 %r1, %r1, %rT;               // bins from high to low
    shl.b32 %r2, %rG, 8;                 // row = ctaid.x here
    add.u32 %r2, %r2, %r1;
    mul.wide.u32 %rd2, %r2, 4;
    add.u64 %rd2, %rd0, %rd2;
    ld.global.u32 %r3, [%rd2];
    mov.u32 %r4, 0;
    st.global.u32 [%rd2], %r4;
    mov.u32 %r5, %r3;
    shfl.sync.up.b32 %r6, %r5, 1, 0, 0xffffffff;
    setp.ge.u32 %p1, %rL, 1;
    @%p1 add.u32 %r5, %r5, %r6;
    shfl.sync.up.b32 %r6, %r5, 2, 0, 0xffffffff;
    setp.ge.u32 %p1, %rL, 2;
    @%p1 add.u32 %r5, %r5, %r6;
    shfl.sync.up.b32 %r6, %r5, 4, 0, 0xffffffff;
    setp.ge.u32 %p1, %rL, 4;
    @%p1 add.u32 %r5, %r5, %r6;
    shfl.sync.up.b32 %r6, %r5, 8, 0, 0xffffffff;
    setp.ge.u32 %p1, %rL, 8;
    @%p1 add.u32 %r5, %r5, %r6;
    shfl.sync.up.b32 %r6, %r5, 16, 0, 0xffffffff;
    setp.ge.u32 %p1, %rL, 16;
    @%p1 add.u32 %r5, %r5, %r6;
    mov.u64 %rd3, s_w;
    mul.wide.u32 %rd4, %rW, 4;
    add.u64 %rd4, %rd3, %rd4;
    setp.eq.u32 %p2, %rL, 31;
    @%p2 st.shared.u32 [%rd4], %r5;
    bar.sync 0;
    ld.shared.u32 %r7, [%rd3+0];
    setp.gt.u32 %p3, %rW, 0;
    @%p3 add.u32 %r5, %r5, %r7;
    ld.shared.u32 %r7, [%rd3+4];
    setp.gt.u32 %p3, %rW, 1;
    @%p3 add.u32 %r5, %r5, %r7;
    ld.shared.u32 %r7, [%rd3+8];
    setp.gt.u32 %p3, %rW, 2;
    @%p3 add.u32 %r5, %r5, %r7;
    ld.shared.u32 %r7, [%rd3+12];
    setp.gt.u32 %p3, %rW, 3;
    @%p3 add.u32 %r5, %r5, %r7;
    ld.shared.u32 %r7, [%rd3+16];
    setp.gt.u32 %p3, %rW, 4;
    @%p3 add.u32 %r5, %r5, %r7;
    ld.shared.u32 %r7, [%rd3+20];
    setp.gt.u32 %p3, %rW, 5;
    @%p3 add.u32 %r5, %r5, %r7;
    ld.shared.u32 %r7, [%rd3+24];
    setp.gt.u32 %p3, %rW, 6;
    @%p3 add.u32 %r5, %r5, %r7;
    ld.shared.u32 %r7, [%rd3+28];
    setp.gt.u32 %p3, %rW, 7;
    @%p3 add.u32 %r5, %r5, %r7;
    sub.u32 %r8, %r5, %r3;
    setp.lt.u32 %p4, %r8, 512;
    setp.ge.u32 %p5, %r5, 512;
    and.pred %p4, %p4, %p5;
    @!%p4 bra L_END;
    mul.wide.u32 %rd5, %rG, 4;
    add.u64 %rd5, %rd1, %rd5;
    st.global.u32 [%rd5], %r1;
L_END:
    ret;
}

.visible .entry svila_sel_count(
    .param .u64 p_sc, .param .u64 p_pos, .param .u64 p_cut, .param .u64 p_cnt, .param .u64 p_thr,
    .param .u32 p_stride, .param .u32 p_off, .param .u32 p_bat)
{
    .shared .align 4 .b8 s_c[4];
    .reg .u32 %r<64>, %rM, %rG, %rT, %rW, %rL, %rS, %rO, %rB, %rV, %rP;
    .reg .u64 %rd<40>, %rdPos, %rdThr;
    .reg .f32 %f<16>, %fT, %fLo, %fSc, %fTh;
    .reg .pred %p<16>;
    mov.u32 %rG, %ctaid.x;
    mov.u32 %rM, %ctaid.y;
    mov.u32 %rT, %tid.x;
    shr.u32 %rW, %rT, 5;
    and.b32 %rL, %rT, 31;
    ld.param.u64 %rd0, [p_sc];
    ld.param.u64 %rdPos, [p_pos];
    ld.param.u64 %rd1, [p_cut];
    ld.param.u64 %rd2, [p_cnt];
    ld.param.u64 %rdThr, [p_thr];
    ld.param.u32 %rS, [p_stride];
    ld.param.u32 %rO, [p_off];
    ld.param.u32 %rB, [p_bat];
    setp.ne.u32 %p0, %rB, 0;
    mov.u32 %r5, 0;
    @%p0 mov.u32 %r5, %rM;
    mul.wide.u32 %rd20, %r5, 4;
    add.u64 %rd20, %rdPos, %rd20;
    ld.global.u32 %rP, [%rd20];
    @!%p0 add.u32 %rP, %rP, %rO;
    @!%p0 add.u32 %rP, %rP, %rM;
    add.u32 %rV, %rP, 1;
    shr.u32 %rV, %rV, 2;
    min.u32 %rV, %rV, %rS;               // visible blocks
    mul.wide.u32 %rd3, %rM, 4;
    add.u64 %rd3, %rd1, %rd3;
    ld.global.u32 %r1, [%rd3];           // cut bin
    ld.global.f32 %fTh, [%rdThr];
    mul.rn.f32 %fLo, %fTh, 0f3F000000;    // bins cover [0.5, 2.0] x last threshold
    mul.rn.f32 %fSc, %fTh, 0f3FC00000;
    mov.f32 %fT, 0f43800000;
    div.rn.f32 %fSc, %fT, %fSc;
    shl.b32 %r10, %rG, 10;
    shl.b32 %r11, %rT, 2;
    add.u32 %r10, %r10, %r11;            // first of my four blocks
    mul.wide.u32 %rd21, %rM, %rS;
    cvt.u64.u32 %rd22, %r10;
    add.u64 %rd21, %rd21, %rd22;
    shl.b64 %rd21, %rd21, 2;
    add.u64 %rd21, %rd0, %rd21;
    mov.f32 %f0, 0fBF800000;
    mov.f32 %f1, %f0;
    mov.f32 %f2, %f0;
    mov.f32 %f3, %f0;
    setp.lt.u32 %p1, %r10, %rV;
    @%p1 ld.global.f32 %f0, [%rd21+0];
    add.u32 %r14, %r10, 1;
    setp.lt.u32 %p1, %r14, %rV;
    @%p1 ld.global.f32 %f1, [%rd21+4];
    add.u32 %r14, %r10, 2;
    setp.lt.u32 %p1, %r14, %rV;
    @%p1 ld.global.f32 %f2, [%rd21+8];
    add.u32 %r14, %r10, 3;
    setp.lt.u32 %p1, %r14, %rV;
    @%p1 ld.global.f32 %f3, [%rd21+12];
    mov.u32 %r20, 0;
    add.u32 %r14, %r10, 0;
    setp.lt.u32 %p3, %r14, %rV;
    sub.rn.f32 %fT, %f0, %fLo;
    mul.rn.f32 %fT, %fT, %fSc;
    max.f32 %fT, %fT, 0f00000000;
    min.f32 %fT, %fT, 0f437F0000;
    cvt.rzi.u32.f32 %r15, %fT;
    setp.ge.u32 %p4, %r15, %r1;
    and.pred %p8, %p3, %p4;
    @%p8 add.u32 %r20, %r20, 1;
    add.u32 %r14, %r10, 1;
    setp.lt.u32 %p3, %r14, %rV;
    sub.rn.f32 %fT, %f1, %fLo;
    mul.rn.f32 %fT, %fT, %fSc;
    max.f32 %fT, %fT, 0f00000000;
    min.f32 %fT, %fT, 0f437F0000;
    cvt.rzi.u32.f32 %r15, %fT;
    setp.ge.u32 %p4, %r15, %r1;
    and.pred %p9, %p3, %p4;
    @%p9 add.u32 %r20, %r20, 1;
    add.u32 %r14, %r10, 2;
    setp.lt.u32 %p3, %r14, %rV;
    sub.rn.f32 %fT, %f2, %fLo;
    mul.rn.f32 %fT, %fT, %fSc;
    max.f32 %fT, %fT, 0f00000000;
    min.f32 %fT, %fT, 0f437F0000;
    cvt.rzi.u32.f32 %r15, %fT;
    setp.ge.u32 %p4, %r15, %r1;
    and.pred %p10, %p3, %p4;
    @%p10 add.u32 %r20, %r20, 1;
    add.u32 %r14, %r10, 3;
    setp.lt.u32 %p3, %r14, %rV;
    sub.rn.f32 %fT, %f3, %fLo;
    mul.rn.f32 %fT, %fT, %fSc;
    max.f32 %fT, %fT, 0f00000000;
    min.f32 %fT, %fT, 0f437F0000;
    cvt.rzi.u32.f32 %r15, %fT;
    setp.ge.u32 %p4, %r15, %r1;
    and.pred %p11, %p3, %p4;
    @%p11 add.u32 %r20, %r20, 1;
    mov.u64 %rd4, s_c;
    setp.eq.u32 %p5, %rT, 0;
    mov.u32 %r21, 0;
    @%p5 st.shared.u32 [%rd4], %r21;
    bar.sync 0;
    shfl.sync.bfly.b32 %r22, %r20, 16, 0x1f, 0xffffffff;
    add.u32 %r20, %r20, %r22;
    shfl.sync.bfly.b32 %r22, %r20, 8, 0x1f, 0xffffffff;
    add.u32 %r20, %r20, %r22;
    shfl.sync.bfly.b32 %r22, %r20, 4, 0x1f, 0xffffffff;
    add.u32 %r20, %r20, %r22;
    shfl.sync.bfly.b32 %r22, %r20, 2, 0x1f, 0xffffffff;
    add.u32 %r20, %r20, %r22;
    shfl.sync.bfly.b32 %r22, %r20, 1, 0x1f, 0xffffffff;
    add.u32 %r20, %r20, %r22;
    setp.eq.u32 %p6, %rL, 0;
    @%p6 atom.shared.add.u32 %r23, [%rd4], %r20;
    bar.sync 0;
    @!%p5 bra L_END;
    ld.shared.u32 %r24, [%rd4];
    shl.b32 %r25, %rM, 9;
    add.u32 %r25, %r25, %rG;
    mul.wide.u32 %rd5, %r25, 4;
    add.u64 %rd5, %rd2, %rd5;
    st.global.u32 [%rd5], %r24;
L_END:
    ret;
}

.visible .entry svila_sel_compact(
    .param .u64 p_sc, .param .u64 p_pos, .param .u64 p_cut, .param .u64 p_cnt, .param .u64 p_thr,
    .param .u64 p_cs, .param .u64 p_ci, .param .u64 p_pa, .param .u64 p_pb,
    .param .u32 p_stride, .param .u32 p_off, .param .u32 p_bat, .param .u32 p_cap)
{
    .shared .align 4 .b8 s_a[8];
    .shared .align 4 .b8 s_w[32];
    .reg .u32 %r<64>, %rM, %rG, %rT, %rW, %rL, %rS, %rO, %rB, %rV, %rP;
    .reg .u64 %rd<40>, %rdPos, %rdThr;
    .reg .f32 %f<16>, %fT, %fLo, %fSc, %fTh;
    .reg .pred %p<16>;
    mov.u32 %rG, %ctaid.x;
    mov.u32 %rM, %ctaid.y;
    mov.u32 %rT, %tid.x;
    shr.u32 %rW, %rT, 5;
    and.b32 %rL, %rT, 31;
    ld.param.u64 %rd0, [p_sc];
    ld.param.u64 %rdPos, [p_pos];
    ld.param.u64 %rd1, [p_cut];
    ld.param.u64 %rd2, [p_cnt];
    ld.param.u64 %rdThr, [p_thr];
    ld.param.u32 %rS, [p_stride];
    ld.param.u32 %rO, [p_off];
    ld.param.u32 %rB, [p_bat];
    setp.ne.u32 %p0, %rB, 0;
    mov.u32 %r5, 0;
    @%p0 mov.u32 %r5, %rM;
    mul.wide.u32 %rd20, %r5, 4;
    add.u64 %rd20, %rdPos, %rd20;
    ld.global.u32 %rP, [%rd20];
    @!%p0 add.u32 %rP, %rP, %rO;
    @!%p0 add.u32 %rP, %rP, %rM;
    add.u32 %rV, %rP, 1;
    shr.u32 %rV, %rV, 2;
    min.u32 %rV, %rV, %rS;               // visible blocks
    mul.wide.u32 %rd3, %rM, 4;
    add.u64 %rd3, %rd1, %rd3;
    ld.global.u32 %r1, [%rd3];           // cut bin
    ld.param.u32 %r2, [p_cap];
    mov.u32 %r3, %nctaid.x;
    // offset of this group and total, from the per-group counts (at most 256 groups)
    mov.u64 %rd4, s_a;
    mov.u32 %r4, 0;
    setp.eq.u32 %p5, %rT, 0;
    @%p5 st.shared.u32 [%rd4], %r4;
    @%p5 st.shared.u32 [%rd4+4], %r4;
    bar.sync 0;
    mov.u32 %r6, 0;
    setp.lt.u32 %p6, %rT, %r3;
    shl.b32 %r7, %rM, 9;
    add.u32 %r7, %r7, %rT;
    mul.wide.u32 %rd5, %r7, 4;
    add.u64 %rd5, %rd2, %rd5;
    @%p6 ld.global.u32 %r6, [%rd5];
    mov.u32 %r8, 0;
    setp.lt.u32 %p7, %rT, %rG;
    @%p7 mov.u32 %r8, %r6;
    shfl.sync.bfly.b32 %r9, %r6, 16, 0x1f, 0xffffffff;
    add.u32 %r6, %r6, %r9;
    shfl.sync.bfly.b32 %r9, %r6, 8, 0x1f, 0xffffffff;
    add.u32 %r6, %r6, %r9;
    shfl.sync.bfly.b32 %r9, %r6, 4, 0x1f, 0xffffffff;
    add.u32 %r6, %r6, %r9;
    shfl.sync.bfly.b32 %r9, %r6, 2, 0x1f, 0xffffffff;
    add.u32 %r6, %r6, %r9;
    shfl.sync.bfly.b32 %r9, %r6, 1, 0x1f, 0xffffffff;
    add.u32 %r6, %r6, %r9;
    shfl.sync.bfly.b32 %r9, %r8, 16, 0x1f, 0xffffffff;
    add.u32 %r8, %r8, %r9;
    shfl.sync.bfly.b32 %r9, %r8, 8, 0x1f, 0xffffffff;
    add.u32 %r8, %r8, %r9;
    shfl.sync.bfly.b32 %r9, %r8, 4, 0x1f, 0xffffffff;
    add.u32 %r8, %r8, %r9;
    shfl.sync.bfly.b32 %r9, %r8, 2, 0x1f, 0xffffffff;
    add.u32 %r8, %r8, %r9;
    shfl.sync.bfly.b32 %r9, %r8, 1, 0x1f, 0xffffffff;
    add.u32 %r8, %r8, %r9;
    setp.eq.u32 %p7, %rL, 0;
    @%p7 atom.shared.add.u32 %r9, [%rd4], %r8;
    @%p7 atom.shared.add.u32 %r9, [%rd4+4], %r6;
    bar.sync 0;
    ld.shared.u32 %r30, [%rd4];          // my offset
    ld.shared.u32 %r31, [%rd4+4];        // survivors of this row
    ld.global.f32 %fTh, [%rdThr];
    mul.rn.f32 %fLo, %fTh, 0f3F000000;    // bins cover [0.5, 2.0] x last threshold
    mul.rn.f32 %fSc, %fTh, 0f3FC00000;
    mov.f32 %fT, 0f43800000;
    div.rn.f32 %fSc, %fT, %fSc;
    shl.b32 %r10, %rG, 10;
    shl.b32 %r11, %rT, 2;
    add.u32 %r10, %r10, %r11;            // first of my four blocks
    mul.wide.u32 %rd21, %rM, %rS;
    cvt.u64.u32 %rd22, %r10;
    add.u64 %rd21, %rd21, %rd22;
    shl.b64 %rd21, %rd21, 2;
    add.u64 %rd21, %rd0, %rd21;
    mov.f32 %f0, 0fBF800000;
    mov.f32 %f1, %f0;
    mov.f32 %f2, %f0;
    mov.f32 %f3, %f0;
    setp.lt.u32 %p1, %r10, %rV;
    @%p1 ld.global.f32 %f0, [%rd21+0];
    add.u32 %r14, %r10, 1;
    setp.lt.u32 %p1, %r14, %rV;
    @%p1 ld.global.f32 %f1, [%rd21+4];
    add.u32 %r14, %r10, 2;
    setp.lt.u32 %p1, %r14, %rV;
    @%p1 ld.global.f32 %f2, [%rd21+8];
    add.u32 %r14, %r10, 3;
    setp.lt.u32 %p1, %r14, %rV;
    @%p1 ld.global.f32 %f3, [%rd21+12];
    mov.u32 %r20, 0;
    add.u32 %r14, %r10, 0;
    setp.lt.u32 %p3, %r14, %rV;
    sub.rn.f32 %fT, %f0, %fLo;
    mul.rn.f32 %fT, %fT, %fSc;
    max.f32 %fT, %fT, 0f00000000;
    min.f32 %fT, %fT, 0f437F0000;
    cvt.rzi.u32.f32 %r15, %fT;
    setp.ge.u32 %p4, %r15, %r1;
    and.pred %p8, %p3, %p4;
    @%p8 add.u32 %r20, %r20, 1;
    add.u32 %r14, %r10, 1;
    setp.lt.u32 %p3, %r14, %rV;
    sub.rn.f32 %fT, %f1, %fLo;
    mul.rn.f32 %fT, %fT, %fSc;
    max.f32 %fT, %fT, 0f00000000;
    min.f32 %fT, %fT, 0f437F0000;
    cvt.rzi.u32.f32 %r15, %fT;
    setp.ge.u32 %p4, %r15, %r1;
    and.pred %p9, %p3, %p4;
    @%p9 add.u32 %r20, %r20, 1;
    add.u32 %r14, %r10, 2;
    setp.lt.u32 %p3, %r14, %rV;
    sub.rn.f32 %fT, %f2, %fLo;
    mul.rn.f32 %fT, %fT, %fSc;
    max.f32 %fT, %fT, 0f00000000;
    min.f32 %fT, %fT, 0f437F0000;
    cvt.rzi.u32.f32 %r15, %fT;
    setp.ge.u32 %p4, %r15, %r1;
    and.pred %p10, %p3, %p4;
    @%p10 add.u32 %r20, %r20, 1;
    add.u32 %r14, %r10, 3;
    setp.lt.u32 %p3, %r14, %rV;
    sub.rn.f32 %fT, %f3, %fLo;
    mul.rn.f32 %fT, %fT, %fSc;
    max.f32 %fT, %fT, 0f00000000;
    min.f32 %fT, %fT, 0f437F0000;
    cvt.rzi.u32.f32 %r15, %fT;
    setp.ge.u32 %p4, %r15, %r1;
    and.pred %p11, %p3, %p4;
    @%p11 add.u32 %r20, %r20, 1;
    mov.u32 %r21, %r20;
    shfl.sync.up.b32 %r22, %r21, 1, 0, 0xffffffff;
    setp.ge.u32 %p1, %rL, 1;
    @%p1 add.u32 %r21, %r21, %r22;
    shfl.sync.up.b32 %r22, %r21, 2, 0, 0xffffffff;
    setp.ge.u32 %p1, %rL, 2;
    @%p1 add.u32 %r21, %r21, %r22;
    shfl.sync.up.b32 %r22, %r21, 4, 0, 0xffffffff;
    setp.ge.u32 %p1, %rL, 4;
    @%p1 add.u32 %r21, %r21, %r22;
    shfl.sync.up.b32 %r22, %r21, 8, 0, 0xffffffff;
    setp.ge.u32 %p1, %rL, 8;
    @%p1 add.u32 %r21, %r21, %r22;
    shfl.sync.up.b32 %r22, %r21, 16, 0, 0xffffffff;
    setp.ge.u32 %p1, %rL, 16;
    @%p1 add.u32 %r21, %r21, %r22;
    mov.u64 %rd6, s_w;
    mul.wide.u32 %rd7, %rW, 4;
    add.u64 %rd7, %rd6, %rd7;
    setp.eq.u32 %p2, %rL, 31;
    @%p2 st.shared.u32 [%rd7], %r21;
    bar.sync 0;
    sub.u32 %r21, %r21, %r20;
    add.u32 %r21, %r21, %r30;
    ld.shared.u32 %r23, [%rd6+0];
    setp.gt.u32 %p3, %rW, 0;
    @%p3 add.u32 %r21, %r21, %r23;
    ld.shared.u32 %r23, [%rd6+4];
    setp.gt.u32 %p3, %rW, 1;
    @%p3 add.u32 %r21, %r21, %r23;
    ld.shared.u32 %r23, [%rd6+8];
    setp.gt.u32 %p3, %rW, 2;
    @%p3 add.u32 %r21, %r21, %r23;
    ld.shared.u32 %r23, [%rd6+12];
    setp.gt.u32 %p3, %rW, 3;
    @%p3 add.u32 %r21, %r21, %r23;
    ld.shared.u32 %r23, [%rd6+16];
    setp.gt.u32 %p3, %rW, 4;
    @%p3 add.u32 %r21, %r21, %r23;
    ld.shared.u32 %r23, [%rd6+20];
    setp.gt.u32 %p3, %rW, 5;
    @%p3 add.u32 %r21, %r21, %r23;
    ld.shared.u32 %r23, [%rd6+24];
    setp.gt.u32 %p3, %rW, 6;
    @%p3 add.u32 %r21, %r21, %r23;
    ld.shared.u32 %r23, [%rd6+28];
    setp.gt.u32 %p3, %rW, 7;
    @%p3 add.u32 %r21, %r21, %r23;
    ld.param.u64 %rd8, [p_cs];
    ld.param.u64 %rd9, [p_ci];
    mul.lo.u32 %r24, %rM, %r2;
    @!%p8 bra L_N0;
    setp.ge.u32 %p3, %r21, %r2;
    @%p3 bra L_META;
    add.u32 %r25, %r24, %r21;
    mul.wide.u32 %rd10, %r25, 4;
    add.u64 %rd11, %rd8, %rd10;
    st.global.f32 [%rd11], %f0;
    add.u64 %rd11, %rd9, %rd10;
    add.u32 %r26, %r10, 0;
    st.global.u32 [%rd11], %r26;
    add.u32 %r21, %r21, 1;
L_N0:
    @!%p9 bra L_N1;
    setp.ge.u32 %p3, %r21, %r2;
    @%p3 bra L_META;
    add.u32 %r25, %r24, %r21;
    mul.wide.u32 %rd10, %r25, 4;
    add.u64 %rd11, %rd8, %rd10;
    st.global.f32 [%rd11], %f1;
    add.u64 %rd11, %rd9, %rd10;
    add.u32 %r26, %r10, 1;
    st.global.u32 [%rd11], %r26;
    add.u32 %r21, %r21, 1;
L_N1:
    @!%p10 bra L_N2;
    setp.ge.u32 %p3, %r21, %r2;
    @%p3 bra L_META;
    add.u32 %r25, %r24, %r21;
    mul.wide.u32 %rd10, %r25, 4;
    add.u64 %rd11, %rd8, %rd10;
    st.global.f32 [%rd11], %f2;
    add.u64 %rd11, %rd9, %rd10;
    add.u32 %r26, %r10, 2;
    st.global.u32 [%rd11], %r26;
    add.u32 %r21, %r21, 1;
L_N2:
    @!%p11 bra L_N3;
    setp.ge.u32 %p3, %r21, %r2;
    @%p3 bra L_META;
    add.u32 %r25, %r24, %r21;
    mul.wide.u32 %rd10, %r25, 4;
    add.u64 %rd11, %rd8, %rd10;
    st.global.f32 [%rd11], %f3;
    add.u64 %rd11, %rd9, %rd10;
    add.u32 %r26, %r10, 3;
    st.global.u32 [%rd11], %r26;
    add.u32 %r21, %r21, 1;
L_N3:
L_META:
    or.b32 %r27, %rG, %rT;
    setp.ne.u32 %p3, %r27, 0;
    @%p3 bra L_END;
    // position words for Cocoon's selector: it derives the field size as (pos + 1) / 4
    ld.param.u64 %rd12, [p_pa];
    ld.param.u64 %rd13, [p_pb];
    mul.wide.u32 %rd14, %rM, 4;
    add.u64 %rd12, %rd12, %rd14;
    add.u64 %rd13, %rd13, %rd14;
    mov.u32 %r28, 0;
    mov.u32 %r29, 0;
    setp.le.u32 %p4, %rV, 512;
    @%p4 bra L_STORE;
    setp.gt.u32 %p5, %r31, %r2;
    @%p5 mov.u32 %r29, %rP;              // too many survivors: run the full selector for this row
    @%p5 bra L_STORE;
    shl.b32 %r28, %r31, 2;
    sub.u32 %r28, %r28, 1;
L_STORE:
    st.global.u32 [%rd12], %r28;
    st.global.u32 [%rd13], %r29;
L_END:
    ret;
}

.visible .entry svila_sel_map(
    .param .u64 p_sc, .param .u64 p_cs, .param .u64 p_ci, .param .u64 p_tmp, .param .u64 p_pa, .param .u64 p_pb,
    .param .u64 p_out, .param .u64 p_thr, .param .u32 p_stride, .param .u32 p_cap)
{
    .shared .align 4 .b8 s_m[64];
    .reg .u32 %r<64>, %rM, %rG, %rT, %rW, %rL, %rS, %rO, %rB, %rV, %rP;
    .reg .u64 %rd<40>, %rdPos, %rdThr;
    .reg .f32 %f<16>, %fT, %fLo, %fSc, %fTh;
    .reg .pred %p<16>;
    mov.u32 %rG, %ctaid.x;
    mov.u32 %rM, %ctaid.y;
    mov.u32 %rT, %tid.x;
    shr.u32 %rW, %rT, 5;
    and.b32 %rL, %rT, 31;
    ld.param.u64 %rd0, [p_sc];
    ld.param.u64 %rd1, [p_cs];
    ld.param.u64 %rd2, [p_ci];
    ld.param.u64 %rd3, [p_tmp];
    ld.param.u64 %rd4, [p_pa];
    ld.param.u64 %rd5, [p_pb];
    ld.param.u64 %rd6, [p_out];
    ld.param.u64 %rdThr, [p_thr];
    ld.param.u32 %rS, [p_stride];
    ld.param.u32 %r1, [p_cap];
    mul.wide.u32 %rd7, %rG, 4;           // row = ctaid.x
    add.u64 %rd8, %rd4, %rd7;
    ld.global.u32 %r2, [%rd8];
    add.u64 %rd8, %rd5, %rd7;
    ld.global.u32 %r3, [%rd8];
    or.b32 %r4, %r2, %r3;
    setp.eq.u32 %p0, %r4, 0;
    @%p0 bra L_END;
    shl.b32 %r5, %rG, 9;
    add.u32 %r5, %r5, %rT;
    mul.wide.u32 %rd9, %r5, 4;
    add.u64 %rd10, %rd6, %rd9;           // &out[row][j]
    setp.ne.u32 %p1, %r3, 0;
    @%p1 bra L_FULL;
    add.u32 %r6, %r2, 1;
    shr.u32 %r6, %r6, 2;                 // survivors
    mov.u32 %r7, %rT;
    setp.gt.u32 %p2, %r6, 512;
    add.u64 %rd11, %rd3, %rd9;
    @%p2 ld.global.u32 %r7, [%rd11];
    mul.lo.u32 %r8, %rG, %r1;
    add.u32 %r8, %r8, %r7;
    mul.wide.u32 %rd12, %r8, 4;
    add.u64 %rd13, %rd2, %rd12;
    ld.global.u32 %r9, [%rd13];
    st.global.u32 [%rd10], %r9;
    add.u64 %rd13, %rd1, %rd12;
    ld.global.f32 %f0, [%rd13];
    bra L_THR;
L_FULL:
    ld.global.u32 %r9, [%rd10];
    mul.wide.u32 %rd14, %rG, %rS;
    cvt.u64.u32 %rd15, %r9;
    add.u64 %rd14, %rd14, %rd15;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd14, %rd0, %rd14;
    ld.global.f32 %f0, [%rd14];
L_THR:
    mov.u32 %r10, %nctaid.x;
    sub.u32 %r10, %r10, 1;
    setp.ne.u32 %p3, %rG, %r10;
    @%p3 bra L_END;
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff;
    min.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 8, 0x1f, 0xffffffff;
    min.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 4, 0x1f, 0xffffffff;
    min.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 0x1f, 0xffffffff;
    min.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 0x1f, 0xffffffff;
    min.f32 %f0, %f0, %f1;
    mov.u64 %rd16, s_m;
    mul.wide.u32 %rd17, %rW, 4;
    add.u64 %rd17, %rd16, %rd17;
    setp.eq.u32 %p4, %rL, 0;
    @%p4 st.shared.f32 [%rd17], %f0;
    bar.sync 0;
    setp.ne.u32 %p5, %rT, 0;
    @%p5 bra L_END;
    ld.shared.f32 %f1, [%rd16+0];
    min.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd16+4];
    min.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd16+8];
    min.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd16+12];
    min.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd16+16];
    min.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd16+20];
    min.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd16+24];
    min.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd16+28];
    min.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd16+32];
    min.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd16+36];
    min.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd16+40];
    min.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd16+44];
    min.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd16+48];
    min.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd16+52];
    min.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd16+56];
    min.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd16+60];
    min.f32 %f0, %f0, %f1;
    max.f32 %f0, %f0, 0f3A83126F;         // keep the bin width positive
    st.global.f32 [%rdThr], %f0;
L_END:
    ret;
}
"#;
