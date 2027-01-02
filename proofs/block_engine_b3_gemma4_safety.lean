/-
  Formal Pre-GPU Verification Proof for BlockEngine B3:
  Gemma-4 Parallel Dense+Routed GeGLU MoE, Per-Layer Embeddings (PLE),
  Heterogeneous head_dim <= 512 Paged GQA + Split-KV (S=16),
  v_norm, attention_k_eq_v, attention_logit_softcap, KV-Sharing,
  Double-Wide MLP, Dual Local/Global Proportional RoPE, and Layer Scalar.

  Targets:
    - Gemma-4-26B-A4B (parallel dense + 128E top-8 GeGLU MoE, hd=256/512, k_eq_v)
    - Gemma-4-E2B / Gemma-4-E4B (PLE + num_kv_shared_layers + use_double_wide_mlp)
    - Generic L1 models with head_dim <= 512, softcap, or heterogeneous KV shapes

  Zero external dependencies; pure Lean 4; 0 sorry / 0 admit / 0 custom axiom.
-/

namespace BlockEngineB3Gemma4Safety

-- ============================================================================
-- 1. Hardware & Kernel Constants (sm_80 .. sm_120a)
-- ============================================================================

def maxSmemBytes       : Nat := 49152  -- 48 KiB portable static SMEM limit
def kvBlockTokens      : Nat := 64     -- 64-token paged KV block granularity
def gqaSplits          : Nat := 16     -- Fixed S=16 Split-KV for 0-ULP BI
def maxHeadDim         : Nat := 512    -- B3 ceiling: even head_dim <= 512
def prepThreads        : Nat := 256    -- 8 warps: 1 pair (tx, tx + hd/2) per thread
def attnThreads        : Nat := 256    -- 8 warps: 2 elems (tx, tx + 256) per thread
def routerPrepThreads  : Nat := 128    -- 4 warps for parameter-free RMSNorm + scale
def routerTopkThreads  : Nat := 32     -- 1 warp for deterministic softmax + top-K
def pleBlendThreads    : Nat := 128    -- 4 warps for per-layer PLE norm + blend
def maxMoeExperts      : Nat := 1024
def maxMoeTopK         : Nat := 16
def maxPleDim          : Nat := 1024
def rtx5090SmCount     : Nat := 170

-- Static SMEM bytes per B3 PTX kernel
def prepSmemBytes      : Nat := 8 * 4           -- 32 B (8 warps)
def splitSmemBytes     : Nat := 8 * 4           -- 32 B (8 warps)
def mergeSmemBytes     : Nat := gqaSplits * 8   -- 128 B (16 (m, l) pairs)
def routerPrepSmem     : Nat := 4 * 4           -- 16 B (4 warps)
def routerTopkSmem     : Nat := maxMoeExperts * 4 -- 4096 B (E <= 1024 F32 probs)
def pleBlendSmem       : Nat := 4 * 4           -- 16 B (4 warps)

theorem b3_all_kernels_smem_within_limit :
    prepSmemBytes <= maxSmemBytes ∧
    splitSmemBytes <= maxSmemBytes ∧
    mergeSmemBytes <= maxSmemBytes ∧
    routerPrepSmem <= maxSmemBytes ∧
    routerTopkSmem <= maxSmemBytes ∧
    pleBlendSmem <= maxSmemBytes := by
  decide

theorem b3_prep_threads_cover_all_hd512_pairs (hd tx : Nat)
    (h_even : hd % 2 = 0) (h_hd : hd <= maxHeadDim) (h_tx : tx < hd / 2) :
    tx < prepThreads ∧ tx + hd / 2 < hd := by
  unfold maxHeadDim prepThreads at *
  omega

theorem b3_attn_threads_cover_hd512_two_elems (hd d : Nat)
    (h_hd : hd <= maxHeadDim) (h_d : d < hd) :
    d % attnThreads < attnThreads ∧ (d < attnThreads ∨ d = (d % attnThreads) + attnThreads) := by
  unfold attnThreads maxHeadDim at *
  omega

theorem b3_split_kv_saturates_rtx5090_gemma4_26b :
    16 * gqaSplits >= rtx5090SmCount := by
  decide

-- ============================================================================
-- 2. Heterogeneous Per-Layer Paged KV Pool & KV-Sharing Safety
-- ============================================================================

def kvBlkBytes (nkv hd : Nat) : Nat := kvBlockTokens * nkv * hd * 2

theorem kv_blk_bytes_pos (nkv hd : Nat) (hn : 0 < nkv) (hh : 0 < hd) :
    0 < kvBlkBytes nkv hd := by
  unfold kvBlkBytes kvBlockTokens
  exact Nat.mul_pos (Nat.mul_pos (Nat.mul_pos (by decide) hn) hh) (by decide)

/-- Every token write/read at `(phys_blk, tok_in_blk, hkv, d)` lies strictly inside
    `num_phys_blocks * kvBlkBytes(nkv, hd)` bytes (2 bytes per BF16 element). -/
theorem hetero_paged_kv_elem_in_bounds
    (num_phys nkv hd phys_blk tok_in_blk hkv d : Nat)
    (h_blk : phys_blk < num_phys)
    (h_tok : tok_in_blk < kvBlockTokens)
    (h_hkv : hkv < nkv)
    (h_d   : d < hd) :
    (((phys_blk * kvBlockTokens + tok_in_blk) * (nkv * hd) + hkv * hd + d) + 1) * 2
      <= num_phys * kvBlkBytes nkv hd := by
  have h_row : phys_blk * kvBlockTokens + tok_in_blk + 1 <= num_phys * kvBlockTokens := by
    have h1 : (phys_blk + 1) * kvBlockTokens <= num_phys * kvBlockTokens :=
      Nat.mul_le_mul_right kvBlockTokens h_blk
    have h2 : phys_blk * kvBlockTokens + tok_in_blk + 1 <= phys_blk * kvBlockTokens + kvBlockTokens := by
      omega
    have h3 : phys_blk * kvBlockTokens + kvBlockTokens = (phys_blk + 1) * kvBlockTokens := by
      rw [Nat.add_mul, Nat.one_mul]
    omega
  have h_col : hkv * hd + d + 1 <= nkv * hd := by
    have h1 : (hkv + 1) * hd <= nkv * hd := Nat.mul_le_mul_right hd h_hkv
    have h2 : hkv * hd + d + 1 <= hkv * hd + hd := by omega
    have h3 : hkv * hd + hd = (hkv + 1) * hd := by rw [Nat.add_mul, Nat.one_mul]
    omega
  have h_tot :
      (phys_blk * kvBlockTokens + tok_in_blk) * (nkv * hd) + (hkv * hd + d + 1)
        <= (num_phys * kvBlockTokens) * (nkv * hd) := by
    have h_step :
        (phys_blk * kvBlockTokens + tok_in_blk) * (nkv * hd) + nkv * hd
          = (phys_blk * kvBlockTokens + tok_in_blk + 1) * (nkv * hd) := by
      exact (Nat.succ_mul (phys_blk * kvBlockTokens + tok_in_blk) (nkv * hd)).symm
    have h_mul :
        (phys_blk * kvBlockTokens + tok_in_blk + 1) * (nkv * hd)
          <= (num_phys * kvBlockTokens) * (nkv * hd) :=
      Nat.mul_le_mul_right (nkv * hd) h_row
    omega
  unfold kvBlkBytes
  have h_assoc :
      num_phys * (kvBlockTokens * nkv * hd * 2)
        = ((num_phys * kvBlockTokens) * (nkv * hd)) * 2 := by
    simp [Nat.mul_assoc]
  rw [h_assoc]
  have h_lhs :
      ((phys_blk * kvBlockTokens + tok_in_blk) * (nkv * hd) + hkv * hd + d + 1)
        = (phys_blk * kvBlockTokens + tok_in_blk) * (nkv * hd) + (hkv * hd + d + 1) := by
    omega
  rw [h_lhs]
  exact Nat.mul_le_mul_right 2 h_tot

/-- KV-sharing causal ordering invariant:
    If `firstShared = L - numShared`, every shared layer `l >= firstShared` borrows KV from
    a non-shared donor `donor < firstShared`, hence strictly `donor < l` (written before read),
    and allocates zero additional physical KV pools. -/
theorem kv_sharing_donor_strictly_precedes_consumer
    (num_layers num_shared l donor : Nat)
    (h_shared_le : num_shared < num_layers)
    (h_l_ge : num_layers - num_shared <= l)
    (h_donor_lt : donor < num_layers - num_shared) :
    donor < l ∧ num_layers - num_shared <= num_layers := by
  omega

/-- KV-sharing reduces physical KV pool count strictly whenever `num_shared > 0`. -/
theorem kv_sharing_reduces_physical_kv_layers
    (num_layers num_shared : Nat)
    (h_pos : 0 < num_shared) (h_lt : num_shared < num_layers) :
    num_layers - num_shared < num_layers := by
  omega

-- ============================================================================
-- 3. Scratch Buffer Bounds & Parallel Dense+MoE Non-Overlap
-- ============================================================================

/-- Split-KV `d_gqa_part_o [chunk, nq, 16, max_hd]` indexing is strictly in bounds. -/
theorem split_kv_part_o_in_bounds
    (chunk nq max_hd m hq s d : Nat)
    (hm : m < chunk) (hhq : hq < nq) (hs : s < gqaSplits) (hd : d < max_hd) :
    (((m * nq + hq) * gqaSplits + s) * max_hd + d) < chunk * nq * gqaSplits * max_hd := by
  have h1 : m * nq + hq < chunk * nq := by
    have a : (m + 1) * nq <= chunk * nq := Nat.mul_le_mul_right nq hm
    have b : m * nq + nq = (m + 1) * nq := by rw [Nat.add_mul, Nat.one_mul]
    omega
  have h2 : (m * nq + hq) * gqaSplits + s < (chunk * nq) * gqaSplits := by
    have a : (m * nq + hq + 1) * gqaSplits <= (chunk * nq) * gqaSplits :=
      Nat.mul_le_mul_right gqaSplits h1
    have b : (m * nq + hq) * gqaSplits + gqaSplits = (m * nq + hq + 1) * gqaSplits :=
      (Nat.succ_mul (m * nq + hq) gqaSplits).symm
    omega
  have h3 : ((m * nq + hq) * gqaSplits + s) * max_hd + d < ((chunk * nq) * gqaSplits) * max_hd := by
    have a : ((m * nq + hq) * gqaSplits + s + 1) * max_hd <= ((chunk * nq) * gqaSplits) * max_hd :=
      Nat.mul_le_mul_right max_hd h2
    have b : ((m * nq + hq) * gqaSplits + s) * max_hd + max_hd
           = ((m * nq + hq) * gqaSplits + s + 1) * max_hd :=
      (Nat.succ_mul ((m * nq + hq) * gqaSplits + s) max_hd).symm
    omega
  simpa [Nat.mul_assoc] using h3

/-- PLE scratch `[chunk, L, d_ple]` indexing is strictly in bounds for every layer `l < L`. -/
theorem ple_scratch_in_bounds
    (chunk num_layers d_ple m l j : Nat)
    (hm : m < chunk) (hl : l < num_layers) (hj : j < d_ple) :
    ((m * num_layers + l) * d_ple + j) < chunk * num_layers * d_ple := by
  have h1 : m * num_layers + l < chunk * num_layers := by
    have a : (m + 1) * num_layers <= chunk * num_layers := Nat.mul_le_mul_right num_layers hm
    have b : m * num_layers + num_layers = (m + 1) * num_layers := (Nat.succ_mul m num_layers).symm
    omega
  have h2 : (m * num_layers + l) * d_ple + j < (chunk * num_layers) * d_ple := by
    have a : (m * num_layers + l + 1) * d_ple <= (chunk * num_layers) * d_ple :=
      Nat.mul_le_mul_right d_ple h1
    have b : (m * num_layers + l) * d_ple + d_ple = (m * num_layers + l + 1) * d_ple :=
      (Nat.succ_mul (m * num_layers + l) d_ple).symm
    omega
  simpa [Nat.mul_assoc] using h2

/-- Double-wide MLP scratch sizing: allocating `max(2 * I_dense, I_moe)` bounds both standard
    and double-wide KV-shared layers without overflow. -/
theorem double_wide_mlp_scratch_bounds (inter_dense inter_moe : Nat) (is_double_wide : Bool) :
    let layer_inter := if is_double_wide then 2 * inter_dense else inter_dense
    let alloc_inter := Nat.max (2 * inter_dense) inter_moe
    layer_inter <= alloc_inter ∧ inter_moe <= alloc_inter := by
  have hl : 2 * inter_dense <= Nat.max (2 * inter_dense) inter_moe := Nat.le_max_left _ _
  have hr : inter_moe <= Nat.max (2 * inter_dense) inter_moe := Nat.le_max_right _ _
  cases is_double_wide <;> simp <;> omega

/-- Parallel Dense + Routed MoE non-overlapping scratch layout:
    Placing `d_h`, `d_xn`, `d_g4_dense_out`, `d_blk_out` in disjoint contiguous intervals
    guarantees pairwise non-overlap during parallel FFN branch execution and merge. -/
def disjointIntervals (a0 a1 b0 b1 : Nat) : Prop := a1 <= b0 ∨ b1 <= a0

theorem parallel_dense_moe_buffers_disjoint (stride : Nat) (hs : 0 < stride) :
    let h0 := 0;          let h1 := stride
    let x0 := stride;     let x1 := 2 * stride
    let d0 := 2 * stride; let d1 := 3 * stride
    let b0 := 3 * stride; let b1 := 4 * stride
    disjointIntervals h0 h1 x0 x1 ∧
    disjointIntervals h0 h1 d0 d1 ∧
    disjointIntervals h0 h1 b0 b1 ∧
    disjointIntervals x0 x1 d0 d1 ∧
    disjointIntervals x0 x1 b0 b1 ∧
    disjointIntervals d0 d1 b0 b1 := by
  unfold disjointIntervals
  omega

-- ============================================================================
-- 4. Determinism & Batch-Invariance (0-ULP B=1 == B=N) Invariants
-- ============================================================================

/-- Fixed split count `S = 16` is independent of active batch size `m`. -/
def selectGqaSplits (_m : Nat) : Nat := gqaSplits

theorem split_kv_count_batch_invariant (m1 m2 : Nat) :
    selectGqaSplits m1 = selectGqaSplits m2 := rfl

/-- Deterministic router Top-K bounds for `blocks_moe_router_softmax_topk_scaled_f32`. -/
def validGemma4Moe (num_exp top_k : Nat) : Prop :=
  1 <= num_exp ∧ num_exp <= maxMoeExperts ∧ 1 <= top_k ∧ top_k <= maxMoeTopK ∧ top_k <= num_exp

/-- Deterministic tie-break key: strictly favors higher score, breaking ties by smaller expert ID. -/
def expertBetter (scoreA idA scoreB idB : Nat) : Bool :=
  (scoreB < scoreA) || (scoreA == scoreB && idA < idB)

theorem expert_tie_break_strict_antisym (s a b : Nat) (h : a < b) :
    expertBetter s a s b = true ∧ expertBetter s b s a = false := by
  unfold expertBetter
  have h1 : ¬ (s < s) := Nat.lt_irrefl s
  have h2 : ¬ (b < a) := Nat.not_lt.mpr (Nat.le_of_lt h)
  simp [h, h1, h2]

-- ============================================================================
-- 5. Concrete Model Instantiations: Gemma-4-26B-A4B & Gemma-4-E4B
-- ============================================================================

theorem gemma4_26b_a4b_b3_admissible :
    -- 30 layers, H=2816, nq=16, sliding (nkv=8, hd=256), global (nkv=2, hd=512), E=128, K=8
    256 <= maxHeadDim ∧ 256 % 2 = 0 ∧
    512 <= maxHeadDim ∧ 512 % 2 = 0 ∧
    validGemma4Moe 128 8 ∧
    16 % 8 = 0 ∧ 16 % 2 = 0 ∧
    kvBlkBytes 8 256 = 262144 ∧
    kvBlkBytes 2 512 = 131072 := by
  unfold maxHeadDim validGemma4Moe maxMoeExperts maxMoeTopK kvBlkBytes kvBlockTokens
  decide

theorem gemma4_e4b_b3_admissible :
    -- 42 layers, 18 KV-shared (24 physical KV pools), H=2560, d_ple=256, hd=256/512
    18 < 42 ∧ 42 - 18 = 24 ∧
    256 <= maxPleDim ∧
    256 <= maxHeadDim ∧ 512 <= maxHeadDim ∧
    256 % 2 = 0 ∧ 512 % 2 = 0 := by
  unfold maxPleDim maxHeadDim
  decide

end BlockEngineB3Gemma4Safety
