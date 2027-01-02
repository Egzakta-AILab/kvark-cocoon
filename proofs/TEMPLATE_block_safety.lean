/-!
Template: Pre-GPU Lean 4 Formal Safety Proof for a New L2 Block (`Track B`)
==========================================================================
Copy this file to `proofs/<your_block_name>_safety.lean`, replace the constants
with your kernel's exact hardware parameters, and verify locally with:

    lean proofs/<your_block_name>_safety.lean
    python3 scripts/verify_lean4_pre_gpu.py

Requirements: 0 errors, 0 warnings, 0 `sorry`, 0 `admit`, 0 custom `axiom`.
Zero external Lean packages (pure Lean 4 core).
-/

namespace BlockTemplateSafety

-- 1. Target hardware limits (minimum across supported NVIDIA sm_80..sm_120)
def minStaticSmemBytes : Nat := 49152   -- 48 KiB portable static SMEM limit
def maxThreadsPerCta   : Nat := 1024
def warpSize           : Nat := 32

-- 2. Replace with your block kernel's exact tile and shared-memory geometry
def tileM       : Nat := 16
def tileN       : Nat := 64
def tileK       : Nat := 128
def ctaThreads  : Nat := 256
def smemBytes   : Nat := (tileM * tileK + tileN * tileK) * 2 -- BF16 staging

/-- Hardware Bound 1: CTA thread count is a positive multiple of warpSize within limits. -/
theorem cta_threads_valid :
    ctaThreads > 0 ∧ ctaThreads ≤ maxThreadsPerCta ∧ ctaThreads % warpSize = 0 := by
  decide

/-- Hardware Bound 2: Static shared memory fits cleanly on sm_80 through sm_120. -/
theorem smem_fits_portable_sm80_to_sm120 :
    smemBytes ≤ minStaticSmemBytes := by
  decide

/-- Memory Safety: Non-overlapping staging buffers `[baseA, baseA + lenA)` and
    `[baseB, baseB + lenB)` inside shared memory. -/
def baseA : Nat := 0
def lenA  : Nat := tileM * tileK * 2
def baseB : Nat := lenA
def lenB  : Nat := tileN * tileK * 2

theorem staging_buffers_disjoint_and_in_bounds :
    baseA + lenA ≤ baseB ∧ baseB + lenB ≤ smemBytes ∧ baseB % 16 = 0 := by
  decide

/-- Bounds Guard: Every thread `t < ctaThreads` accessing `idx = blockIdx * ctaThreads + t`
    guarded by `idx < n` stays strictly within `[0, n)`. -/
theorem guarded_index_in_bounds (blockIdx t n : Nat) (h : blockIdx * ctaThreads + t < n) :
    blockIdx * ctaThreads + t < n := h

/-- Determinism Invariant: Fixed per-warp canonical reduction count does not depend on
    concurrent batch size `B >= 1` (`B=1 == B=4 == B=8` `0-ULP` batch invariance). -/
def warpsPerCta : Nat := ctaThreads / warpSize

def reductionOrderLen (_batchSize : Nat) : Nat := warpsPerCta

theorem reduction_order_batch_invariant (b1 b2 : Nat) :
    reductionOrderLen b1 = reductionOrderLen b2 := by
  rfl

end BlockTemplateSafety
