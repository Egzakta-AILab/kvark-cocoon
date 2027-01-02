/-!
  Formal Verification of VRAM-Aware Continuous-Batch Pool Auto-Sizing for Gemma-4
  (`crates/cocoon-engine/src/gemma4.rs::gemma4_auto_batch_cap`).

  Machine-checked in pure Lean 4 (zero external dependencies, zero sorry/admit/axiom).
  Proves before any GPU execution:
    1. `autoBatchCap_bounds`: `1 <= autoBatchCap <= wantedBatchCap`.
    2. `autoBatchCap_fits_vram`: whenever `autoBatchCap > 1` and `perSlotKv > 0`,
       `autoBatchCap * perSlotKv + headroom <= freeVram`, preventing CUDA OOM when
       allocating multi-slot KV pools after large BF16 checkpoints load.
    3. Concrete hardware checks for `Gemma-4-31B-IT` (`6.875 GiB/slot` at `max_seq=8192`,
       `2 GiB` safety headroom) on 96 GiB `RTX PRO 6000 WS` (`B=8 -> 3`), 141 GiB `H200`
       (`B=8`), and tight VRAM (`B=1` zero-extra-VRAM `kv_single` reuse).
-/

namespace Gemma4AutoBatchCap

def wantedBatchCap (reqCap maxBatch : Nat) : Nat :=
  let capHi := max maxBatch 1
  if reqCap = 0 then capHi
  else min (max reqCap 1) capHi

def autoBatchCap (reqCap maxBatch freeVram perSlotKv headroom : Nat) : Nat :=
  let wanted := wantedBatchCap reqCap maxBatch
  if wanted <= 1 then
    wanted
  else if perSlotKv = 0 then
    wanted
  else
    let avail := freeVram - headroom
    let fit := avail / perSlotKv
    max (min wanted fit) 1

theorem wantedBatchCap_pos (reqCap maxBatch : Nat) :
    1 <= wantedBatchCap reqCap maxBatch := by
  unfold wantedBatchCap
  dsimp only
  by_cases h0 : reqCap = 0 <;> simp [h0] <;> omega

theorem autoBatchCap_bounds (reqCap maxBatch freeVram perSlotKv headroom : Nat) :
    1 <= autoBatchCap reqCap maxBatch freeVram perSlotKv headroom ∧
    autoBatchCap reqCap maxBatch freeVram perSlotKv headroom <= wantedBatchCap reqCap maxBatch := by
  have hw := wantedBatchCap_pos reqCap maxBatch
  unfold autoBatchCap
  dsimp only
  by_cases h1 : wantedBatchCap reqCap maxBatch <= 1
  · simp [h1]; omega
  · simp [h1]
    by_cases h2 : perSlotKv = 0
    · simp [h2]; omega
    · simp [h2]; omega

theorem autoBatchCap_fits_vram
    (reqCap maxBatch freeVram perSlotKv headroom : Nat)
    (hgt1 : autoBatchCap reqCap maxBatch freeVram perSlotKv headroom > 1)
    (hkv : perSlotKv > 0) :
    autoBatchCap reqCap maxBatch freeVram perSlotKv headroom * perSlotKv + headroom <= freeVram := by
  unfold autoBatchCap at hgt1 ⊢
  dsimp only at hgt1 ⊢
  have hkv0 : perSlotKv ≠ 0 := by omega
  by_cases h1 : wantedBatchCap reqCap maxBatch <= 1
  · simp [h1] at hgt1
    omega
  · simp [h1, hkv0] at hgt1 ⊢
    have hfit_gt1 : (freeVram - headroom) / perSlotKv > 1 := by omega
    have hle_fit :
        max (min (wantedBatchCap reqCap maxBatch) ((freeVram - headroom) / perSlotKv)) 1 <=
        (freeVram - headroom) / perSlotKv := by omega
    have hmul_le :
        max (min (wantedBatchCap reqCap maxBatch) ((freeVram - headroom) / perSlotKv)) 1 * perSlotKv <=
        ((freeVram - headroom) / perSlotKv) * perSlotKv :=
      Nat.mul_le_mul_right perSlotKv hle_fit
    have hdiv : ((freeVram - headroom) / perSlotKv) * perSlotKv <= freeVram - headroom := by
      have hdm := Nat.div_add_mod (freeVram - headroom) perSlotKv
      have hcomm : ((freeVram - headroom) / perSlotKv) * perSlotKv =
          perSlotKv * ((freeVram - headroom) / perSlotKv) := Nat.mul_comm _ _
      omega
    have hsub_pos : freeVram - headroom > 0 := by
      have h1_le : 1 * 1 <= ((freeVram - headroom) / perSlotKv) * perSlotKv :=
        Nat.mul_le_mul (by omega) (by omega)
      omega
    omega

def gemma431bSlotKv8k : Nat := 50 * (8192 * 16 * 256 * 4) + 10 * (8192 * 4 * 512 * 4)
def gemma4Headroom2GiB : Nat := 2 * 1024 * 1024 * 1024

theorem gemma4_31b_pro6000_h200_tight_auto_caps :
    gemma431bSlotKv8k = 7381975040 ∧
    autoBatchCap 8 8 (29 * 1024 * 1024 * 1024) gemma431bSlotKv8k gemma4Headroom2GiB = 3 ∧
    autoBatchCap 8 8 (75 * 1024 * 1024 * 1024) gemma431bSlotKv8k gemma4Headroom2GiB = 8 ∧
    autoBatchCap 8 8 (10 * 1024 * 1024 * 1024) gemma431bSlotKv8k gemma4Headroom2GiB = 1 := by
  decide

end Gemma4AutoBatchCap
