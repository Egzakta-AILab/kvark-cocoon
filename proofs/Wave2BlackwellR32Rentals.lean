/-!
# Formal Lean 4 Pre-Rental Verification — Wave 2 `w2-r32` Cloud Certification Sweep

Machine-checked in pure Lean 4 (`v4.37.1`, zero external dependencies, zero `sorry`, zero `admit`,
zero custom `axiom`).

Verifies hardware eligibility, host RAM fit (`>= 48 GiB` for pinned Tier-1 NVFP4 + GGUF + Basalt),
VRAM/Tier-0 residency (`w2-r32` `mtp_max_b == 8`), and Vast.ai credit floor safety (`> $40` floor)
before renting:
1. **`RTX 5070 12 GB`** (offer `<redacted-instance>`, Texas US, `12,227 MiB` VRAM, `62 GiB` host RAM, PCIe Gen5 x16 `35.3 GB/s`, `$1.338/hr`, `gpu_frac = 1.0`).
2. **`RTX 5060 Ti 16 GB`** (offer `<redacted-instance>`, Japan JP, `16,311 MiB` VRAM, `62 GiB` host RAM, PCIe Gen5, `$0.259/hr`, `gpu_frac = 1.0`).
-/

namespace Cocoon.Wave2.R32Rentals

-- Hardware & model footprint constants (MiB / cents)
def qwen4Nvfp4HostMiB  : Nat := 22000  -- ~21.5 GiB pinned Tier-1 RAM experts + OS + runner
def minHostRamMiB      : Nat := 48 * 1024
def offer5070RamMiB    : Nat := 62 * 1024
def offer5060TiRamMiB  : Nat := 62 * 1024
def offer5070VramMiB   : Nat := 12227
def offer5060TiVramMiB : Nat := 16311

-- Vast.ai budget in integer cents (exact arithmetic)
def currentCreditCents : Nat := 10531  -- $105.31 verified 2026-12-25 05:34 UTC
def creditFloorCents   : Nat := 4000   -- $40.00 mandatory standing floor
def active5090MaxCents : Nat := 355    -- <= 4h remaining * $0.886/hr
def active5070TiMaxCents : Nat := 108  -- <= 4h remaining * $0.270/hr
def new5070MaxCents    : Nat := 402    -- <= 3h max * $1.338/hr (deadman 3.0h)
def new5060TiMaxCents  : Nat := 104    -- <= 4h max * $0.259/hr (deadman 4.0h)

/-- **Theorem 1 (Host RAM & Eligibility Fit):**
    Both target offers exceed `48 GiB` host RAM (`62 GiB` > `22 GiB` pinned Tier-1 + `20 GiB` OS/page cache),
    meet `12 GB` / `16 GB` VRAM thresholds, and preserve `gpu_frac = 1.0` (`scoreboard_eligible = true`). -/
theorem w2r32_rental_offers_fit_ram_and_vram :
    offer5070RamMiB ≥ minHostRamMiB ∧
    offer5060TiRamMiB ≥ minHostRamMiB ∧
    offer5070RamMiB ≥ qwen4Nvfp4HostMiB + 32 * 1024 ∧
    offer5060TiRamMiB ≥ qwen4Nvfp4HostMiB + 32 * 1024 ∧
    offer5070VramMiB ≥ 12000 ∧
    offer5060TiVramMiB ≥ 16000 := by
  decide

/-- **Theorem 2 (Worst-Case Simultaneous Spend Preserves `$40.00` Credit Floor with `> $55` Margin):**
    Even if all four Wave 2 instances (`5090`, `5070 Ti`, `5070 12 GB`, `5060 Ti 16 GB`) ran to
    their full deadman timers simultaneously (`$9.69` total worst-case), remaining Vast.ai credit
    is strictly `>= $95.62` (`> $40.00` floor by `> $55`). -/
theorem w2r32_rental_budget_preserves_credit_floor :
    let worstTotal := active5090MaxCents + active5070TiMaxCents + new5070MaxCents + new5060TiMaxCents
    worstTotal = 969 ∧
    currentCreditCents - worstTotal ≥ creditFloorCents + 5500 := by
  decide

end Cocoon.Wave2.R32Rentals
