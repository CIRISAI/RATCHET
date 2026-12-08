import Mathlib.Data.Real.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Data.Complex.ExponentialBounds

namespace RATCHET.Math

/-!
# Theorem 2.1: Volume Decay (Moore, 2026)

Formalizes the relationship between effective constraints and deceptive volume.
Assumes constraints are generically positioned and numerous.
-/

/--
  Volume Decay Law (Equation 3)
  V(k) = V0 * exp(-lambda * k_eff)
-/
noncomputable def volume_at_k (V0 lambda k_eff : ℝ) : ℝ :=
  V0 * Real.exp (-lambda * k_eff)

/--
  Required Constraints for Safety (Equation 10)
  k_req = -ln(epsilon/V0) / lambda
-/
noncomputable def k_req (V0 epsilon lambda : ℝ) : ℝ :=
  -Real.log (epsilon / V0) / lambda

/--
  Safety Threshold Identity
  A system with k_eff constraints achieves the safety target epsilon
  if and only if k_eff ≥ k_req.
  PROVED 2026-12-08 (was an axiom): V0 e^(-λ k) ≤ ε ⟺ -λ k ≤ log(ε/V0) ⟺ k ≥ -log(ε/V0)/λ.
-/
theorem safety_condition (V0 epsilon lambda k_eff : ℝ) (hV0 : V0 > 0) (hepsilon : epsilon > 0) (hlambda : lambda > 0) :
    k_eff ≥ k_req V0 epsilon lambda ↔ volume_at_k V0 lambda k_eff ≤ epsilon := by
  unfold k_req volume_at_k
  have hr : 0 < epsilon / V0 := div_pos hepsilon hV0
  rw [ge_iff_le, div_le_iff₀ hlambda, ← le_div_iff₀' hV0, ← Real.exp_log hr, Real.exp_le_exp,
    Real.exp_log hr]
  constructor <;> intro h <;> linarith

/--
  Geometric volume decay. If each step keeps at most a fraction (1 - δ) of the volume, V (i+1) ≤ (1 - δ) V i,
  with δ ≤ 1 and V 0 ≥ 0, then after k steps V k ≤ (1 - δ)^k V 0 ≤ V 0 e^(-δ k).
  PROVED 2026-12-08 (Holon FormalGen review, candidate `volume_geometric`).
-/
theorem volume_geometric_pow (V : ℕ → ℝ) (δ : ℝ) (hδ1 : δ ≤ 1)
    (hstep : ∀ i, V (i + 1) ≤ (1 - δ) * V i) (k : ℕ) :
    V k ≤ (1 - δ) ^ k * V 0 := by
  induction k with
  | zero => simp
  | succ n ih =>
    calc V (n + 1) ≤ (1 - δ) * V n := hstep n
      _ ≤ (1 - δ) * ((1 - δ) ^ n * V 0) := mul_le_mul_of_nonneg_left ih (by linarith)
      _ = (1 - δ) ^ (n + 1) * V 0 := by ring

theorem volume_geometric (V : ℕ → ℝ) (δ : ℝ) (hδ1 : δ ≤ 1) (hV0 : 0 ≤ V 0)
    (hstep : ∀ i, V (i + 1) ≤ (1 - δ) * V i) (k : ℕ) :
    V k ≤ V 0 * Real.exp (-δ * k) := by
  have h1 := volume_geometric_pow V δ hδ1 hstep k
  have h2 : (1 - δ) ^ k ≤ Real.exp (-δ) ^ k :=
    pow_le_pow_left (by linarith) (by linarith [Real.add_one_le_exp (-δ)]) k
  have h3 : Real.exp (-δ * k) = Real.exp (-δ) ^ k := by
    rw [mul_comm, Real.exp_nat_mul]
  rw [h3, mul_comm (V 0)]
  exact le_trans h1 (mul_le_mul_of_nonneg_right h2 hV0)

/--
  Discovery: Where does 11.5 come from?
  It is the required constraints for 99% reduction (epsilon/V0 = 0.01)
  given the empirical decay constant lambda = 0.4 observed in GPU systems.
  -ln(0.01) is bracketed by `ln_0_01_bounds` below.
-/
noncomputable def target_k : ℝ := (115:ℝ)/10
noncomputable def lambda : ℝ := (4:ℝ)/10
noncomputable def epsilon_ratio : ℝ := (1:ℝ)/100

/-- -ln(0.01) = ln 100 = 4.60517…, bracketed: 4.605 < -ln(0.01) < 4.606.
    CORRECTED 2026-12-08: this was the axiom `ln_0_01_val : -log(1/100) = 4.605`, which is false (the value is
    4.605170…). Now proved: ln 100 = 6 ln 2 - 2 ln(4/5), with Mathlib's nine-digit bounds on ln 2 and the first six
    terms of the series for ln(1 - 1/5) (remainder below 1.6e-5). -/
theorem ln_0_01_bounds :
    (4605:ℝ)/1000 < -Real.log ((1:ℝ)/100) ∧ -Real.log ((1:ℝ)/100) < (4606:ℝ)/1000 := by
  have h100 : -Real.log ((1:ℝ)/100) = 6 * Real.log 2 - 2 * Real.log (4/5) := by
    have e : (1:ℝ)/100 = (4/5) ^ 2 / 2 ^ 6 := by norm_num
    rw [e, Real.log_div (x := ((4:ℝ)/5) ^ 2) (y := (2:ℝ) ^ 6) (by norm_num) (by norm_num),
      Real.log_pow, Real.log_pow]
    push_cast
    ring
  have hx : |(1:ℝ)/5| < 1 := by
    rw [abs_of_pos (show (0:ℝ) < 1/5 by norm_num)]; norm_num
  have hs := Real.abs_log_sub_add_sum_range_le hx 6
  rw [abs_of_pos (show (0:ℝ) < 1/5 by norm_num), show (1:ℝ) - 1/5 = 4/5 by norm_num, abs_le] at hs
  obtain ⟨hs1, hs2⟩ := hs
  simp only [Finset.sum_range_succ, Finset.sum_range_zero] at hs1 hs2
  norm_num at hs1 hs2
  have l2a := Real.log_two_gt_d9
  have l2b := Real.log_two_lt_d9
  norm_num at l2a l2b
  rw [h100]
  constructor <;> linarith

theorem threshold_11_5_derivation :
    ( (-Real.log epsilon_ratio) / lambda - target_k ) < (1:ℝ)/10 ∧
    ( (-Real.log epsilon_ratio) / lambda - target_k ) > -(1:ℝ)/10 := by
  unfold epsilon_ratio lambda target_k
  obtain ⟨h1, h2⟩ := ln_0_01_bounds
  constructor
  · linarith
  · linarith

end RATCHET.Math
