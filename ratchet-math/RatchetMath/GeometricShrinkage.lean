import Mathlib.Data.Real.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real

namespace RATCHET.Math

/-!
# Geometric Shrinkage in High Dimensions

This module formalizes the adversarial audit of the "2.3/r" law: the number of constraints needed to reach a volume
reduction Q scales with sqrt(D)/r.

SCOPE. Every theorem here is a fact about the MODEL volume_reduction = (1 - p)^k, with p = hitting_prob r D, under
the volume-decay law. CCA v5 withdrew that law as a description of measured systems (it was wrong by 1.9 to 4.1x).
These are statements about the model, not about a measured system.

The least k reaching (1 - p)^k ≤ Q is bracketed on both sides (2026-12-08, replacing the axiom k_req_high_d):
  * `k_req_high_d_sufficient`: every k ≥ |ln Q| / p reaches it, since (1 - p)^k ≤ e^(-pk);
  * `k_req_high_d_necessary`: every k that reaches it has k ≥ (1 - p) |ln Q| / p, since -ln(1 - p) ≤ p / (1 - p).
With |ln Q| / p = sqrt(D) |ln Q| / (2.5 r), the requirement scales with sqrt(D)/r up to the factor (1 - p).
-/

/-- 
  The Hitting Probability p of a random hyperplane on a ball of radius r 
  in D-dimensional reasoning space.
  
  Discovery: In high dimensions, the expected width of the hypercube projection 
  is approx sqrt(2D/pi). Thus p ~ 2.5 * r / sqrt(D).
-/
noncomputable def hitting_prob (r : ℝ) (D : ℝ) : ℝ :=
  ( (25:ℝ)/10 * r ) / (Real.sqrt D)

/--
  The volume reduction factor after k independent constraints.
-/
noncomputable def volume_reduction (r : ℝ) (D : ℝ) (k : ℝ) : ℝ :=
  (1 - hitting_prob r D) ^ k

/-! ## The least k, bracketed (general p) -/

/-- Sufficiency: for 0 < p < 1 and 0 < Q < 1, every k ≥ |ln Q| / p gives (1 - p)^k ≤ Q, because
    ln(1 - p) ≤ -p, so (1 - p)^k = e^(k ln(1 - p)) ≤ e^(-pk) ≤ Q. -/
theorem one_sub_rpow_le_of_ge (p Q k : ℝ) (hp0 : 0 < p) (hp1 : p < 1) (hQ : 0 < Q) (hQ1 : Q < 1)
    (hk : k ≥ |Real.log Q| / p) : (1 - p) ^ k ≤ Q := by
  have hlogQ : Real.log Q < 0 := Real.log_neg hQ hQ1
  rw [abs_of_neg hlogQ] at hk
  have hk' : -Real.log Q ≤ k * p := (div_le_iff₀ hp0).mp hk
  have hk0 : 0 ≤ k := by nlinarith
  have h1p : (0 : ℝ) < 1 - p := by linarith
  have hlog : Real.log (1 - p) ≤ -p := by
    have := Real.log_le_sub_one_of_pos h1p
    linarith
  rw [Real.rpow_def_of_pos h1p]
  calc Real.exp (Real.log (1 - p) * k) ≤ Real.exp (Real.log Q) :=
        Real.exp_le_exp.mpr (by nlinarith [mul_le_mul_of_nonneg_right hlog hk0])
    _ = Q := Real.exp_log hQ

/-- Necessity: for 0 < p < 1 and 0 < Q < 1, every k with (1 - p)^k ≤ Q has k ≥ (1 - p) |ln Q| / p, because
    k (-ln(1 - p)) ≥ -ln Q and -ln(1 - p) = ln(1/(1 - p)) ≤ 1/(1 - p) - 1 = p / (1 - p). -/
theorem ge_of_one_sub_rpow_le (p Q k : ℝ) (hp0 : 0 < p) (hp1 : p < 1) (hQ : 0 < Q) (hQ1 : Q < 1)
    (h : (1 - p) ^ k ≤ Q) : k ≥ (1 - p) * |Real.log Q| / p := by
  have hlogQ : Real.log Q < 0 := Real.log_neg hQ hQ1
  rw [abs_of_neg hlogQ]
  have h1p : (0 : ℝ) < 1 - p := by linarith
  have h1p' : (1 : ℝ) - p ≠ 0 := h1p.ne'
  rw [Real.rpow_def_of_pos h1p, ← Real.exp_log hQ, Real.exp_le_exp] at h
  have hL0 : Real.log (1 - p) < 0 := Real.log_neg h1p (by linarith)
  have hLub : -Real.log (1 - p) ≤ p / (1 - p) := by
    have := Real.log_le_sub_one_of_pos (inv_pos.mpr h1p)
    rw [Real.log_inv] at this
    have e : (1 - p)⁻¹ - 1 = p / (1 - p) := by
      rw [inv_eq_one_div, div_sub_one h1p', sub_sub_cancel]
    linarith
  have hk : 0 < k := by nlinarith
  have h3 : -Real.log Q ≤ k * (p / (1 - p)) := by
    nlinarith [mul_le_mul_of_nonneg_left hLub hk.le]
  have h4 : k * (p / (1 - p)) * (1 - p) = k * p := by
    rw [mul_assoc, div_mul_cancel₀ p h1p']
  rw [ge_iff_le, div_le_iff₀ hp0]
  nlinarith [mul_le_mul_of_nonneg_right h3 h1p.le]

/-! ## In the model: p = hitting_prob r D -/

/-- 0 < p < 1 when r > 0, D ≥ 1 and 2.5 r < sqrt(D). -/
theorem hitting_prob_pos_lt_one (r D : ℝ) (hr : r > 0) (hD : D ≥ 1) (hrD : (25:ℝ)/10 * r < Real.sqrt D) :
    0 < hitting_prob r D ∧ hitting_prob r D < 1 := by
  have hs : 0 < Real.sqrt D := Real.sqrt_pos.mpr (by linarith)
  unfold hitting_prob
  exact ⟨div_pos (by linarith) hs, (div_lt_one hs).mpr hrD⟩

/--
  High-Dimensional Stability Requirement, two-sided. With p = hitting_prob r D = 2.5 r / sqrt(D):
  (i) every k ≥ |ln Q| / p achieves volume_reduction ≤ Q, and
  (ii) every k achieving volume_reduction ≤ Q has k ≥ (1 - p) |ln Q| / p.
  REPLACES 2026-12-08 the axiom `k_req_high_d`, which asserted only that some k at or above the bound works (true,
  but it took no lower bound on the least k). A fact about the model (1 - p)^k; see the module docstring.
-/
theorem k_req_high_d (r D Q : ℝ) (hr : r > 0) (hD : D ≥ 1) (hrD : (25:ℝ)/10 * r < Real.sqrt D)
    (hQ : Q > 0) (hQ_lt_1 : Q < 1) :
    (∀ k : ℝ, k ≥ |Real.log Q| / hitting_prob r D → volume_reduction r D k ≤ Q) ∧
    (∀ k : ℝ, volume_reduction r D k ≤ Q →
      k ≥ (1 - hitting_prob r D) * |Real.log Q| / hitting_prob r D) := by
  obtain ⟨hp0, hp1⟩ := hitting_prob_pos_lt_one r D hr hD hrD
  exact ⟨fun k hk => one_sub_rpow_le_of_ge _ Q k hp0 hp1 hQ hQ_lt_1 hk,
    fun k hk => ge_of_one_sub_rpow_le _ Q k hp0 hp1 hQ hQ_lt_1 hk⟩

/-- |ln Q| / p is the sqrt(D) |ln Q| / (2.5 r) form of the bound. -/
theorem bound_eq (r D Q : ℝ) :
    |Real.log Q| / hitting_prob r D = (Real.sqrt D / ((25:ℝ)/10 * r)) * |Real.log Q| := by
  unfold hitting_prob
  rw [div_div_eq_mul_div]
  ring

/-- 
  Discovery: For D=1024, r=0.2, Q=0.01 (where |log 0.01| ≈ 4.6), 
  k_req is significantly greater than the low-D assumption.
-/
noncomputable def D_audit : ℝ := 1024
noncomputable def r_audit : ℝ := (2:ℝ)/10
noncomputable def log_Q_abs_audit : ℝ := (46:ℝ)/10 -- approximation of |log 0.01|
noncomputable def k_old : ℝ := (115:ℝ)/10
noncomputable def k_new : ℝ := (Real.sqrt D_audit / ((25:ℝ)/10 * r_audit)) * log_Q_abs_audit

theorem threshold_inflation_audit (h : Real.sqrt D_audit = 32) :
    k_new / k_old > 25 := by
  unfold k_new log_Q_abs_audit r_audit k_old
  rw [h]
  norm_num

theorem sqrt_D_audit : Real.sqrt D_audit = 32 := by
  unfold D_audit
  rw [show (1024:ℝ) = 32 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]

/-- The audit on the NECESSITY bound: at D = 1024, r = 0.2, p = 0.015625, and the least k reaching Q is at least
    (1 - p) k_new = 0.984375 x 294.4, which is still more than 25 x k_old (25.2 x 11.5). With the approximation
    |ln 0.01| ≈ 4.6 used by k_new. -/
theorem threshold_inflation_audit_necessary :
    (1 - hitting_prob r_audit D_audit) * k_new / k_old > 25 := by
  unfold k_new hitting_prob log_Q_abs_audit r_audit k_old
  rw [sqrt_D_audit]
  norm_num


end RATCHET.Math
