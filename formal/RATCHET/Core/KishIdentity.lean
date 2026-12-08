/-
RATCHET: the Kish identity, as a theorem

`EffectiveConstraints.k_eff` defines k_eff = k / (1 + ρ(k-1)). This file proves what that definition is FOR:
1 / k_eff is the variance of the mean of k variables with unit variances and common pairwise correlation ρ.

  * `kish_identity`: the algebraic form. For the equicorrelation matrix Σ (1 on the diagonal, ρ off it),
    the quadratic form (1/k) 1ᵀ Σ 1 (1/k), which is the variance of the mean for covariance Σ, equals 1 / k_eff.
  * `kish_variance_of_mean`: the probabilistic form. For square-integrable, centred random variables
    X₁ … X_k with E[Xᵢ Xⱼ] = 1 if i = j and ρ otherwise, Var((1/k) Σ Xᵢ) = 1 / k_eff k ρ.

Both hold for every k and every ρ (no hypothesis on the sign of 1 + ρ(k-1)).

Source: Kish, L. (1965). Survey Sampling. Wiley (the design effect 1 + ρ(k-1)).
Added 2026-12-08 at RATCHET's request (Holon FormalGen review, finding R4: the identity was a definition).
-/

import RATCHET.Core.EffectiveConstraints
import Mathlib.Probability.Variance
import Mathlib.Algebra.BigOperators.Ring

namespace RATCHET.KishIdentity

open RATCHET.EffectiveConstraints Finset MeasureTheory ProbabilityTheory

/-- 1 / k_eff k ρ = (1 + ρ (k - 1)) / k, for every k and ρ (for k = 0 both sides are 0, for k = 1 both are 1). -/
theorem one_div_k_eff (k : ℕ) (ρ : ℝ) : 1 / k_eff k ρ = (1 + ρ * ((k : ℝ) - 1)) / k := by
  unfold k_eff
  split_ifs with h
  · interval_cases k <;> simp
  · rw [one_div_div]

/-- The equicorrelation matrix: 1 on the diagonal (unit variances), ρ off it (common pairwise correlation). -/
def equicorr (k : ℕ) (ρ : ℝ) (i j : Fin k) : ℝ := if i = j then 1 else ρ

/-- Each row of the equicorrelation matrix sums to 1 + ρ(k-1). -/
theorem equicorr_row_sum (k : ℕ) (ρ : ℝ) (i : Fin k) :
    ∑ j, equicorr k ρ i j = 1 + ρ * ((k : ℝ) - 1) := by
  have h : ∀ j : Fin k, equicorr k ρ i j = ρ + (if i = j then 1 - ρ else 0) := by
    intro j; unfold equicorr; split_ifs <;> ring
  rw [Finset.sum_congr rfl (fun j _ => h j), Finset.sum_add_distrib, Finset.sum_ite_eq]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, Finset.mem_univ,
    if_true]
  ring

/-- All entries of the equicorrelation matrix sum to k (1 + ρ(k-1)). -/
theorem equicorr_total (k : ℕ) (ρ : ℝ) :
    ∑ i, ∑ j, equicorr k ρ i j = k * (1 + ρ * ((k : ℝ) - 1)) := by
  simp only [equicorr_row_sum, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]

/-- **The Kish identity.** For k variables with unit variances and common pairwise correlation ρ, the variance of
    their mean, (1/k) 1ᵀ Σ 1 (1/k) with Σ the equicorrelation matrix, is 1 / k_eff k ρ. So k_eff is the number of
    independent unit-variance variables whose mean has the same variance. -/
theorem kish_identity (k : ℕ) (ρ : ℝ) :
    ∑ i : Fin k, ∑ j : Fin k, (1 / (k : ℝ)) * equicorr k ρ i j * (1 / (k : ℝ)) = 1 / k_eff k ρ := by
  rw [one_div_k_eff]
  have e : ∀ i j : Fin k,
      (1 / (k : ℝ)) * equicorr k ρ i j * (1 / (k : ℝ)) = (1 / (k : ℝ)) ^ 2 * equicorr k ρ i j := by
    intro i j; ring
  simp_rw [e, ← Finset.mul_sum, equicorr_total]
  rcases Nat.eq_zero_or_pos k with hk | hk
  · subst hk; simp
  · have hk' : (k : ℝ) ≠ 0 := by exact_mod_cast hk.ne'
    first
      | (field_simp; ring)
      | field_simp

/-- **The Kish identity, probabilistic form.** Let X₁ … X_k be square-integrable random variables on a probability
    space, centred, with E[Xᵢ Xⱼ] = 1 for i = j and ρ for i ≠ j (unit variances, pairwise correlation ρ). Then
    Var((1/k) Σᵢ Xᵢ) = 1 / k_eff k ρ. -/
theorem kish_variance_of_mean {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    (k : ℕ) (ρ : ℝ) (X : Fin k → Ω → ℝ)
    (hX : ∀ i, Memℒp (X i) 2 μ)
    (hcent : ∀ i, ∫ ω, X i ω ∂μ = 0)
    (hcov : ∀ i j, ∫ ω, X i ω * X j ω ∂μ = equicorr k ρ i j) :
    variance (fun ω => (1 / (k : ℝ)) * ∑ i, X i ω) μ = 1 / k_eff k ρ := by
  have hY : Memℒp (fun ω => (1 / (k : ℝ)) * ∑ i, X i ω) 2 μ :=
    (memℒp_finset_sum Finset.univ (fun i _ => hX i)).const_mul (1 / (k : ℝ))
  have hint : ∀ i, Integrable (X i) μ := fun i => (hX i).integrable one_le_two
  have hprod : ∀ i j, Integrable (fun ω => X i ω * X j ω) μ := by
    intro i j
    have h := Memℒp.smul (p := 1) (hX j) (hX i) (by rw [ENNReal.add_halves, div_one])
    rw [memℒp_one_iff_integrable] at h
    exact h
  have hmean : ∫ ω, (1 / (k : ℝ)) * ∑ i, X i ω ∂μ = 0 := by
    rw [integral_mul_left, integral_finset_sum _ (fun i _ => hint i)]
    simp [hcent]
  have e : ∀ ω, ((1 / (k : ℝ)) * ∑ i, X i ω) ^ 2
      = ∑ i, ∑ j, (1 / (k : ℝ)) ^ 2 * (X i ω * X j ω) := by
    intro ω
    rw [mul_pow, sq (∑ i, X i ω), Finset.sum_mul_sum]
    simp_rw [Finset.mul_sum]
  have hsq : ∫ ω, ((1 / (k : ℝ)) * ∑ i, X i ω) ^ 2 ∂μ
      = ∑ i : Fin k, ∑ j : Fin k, (1 / (k : ℝ)) * equicorr k ρ i j * (1 / (k : ℝ)) := by
    simp_rw [e]
    rw [integral_finset_sum]
    · refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [integral_finset_sum]
      · refine Finset.sum_congr rfl (fun j _ => ?_)
        rw [integral_mul_left, hcov]
        ring
      · intro j _
        exact (hprod i j).const_mul _
    · intro i _
      exact integrable_finset_sum _ (fun j _ => (hprod i j).const_mul _)
  rw [variance_def' hY]
  simp only [Pi.pow_apply]
  rw [hmean, hsq, kish_identity]
  ring

end RATCHET.KishIdentity
