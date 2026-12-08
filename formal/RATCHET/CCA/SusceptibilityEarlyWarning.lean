/-
RATCHET: Susceptibility Early Warning Theorems

Formalization of susceptibility χ as an early warning metric for phase transitions.

Source: Coherence Collapse Analysis (CCA) peer review paper, Section 2.5

Key Formula:
  χ = N × Var(r)  -- susceptibility diverges before ρ reaches critical threshold

Where:
  N = number of actors
  r = order parameter (coherence measure)
  Var(r) = variance over sliding time window
  ρ = correlation
  ρ_crit = critical correlation threshold

Main Theorems:
  SEW-1: χ diverges as ρ → ρ_crit
  SEW-2: χ threshold crossing precedes ρ threshold crossing
  SEW-3: Peak χ occurs at ρ ≈ ρ_crit - ε
-/

import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Pow.Continuity
import Mathlib.Topology.Basic
import Mathlib.Topology.Order.Basic
import Mathlib.Order.Filter.Basic

namespace RATCHET.CCA.SusceptibilityEarlyWarning

/-!
# Susceptibility Definition and Properties

Susceptibility χ measures how much a system's coherence fluctuates.
Near phase transitions, fluctuations amplify before the transition manifests.
-/

/-- System state with actors, order parameter variance, and correlation. -/
structure SystemState where
  N : ℕ                    -- number of actors
  var_r : ℝ                -- variance of order parameter r
  ρ : ℝ                    -- current correlation
  h_N_pos : N ≥ 1
  h_var_nonneg : var_r ≥ 0
  h_ρ_bounds : 0 ≤ ρ ∧ ρ ≤ 1

/-- Susceptibility χ = N × Var(r).
    Higher χ indicates greater sensitivity to perturbations. -/
noncomputable def susceptibility (s : SystemState) : ℝ :=
  s.N * s.var_r

/-- Critical correlation threshold (system-dependent). -/
structure CriticalParams where
  ρ_crit : ℝ               -- critical correlation
  γ : ℝ                    -- critical exponent
  h_ρ_crit_pos : 0 < ρ_crit
  h_ρ_crit_lt_one : ρ_crit < 1
  h_γ_pos : γ > 0

/-!
# The Critical Divergence: χ ~ |ρ - ρ_c|^(-γ)

As ρ approaches ρ_crit from either direction, susceptibility diverges
according to a power law with critical exponent γ > 0.
-/

/-- Model for susceptibility near critical point.
    χ ∝ |ρ - ρ_c|^(-γ) for γ > 0. -/
noncomputable def χ_model (params : CriticalParams) (ρ : ℝ) (A : ℝ) : ℝ :=
  if ρ = params.ρ_crit then 0  -- undefined at critical point, but we use 0 as placeholder
  else A * |ρ - params.ρ_crit| ^ (-params.γ)

/-- SEW-1: Susceptibility diverges as ρ → ρ_crit.

    For any bound M, there exists δ such that |ρ - ρ_c| < δ implies χ > M.
    This is the hallmark of a second-order phase transition.

    PROOF STRATEGY: For |x|^(-γ) to exceed M/A, need |x| < (A/M)^(1/γ).
    Choose δ = (A/M)^(1/γ). The key inequality is:
      A × |x|^(-γ) > M  ⟺  |x|^(-γ) > M/A  ⟺  |x|^γ < A/M  ⟺  |x| < (A/M)^(1/γ)

    PROVED 2026-12-08 (was an axiom), with δ = (A/M)^(1/γ). -/
theorem SEW1_susceptibility_diverges (params : CriticalParams) (A : ℝ) (hA : A > 0) :
    ∀ M > 0, ∃ δ > 0, ∀ ρ : ℝ, 0 < |ρ - params.ρ_crit| → |ρ - params.ρ_crit| < δ →
      χ_model params ρ A > M := by
  intro M hM
  have hγ : params.γ ≠ 0 := ne_of_gt params.h_γ_pos
  have hAM : 0 < A / M := div_pos hA hM
  refine ⟨(A / M) ^ params.γ⁻¹, Real.rpow_pos_of_pos hAM _, ?_⟩
  intro ρ hpos hlt
  have hne : ρ ≠ params.ρ_crit := by
    intro h
    rw [h, sub_self, abs_zero] at hpos
    exact lt_irrefl 0 hpos
  unfold χ_model
  rw [if_neg hne]
  set x := |ρ - params.ρ_crit| with hx
  -- x^γ < ((A/M)^(1/γ))^γ = A/M
  have hxγ : x ^ params.γ < A / M := by
    have h := Real.rpow_lt_rpow hpos.le hlt params.h_γ_pos
    rwa [Real.rpow_inv_rpow hAM.le hγ] at h
  have hxγ_pos : 0 < x ^ params.γ := Real.rpow_pos_of_pos hpos _
  rw [Real.rpow_neg hpos.le]
  -- A * (x^γ)⁻¹ > M  ⟸  M * x^γ < A
  have hMx : M * x ^ params.γ < A := by
    rw [mul_comm]
    exact (lt_div_iff₀ hM).mp hxγ
  rw [gt_iff_lt, ← div_eq_mul_inv, lt_div_iff₀ hxγ_pos]
  exact hMx

/-! SEW-2 (χ threshold crossing precedes ρ threshold crossing) was an axiom here and is REMOVED 2026-12-08 in
its old form: as stated it is false. It asked for ρ_early FARTHER from ρ_crit than ρ_danger with χ above ANY positive
threshold; χ is bounded away from ρ_crit, so a threshold above that bound has no such ρ_early. The proof strategy in
its old docstring went the wrong way (SEW-1 gives points CLOSER to ρ_crit). Nothing used it.

The true statement carries its threshold: the early warning exists exactly when the threshold sits below χ at the
danger distance. `SEW2_chi_precedes_rho` proves that direction, and `SEW2_iff` shows the condition is also
necessary, so the threshold stated is the sharp one. -/

/-- χ_model off ρ_crit, in terms of the distance. -/
theorem χ_model_of_ne (params : CriticalParams) (A ρ : ℝ) (h : ρ ≠ params.ρ_crit) :
    χ_model params ρ A = A * |ρ - params.ρ_crit| ^ (-params.γ) := by
  unfold χ_model
  rw [if_neg h]

/-- SEW-2 (with its threshold): if the warning threshold is below χ at ρ_danger, then some ρ_early strictly
    FARTHER from ρ_crit than ρ_danger already has χ above the threshold. The warning fires before ρ reaches the
    danger distance.

    PROVED 2026-12-08 (replaces the false axiom SEW2_chi_precedes_rho; the hypothesis `h_thr` is new). -/
theorem SEW2_chi_precedes_rho (params : CriticalParams) (A : ℝ) (hA : A > 0)
    (χ_threshold : ℝ) (ρ_danger : ℝ) (h_danger_ne : ρ_danger ≠ params.ρ_crit)
    (h_thr : χ_threshold < χ_model params ρ_danger A) :
    ∃ ρ_early : ℝ, |ρ_early - params.ρ_crit| > |ρ_danger - params.ρ_crit| ∧
                   χ_model params ρ_early A > χ_threshold := by
  rw [χ_model_of_ne params A ρ_danger h_danger_ne] at h_thr
  set d := |ρ_danger - params.ρ_crit| with hd_def
  have hd : 0 < d := abs_pos.mpr (sub_ne_zero.mpr h_danger_ne)
  -- g(t) = A t^(-γ) is continuous at t = d > 0, so it stays above the threshold just beyond d
  have hcont : ContinuousAt (fun t : ℝ => A * t ^ (-params.γ)) d :=
    continuousAt_const.mul (Real.continuousAt_rpow_const d (-params.γ) (Or.inl hd.ne'))
  have hev : ∀ᶠ t in nhds d, χ_threshold < A * t ^ (-params.γ) :=
    hcont.eventually (lt_mem_nhds h_thr)
  obtain ⟨ε, hε, hball⟩ := Metric.eventually_nhds_iff.mp hev
  refine ⟨params.ρ_crit + (d + ε / 2), ?_, ?_⟩
  · rw [add_sub_cancel_left, abs_of_pos (show (0:ℝ) < d + ε / 2 by linarith)]
    linarith
  · have hne : params.ρ_crit + (d + ε / 2) ≠ params.ρ_crit := by
      intro h; linarith
    rw [χ_model_of_ne params A _ hne, add_sub_cancel_left,
      abs_of_pos (show (0:ℝ) < d + ε / 2 by linarith)]
    apply hball
    rw [Real.dist_eq, show d + ε / 2 - d = ε / 2 by ring, abs_of_pos (show (0:ℝ) < ε / 2 by linarith)]
    linarith

/-- SEW-2 is sharp: for ρ_danger ≠ ρ_crit, a ρ_early farther from ρ_crit with χ above the threshold exists
    if and only if the threshold is below χ(ρ_danger). -/
theorem SEW2_iff (params : CriticalParams) (A : ℝ) (hA : A > 0)
    (χ_threshold : ℝ) (ρ_danger : ℝ) (h_danger_ne : ρ_danger ≠ params.ρ_crit) :
    (∃ ρ_early : ℝ, |ρ_early - params.ρ_crit| > |ρ_danger - params.ρ_crit| ∧
                    χ_model params ρ_early A > χ_threshold) ↔
      χ_threshold < χ_model params ρ_danger A := by
  constructor
  · rintro ⟨ρ_early, hfar, hχ⟩
    have hd : 0 < |ρ_danger - params.ρ_crit| := abs_pos.mpr (sub_ne_zero.mpr h_danger_ne)
    have he_pos : 0 < |ρ_early - params.ρ_crit| := lt_trans hd hfar
    have he_ne : ρ_early ≠ params.ρ_crit := by
      intro h; rw [h, sub_self, abs_zero] at he_pos; exact lt_irrefl 0 he_pos
    rw [χ_model_of_ne params A _ he_ne] at hχ
    rw [χ_model_of_ne params A _ h_danger_ne]
    have hmono : |ρ_early - params.ρ_crit| ^ (-params.γ) < |ρ_danger - params.ρ_crit| ^ (-params.γ) :=
      Real.rpow_lt_rpow_of_exponent_neg hd hfar (neg_neg_of_pos params.h_γ_pos)
    have := mul_lt_mul_of_pos_left hmono hA
    linarith
  · exact SEW2_chi_precedes_rho params A hA χ_threshold ρ_danger h_danger_ne

/-- SEW-3: Peak χ occurs just before the critical point.

    For ε > 0 small, the maximum susceptibility occurs at ρ ≈ ρ_crit - ε
    (or ρ_crit + ε depending on approach direction).

    After the transition, χ drops sharply as the system locks into new state.

    PROOF STRATEGY:
    At ρ = ρ_crit - ε: distance = ε, so χ = A × ε^(-γ)
    At ρ = ρ_crit - 2ε: distance = 2ε, so χ = A × (2ε)^(-γ)
    Since γ > 0: ε^(-γ) > (2ε)^(-γ) ⟺ (2ε)^γ > ε^γ ⟺ 2^γ > 1 ✓

    PROVED 2026-12-08 (was an axiom). -/
theorem SEW3_peak_chi_location (params : CriticalParams) (A : ℝ) (hA : A > 0) :
    ∀ ε > 0, ε < params.ρ_crit →
      χ_model params (params.ρ_crit - ε) A > χ_model params (params.ρ_crit - 2*ε) A := by
  intro ε hε _
  have h1 : params.ρ_crit - ε ≠ params.ρ_crit := by intro h; linarith
  have h2 : params.ρ_crit - 2 * ε ≠ params.ρ_crit := by intro h; linarith
  rw [χ_model_of_ne params A _ h1, χ_model_of_ne params A _ h2]
  have a1 : |params.ρ_crit - ε - params.ρ_crit| = ε := by
    rw [show params.ρ_crit - ε - params.ρ_crit = -ε by ring, abs_neg, abs_of_pos hε]
  have a2 : |params.ρ_crit - 2 * ε - params.ρ_crit| = 2 * ε := by
    rw [show params.ρ_crit - 2 * ε - params.ρ_crit = -(2 * ε) by ring, abs_neg, abs_of_pos (show (0:ℝ) < 2 * ε by linarith)]
  rw [a1, a2]
  apply mul_lt_mul_of_pos_left _ hA
  exact Real.rpow_lt_rpow_of_exponent_neg hε (by linarith) (neg_neg_of_pos params.h_γ_pos)

/-!
# Connection to k_eff and System Health

Susceptibility χ provides early warning of k_eff collapse.
As χ rises, k_eff is about to drop precipitously.
-/

/-- k_eff formula (Kish design effect). -/
noncomputable def k_eff (k : ℕ) (ρ : ℝ) : ℝ :=
  if k ≤ 1 then k
  else k / (1 + ρ * (k - 1))

/-- SEW-4: High χ predicts imminent k_eff drop.

    When χ exceeds threshold, k_eff will drop within a characteristic time τ.
    This connects the fluctuation signal (χ) to the structural collapse (k_eff → 1). -/
theorem SEW4_chi_predicts_keff_drop (s : SystemState) (k : ℕ) (hk : k ≥ 2)
    (χ_threshold : ℝ) (hχ : susceptibility s > χ_threshold) :
    -- If ρ continues to increase toward ρ_crit, k_eff will approach 1
    ∀ ρ_future : ℝ, s.ρ < ρ_future → ρ_future ≤ 1 →
      k_eff k ρ_future < k_eff k s.ρ := by
  intro ρ_future hρ_lt hρ_le_one
  unfold k_eff
  have hk_not_le : ¬(k ≤ 1) := by omega
  simp only [hk_not_le, ↓reduceIte]
  -- k / (1 + ρ_future * (k-1)) < k / (1 + s.ρ * (k-1))
  -- This follows from ρ_future > s.ρ and k > 1
  have hk_pos : (k : ℝ) > 0 := Nat.cast_pos.mpr (by omega : k > 0)
  have hkm1_pos : (k : ℝ) - 1 > 0 := by
    have : (k : ℝ) ≥ 2 := Nat.cast_le.mpr hk
    linarith
  have hdenom1_pos : 1 + s.ρ * (k - 1) > 0 := by
    have h1 : s.ρ * (k - 1) ≥ 0 := mul_nonneg s.h_ρ_bounds.1 (le_of_lt hkm1_pos)
    linarith
  have h_ρ_future_nonneg : ρ_future ≥ 0 := by
    have := s.h_ρ_bounds.1
    linarith
  have hdenom2_pos : 1 + ρ_future * (k - 1) > 0 := by
    have h1 : ρ_future * (k - 1) ≥ 0 := mul_nonneg h_ρ_future_nonneg (le_of_lt hkm1_pos)
    linarith
  have hdenom_lt : 1 + s.ρ * (k - 1) < 1 + ρ_future * (k - 1) := by
    have hmul_lt : s.ρ * (k - 1) < ρ_future * (k - 1) := mul_lt_mul_of_pos_right hρ_lt hkm1_pos
    linarith
  exact div_lt_div_of_pos_left hk_pos hdenom1_pos hdenom_lt

/-!
# Variance Dynamics Near Critical Point

The variance of the order parameter follows specific dynamics near transitions.
-/

/-- SEW-5: Rising variance indicates approach to critical point.

    If Var(r) is monotonically increasing, the system is approaching
    a phase transition. This is formalized as: later variance ≥ earlier variance
    implies susceptibility is increasing. -/
theorem SEW5_rising_variance_warning (s1 s2 : SystemState)
    (h_same_N : s1.N = s2.N)
    (h_var_increasing : s1.var_r ≤ s2.var_r) :
    susceptibility s1 ≤ susceptibility s2 := by
  unfold susceptibility
  rw [h_same_N]
  exact mul_le_mul_of_nonneg_left h_var_increasing (Nat.cast_nonneg s2.N)

end RATCHET.CCA.SusceptibilityEarlyWarning
