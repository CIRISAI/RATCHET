/-
RATCHET: Intervention Paradox Theorems

Formalization of the counterintuitive result that near critical points,
interventions that decrease ρ can increase susceptibility χ.

Source: Coherence Collapse Analysis (CCA) peer review paper, Section 7.2

Key Result:
  Near critical point ρ_c, χ ~ |ρ - ρ_c|^(-γ) for γ > 0.
  Interventions that rapidly decrease ρ push systems toward ρ_c,
  triggering the very collapse they sought to prevent.

Main Theorems:
  IP-1: Rapid decorrelation increases χ (Intervention Paradox core)
  IP-2: Path through critical zone is unavoidable
  IP-3: Rate of ρ change affects peak χ
-/

import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Topology.Basic
import Mathlib.Topology.Order.IntermediateValue

namespace RATCHET.CCA.InterventionParadox

/-!
# Critical Point Dynamics

The intervention paradox arises from the critical scaling χ ~ |ρ - ρ_c|^(-γ).
-/

/-- Parameters for critical point behavior. -/
structure CriticalParams where
  ρ_crit : ℝ               -- critical correlation
  γ : ℝ                    -- critical exponent (> 0)
  A : ℝ                    -- amplitude constant (> 0)
  h_ρ_crit_pos : 0 < ρ_crit
  h_ρ_crit_lt_one : ρ_crit < 1
  h_γ_pos : γ > 0
  h_A_pos : A > 0

/-- Susceptibility as a function of distance from critical point.
    χ(ρ) = A × |ρ - ρ_c|^(-γ)
    This diverges as ρ → ρ_c. -/
noncomputable def χ (params : CriticalParams) (ρ : ℝ) : ℝ :=
  if ρ = params.ρ_crit then 0  -- placeholder for undefined
  else params.A * |ρ - params.ρ_crit| ^ (-params.γ)

/-- System state in the rigidity regime. -/
structure RigidityState where
  ρ : ℝ                    -- current correlation (high, > 0.7)
  h_rigidity : ρ > 0.7
  h_le_one : ρ ≤ 1

/-- Target healthy state. -/
structure HealthyState where
  ρ : ℝ                    -- target correlation (moderate, ~ 0.4)
  h_lower : ρ > 0.2
  h_upper : ρ < 0.7

/-!
# The Intervention Paradox

Moving from rigidity (high ρ) to healthy (moderate ρ) requires
passing through the critical zone where χ peaks.
-/

/-- χ comparison for the intervention paradox, at ε = (ρ_start - ρ_crit)/2: the point halfway to ρ_crit has
    the larger χ, since ε^(-γ) > (2ε)^(-γ) for γ > 0.

    CORRECTED 2026-12-08: this was an axiom for EVERY ε, which is false (at ε = ρ_start - ρ_crit it states
    χ(ρ_start) > χ(ρ_start)), and IP-1 was proved from it. Now a theorem for the ε IP-1 uses. -/
theorem IP1_chi_comparison (params : CriticalParams) (ρ_start : ℝ)
    (h_start_above : ρ_start > params.ρ_crit) :
    χ params (params.ρ_crit + (ρ_start - params.ρ_crit) / 2) > χ params ρ_start := by
  have hε : 0 < (ρ_start - params.ρ_crit) / 2 := by linarith
  have h1 : params.ρ_crit + (ρ_start - params.ρ_crit) / 2 ≠ params.ρ_crit := by linarith
  have h2 : ρ_start ≠ params.ρ_crit := ne_of_gt h_start_above
  unfold χ
  rw [if_neg h1, if_neg h2]
  have a1 : |params.ρ_crit + (ρ_start - params.ρ_crit) / 2 - params.ρ_crit| = (ρ_start - params.ρ_crit) / 2 := by
    rw [show params.ρ_crit + (ρ_start - params.ρ_crit) / 2 - params.ρ_crit = (ρ_start - params.ρ_crit) / 2 by ring]
    exact abs_of_pos hε
  have a2 : |ρ_start - params.ρ_crit| = ρ_start - params.ρ_crit := abs_of_pos (by linarith)
  rw [a1, a2]
  apply mul_lt_mul_of_pos_left _ params.h_A_pos
  exact Real.rpow_lt_rpow_of_exponent_neg hε (by linarith) (by linarith [params.h_γ_pos])

/-- IP-1: Intervention Paradox Core Theorem.

    For a system in rigidity regime (ρ > ρ_c), any intervention
    that decreases ρ toward the healthy corridor must pass through
    a region where χ is higher than at the starting point.

    Specifically: if ρ_start > ρ_c > ρ_target, then there exists
    ρ_transit with ρ_target < ρ_transit < ρ_start such that
    χ(ρ_transit) > χ(ρ_start). -/
theorem IP1_intervention_paradox (params : CriticalParams)
    (ρ_start : ℝ) (ρ_target : ℝ)
    (h_start_above : ρ_start > params.ρ_crit)
    (h_target_below : ρ_target < params.ρ_crit)
    (h_start_le_one : ρ_start ≤ 1)
    (h_target_ge_zero : ρ_target ≥ 0) :
    ∃ ρ_transit : ℝ, ρ_target < ρ_transit ∧ ρ_transit < ρ_start ∧
      χ params ρ_transit > χ params ρ_start := by
  -- Choose ρ_transit closer to ρ_crit than ρ_start
  -- Since χ ~ |ρ - ρ_c|^(-γ) and γ > 0, smaller distance → larger χ
  let ε := (ρ_start - params.ρ_crit) / 2
  use params.ρ_crit + ε
  constructor
  · -- ρ_target < ρ_transit
    -- ρ_transit = ρ_crit + ε, and ρ_target < ρ_crit, so ρ_target < ρ_transit
    have hε_pos : ε > 0 := by
      simp only [ε]
      linarith
    linarith
  constructor
  · -- ρ_transit < ρ_start
    -- ρ_transit = ρ_crit + ε = ρ_crit + (ρ_start - ρ_crit)/2
    -- = (ρ_crit + ρ_start)/2 < ρ_start
    simp only [ε]
    linarith
  · -- χ(ρ_transit) > χ(ρ_start)
    -- Distance from ρ_transit to ρ_crit is ε
    -- Distance from ρ_start to ρ_crit is 2ε
    -- Since χ ~ distance^(-γ), smaller distance → larger χ
    exact IP1_chi_comparison params ρ_start h_start_above

/-- IP-2: Path Through Critical Zone is Unavoidable.

    Any continuous path from ρ_start > ρ_c to ρ_target < ρ_c
    must pass through ρ_c, where χ diverges.

    This is a topological necessity: there's no way to avoid
    the critical spike.

    Proved by the intermediate value theorem (`intermediate_value_Icc'`): f(0) = ρ_start > ρ_crit and
    f(1) = ρ_target < ρ_crit, f is continuous on [0, 1], so f takes the value ρ_crit there.

    PROVED 2026-12-08 (was an axiom). -/
theorem IP2_critical_transit_unavoidable (params : CriticalParams)
    (ρ_start ρ_target : ℝ)
    (h_start_above : ρ_start > params.ρ_crit)
    (h_target_below : ρ_target < params.ρ_crit) :
    ∀ f : ℝ → ℝ, Continuous f → f 0 = ρ_start → f 1 = ρ_target →
      ∃ t : ℝ, 0 ≤ t ∧ t ≤ 1 ∧ f t = params.ρ_crit := by
  intro f hf h0 h1
  have hmem : params.ρ_crit ∈ Set.Icc (f 1) (f 0) := by
    rw [h0, h1]
    exact ⟨le_of_lt h_target_below, le_of_lt h_start_above⟩
  obtain ⟨t, ⟨ht0, ht1⟩, hft⟩ :=
    intermediate_value_Icc' (zero_le_one : (0:ℝ) ≤ 1) hf.continuousOn hmem
  exact ⟨t, ht0, ht1, hft⟩

/-- IP-3: Rate of Change Affects Peak Susceptibility.

    Faster rate of ρ change (more aggressive intervention)
    leads to less time for the system to adapt, potentially
    increasing effective peak χ due to hysteresis effects.

    Modeling assumption: χ_effective = χ_static × (1 + rate_factor). -/
structure InterventionRate where
  rate : ℝ                 -- dρ/dt (negative for decorrelation)
  h_neg : rate < 0         -- decorrelation
  h_bounded : rate > -1    -- physical constraint

/-- Effective susceptibility including rate effects. -/
noncomputable def χ_effective (params : CriticalParams) (ρ : ℝ)
    (rate : InterventionRate) : ℝ :=
  let χ_static := χ params ρ
  let rate_factor := |rate.rate|  -- faster rate → higher multiplier
  χ_static * (1 + rate_factor)

theorem IP3_faster_rate_higher_chi (params : CriticalParams) (ρ : ℝ)
    (rate1 rate2 : InterventionRate)
    (h_ρ_ne : ρ ≠ params.ρ_crit)
    (h_faster : |rate1.rate| > |rate2.rate|) :
    χ_effective params ρ rate1 > χ_effective params ρ rate2 := by
  unfold χ_effective χ
  simp only [h_ρ_ne, ↓reduceIte]
  -- χ_static × (1 + |rate1|) > χ_static × (1 + |rate2|)
  -- Need χ_static > 0 and (1 + |rate1|) > (1 + |rate2|)
  have h_chi_pos : params.A * |ρ - params.ρ_crit| ^ (-params.γ) > 0 := by
    apply mul_pos params.h_A_pos
    apply Real.rpow_pos_of_pos
    exact abs_pos.mpr (sub_ne_zero.mpr h_ρ_ne)
  have h_factor : 1 + |rate1.rate| > 1 + |rate2.rate| := by linarith
  exact mul_lt_mul_of_pos_left h_factor h_chi_pos

/-!
# Classification of Naive Interventions

The paper identifies four intervention types that paradoxically increase χ:
1. Reducing coupling strength (regulatory restriction)
2. Adding diversity rapidly (many new uncorrelated agents)
3. Adding noise (randomization)
4. Isolation (cutting connections)
-/

/-- Types of naive interventions. -/
inductive NaiveIntervention
  | ReduceCoupling     -- regulatory restriction
  | AddDiversityFast   -- rapid addition of uncorrelated agents
  | AddNoise           -- randomization
  | Isolation          -- cutting connections

/-- Effect of intervention on ρ. All these decrease ρ. -/
def intervention_effect (i : NaiveIntervention) : ℝ → ℝ :=
  fun ρ => match i with
    | .ReduceCoupling => ρ * 0.7      -- 30% reduction
    | .AddDiversityFast => ρ * 0.5    -- 50% reduction (fastest)
    | .AddNoise => ρ * 0.8            -- 20% reduction
    | .Isolation => ρ * 0.6           -- 40% reduction

/-- IP-4: All naive interventions decrease ρ. -/
theorem IP4_naive_decreases_rho (i : NaiveIntervention) (ρ : ℝ) (hρ : ρ > 0) :
    intervention_effect i ρ < ρ := by
  unfold intervention_effect
  cases i <;> nlinarith

/-- AXIOM: rpow monotonicity for χ comparison.

    For 0 < a < b and γ > 0: a^(-γ) > b^(-γ)
    (smaller distance → larger χ).

    PROVED 2026-12-08 (was an axiom): Mathlib's `Real.rpow_lt_rpow_of_exponent_neg`. -/
theorem rpow_neg_exp_antimono (a b γ : ℝ) (ha : 0 < a) (hab : a < b) (hγ : γ > 0) :
    a ^ (-γ) > b ^ (-γ) :=
  Real.rpow_lt_rpow_of_exponent_neg ha hab (neg_neg_of_pos hγ)

/-- IP-5: Naive interventions in rigidity regime increase χ if they
    push ρ closer to ρ_crit. -/
theorem IP5_naive_increases_chi (params : CriticalParams) (i : NaiveIntervention)
    (state : RigidityState)
    (h_above_crit : state.ρ > params.ρ_crit)
    (h_effect_above_crit : intervention_effect i state.ρ > params.ρ_crit) :
    χ params (intervention_effect i state.ρ) > χ params state.ρ := by
  unfold χ
  have h_old_ne : state.ρ ≠ params.ρ_crit := ne_of_gt h_above_crit
  have h_new_ne : intervention_effect i state.ρ ≠ params.ρ_crit :=
    ne_of_gt h_effect_above_crit
  simp only [h_old_ne, h_new_ne, ↓reduceIte]
  have h_state_pos : state.ρ > 0 := by linarith [state.h_rigidity]
  have h_closer : |intervention_effect i state.ρ - params.ρ_crit| <
                  |state.ρ - params.ρ_crit| := by
    rw [abs_of_pos (by linarith : intervention_effect i state.ρ - params.ρ_crit > 0)]
    rw [abs_of_pos (by linarith : state.ρ - params.ρ_crit > 0)]
    have h_effect : intervention_effect i state.ρ < state.ρ :=
      IP4_naive_decreases_rho i state.ρ h_state_pos
    linarith
  have h_new_pos : |intervention_effect i state.ρ - params.ρ_crit| > 0 :=
    abs_pos.mpr (sub_ne_zero.mpr h_new_ne)
  have h_rpow := rpow_neg_exp_antimono
    |intervention_effect i state.ρ - params.ρ_crit|
    |state.ρ - params.ρ_crit|
    params.γ h_new_pos h_closer params.h_γ_pos
  exact mul_lt_mul_of_pos_left h_rpow params.h_A_pos

/-!
# Safe Intervention Strategies

The only safe interventions are those that dilute rather than disconnect.
-/

/-- Safe intervention strategies. -/
inductive SafeIntervention
  | Compartmentalize    -- isolate subsystems first
  | AddS3Gradually      -- dilute with empathetic agents
  | AdaptiveCoupling    -- self-regulating negative feedback

/-- S3 agent addition rate (gradual). -/
structure S3AdditionRate where
  rate : ℝ
  h_pos : rate > 0
  h_gradual : rate < 0.1  -- at most 10% per time unit

/-! IP-6 (gradual S3 addition keeps χ bounded) was an axiom here and is REMOVED 2026-12-08: as stated it is false
(its upper bound χ(ρ_new) < χ(ρ)(1 + 10 r t) fails for large γ, since χ(ρ_new)/χ(ρ) = (d/d_new)^γ is unbounded in
γ while the bound is fixed). Nothing used it. Its first conjunct is true and is proved below
(`IP6_S3_dilution_raises_chi`), and the exact ratio that replaces the second conjunct is `IP6_chi_ratio`. -/

/-- IP-6, first conjunct: while the diluted correlation ρ_new = ρ(1 - r t) stays above ρ_crit, gradual S3 addition
    RAISES χ, because ρ_new is closer to ρ_crit than ρ is. This is the intervention paradox again, for the safe
    strategy: dilution approaching ρ_crit from above still raises χ.

    PROVED 2026-12-08 (the true part of the removed axiom IP6_S3_reduces_chi). -/
theorem IP6_S3_dilution_raises_chi (params : CriticalParams) (ρ : ℝ)
    (h_rigidity : ρ > 0.7) (h_above_crit : ρ > params.ρ_crit)
    (s3_rate : S3AdditionRate) (t : ℝ) (ht : t > 0) :
    let ρ_new := ρ * (1 - s3_rate.rate * t)
    ρ_new > params.ρ_crit → χ params ρ_new > χ params ρ := by
  intro ρ_new h_new
  have hρ_pos : ρ > 0 := lt_trans params.h_ρ_crit_pos h_above_crit
  have hrt : s3_rate.rate * t > 0 := mul_pos s3_rate.h_pos ht
  have h_lt : ρ_new < ρ := by
    show ρ * (1 - s3_rate.rate * t) < ρ
    nlinarith [mul_pos hρ_pos hrt]
  have h_new_ne : ρ_new ≠ params.ρ_crit := ne_of_gt h_new
  have h_old_ne : ρ ≠ params.ρ_crit := ne_of_gt h_above_crit
  unfold χ
  rw [if_neg h_new_ne, if_neg h_old_ne]
  rw [abs_of_pos (sub_pos.mpr h_new), abs_of_pos (sub_pos.mpr h_above_crit)]
  apply mul_lt_mul_of_pos_left _ params.h_A_pos
  exact rpow_neg_exp_antimono _ _ params.γ (sub_pos.mpr h_new) (by linarith) params.h_γ_pos

/-- The exact χ ratio that the removed second conjunct of IP-6 tried to bound: off ρ_crit,
    χ(ρ_new) = χ(ρ) · (d / d_new)^γ with d = |ρ - ρ_crit| and d_new = |ρ_new - ρ_crit|. The factor (d/d_new)^γ
    is unbounded in γ, which is why no fixed bound such as 1 + 10 r t can hold for every CriticalParams. -/
theorem IP6_chi_ratio (params : CriticalParams) (ρ ρ_new : ℝ)
    (h_ne : ρ ≠ params.ρ_crit) (h_new_ne : ρ_new ≠ params.ρ_crit) :
    χ params ρ_new =
      χ params ρ * (|ρ - params.ρ_crit| / |ρ_new - params.ρ_crit|) ^ params.γ := by
  unfold χ
  rw [if_neg h_new_ne, if_neg h_ne]
  have hd : 0 < |ρ - params.ρ_crit| := abs_pos.mpr (sub_ne_zero.mpr h_ne)
  have hdn : 0 < |ρ_new - params.ρ_crit| := abs_pos.mpr (sub_ne_zero.mpr h_new_ne)
  rw [Real.div_rpow hd.le hdn.le, Real.rpow_neg hd.le, Real.rpow_neg hdn.le]
  have h1 : 0 < |ρ - params.ρ_crit| ^ params.γ := Real.rpow_pos_of_pos hd _
  have h2 : 0 < |ρ_new - params.ρ_crit| ^ params.γ := Real.rpow_pos_of_pos hdn _
  have h1' := h1.ne'
  have h2' := h2.ne'
  field_simp
  try ring

end RATCHET.CCA.InterventionParadox
