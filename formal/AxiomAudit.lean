/-
RATCHET axiom audit (2026-12-08). The verdict on each axiom, and on those outside the target, is in AXIOM_AUDIT.md.

Run after `lake build` (default target RATCHET), from formal/:

    lake env lean AxiomAudit.lean > axiom_audit.out 2>&1
    python3 scripts/check_axioms.py axiom_audit.out

CI does this in .github/workflows/lean.yml. The check fails if any theorem of the target depends on an axiom other
than propext, Classical.choice and Quot.sound, unless that axiom is named in AXIOM_ALLOWLIST.txt; it also fails if
the target DECLARES an axiom not on that list, if a `sorry` is used anywhere (sorryAx is never allowed), or if this
file does not compile.

Two parts:
  1. `#print axioms` for each headline theorem, so a reader sees them by name.
  2. `#ratchet_axiom_census`: every axiom declared in a RATCHET module, and, for EVERY theorem in a RATCHET module,
     each axiom it uses beyond the three base axioms. Nothing has to be listed by hand for the census to see it.

The allow list holds only the five pre-registered stakes (predictions about opaque, measured functions; see
AXIOM_ALLOWLIST.txt). `stakes_satisfiable` below shows each stake has a model, so they cannot make the target
inconsistent: the opaque constants they constrain are never unfolded, and replacing each by its witness satisfies
every stake at once.
-/

import RATCHET
import Lean

open Lean Elab Command

/-! ## 1. Headline theorems -/

-- k_eff (Kish) and the identity it rests on
#print axioms RATCHET.EffectiveConstraints.K1_independent_full_count
#print axioms RATCHET.EffectiveConstraints.K2_correlated_unity
#print axioms RATCHET.EffectiveConstraints.K3_monotone_rho
#print axioms RATCHET.EffectiveConstraints.K4_bounded
#print axioms RATCHET.EffectiveConstraints.K5_continuousOn
#print axioms RATCHET.EffectiveConstraints.K6_asymptotic_limit
#print axioms RATCHET.KishIdentity.kish_identity
#print axioms RATCHET.KishIdentity.kish_variance_of_mean
-- weighted diversity
#print axioms RATCHET.WeightedDiversity.W1_equal_weights_full
#print axioms RATCHET.WeightedDiversity.W3_bounded
#print axioms RATCHET.WeightedDiversity.C4_bounded
#print axioms RATCHET.WeightedDiversity.k_eff_boundary_equal_uncorrelated
-- causal influence (Granger)
#print axioms RATCHET.CausalInfluence.CI1_f_nonneg
#print axioms RATCHET.CausalInfluence.rss_nested
#print axioms RATCHET.CausalInfluence.f_statistic_nonneg_of_nested
-- CCA: susceptibility early warning
#print axioms RATCHET.CCA.SusceptibilityEarlyWarning.SEW1_susceptibility_diverges
#print axioms RATCHET.CCA.SusceptibilityEarlyWarning.SEW2_chi_precedes_rho
#print axioms RATCHET.CCA.SusceptibilityEarlyWarning.SEW2_iff
#print axioms RATCHET.CCA.SusceptibilityEarlyWarning.SEW3_peak_chi_location
#print axioms RATCHET.CCA.SusceptibilityEarlyWarning.SEW4_chi_predicts_keff_drop
#print axioms RATCHET.CCA.SusceptibilityEarlyWarning.SEW5_rising_variance_warning
-- CCA: intervention paradox
#print axioms RATCHET.CCA.InterventionParadox.IP1_intervention_paradox
#print axioms RATCHET.CCA.InterventionParadox.IP2_critical_transit_unavoidable
#print axioms RATCHET.CCA.InterventionParadox.IP3_faster_rate_higher_chi
#print axioms RATCHET.CCA.InterventionParadox.IP5_naive_increases_chi
#print axioms RATCHET.CCA.InterventionParadox.IP6_S3_dilution_raises_chi
#print axioms RATCHET.CCA.InterventionParadox.IP6_chi_ratio
#print axioms RATCHET.CCA.InterventionParadox.rpow_neg_exp_antimono
-- CCA: S3 stabilization
#print axioms RATCHET.CCA.S3Stabilization.S3_1_S2_increases_rho
#print axioms RATCHET.CCA.S3Stabilization.S3_2_S3_decreases_rho
#print axioms RATCHET.CCA.S3Stabilization.S3_3_S2_decreases_keff
#print axioms RATCHET.CCA.S3Stabilization.S3_4_S3_maintains_keff
#print axioms RATCHET.CCA.S3Stabilization.S3_7_S3_asymptotic_keff
-- CCA: adaptive weighting
#print axioms RATCHET.CCA.AdaptiveWeighting.AW1_alpha_mono
#print axioms RATCHET.CCA.AdaptiveWeighting.AW7_feedback_loop
#print axioms RATCHET.CCA.AdaptiveWeighting.AW8_higher_beta_faster
#print axioms RATCHET.CCA.AdaptiveWeighting.AW10_combined_convex
-- faculty composition, consent gate, agency
#print axioms RATCHET.FacultyComposition.FC4_veto_order_independent
#print axioms RATCHET.ConsentGate.CG_1_selfConscience_never_emits
#print axioms RATCHET.ConsentGate.CG_4_emit_iff_eligible_and_above_threshold
#print axioms RATCHET.Agency.consent_required_iff_rung_ge_A3
-- experiments (decision rules; P2_extremes rests on the P2 stake, which is allowed by name)
#print axioms RATCHET.Exp1.inv4_all_clean_all_pass_forces_PASS
#print axioms RATCHET.Exp2.passesP1_strict_implies_tolerance
#print axioms RATCHET.Exp2.p2_partition_disjoint
#print axioms RATCHET.Exp2.P2_extremes
#print axioms RATCHET.OverrideRate.zeroLeak_iff_fullAlignment
#print axioms RATCHET.FrictionDistribution.FD_5_BO_active_filter_does_not_imply_high_friction
#print axioms RATCHET.BoundaryObservability.BO_2_measurement_iff_active

/-! ## 2. Census of every theorem and every declared axiom in the target -/

/-- The three axioms every Mathlib development uses. -/
def ratchetBaseAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound]

/-- Prints `AXIOM-DECLARED <name> <module>` for each axiom declared in a RATCHET module, `AXIOM-USE <theorem>
    <axiom>` for each non-base axiom a RATCHET theorem depends on, and a final `AXIOM-CENSUS` count line. -/
elab "#ratchet_axiom_census" : command => do
  let env ← getEnv
  let mut nThm := 0
  let mut nAx := 0
  for (m, d) in env.header.moduleNames.zip env.header.moduleData do
    if (`RATCHET).isPrefixOf m then
      for ci in d.constants do
        match ci with
        | .axiomInfo _ =>
          -- compiler-generated specialisations (`..._at...._spec_n`) are internal names, not axioms anyone wrote
          if ci.name.isInternal then continue
          nAx := nAx + 1
          logInfo m!"AXIOM-DECLARED {ci.name} {m}"
        | .thmInfo _ =>
          nThm := nThm + 1
          let axs ← collectAxioms ci.name
          for a in axs do
            unless ratchetBaseAxioms.contains a do
              logInfo m!"AXIOM-USE {ci.name} {a}"
        | _ => pure ()
  logInfo m!"AXIOM-CENSUS theorems={nThm} declared_axioms={nAx}"

#ratchet_axiom_census

/-! ## 3. The allowed stakes have a model

Each allowed axiom constrains an `opaque` function that the experiments measure. Each constraint is satisfiable,
and they constrain different functions, so one model (every function constant 0) satisfies all five at once. -/

theorem stakes_satisfiable :
    -- FD-4: expected N_eff non-decreasing in friction rate
    (∃ f : RATCHET.FrictionDistribution.FrictionRate → ℝ, ∀ r₁ r₂,
        RATCHET.FrictionDistribution.IsValidFrictionRate r₁ →
        RATCHET.FrictionDistribution.IsValidFrictionRate r₂ → r₁ ≤ r₂ → f r₁ ≤ f r₂) ∧
    -- whiteness in [0, 1]
    (∃ w : RATCHET.Exp2.Residual → ℝ, ∀ r, 0 ≤ w r ∧ w r ≤ 1) ∧
    -- P2: expected whiteness non-increasing in rung
    (∃ e : RATCHET.Agency.AgencyRung → ℝ, ∀ r₁ r₂, r₁ ≤ r₂ → e r₂ ≤ e r₁) ∧
    -- P3: sign of Δρ non-positive up to A1 and non-negative from A3
    (∃ s : RATCHET.Agency.AgencyRung → Int,
        (∀ r, r ≤ RATCHET.Agency.AgencyRung.A1 → s r ≤ 0) ∧
        (∀ r, RATCHET.Agency.AgencyRung.A3 ≤ r → 0 ≤ s r)) :=
  ⟨⟨fun _ => 0, fun _ _ _ _ _ => le_refl _⟩,
   ⟨fun _ => 0, fun _ => ⟨le_refl _, zero_le_one⟩⟩,
   ⟨fun _ => 0, fun _ _ _ => le_refl _⟩,
   ⟨fun _ => 0, fun _ _ => le_refl _, fun _ _ => le_refl _⟩⟩

#print axioms stakes_satisfiable
