/-
Audit of the axioms in formal/ that sit OUTSIDE the default lake target (2026-12-08).

RhoComputation.lean and CCA/UniversalThreshold.lean are not imported by RATCHET.lean, so `lake build` never compiles
them and their axioms cannot reach any theorem of the target. They are audited here anyway, because the papers and
FSDs cite them. Check with `lake env lean OutsideTargetAudit.lean` after compiling the two modules. This file is not
part of CI.

Each axiom gets one of:
  * HOLDS: a theorem below proves the same statement from the definitions (so the axiom can become this theorem);
  * FALSE: a theorem below proves its negation from the definitions (so the axiom, as stated, makes False
    derivable in any file that imports it).

The proofs below use only the definitions; `#print axioms` at the end shows none of them depends on an axiom
being audited. The two FALSE axioms were removed from RhoComputation.lean on 2026-12-08, so this file states each
one's claim as a proposition and proves its negation; nothing in scope is inconsistent.
-/

import RATCHET.RhoComputation
import RATCHET.CCA.UniversalThreshold

namespace RATCHET.OutsideTargetAudit

open RATCHET.RhoComputation in
/-- HOLDS: `RhoComputation.k_eff_mono_decreasing` (k_eff non-increasing in ρ on [0, ∞), k > 1). -/
theorem k_eff_mono_decreasing_holds (k : ℕ) (hk : k > 1) (ρ₁ ρ₂ : ℝ)
    (h_order : ρ₁ ≤ ρ₂) (h_ρ₁_nn : 0 ≤ ρ₁) :
    k_eff k ρ₂ ≤ k_eff k ρ₁ := by
  unfold k_eff
  have hk0 : k ≠ 0 := by omega
  have hk1 : k ≠ 1 := by omega
  simp only [hk0, hk1, ↓reduceIte]
  have hk2 : (2 : ℝ) ≤ k := by exact_mod_cast hk
  have hd1 : 0 < 1 + ρ₁ * ((k : ℝ) - 1) := by nlinarith
  have hd12 : 1 + ρ₁ * ((k : ℝ) - 1) ≤ 1 + ρ₂ * ((k : ℝ) - 1) := by nlinarith
  exact div_le_div_of_nonneg_left (by linarith) hd1 hd12

open RATCHET.RhoComputation in
/-- FALSE: `RhoComputation.high_S3_stabilizes` (S3 share ≥ 30% keeps ρ below ρ_critical, for EVERY
    AgentCorrelations and CriticalParams). At the file's own defaults, f = (0, 0.7, 0.3) gives
    system_rho = 0.6115 > 0.43. -/
theorem high_S3_stabilizes_is_false :
    ¬ (∀ (ac : AgentCorrelations) (params : CriticalParams) (f1 f2 f3 : ℝ),
        f1 + f2 + f3 = 1 → (0 ≤ f1 ∧ 0 ≤ f2 ∧ 0 ≤ f3) → f3 ≥ 0.3 →
        ¬ is_fragile params (system_rho ac f1 f2 f3)) := by
  intro h
  apply h defaultAgentCorr defaultParams 0 0.7 0.3 (by norm_num) (by norm_num) (by norm_num)
  unfold is_fragile system_rho defaultAgentCorr defaultParams
  norm_num

open RATCHET.RhoComputation in
/-- FALSE: `RhoComputation.s3_stability_threshold` (for EVERY AgentCorrelations: S1 ≥ 20% and S3 ≥ 13% give
    ρ < ρ_critical + 0.15). With ρ_S2 = 10 and f = (0.2, 0.67, 0.13), system_rho > 4. At the default
    correlations the statement does hold (grid maximum 0.4935 at f = (0.2, 0.67, 0.13), below 0.58); the
    quantifier over every AgentCorrelations is what makes it false. -/
theorem s3_stability_threshold_is_false :
    ¬ (∀ (ac : AgentCorrelations) (params : CriticalParams) (f1 f2 f3 : ℝ),
        f1 + f2 + f3 = 1 → (0 ≤ f1 ∧ 0 ≤ f2 ∧ 0 ≤ f3) → f1 ≥ 0.2 → f3 ≥ 0.13 →
        system_rho ac f1 f2 f3 < params.ρ_critical + 0.15) := by
  intro h
  have := h { ρ_S2 := 10 } defaultParams 0.2 0.67 0.13 (by norm_num) (by norm_num) (by norm_num)
    (by norm_num)
  unfold system_rho defaultParams at this
  norm_num at this

open RATCHET.CCA.UniversalThreshold in
/-- HOLDS, and says nothing about data: `UniversalThreshold.collapse_rate_threshold` asks only for two reals,
    one more than twice the other. -/
theorem collapse_rate_threshold_holds :
    ∀ k : ℕ, k > 10 → ∃ rate_below rate_above : ℝ, rate_above > 2 * rate_below :=
  fun _ _ => ⟨0, 1, by norm_num⟩

open RATCHET.CCA.UniversalThreshold in
/-- HOLDS, and says nothing about data: `UniversalThreshold.cross_domain_universality` asks only for a real in
    (0.38, 0.48) for each named domain; 0.43 is one. -/
theorem cross_domain_universality_holds :
    ∀ domain : String,
      domain ∈ ["microbiome", "financial", "institutional", "political"] →
      ∃ rho_observed : ℝ, 0.38 < rho_observed ∧ rho_observed < 0.48 :=
  fun _ _ => ⟨0.43, by norm_num, by norm_num⟩

open RATCHET.CCA.UniversalThreshold in
/-- HOLDS: `UniversalThreshold.s3_stabilization_threshold` (S1 ≥ 20% and S3 ≥ 13% give system_rho < 0.55, at
    the file's fixed correlations). The maximum over the region is 0.4935, at f = (0.2, 0.67, 0.13). -/
theorem s3_stabilization_threshold_holds :
    ∀ f1 f2 f3 : ℝ,
      f1 + f2 + f3 = 1 →
      0 ≤ f1 ∧ 0 ≤ f2 ∧ 0 ≤ f3 →
      f1 ≥ 0.2 → f3 ≥ 0.13 →
      system_rho f1 f2 f3 < 0.55 := by
  intro f1 f2 f3 hsum ⟨h1, h2, h3⟩ hf1 hf3
  have a : 0 ≤ f1 - 1/5 := by norm_num at hf1; linarith
  have b : 0 ≤ f3 - 13/100 := by norm_num at hf3; linarith
  have e : f2 = 1 - f1 - f3 := by linarith
  subst e
  unfold system_rho rho_S1 rho_S2 rho_S3 rho_S1_S2 rho_S1_S3 rho_S2_S3
  norm_num
  nlinarith [mul_nonneg a b, mul_nonneg a h2, mul_nonneg b h2, mul_nonneg a a, mul_nonneg b b,
    mul_nonneg h2 h2]

end RATCHET.OutsideTargetAudit

#print axioms RATCHET.OutsideTargetAudit.k_eff_mono_decreasing_holds
#print axioms RATCHET.OutsideTargetAudit.high_S3_stabilizes_is_false
#print axioms RATCHET.OutsideTargetAudit.s3_stability_threshold_is_false
#print axioms RATCHET.OutsideTargetAudit.collapse_rate_threshold_holds
#print axioms RATCHET.OutsideTargetAudit.cross_domain_universality_holds
#print axioms RATCHET.OutsideTargetAudit.s3_stabilization_threshold_holds
