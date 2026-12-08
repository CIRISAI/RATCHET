# Axiom audit of RATCHET's Lean (2026-12-08)

Branch `lean/fidelity-from-holon`, from master 1590fe57. Written with RATCHET's session, at its request, from the
FormalGen review of 5a69097e (Holon). The checked-in, machine-run part of this audit is `AxiomAudit.lean` (CI:
`.github/workflows/lean.yml`); this file records the judgement on each axiom.

## The rule now enforced

`lake build` of the default target `RATCHET` must pass, and `AxiomAudit.lean` must show that no theorem of the
target uses an axiom beyond `propext`, `Classical.choice` and `Quot.sound`, except the five named in
`AXIOM_ALLOWLIST.txt`. The census in `AxiomAudit.lean` reads every theorem in every RATCHET module, so this needs no
hand-kept list; `sorry` fails it; a newly declared axiom fails it until it is put on the allow list with a reason.

## The 17 axioms of the default target at 1590fe57

| # | axiom | file | verdict | now |
|---|---|---|---|---|
| 1 | `SEW1_susceptibility_diverges` | CCA/SusceptibilityEarlyWarning | true | **theorem**, δ = (A/M)^(1/γ) |
| 2 | `SEW3_peak_chi_location` | CCA/SusceptibilityEarlyWarning | true | **theorem** (ε^(-γ) > (2ε)^(-γ)) |
| 3 | `IP2_critical_transit_unavoidable` | CCA/InterventionParadox | true | **theorem**, intermediate value theorem (`intermediate_value_Icc'`) |
| 4 | `rpow_neg_exp_antimono` | CCA/InterventionParadox | true | **theorem**, Mathlib `Real.rpow_lt_rpow_of_exponent_neg` |
| 5 | `S3_1_S2_increases_rho` | CCA/S3Stabilization | true | **theorem** (new_ρ − ρ = m(c − ρ)/(n + m)) |
| 6 | `S3_2_S3_decreases_rho` | CCA/S3Stabilization | true | **theorem** (same identity) |
| 7 | `S3_3_S2_decreases_keff` | CCA/S3Stabilization | true | **theorem** (k_eff strictly decreasing in ρ ≥ 0) |
| 8 | `S3_4_S3_maintains_keff` | CCA/S3Stabilization | true | **theorem**: k_eff(n+m, ρ_new) > k_eff(n+m, ρ) ≥ k_eff(n, ρ) |
| 9 | `S3_7_S3_asymptotic_keff` | CCA/S3Stabilization | true | **theorem** (k > 1.5(0.6 + 0.4k) iff k > 2.25) |
| 10 | `AW8_higher_beta_faster` | CCA/AdaptiveWeighting | true | **theorem** (sigmoid monotone) |
| 11 | `W1_equal_weights_full` | Core/WeightedDiversity | true | **theorem** |
| 12 | `W3_upper_bound_axiom` | Core/WeightedDiversity | true | **theorem** (Cauchy-Schwarz, Mathlib `sq_sum_le_card_mul_sum_sq`); the name is kept so callers do not change |
| 13 | `FD_4_monotone_in_friction_rate` | Experiments/FrictionDistribution | open (empirical) | **allowed stake**: a prediction about the opaque measured curve `expectedNeffAtFrictionRate`; exp1b decides it |
| 14 | `whiteness_bounded` | Experiments/Exp2Predictions | open (engine contract) | **allowed stake**: the engine's whiteness statistic lies in [0, 1]; a property of an opaque function, checked by the engine, not provable in Lean |
| 15 | `P2_monotone_in_rung` | Experiments/Exp2Predictions | open (empirical) | **allowed stake**: P2, Exp 2 decides it |
| 16 | `P3_low_agency_negative` | Experiments/Exp2Predictions | open (empirical) | **allowed stake**: P3, Exp 2 decides it |
| 17 | `P3_high_agency_positive` | Experiments/Exp2Predictions | open (empirical) | **allowed stake**: P3, Exp 2 decides it |

12 of 17 are now theorems. The other 5 are pre-registered predictions about `opaque` functions that experiments
measure: Lean cannot prove them and should not, and they are on the allow list by name, with reasons.
`AxiomAudit.stakes_satisfiable` shows each has a model (all five functions constant 0), so they cannot make the
target inconsistent. Theorems that rest on a stake are visible in the audit output; today that is
`Exp2.P2_extremes`, which is P2 restated at its extremes, not a derivation.

### What was removed before this branch, now restored as true theorems

RATCHET's 1590fe57 removed four false axioms. The true statements they meant:

| removed | true statement, now proved | where |
|---|---|---|
| `IP6_S3_reduces_chi`, first conjunct | `IP6_S3_dilution_raises_chi`: while ρ_new = ρ(1 − r t) > ρ_c, χ(ρ_new) > χ(ρ) | CCA/InterventionParadox |
| `IP6_S3_reduces_chi`, second conjunct (false: unbounded in γ) | `IP6_chi_ratio`: χ(ρ_new) = χ(ρ)·(d/d_new)^γ exactly, which is why no fixed bound holds | CCA/InterventionParadox |
| `SEW2_chi_precedes_rho` (false for a large threshold) | `SEW2_chi_precedes_rho`, with the threshold below χ(ρ_danger); `SEW2_iff`: that condition is necessary and sufficient | CCA/SusceptibilityEarlyWarning |
| `CI2_nested_rss` (hypotheses `True`) | `rss_nested`: Kr ≤ Ku gives ‖y − P_Ku y‖² ≤ ‖y − P_Kr y‖² (OLS as orthogonal projection); `rss_nested_infDist` for sets; `f_statistic_nonneg_of_nested` discharges CI-1's ordering | Core/NestedRSS |
| (`IP1_chi_comparison`, `K5_continuous`, `K6`, `k_eff_limit`: fixed by RATCHET at 1590fe57) | unchanged here | |

### The Kish identity

`Core/KishIdentity.lean`: `kish_identity` (the quadratic form (1/k)·1ᵀΣ1·(1/k) of the equicorrelation matrix is
1/k_eff, for every k and ρ) and `kish_variance_of_mean` (for square-integrable centred X₁…X_k on a probability
space with E[XᵢXⱼ] = 1 if i = j and ρ otherwise, Var((1/k)ΣXᵢ) = 1/k_eff k ρ). k_eff stays a definition; what it
is a definition OF is now a theorem.

## Outside the default target (not compiled by `lake build`, not in CI)

`OutsideTargetAudit.lean` holds the proofs and counterexamples for these. It imports the false axioms, so it is
inconsistent by design and nothing should import it.

| axiom | file | verdict | evidence |
|---|---|---|---|
| `k_eff_mono_decreasing` | RhoComputation | true | `k_eff_mono_decreasing_holds` |
| `high_S3_stabilizes` | RhoComputation | **false; removed** | `high_S3_stabilizes_is_false`: at the file's own defaults, f = (0, 0.7, 0.3) gives ρ = 0.6115 > 0.43. At the defaults f₃ ≥ 0.62 suffices (grid search, boundary near 0.613; not in Lean) |
| `s3_stability_threshold` | RhoComputation | **false** as stated, **removed** (quantifies every AgentCorrelations); true at the defaults | `s3_stability_threshold_is_false` (ρ_S2 = 10, f = (0.2, 0.67, 0.13)) |
| `collapse_rate_threshold` | CCA/UniversalThreshold | true, content-free (two reals, one more than twice the other) | `collapse_rate_threshold_holds` |
| `cross_domain_universality` | CCA/UniversalThreshold | true, content-free (some real in (0.38, 0.48)) | `cross_domain_universality_holds` |
| `s3_stabilization_threshold` | CCA/UniversalThreshold | true (maximum 0.4935 at f = (0.2, 0.67, 0.13), below 0.55; the function is convex on the region) | `s3_stabilization_threshold_holds` |

`formal/proofs/` (TopologicalCollapseGaps, DetectionPower, TCGapsVerification: 27 `sorry`) and `formal/mathlib_ext/`
(31 axioms) sit outside every lake root and are never compiled. They are not audited one by one here; nothing in the
target imports them, and nothing should cite them as proved. Their counts are held in
`ratchet-math/LEAN_BASELINE.txt` and checked in CI, so a new one fails and a removed one is reported.

## ratchet-math

| axiom | verdict | now |
|---|---|---|
| `VolumeDecay.safety_condition` | true | **theorem** (V₀e^(−λk) ≤ ε ⟺ k ≥ −ln(ε/V₀)/λ) |
| `VolumeDecay.ln_0_01_val` (−ln 0.01 = 4.605) | **false** (−ln 0.01 = 4.605170…) | replaced by **theorem** `ln_0_01_bounds`: 4.605 < −ln 0.01 < 4.606 (ln 100 = 6 ln 2 − 2 ln(4/5), Mathlib's ln 2 bounds, six series terms); `threshold_11_5_derivation` re-proved from it |
| `TruthManifold.resolution_stability_bound` | true | **theorem** (e^(−8.08) < e^(−7) < 1/1000) |
| `GeometricShrinkage.k_req_high_d` | true as written, but only an existential (some k at or above the bound works) | replaced by the two-sided **theorem** `k_req_high_d` (RATCHET's review of #40): with p = 2.5r/√D and 0 < p < 1 (2.5r < √D), every k ≥ \|ln Q\|/p reaches (1 − p)^k ≤ Q, and every k that reaches it has k ≥ (1 − p)\|ln Q\|/p. `threshold_inflation_audit_necessary`: at D = 1024, r = 0.2 (p = 0.015625), (1 − p)·k_new/k_old = 25.2 > 25. Facts about the model (1 − p)^k under the volume-decay law CCA v5 withdrew, not about a measured system |

New: `VolumeDecay.volume_geometric_pow` and `volume_geometric`: from V(i+1) ≤ (1 − δ)V(i) with δ ≤ 1 and
V(0) ≥ 0, V(k) ≤ (1 − δ)^k V(0) ≤ V(0)e^(−δk).

The package root `RatchetMath.lean` already imported FundamentalIdentity, GeometricShrinkage and VolumeDecay (the
review's note that it builds nothing read `RatchetMath/Basic.lean`, which holds `def hello := "world"`). At RATCHET's
word (2026-12-08: "make its root import its modules"), it now imports all five, TruthManifold and Basic included.
`ratchet-math/.github/workflows/lean_action_ci.yml` sits inside the subdirectory, where GitHub does not run it; the
root workflow's `ratchet-math` job builds the package instead, as its own gate: `AxiomCensus.lean` and
`scripts/check_baseline.py` report the declared axioms and sorry of RatchetMath, plus the text counts of
`formal/proofs/` (27 sorry lines) and `formal/mathlib_ext/` (31 axioms), and fail only on a new one against
`ratchet-math/LEAN_BASELINE.txt`.
