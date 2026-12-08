# Suggested wording, for RATCHET to accept, change or leave

Written 2026-12-08 on branch `lean/fidelity-from-holon`, alongside the Lean changes on that branch. Nothing here
has been applied: these files are RATCHET's, and the CCA paper is a published Zenodo record, so whether it gets a
new version is the research lead's decision.

The aim of every entry is the same: each sentence about the Lean says exactly what the Lean now proves, no more
and no less. The science around it is untouched. Where the Lean has grown (the Kish identity, the 1/ρ ceiling,
SEW-1 to SEW-3, IP-2, S3-1 to S3-7, nested RSS, volume decay), the wording can now say more than it did; where a
result lives only in the text (the singularity boundary, the three timescales, the stability criterion), the
wording says it is derived in the text rather than machine-verified.

Theorem names are given in full. `formal/AxiomAudit.lean` prints the axioms of each one; for all of those cited
below they are only `propext`, `Classical.choice` and `Quot.sound`.

---

## 1. CCA abstract, `CCA_PAPER/coherence_collapse_analysis.tex:81`

**Now:**

> We apply the Kish design-effect identity $\keff = k/(1 + \rho(k-1))$ to coordination among partially-correlated
> constraints in complex systems, showing that the number of effective independent degrees of freedom collapses to
> unity as the correlation parameter $\rho \to 1$. The identity is a M\"obius transformation in $\rho$ with
> asymptotic ceiling $\keff \to 1/\rho$ for $k \to \infty$ at fixed $\rho > 0$: increasing nominal constituent
> count does not restore diversity lost to correlation. We identify a singularity boundary $\Kreq \cdot \rho \geq 1$
> separating phase regimes (chaos, healthy, rigidity) and derive three closed-form collapse timescales ($\Ttruth$,
> $\Tentropy$, $\Tcapture$), together with a stability criterion $\alpha/k \geq d$. These are algebraic results,
> formalized and machine-verified in Lean 4; the Lean development establishes internal consistency and does not
> bear on external validity.

**Suggested:**

> We apply the Kish design-effect identity $\keff = k/(1 + \rho(k-1))$ to coordination among partially-correlated
> constraints in complex systems, showing that the number of effective independent degrees of freedom collapses to
> unity as the correlation parameter $\rho \to 1$. The identity is a M\"obius transformation in $\rho$ with
> asymptotic ceiling $\keff \to 1/\rho$ for $k \to \infty$ at fixed $\rho > 0$: increasing nominal constituent
> count does not restore diversity lost to correlation. These properties of $\keff$ (the variance identity, the
> collapse to unity, strict monotonicity in $\rho$, the bounds $1 \le \keff \le k$ and the $1/\rho$ ceiling) are
> machine-verified in Lean 4. We further identify a singularity boundary $\Kreq \cdot \rho \geq 1$ separating
> phase regimes (chaos, healthy, rigidity) and derive three closed-form collapse timescales ($\Ttruth$,
> $\Tentropy$, $\Tcapture$), together with a stability criterion $\alpha/k \geq d$; these are derived in the text
> and are not yet formalized. The Lean development establishes internal consistency and does not bear on external
> validity.

**Rests on:** `RATCHET.KishIdentity.kish_identity` and `RATCHET.KishIdentity.kish_variance_of_mean` (the identity:
1/k_eff is the variance of the mean of k unit-variance variables with pairwise correlation ρ);
`RATCHET.EffectiveConstraints.K2_correlated_unity` (k_eff = 1 at ρ = 1), `K3_monotone_rho`, `K4_bounded`,
`K6_asymptotic_limit` (k_eff → 1/ρ). The boundary, the timescales and the stability criterion have no Lean on
master; the chronometry branch (73999c81) holds drafts with `sorry`, and what to do with it is the lead's call.

---

## 2. CCA closing paragraph, `CCA_PAPER/coherence_collapse_analysis.tex:1934`

**Now (lines 1930 to 1935):**

> The effective-count map $\keff = k/(1+\rho(k-1))$ is an identity with a M\"obius structure: strictly monotone in
> $\rho$, saturating at $1/\rho$. Scale cannot restore diversity that correlation has collapsed, and this holds
> without calibration on any substrate. The stability condition $\alpha/k \geq d$ and the three closed-form
> collapse timescales follow from stated assumptions and are machine-verified in Lean --- which establishes
> internal consistency and, as \S\ref{sec:formal-verification} says, nothing about the world.

**Suggested:**

> The effective-count map $\keff = k/(1+\rho(k-1))$ is an identity with a M\"obius structure: strictly monotone in
> $\rho$, saturating at $1/\rho$, and both properties, with the identity itself, are machine-verified in Lean.
> Scale cannot restore diversity that correlation has collapsed, and this holds without calibration on any
> substrate. The stability condition $\alpha/k \geq d$ and the three closed-form collapse timescales follow from
> stated assumptions in the text; formalizing them is open. Machine verification establishes internal consistency
> and, as \S\ref{sec:formal-verification} says, nothing about the world.

**Rests on:** as entry 1 (`K3_monotone_rho`, `K6_asymptotic_limit`, `kish_identity`).

The same correction applies wherever the paper says the timescales or the stability criterion are machine-verified:
the contributions list at `tex:350` and `tex:356` (356 already says "the algebraic results", which is accurate if
it means K1 to K6 and the identity), and §`sec:formal-verification` at `tex:1048` onward, whose printed
`CT1_singularity_boundary` and file list (`EmergentDeceptionBounds.lean`, `MIAmplificationTheory.lean`,
`Chronometry.lean`) are not on master.

---

## 3. Exp 2 regime table, `experiments/exp2_cross_substrate/REGIME.md:894`

**Now:**

> | Intervention Paradox, S3 stabilization, Susceptibility EWS | **Proven theorems** | Mathematical consequences of the algebra |

**Suggested:**

> | Intervention Paradox, S3 stabilization, Susceptibility EWS | **Proven theorems** (no axioms; 2026-12-08) | Mathematical consequences of the algebra and of the critical scaling χ ∝ \|ρ − ρ_c\|^(−γ). Two are stated with their conditions: SEW-2 holds for a warning threshold below χ at the danger point (and only then), and IP-6 is its first conjunct (dilution approaching ρ_c from above raises χ) |

**Rests on:** `RATCHET.CCA.InterventionParadox.IP1_intervention_paradox` to `IP6_S3_dilution_raises_chi` and
`IP6_chi_ratio`; `RATCHET.CCA.S3Stabilization.S3_1_S2_increases_rho` to `S3_7_S3_asymptotic_keff`;
`RATCHET.CCA.SusceptibilityEarlyWarning.SEW1_susceptibility_diverges`, `SEW2_chi_precedes_rho`, `SEW2_iff`,
`SEW3_peak_chi_location`, `SEW4_chi_predicts_keff_drop`, `SEW5_rising_variance_warning`. Before this branch the
four CCA files held 13 axioms (three false as stated), so the row said more than the Lean held; with this branch it
holds as written. (S3-6 and AW-9 are still stated as `True`; the row does not cite them.)

A small companion fix on the same page: `REGIME.md:1233` says `Exp2Predictions.lean` has "272 lines, all theorems
proved". The file has 735 lines and four axioms, which are the pre-registered stakes `whiteness_bounded`,
`P2_monotone_in_rung`, `P3_low_agency_negative` and `P3_high_agency_positive`. Suggested: "(735 lines; every
theorem proved; four stakes held as axioms by design: whiteness_bounded, P2_monotone_in_rung,
P3_low_agency_negative, P3_high_agency_positive; P2_extremes follows from the P2 stake)".

---

## 4. Synthesis paper status table, `papers/coherence_substrate_synthesis/main.tex:542`

**Now:**

> Topological volume decay & Formally Verified & Lean~4 proofs in RATCHET. Requires convexity (F-2). \\

**Suggested:**

> Topological volume decay & Formally Verified (geometric step) & Lean~4 (\texttt{ratchet-math}): if each
> independent constraint keeps at most a fraction $1-\delta$ of the remaining volume, then
> $V_k \le (1-\delta)^k V_0 \le V_0 e^{-\delta k}$, and the safety threshold $k \ge -\ln(\varepsilon/V_0)/\lambda$
> holds exactly when $V_0 e^{-\lambda k} \le \varepsilon$. That each constraint achieves the per-step bound is the
> geometric assumption; it requires convexity (F-2) and is not formalized. \\

**Rests on:** `RATCHET.Math.volume_geometric_pow`, `RATCHET.Math.volume_geometric`, `RATCHET.Math.safety_condition`
(all in `ratchet-math/RatchetMath/VolumeDecay.lean`). The files the row used to point at
(`formal/proofs/TopologicalCollapseGaps.lean` and its neighbours, `formal/mathlib_ext/`) are outside every lake
target and hold `sorry` and axioms; they are not what this row should cite.

A companion fix one line down (`main.tex:543`): "NP-completeness proven" has no Lean, and
`FORMALIZATION_ROADMAP.md:138` says no formal reduction from 3-SAT exists. Suggested: "NP-completeness argued
(reduction in the text, not formalized)".

---

## 5. README, the Kish identity, `README.md:421`

**Now:**

> **`k_eff = k / (1 + ρ(k−1))`** — the Kish design effect. **proved**: an identity
> from survey statistics. It needs no experimental validation and can receive none —
> computing it and comparing it against itself is arithmetic, not evidence.
> Machine-checked proofs are in [`formal/`](formal/) (Lean 4).

**Suggested:**

> **`k_eff = k / (1 + ρ(k−1))`** — the Kish design effect. **proved**: for k variables
> with unit variances and common pairwise correlation ρ, the variance of their mean is
> 1/k_eff, so k_eff is the number of independent variables whose mean would be as
> precise. It needs no experimental validation and can receive none —
> computing it and comparing it against itself is arithmetic, not evidence.
> Machine-checked in [`formal/`](formal/) (Lean 4): the identity
> (`KishIdentity.kish_variance_of_mean`), the collapse to 1 at ρ = 1, strict monotonicity
> in ρ, 1 ≤ k_eff ≤ k, and the 1/ρ ceiling (`EffectiveConstraints.K2`–`K6`). CI builds the
> Lean and fails on any axiom outside a short list of named, pre-registered stakes
> (`formal/AXIOM_ALLOWLIST.txt`).

**Rests on:** `RATCHET.KishIdentity.kish_identity`, `RATCHET.KishIdentity.kish_variance_of_mean`,
`RATCHET.EffectiveConstraints.K2_correlated_unity`, `K3_monotone_rho`, `K4_bounded`, `K6_asymptotic_limit`.
`CLAUDE.md:283` and `:284` can carry the same sentence ("the Kish identity, proved" and "1/ρ ceiling; strictly
monotone in ρ, proved" are now both true as written).
