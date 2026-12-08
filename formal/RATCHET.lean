/-
RATCHET: Reference Architecture for Testing Coherence and Honesty in Emergent Traces

This is the main entry point for RATCHET's formal verification.

GROUNDED COMPONENTS (with citations):
- EffectiveConstraints: k_eff formula (Kish 1965)
- KishIdentity: 1/k_eff is the variance of the mean of k equicorrelated unit-variance variables (proved)
- NestedRSS: nested OLS leaves RSS_u ≤ RSS_r (proved; CI-2)
- ExplosiveSynchronization: ES-proximity phase theory (PNAS 2025)
- CausalInfluence: Granger causality (Granger 1969)
- FacultyComposition: Veto logic and threshold nesting (axiomatic exploration)

CCA PEER REVIEW THEOREMS (2026):
- SusceptibilityEarlyWarning: χ = N × Var(r) divergence
- InterventionParadox: Near-critical paradoxical dynamics
- S3Stabilization: Agent type effects on stability
- AdaptiveWeighting: α(χ) smooth transition function

OPERATIONAL / EXPERIMENTAL (2026):
- ConsentGate: Counter-RII detection-gate invariants (CG-1..CG-6)
- Exp1Predictions: Exp 1 locked decision rule (Inv-1..Inv-5 + sanity)
- BoundaryObservability: N_eff conditional on faculty firing (BO-1..BO-4)

AXIOMS: `AxiomAudit.lean` (run in CI by .github/workflows/lean.yml) prints the axioms of the headline theorems and
lists every axiom declared in this target. The only ones allowed beyond propext, Classical.choice and Quot.sound are
the pre-registered stakes named in AXIOM_ALLOWLIST.txt.

See RATCHET/Core/ for core implementations.
See RATCHET/CCA/ for CCA paper theorems.
See RATCHET/Experiments/ for pre-registered experimental predictions.
-/

import RATCHET.Core.EffectiveConstraints
import RATCHET.Core.KishIdentity
import RATCHET.Core.NestedRSS
import RATCHET.Core.WeightedDiversity
import RATCHET.Core.ExplosiveSynchronization
import RATCHET.Core.CausalInfluence
import RATCHET.Core.FacultyComposition
import RATCHET.Core.ConsentGate
import RATCHET.Core.AgencyRung
import RATCHET.Experiments.Exp1Predictions
import RATCHET.Experiments.BoundaryObservability
import RATCHET.Experiments.FrictionDistribution
import RATCHET.Experiments.ShardObservability
import RATCHET.Experiments.Exp2Predictions
import RATCHET.Experiments.OverrideRate
import RATCHET.CCA
