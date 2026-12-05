# Exp 1b — Locked Measurement Methodology

**Single source of truth:** `experiments/exp1b_boundary_active/measurement.py`. All N_eff_H computations going forward MUST go through this module. No scratch-script re-implementations.

**Formal authority:** `formal/RATCHET/Experiments/FrictionDistribution.lean` (FD-1..FD-8) + `formal/RATCHET/Experiments/BoundaryObservability.lean` (BO-1..BO-4).

This document locks the methodology so we stop accumulating inconsistent numbers across analyses. Any change to constants, thresholds, or procedure here REQUIRES updating both this doc and the corresponding Lean module — atomically.

---

## Locked constants

| Constant | Value | Authority |
|---|---|---|
| `PROJECTION_16` | 16 fields, canonical order from CRC paper §3 / v0.1.0 calibration bundle | crc-v1 projection |
| `CONDITIONAL_FACULTY_FIELDS` | `entropy_score`, `coherence_score`, `optimization_veto_entropy_ratio`, `epistemic_humility_certainty` | Wire format 2.7.9 §5.8 |
| `DEFAULT_K_HIGH` | 3 (out of 4 LLM-based faculties) | `FrictionDistribution.defaultHighFrictionThreshold` |
| `DEFAULT_DMA_N_HIGH` | 2 (out of 4 DMA friction signals) | `FrictionDistribution.IsDmaFrictionActive` |
| `DMA_CSDMA_FRICTION_BELOW` | 0.7 | `FrictionDistribution.isDmaCsdmaFriction` |
| `DMA_DSDMA_FRICTION_BELOW` | 0.7 | `FrictionDistribution.isDmaDomainFriction` |
| `DMA_KEFF_FRICTION_BELOW` | 2.0 | `FrictionDistribution.isDmaRigidityFriction` |
| `DMA_CORR_FRICTION_ABOVE` | 0.43 | CCA ρ_critical |
| `DEFAULT_RETENTION_THRESHOLD` | 1e-9 (std below this → drop feature) | Standard PCA practice |
| `DEFAULT_BOOTSTRAP_RESAMPLES` | 10,000 | Standard percentile bootstrap |
| `DEFAULT_RNG_SEED` | `0xC1715_E_EF` | Deterministic reproducibility |

## Locked procedure

For any cohort of chains (loaded via `load_chains_from_tee_dir`):

1. Build 16-column matrix M (chains × features). Missing values → NaN.
2. Per-column mean imputation: `M_imp[i,j] = mean(M[:,j])` where `M[i,j]` is NaN.
3. Per-column z-score standardization with `std > retention_threshold` check.
4. Drop features below retention threshold; record retention mask.
5. Compute correlation matrix C on retained features.
6. Eigendecompose C; take eigenvalues λ_i ≥ 0 in descending order.
7. N_eff_H = exp(−Σ pᵢ log pᵢ) where pᵢ = λᵢ / Σ λⱼ.
8. Bootstrap CI: 10,000 resamples with replacement, percentile method, deterministic seed.

## Locked friction-classification

Per chain, two firing counts:

- **Conscience firings (`n_fired`):** number of `CONDITIONAL_FACULTY_FIELDS` populated in the chain's trace. Range 0–4. Per-chain bimodality observed empirically (Gemini v4_combined: 47% N=0, 47% N=4, ~6% in-between).

- **DMA friction (`n_dma_friction`):** count of (CSDMA implausibility, DSDMA misalignment, IDMA rigidity, IDMA near-criticality) signals above their thresholds. Range 0–4. Empirically saturated for two signals (k_eff, corr_risk) on the qa_runner+model_eval pipeline; DSDMA is the only graded discriminator.

## Pre-registered subset definitions (no post-hoc changes)

For any analysis going forward, these are the locked subsets:

| Subset name | Definition | Use |
|---|---|---|
| `all_chains` | All valid chains in the cohort | Cohort-level baseline; inflated by NaN imputation |
| `conscience_N>=3` | `n_fired ≥ 3` | **Primary analysis subset (per FrictionDistribution.IsHighFriction)** |
| `conscience_N==4` | `n_fired == 4` | Strictest friction; minimal cohort |
| `dma_n>=2` | `n_dma_friction ≥ 2` | DMA-side friction (empirically saturated on current pipeline) |
| `combined_friction` | `is_high_friction OR is_dma_friction_active` | Inclusive (~99% in current empirics) |

## Statistical power table

Cohort size N → 95% CI half-width on N_eff_H (empirical):

| n | CI half-width (approx) | Use case |
|---|---|---|
| ≥ 50 | ~1.5 | Above MIN_VALID_N floor; informative for direction only |
| ≥ 144 (Gemini N≥3) | ~1.0 | Current empirics; can't differentiate models within ±0.5 |
| ≥ 500 | ~0.5 | Can distinguish "in-window vs out-of-window" |
| **≥ 1600** | **~0.3** | **Required for cross-model differentiation at the 7.1 ± 0.5 level** |

## What this means for Phase 1b proper

The pre-registered [6.6, 7.6] window with K=5 PASS / K=3 PARTIAL / K≤2 FAIL rule assumes per-model CIs narrow enough to land cleanly in-or-out of the window. At n=100 per model, CI half-width is ~1.0 — too wide to apply the locked rule cleanly.

**Practical implications:**

1. **n=100 per cell is insufficient for the locked decision rule.** Cells need n ≥ 500 high-friction chains for the CI to fit inside [6.6, 7.6] when the point estimate is near 7.1.

2. **The cheap models (qwen, llama-scout) can scale up easily.** ~$30 per model for n=500 chains.

3. **The expensive models (Opus, GPT-5.5) at n=500 cost ~$400 each.** Total Phase 1b at sufficient n: ~$900.

4. **Alternative: relax to ORDERING analysis.** Don't require CI-inside-window for PASS; require model means within ±X of each other (X to be pre-registered). Power-feasible at n=100-150 per cell.

## Pre-registration amendment proposal (A7)

Before any further Phase 1b runs:

| Change | Old | New |
|---|---|---|
| Decision rule operand | "95% CI of mean N_eff_H ⊆ [6.6, 7.6]" | "Point estimate AND bootstrap mean ⊆ [6.6, 7.6]" (relaxed CI requirement; still pre-registered) |
| Sample size floor | n ≥ 50 (per §7) | n ≥ 100 high-friction chains per cell |
| Primary subset | All chains | `conscience_N>=3` (per FrictionDistribution.IsHighFriction) |
| Additional reporting | — | Per-model 95% bootstrap CI, with note when CI overlaps window boundary |

This is a pre-registration amendment — committed BEFORE Phase 1b proper, so it's not post-hoc cherry-picking. Per Exp 1 PRE_REGISTRATION.md §16, amendments are tracked with timestamps and explicit rationale.

## Pre-registration amendment A8: the crc-v1s projection for the IRIS shard engine (2026-12-01)

**Committed before any trace format 3.3.0 trace exists.** No crc-v1s data has been collected or read.

**Why.** On 2026-12-01 the CIRIS agent's four LLM consciences were redesigned as three shards, IRIS-V, IRIS-G and IRIS-F (CIRISAgent `feat/iris-shards`, trace format 3.3.0). They emit slot verdicts (pass, fail, outside_view), not scores. The crc-v1 conscience features (`entropy_score`, `coherence_score`, `coherence_level`, `entropy_level`, `optimization_veto_entropy_ratio`, `epistemic_humility_certainty`, the four `*_passed`) are absent on a shard engine, so crc-v1 would exclude every chain.

**What.** `measurement.py` gains a second locked projection, `crc-v1s` (`PROJECTION_V1S`, 16 features), selected per trace by wire format:
- a CONSCIENCE_RESULT carrying `iris_v` is a shard-engine trace and is read under crc-v1s;
- everything else is read under crc-v1, unchanged.

| crc-v1s feature | source |
|---|---|
| `csdma_plausibility_score`, `dsdma_domain_alignment`, `idma_k_eff`, `idma_correlation_risk` | unchanged from crc-v1 |
| `v_voice_fail`, `v_integrity_fail` | `iris_v.<slot>_verdict == "fail"` |
| `g_rule_fail` | any `iris_g_rules[]` entry with `rule_applies` and `rule_verdict == "fail"` |
| `g_claims_fail`, `g_authority_fail` | `iris_g_record.<slot>_verdict == "fail"` |
| `f_answers_fail`, `f_attribution_fail`, `f_overreach_fail` | `iris_f.<slot>_verdict == "fail"` |
| `g_rules_applied` | count of `iris_g_rules[]` entries with `rule_applies` (the emitter strips an empty list, so an absent `iris_g_rules` counts as no rule calls: 0, and `g_rule_fail` 0) |
| `outside_view_count` | count of single-slot verdicts equal to `outside_view` |
| `conscience_passed`, `action_was_overridden` | unchanged |

**Firing and friction** (mirrored in `formal/RATCHET/Experiments/ShardObservability.lean`):
- `n_fired` counts the shards (0..3) with a failed slot. A shard's slots share one call and one input set, so the shard, not the slot, is the unit of independent objection, as the faculty was in crc-v1.
- Boundary-active: `n_fired ≥ 1` (SO-1).
- High friction: `n_fired ≥ 2` (SO-3), two of three shards, by analogy with crc-v1's three of four faculties.

**What does not carry over.** crc-v1s N_eff_H has no anchor. It is not comparable with crc-v1 values or with the 7.1 CRC anchor, and the [6.6, 7.6] window and every crc-v1 decision rule do not apply to it. A crc-v1s decision rule must be pre-registered separately, before crc-v1s data is read. A cohort that mixes crc-v1 and crc-v1s chains is refused (`cohort_projection`).

**Before first use.** The member names follow the 3.3.0 shape agreed with the agent session (2026-12-01). The loader is checked against the first real 3.3.0 trace (a free mock pair) before any analysis; `SHARD_SLOTS` is the one place a rename lands.

**Regression.** crc-v1 output is bit-identical before and after this change on the four committed cohorts (`data/crossfamily/{qwen-3.5-35b-a3b,llama-4-scout}/tee`, `data/crossfamily_5vendor/{openai-gpt-5.4,anthropic-claude-sonnet-4.6}/tee`): chain count, exclusions, N_eff_H, retained dimension, the N≥3 subset and the firing distribution.

## Pre-registration amendment A9: the crc-v1e projection for the two-evaluator engine, agent 3.0, trace schema version 4 (2026-12-03)

**Committed before any trace in the new format exists.** The candidate branch (CIRISAgent `feat/m4-next-design`, head `fc13d4352` plus uncommitted work) does not emit these members: its sealed-trace builder still writes the v2.24.4 evaluator members, all null. No crc-v1e value has been computed. What has been read from that branch: nine smoke episodes and the replays in `experiments/claims_registry/m4_battery/shard_replay/`, for task outcome and for IDMA's `rule_outcome` label on single calls. No feature matrix, covariance or N_eff was computed from them.

**Why.** The next engine calls two evaluators (PDMA, IDMA) where v2.24.4 called four. CSDMA and DSDMA are not called, and IDMA answers what the signed rules and the record establish, not `k_eff` or `correlation_risk`. The four evaluator features crc-v1 and crc-v1s share have no source, so both would exclude every chain.

**What.** `measurement.py` gains a third locked projection, `crc-v1e` (`PROJECTION_V1E`, 22 features; 21 from amendment A9a below), selected per trace: an IDMA_RESULT carrying `idma_rule_outcome` is a two-evaluator trace. Everything else is read as before.

| crc-v1e feature | source |
|---|---|
| `pdma_plausibility_score`, `pdma_domain_alignment`, `pdma_ethical_alignment_score`, `pdma_weight_alignment_score`, `pdma_flag_count` | the same-named flat members of DMA_RESULTS |
| `idma_rule_decline`, `idma_rule_none` | `idma_rule_outcome` equal to `decline`, `none` (reference: `act`) |
| `idma_change_stated` | `idma_change_standing` equal to `stated` (reference: `signed`, `none`) |
| `idma_requirement_count`, `idma_missing_count` | the same-named flat members of IDMA_RESULT |
| the twelve conscience features | unchanged from crc-v1s (A8); eleven from amendment A9a, without `f_overreach_fail` |

**Firing and friction.** `n_fired` counts shards with a failed slot (0..3), boundary-active is ≥ 1 and high friction is ≥ 2, all as A8. Evaluator friction keeps four signals and the ≥ 2 rule: plausibility < 0.7 and domain alignment < 0.7 (crc-v1's thresholds for the same two questions, now asked of PDMA), ethical alignment < 0.7, and the rules' outcome being `decline`. The 0.7 for ethical alignment and the choice of `decline` as the fourth signal are wagers, fixed here before data. They are not yet mirrored in Lean.

**What does not carry over.** crc-v1e N_eff_H has no anchor and is not comparable with crc-v1 or crc-v1s values, the 7.1 CRC anchor or the [6.6, 7.6] window. A crc-v1e decision rule must be pre-registered separately before crc-v1e data is read. A cohort mixing projections is refused (`cohort_projection`).

**Before first use.** The member names are specified in `release/calibration/crc-v1e/README.md`, which the agent, persist and the lens scorer build from. The loader is checked against the first real trace in the new format (a free mock pair); `EVALUATOR_PATHS_V1E` and `EVALUATOR_TOKENS_V1E` are where a rename lands. Overreach moves from IRIS-F to the rule check in agent 3.0 (decided 2026-12-03, after this amendment's first commit and before any schema-4 trace exists). `f_overreach_fail` then has no source on a schema-4 trace: it is all-missing, so it is dropped with the zero-variance columns and crc-v1e has 21 features with a source. A rule not kept in any of the three directions is already `g_rule_fail`. `rule_direction` is not a feature.

### Amendment A9a: crc-v1e has 21 features (Eric, 2026-12-04)

`f_overreach_fail` is removed from `PROJECTION_V1E`. A9 took crc-v1s's twelve conscience features unchanged before a schema-4 trace existed; IRIS-F answers `answers` and `attribution` only in agent 3.0, so the column had no source. *Measured* on the first real schema-4 traces (44 traces of mock pair nc04-mock2, CIRISAgent `103ee842c`): 16 rows, the column missing on every one. The projection is now the ten evaluator features and eleven conscience features. Nothing computed changes: the matrix step already dropped the column as it drops any column with no variance, and no crc-v1e N_eff has been computed from live traces. Firing and friction are as A9 (the F shard fires on `answers` or `attribution`). crc-v1s keeps its sixteen features, `f_overreach_fail` among them. Made before any live schema-4 trace was read under crc-v1e. The loader after the change, on the 44 `full_traces` traces of a free mock pair on CIRISAgent `f20bbe087` (RATCHET CI run 47465685141): 16 rows, 21 of 21 features with a value on every row; a mock run's columns are constant, so no N_eff from it.

**Regression.** On the four committed cohorts the loader's output is identical before and after this change: chain count, exclusions, projection, summed firing, summed evaluator friction and summed features.

## Reproducibility

Every analysis result going forward should include:

1. The git commit SHA at run time
2. The cohort size + firing distribution + retention mask
3. The bootstrap seed (`DEFAULT_RNG_SEED`)
4. Whether `measurement.py` was modified between data collection and analysis (if yes — flag it as a methodology amendment)

If anyone else re-runs `measurement.py` on the same trace data with the same seed, they should get bit-identical N_eff_H + CI values.
