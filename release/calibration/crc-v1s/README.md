# crc-v1s: the 16-feature projection for the IRIS shard engine (SPEC ONLY, UNCALIBRATED)

**Status: no calibration values ship in this directory. Do not score with it.** There is no `bundle.yaml`, `bundle.cbor` or `bundle.sha256` here on purpose: a consumer that loads bundles by file cannot pick this one up by accident.

## Why it exists

crc-v1 (`../crc-v1/`) is the 16-feature conscience projection. Its standardization and cohort centroids are fitted to the four LLM consciences' scores: `entropy_score`, `coherence_score`, `coherence_level`, `entropy_level`, `optimization_veto_entropy_ratio`, `epistemic_humility_certainty` and the four `*_passed`.

On 2026-12-01 the CIRIS agent's consciences were redesigned as three shards, IRIS-V, IRIS-G and IRIS-F (CIRISAgent `feat/iris-shards`, trace format 3.3.0). They emit slot verdicts, not scores, so on a shard-engine trace those crc-v1 inputs are absent. crc-v1 must not score such a trace: a CONSCIENCE_RESULT carrying `iris_v` is skipped with a recorded reason, never imputed. The guard lives in the consumer (lens-core) code, so crc-v1's pinned sha256 is unchanged. Server 0.6 carries no detection scoring today; this is the rule when detection returns.

## The projection (pre-registered)

It is defined in RATCHET `experiments/exp1b_boundary_active/measurement.py` (`PROJECTION_V1S`, selected per trace by the presence of `iris_v`). It was pre-registered as METHODOLOGY.md amendment A8 before any 3.3.0 trace existed, and is mirrored in `formal/RATCHET/Experiments/ShardObservability.lean` (SO-1..SO-5).

| feature | source on a 3.3.0 trace |
|---|---|
| `csdma_plausibility_score`, `dsdma_domain_alignment`, `idma_k_eff`, `idma_correlation_risk` | unchanged from crc-v1 |
| `v_voice_fail`, `v_integrity_fail` | `iris_v.<slot>_verdict == "fail"` |
| `g_rule_fail` | any `iris_g_rules[]` entry that applies and fails |
| `g_claims_fail`, `g_authority_fail` | `iris_g_record.<slot>_verdict == "fail"` |
| `f_answers_fail`, `f_attribution_fail`, `f_overreach_fail` | `iris_f.<slot>_verdict == "fail"` |
| `g_rules_applied` | count of applying `iris_g_rules[]` entries |
| `outside_view_count` | count of `outside_view` slot verdicts |
| `conscience_passed`, `action_was_overridden` | unchanged |

Firing counts shards (0..3) with a failed slot. Boundary-active is ≥ 1, and high friction is ≥ 2.

## What it takes to ship values

1. A calibration corpus of real 3.3.0 shard-engine traces. No synthetic data, and no mapping of verdicts onto crc-v1's score features.
2. The loader checked against the first real 3.3.0 trace (a free mock pair), as A8 requires.
3. The crc-v1 bundle procedure (`../crc-v1/README.md`) rerun on that corpus with a crc-v1s builder (`scripts/build_calibration_bundle.py` is crc-v1 only and refuses shard-engine traces): feature means and standardization, retention mask, and cohort centroids. Then write `bundle.yaml`, `bundle.cbor`, `bundle.sha256` and `bundle.signing.txt` here.
4. A pre-registered decision rule before any crc-v1s value is read. crc-v1s carries no anchor: its N_eff and centroids are not comparable with crc-v1 or the 7.1 CRC anchor.

Until then the consumer's `PROJECTION_VERSION` stays `crc-v1`, and shard-engine traces are not scored by the projection at all.
