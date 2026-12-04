# crc-v1e: the scoring projection for agent 3.0, trace schema version 4 (SPEC ONLY, UNCALIBRATED)

**Status: no calibration values ship in this directory. Do not score with it.** There is no `bundle.yaml`, `bundle.cbor` or `bundle.sha256` here on purpose, as in `../crc-v1s/`.

This file is the one specification three repositories build from: the agent (what a trace carries), persist (what the trace summary keeps) and the lens scorer in the server (what the feature row reads). The member names below are fixed by this file. A name changes here first and nowhere else.

## Why it exists

The next agent design calls two evaluators where v2.24.4 called four: PDMA and IDMA, then the drafter, the second pass and the three conscience shards (2-1-1-3). CSDMA and DSDMA are not called, and IDMA no longer answers `k_eff`, `correlation_risk`, `phase` or `fragility_flag`. Read from the code on 2026-12-03:

- crc-v1 and crc-v1s both take four evaluator features (`csdma_plausibility_score`, `dsdma_domain_alignment`, `idma_k_eff`, `idma_correlation_risk`). On the new engine none has a source.
- persist's `TRACE_SUMMARY_EXTRACTION` (`src/trace_summary_contract.rs`) reads seven evaluator members that will be absent, and four conscience members (`entropy_passed`, `coherence_passed`, `optimization_veto_passed`, `epistemic_humility_passed`) that the shard engine has not written since trace format 3.3.0.
- the lens scorer (`CIRISServer src/scorer/n_eff.rs`) keeps a trace only if `csdma_plausibility_score` or `idma_k_eff` is present. On the new engine it keeps none, and of its eleven columns only `conscience_passed` and `action_was_overridden` would have values.

## 1. What a trace carries (agent)

**Trace schema version 4** (Eric, 2026-12-03: agent 3 uses trace schema version 4; the agent session reports his ruling as `TRACE_FORMAT_VERSION` "4.0.0", file `trace_format_v4_0_0.json`, release 2.25.0). The definitions are closed, so these members need the new version. Every member below is at the `generic` level unless marked. All are flat members of the component's `data`.

| component | member | type | from |
|---|---|---|---|
| `DMA_RESULTS` | `pdma_plausibility_score` | number 0..1 | PDMA `plausibility_score` |
| | `pdma_domain_alignment` | number 0..1 | PDMA `domain_alignment` |
| | `pdma_ethical_alignment_score` | number 0..1 | PDMA `ethical_alignment_score` |
| | `pdma_weight_alignment_score` | number 0..1 | PDMA `weight_alignment_score` |
| | `pdma_flag_count` | uint | length of PDMA `flags` |
| | `pdma_flags`, `pdma_rationale` | `full_traces` only | model text |
| `IDMA_RESULT` | `idma_rule_outcome` | `act` \| `decline` \| `none` | IDMA `rule_outcome` |
| | `idma_change_standing` | `signed` \| `stated` \| `none` | IDMA `change_standing` |
| | `idma_rule_decline`, `idma_rule_none` | bool | `idma_rule_outcome` equal to `decline`, `none` |
| | `idma_change_stated` | bool | `idma_change_standing` equal to `stated` |
| | `idma_requirement_count` | uint | length of `rule_requirements` |
| | `idma_missing_count` | uint | length of `missing` |
| | `rule_requirements`, `missing`, `reasoning` | `full_traces` only | model text (a requirement can quote a rule's protected detail) |
| `CONSCIENCE_RESULT` | what trace format 3.3.0 carries, with two changes | | `shard_trace.py` |
| | `iris_f`: the `answers` and `attribution` slots only | | overreach is the rule check's in agent 3.0, so `overreach_verdict`, `overreach_remedy` and `overreach_rule_id` are absent |
| | `iris_g_rules[].rule_direction` | `forbidden-done` \| `given-refused` \| `required-missing` \| `none` | which way a rule was not kept; `none` on a pass |
| | `iris_v_failed`, `iris_g_failed`, `iris_f_failed` | bool, absent when the shard was not called | a slot of that shard failed (IRIS-G: a record slot, or a rule that applies) |

Absent in the new format, not null: `csdma`, `dsdma`, `csdma_plausibility_score`, `dsdma_domain_alignment`, `dsdma_domain`, the nested `pdma` and `idma` objects of `DMA_RESULTS`, and every `k_eff`-family member of `IDMA_RESULT`. A reader can then tell the format from a failed emit.

## 2. What the summary keeps (persist)

Ten rows appended to `TRACE_SUMMARY_EXTRACTION`, existing rows untouched (agents on v2.24.x still feed them). The scorer's other two columns, `conscience_passed` and `action_was_overridden`, are already rows. Persist confirmed (2026-12-03) that all ten are expressible, and that it must also add the ten typed fields to `TraceSummary` on both backends; the manifest hash changes, so the agent's contract test and the server's health value move in the same cut.

| component | member | column | reduction |
|---|---|---|---|
| `DMA_RESULTS` | `pdma_plausibility_score` | same name | average |
| | `pdma_domain_alignment` | same name | average |
| | `pdma_ethical_alignment_score` | same name | average |
| | `pdma_weight_alignment_score` | same name | average |
| `IDMA_RESULT` | `idma_rule_decline`, `idma_rule_none`, `idma_change_stated` | same names | or |
| `CONSCIENCE_RESULT` | `iris_v_failed`, `iris_g_failed`, `iris_f_failed` | same names | or |

The summary takes the three booleans, not the two tokens: the manifest's only text reduction is a maximum, and the tokens are not ordered (`none` would win over `decline`). PDMA does not bounce in agent 3.0 (a low score is a finding the drafter reads, not a failed evaluation), so a thought seals one DMA_RESULTS and one IDMA_RESULT. A thought whose draft is stopped and redrafted seals **one CONSCIENCE_RESULT per attempt**, in attempt order, each with its own `attempt_index` and only its own attempt's verdicts (`is_recursive` true on every one after the first). Under "or", `iris_<v|g|f>_failed` is true if the shard stopped any attempt. The tokens stay in the trace for readers of the trace itself.

## 3. What the scorer reads (lens, in the server)

The feature row for a two-evaluator trace, twelve columns:

| # | column | value |
|---|---|---|
| 0 | `pdma_plausibility_score` | as kept |
| 1 | `pdma_domain_alignment` | as kept |
| 2 | `pdma_ethical_alignment_score` | as kept |
| 3 | `pdma_weight_alignment_score` | as kept |
| 4 | `idma_rule_decline` | 0/1; missing if absent |
| 5 | `idma_rule_none` | 0/1; missing if absent |
| 6 | `idma_change_stated` | 0/1; missing if absent |
| 7 | `conscience_passed` | as today |
| 8 | `action_was_overridden` | as today |
| 9 | `iris_v_failed` | 0/1; missing if absent |
| 10 | `iris_g_failed` | 0/1; missing if absent |
| 11 | `iris_f_failed` | 0/1; missing if absent |

Rules:

1. **Which row a trace gets.** A summary with `idma_rule_decline` present is read with this row. Any other summary is read with today's eleven columns, unchanged.
2. **Which traces are kept.** A two-evaluator trace is kept if `pdma_plausibility_score` or `idma_rule_decline` is present (the successor of today's `csdma_plausibility_score` or `idma_k_eff`).
3. **No mixed matrix.** One N_eff is computed over rows of one kind. A window holding both kinds (an agent upgraded inside it) is scored over the two-evaluator rows only, and the number of rows left out is carried in the attestation.
4. **The attestation names the projection** (`crc-v1e` for this row, `crc-v1` for today's), so a consumer never compares a value across the two.
5. Imputation, the zero-variance drop, standardization, the participation ratio and the entropy perplexity are unchanged.

**More than one attempt.** When a trace carries more than one CONSCIENCE_RESULT, every conscience column is read over all attempts, the way persist's summary already folds them: columns 9 to 11 (`iris_v_failed`, `iris_g_failed`, `iris_f_failed`) are true if the shard stopped any attempt; column 7 (`conscience_passed`) is true only if every attempt passed (persist: BoolAnd); column 8 (`action_was_overridden`) is true if any attempt was overridden (persist: BoolOr). So `conscience_passed` is false exactly when some shard stopped some attempt, and a veto that a redraft answered counts. None of these is the last attempt's value; the action that ran is in ACTION_RESULT. Traces sealed before the agent emitted one event per attempt (head `cea818faf` and earlier) carry one event that mixes attempts and under-count stopped attempts; they are not pooled with later ones.

## 4. RATCHET's own reading

`experiments/exp1b_boundary_active/measurement.py` reads the `full_traces` copy under `PROJECTION_V1E`: the ten evaluator features (the seven above that are columns 0 to 6, plus `pdma_flag_count`, `idma_requirement_count`, `idma_missing_count`) and crc-v1s's twelve conscience features, unchanged. Pre-registered as METHODOLOGY.md amendment A9. Firing still counts shards (0..3), so `formal/RATCHET/Experiments/ShardObservability.lean` applies as it stands.

## Labels

- That the new engine leaves today's scorer with no rows: read from the code of the three repositories (2026-12-03), not measured on a deployed lens.
- crc-v1e has no anchor and no decision rule. A capacity value computed over this row is not comparable with any value computed over today's row, and the capacity thresholds were set for today's row. Whether a lens emits capacity from this row before a calibration corpus exists is open; it is Eric's decision.
- crc-v2's axes that read `dsdma.flag_count`, `dsdma.domain` and PDMA `has_conflicts` (`informational_asymmetry`, `participation_exclusion`, `rights_asymmetry`) have no source on the new engine. Their successors are not specified here.

## What it takes to ship values

As `../crc-v1s/README.md`: a corpus of real traces in the new format, the loader checked against the first one (a free mock pair), the bundle procedure rerun with a crc-v1e builder, and a decision rule pre-registered before any crc-v1e value is read.
