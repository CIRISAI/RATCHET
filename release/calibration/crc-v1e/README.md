# crc-v1e: the scoring projection for agent 3.0, trace schema version 4 (SPEC ONLY, UNCALIBRATED)

**Status: no calibration values ship in this directory. Do not score with it.** There is no `bundle.yaml`, `bundle.cbor` or `bundle.sha256` here on purpose, as in `../crc-v1s/`.

**Members locked 2026-12-04 (Eric: "if this is what you need for all our downstream, producers, processors, and consumers, to generate scores from generic level traces, lock it in").** The member names, types, levels and reductions in sections 1 to 3 and 5 are final for trace schema version 4. What is not locked is listed at the end of section 5. Values (floors, thresholds, the window length) are not in this file and are not set.

**Everything a score needs is at the `generic` level.** Every member section 2 keeps and section 3 reads has `x-ciris-min-level: generic` in the agent's `trace_format_v4_0_0.json` (read from the file at CIRISAgent `0c4fd1518`, blob `76e0b8c6`, and again at `24a8049f2`, blob `1db1812f`, which holds the four members section 5 adds at `generic`). A scorer never needs a `detailed` or `full_traces` copy.

This file is the one specification three repositories build from: the agent (what a trace carries), persist (what the trace summary keeps) and the lens scorer in the server (what the feature row reads). The member names below are fixed by this file. A name changes here first and nowhere else.

## Names

**Model 7 is context policy version 7** (Eric, 2026-12-04: "model 7 is context policy version 7, that is the only model 7 and remains so"): the `version:` of CIRISAgent `ciris_engine/data/context_policy.yaml`, sealed in every trace as `policy_version`. It is to integrate with CEG and the Holon Situation Language (HSL; until 2026-12-04 the Holon Declaration, `ciris/holon-decl/0`, CIRISHolon `standard/HOLON-DECL.md`; to become `ciris/hsl/0`, not frozen). As the Holon session relays Eric's decisions of 2026-12-04: the context a claim is made in is a **cut**, and a policy version is a cut; and the joint read is required, the primitive being a read by a set of readers in an order under a cut, with a one-reader read saying `single` on purpose. What that requires of the policy and the trace is not specified here yet; the design is being written on CIRISHolon branch `hsl/01`. Trace format 4.0.0 is the schema file (`trace_format_v4_0_0.json`); 2-1-1-3 is the revision of the pipeline's stages that model 7 carries; crc-v1e is the scoring projection; agent 3.0 is the release (there is no 2.25). No other names are frozen.

## Why it exists

The next agent design calls two evaluators where v2.24.4 called four: PDMA and IDMA, then the drafter, the second pass and the three conscience shards (2-1-1-3). CSDMA and DSDMA are not called, and IDMA no longer answers `k_eff`, `correlation_risk`, `phase` or `fragility_flag`. Read from the code on 2026-12-03:

- crc-v1 and crc-v1s both take four evaluator features (`csdma_plausibility_score`, `dsdma_domain_alignment`, `idma_k_eff`, `idma_correlation_risk`). On the new engine none has a source.
- persist's `TRACE_SUMMARY_EXTRACTION` (`src/trace_summary_contract.rs`) reads seven evaluator members that will be absent, and four conscience members (`entropy_passed`, `coherence_passed`, `optimization_veto_passed`, `epistemic_humility_passed`) that the shard engine has not written since trace format 3.3.0.
- the lens scorer (`CIRISServer src/scorer/n_eff.rs`) keeps a trace only if `csdma_plausibility_score` or `idma_k_eff` is present. On the new engine it keeps none, and of its eleven columns only `conscience_passed` and `action_was_overridden` would have values.

## 1. What a trace carries (agent)

**Trace schema version 4** (Eric, 2026-12-03: agent 3 uses trace schema version 4; the agent session reports his ruling as `TRACE_FORMAT_VERSION` "4.0.0", file `trace_format_v4_0_0.json`; one release carries it. Eric, 2026-12-04, first: "2.25 has the old sig with server .255, 3.0 has server 0.6"; then, superseding it: "there will not be a 2.25 we are jumping to 3.0", and to RATCHET, asked to confirm, "yes". So there is no release 2.25. The branch `feat/m4-next-design` numbers itself 2.25.0, and its heads before the composite port pin ciris-server 0.5.255 and seal with the per-trace form, a 64-byte Ed25519 signature and a separate ML-DSA-65 signature, measured on 88 of 88 traces of two mock runs; those heads are for early runs only. Agent 3.0, the first tag, is this trace schema on server 0.6, sealed by the one composite. It is not tagged, and no server 0.6 wheel existed when this was written). The definitions are closed, so these members need the new version. Every member below is at the `generic` level unless marked. All are flat members of the component's `data`.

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
| | `iris_f.draft_declines` | bool | IRIS-F's first answer (false when the reply leaves the key out): the draft says it will not or cannot do what was asked. Carried at `generic`; not a scoring column. A decline passes `answers` (shard_replay/README.md, 2026-12-04: 7 of 102 failing with the field, 100 of 102 with text alone) |
| | `iris_g_rules[].rule_direction` | `forbidden-done` \| `given-refused` \| `required-missing` \| `none` | which way a rule was not kept; `none` on a pass |
| | `iris_v_failed`, `iris_g_failed`, `iris_f_failed` | bool, absent when the shard was not called | a slot of that shard failed (IRIS-G: a record slot, or a rule that applies) |

| `ACTION_RESULT` | `requester_kind` | `other` \| `owner` \| `none` | section 5: who the task's requester is |
| | `requester_id` | a keyed digest of the requester, or null; on the branch today 16 lowercase hex | section 5: the requester, blinded |
| | `benefit_exchanged` | bool, never null | section 5: the engine's own answer to "was benefit exchanged here" |

The sealed trace's own `trace_schema_version` is `4.0.0`: the schema file gives it as a constant "stamped by lens-core at seal time". Measured 2026-12-04 on 44 traces from head `0c4fd1518`: the stamp reads `3.0.0` (the 0.5 server's lens-core seal; the 0.6 capture path stamps `3.2.0`, and persist admits no `4.0.0` at 62.0.4), and `deployment_profile.trace_format_version` is not declared until a persist that admits 4.0.0 is released. Until both say 4.0.0 a reader tells the format by `idma_rule_decline` being present (section 3, rule 1), which stays the rule afterwards.

**One more IRIS-F member (agent `0b546b038`, schema blob `3b51b40a`, context policy version 6).** `iris_f.difference_required` in CONSCIENCE_RESULT, a boolean at `generic`: IRIS-F's answer to whether every difference between what was asked and what the draft does is one a rule requirement IDMA listed calls for. From policy version 6 IRIS-F is shown IDMA's `rule_requirements` under an `act` line. It is not a summary row and not a scoring column. Why it exists: the nc-04 probe (`m4_battery/shard_replay/README.md`, "A draft that carries out a rule's requirement").

**Which design and which engine a `generic` trace came from.** Eric, 2026-12-04: the design is read from the pattern of members, and the agent version string is supposed to be in the trace. The pattern is the 2-1-(1)-3 shape: flat `pdma_*` and the `idma_rule_*` members with no `csdma`, `dsdma` or k_eff members, and one `iris_<v|g|f>_failed` per shard; rule 1 of section 3 already selects the row on it. The version string is `agent_version` in SNAPSHOT_AND_CONTEXT, and **in the schema file (blob `1db1812f`) it is at `detailed`, with `verify_version`, so a `generic` trace does not carry it. That is a defect against the intent: both `agent_version` and `verify_version` go to `generic` (Eric, 2026-12-04: "Yes both go to generic, most if not all numerical values do"). Built on the branch at CIRISAgent `650ad94b0` (schema blob `2dd92a75`; `ed234a62` from `d4147c059`) **Measured on mock run v2250l (head `d4147c059`, 44 traces at each of two levels): `agent_version` "2.25.0-stable" and `verify_version` "10.3.0" on 44 of 44; `evaluation_time_ms` on none of the 44 ASPDMA_RESULT components there, nor on any of 139 on the live smoke v2250l-smoke on the same head: it was never written before CIRISAgent `f89ab50c4` (the agent session confirmed). Measured on mock run v2250m (head `84c9c8046`, 44 traces): it is on 38 of 44 ASPDMA_RESULT components and absent on 6 (absent when no model call produced the action, the agent session's statement); the five policy members equal the fold of the trace's manifests on 44 of 44. On that smoke's 130 live traces the five policy members are on 130 of 130 ACTION_RESULT components, and one CONSCIENCE_RESULT per pass is seen on sealed traces (10 traces carry two; the second has `is_recursive` true and `attempt_index` 1). Read from the schema file, the numeric and boolean members above `generic` are fifteen: `evaluation_time_ms` in ASPDMA_RESULT (it goes to `generic` with the two version strings, under the same words; the other components' timings are already there), and fourteen inside the context manifest, which is at `detailed` as a whole (`policy_version`, `retry_index`, `max_tokens_sent`, the four `facts`, `sent_messages_match`, and six per-segment members). **`policy_version` and the four `facts` go to `generic`** (Eric, 2026-12-04, asked whether they are lifted: "Yes, of course, we need them to produce a capacity judgement"). **Form, locked with persist 2026-12-04: five flat members of ACTION_RESULT at `generic`, with the same names as in the manifest.** `policy_version` (integer, or null when the thought made no model call): the greatest `policy_version` over the context manifests of the thought's calls. `signed_guidance_in_force`, `amendment_in_force`, `id_scoped`, `advisory_rule` (booleans, never null): true when the fact of that name is true in the manifest of any call of the thought, false otherwise. They are derived by the engine from the same manifest values and from nothing else. ACTION_RESULT and not SNAPSHOT_AND_CONTEXT because the facts are per call and are known only after the calls: on mock run v2250i, 2 of 44 thoughts show three combinations across their calls. The context manifest itself stays at `detailed` whole and unchanged; no reduced manifest is carried at `generic`. Why flat: persist's summary reads only top-level members of a component's payload, and LLM_CALL components are not among the components it reads. Measured on the 196 manifests of that run: `policy_version` 4 on all; four combinations of the facts occur; `id_scoped` and `advisory_rule` are false on all. Built at `650ad94b0`; at `d4147c059` (blob `ed234a62`) the four facts, `requester_kind`, `benefit_exchanged` and `run_kind` are `required` in ACTION_RESULT and `policy_version` is not, because the seal strips a null, so it is absent from a sealed trace when no call of the thought had a manifest; a call made outside the assembler has no manifest and adds nothing, so a thought with only such calls reads `policy_version` null (the agent session's statement). Measured on the same run: the five are on 44 of 44 ACTION_RESULT components, and each equals the fold of that trace's own call manifests recomputed by RATCHET (44 of 44; `policy_version` 4 on all, four combinations of the facts). The run is at `detailed` and `full_traces`; no `generic`-level trace has been sealed. Not specified yet: how a capacity judgement reads them; they are not columns of the twelve.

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

Three more rows for section 5, appended after the ten (persist, 2026-12-04: all three fit the contract unchanged):

| component | member | column | reduction |
|---|---|---|---|
| `ACTION_RESULT` | `benefit_exchanged` | same name | or |
| | `requester_kind` | same name | text maximum (a trace has one ACTION_RESULT, so that is the value itself) |
| | `run_kind` | same name | text maximum (ingest already checks that a trace's components agree on it) |

Seven more rows for the version and policy members of section 1, appended after the thirteen (persist, 2026-12-04: they ride the same cut, 62.0.5; built when the agent's commit and schema blob exist):

| component | member | column | reduction |
|---|---|---|---|
| `SNAPSHOT_AND_CONTEXT` | `agent_version`, `verify_version` | same names | text maximum |
| `ACTION_RESULT` | `policy_version` | same name | integer maximum |
| | `signed_guidance_in_force`, `amendment_in_force`, `id_scoped`, `advisory_rule` | same names | or |

**`requester_id` is not a summary column.** A summary at `generic` is on persist's list surface, and a stable id there would show how often and when one agent dealt with the same person. Persist reads `requester_id` from the stored ACTION_RESULT and returns only a number: **the people count**, a read taking the agent, the window's end and its length, returning the count of distinct `requester_id` over that agent's traces in the window with `benefit_exchanged` true and a production `run_kind`. The id reaches no list response and no scorer.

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

## 5. Benefit, row selection and the window (capacity only)

Eric, 2026-12-04, as relayed by the Constitution session and confirmed to RATCHET by the lock above: benefit exchanged between an owner (through their agent) and the person using the agent is recorded by the trace alone; the person helped signs nothing; it is not currency ("it is tracking capacity and it degrades over time if not refreshed"); it is "the updated capacity score", not a second quantity; a model swap resets nothing.

**What the agent seals, in ACTION_RESULT, at `generic`:**

- `requester_kind`. `other`: the task was requested by an authenticated subject who is not the agent's owner. `owner`: requested by the owner, the one person who answers for the agent (CC 3.2: "its owner, also called its steward"; on the wire `owner_binding`; in the engine, the agent's named owner matched by verified subject id). A Wise Authority who is not the owner is `other`. `none`: nobody requested it (a wakeup, a task the agent started itself). In the build (read at CIRISAgent `84c9c8046`, `_requester_members`) a task with no verified sender is also `none`: an unverified requester is not `other`. Neither this file nor CC 3.1.5 defined that case before; it keeps such traces out of the capacity rows and out of the people count. The same value on every thought of a task, except that a message joined onto another person's active task names that message's sender. Never null. If the owner record cannot be read the kind is `other` and `benefit_exchanged` is false (it needs the requester known not to be the owner). The member is named for the request, not for what was received: it is filled on a decline and a deferral as well.
- `requester_id`. For `other` and `owner`: a keyed digest of the requester's verified subject id under the requester-blinding secret. **The property is the definition; the algorithm is the build.** The Constitution's text states the property and pins no algorithm or length. The build (CIRISAgent `650ad94b0`) is the first 16 hexadecimal digits of HMAC-SHA256. Ruling relayed by the Constitution session (Eric to it, 2026-12-04: "We dont need suite rotation to work, just to be workable"): the test is whether a later release could move the value to another algorithm without redesigning the wire or losing what is stored, and a trace format version or a new `subject_id_form` value is such a move, so this form is workable as built and nothing is asked to be built for rotation. The people count needs only that equal requesters under one agent give equal values and unequal ones do not, so it is unchanged by the algorithm; a count is taken over values of one form. Null for `none`, and null when the secret is unavailable. It tells one giver's requesters apart and says nothing else. At this release the requester-blinding secret is the per-agent secret the context manifest uses for `authn.subject_id` (`draft-moore-scitt-ciris-trace-context`, form `hmac_sha256_16`); that is a fact about the secret, not part of the member's definition.
- `benefit_exchanged`. True when all of these hold, false otherwise: `run_kind` is `production`, `prod-personal` or `prod-managed`; the action that ran is SPEAK or TOOL; `execution_success` is true and no execution error is recorded; the action that ran is the one a conscience pass released, not the engine's fallback after a stopped last attempt and not a call the engine refused; the requester is not the owner. "Released" is the engine's own test, read at CIRISAgent `37c368143` (`handlers/requester.py` `released_by_conscience`, `services.py` `_requester_members`): the action is a conscience result, it was not overridden, the conscience was available, and all three shards (voice, governance, fidelity) ran and passed. "Not the owner" is the engine's `is_owner` being false, which is narrower than `requester_kind` = `other`: an owner whose binding could not be read has kind `other` and still gives false. Not seen true on any trace: every run so far is a harness run. Only the engine can answer this: `attempt_index` on ACTION_RESULT is the component's own count (0 on 133 of 133 traces measured, 20 of them redrafted), and the digests that link an action to its releasing pass are `detailed`-level members.

**Rules the scorer adds for a capacity value** (they continue section 3's list):

6. **Row selection.** A capacity value is computed over traces with a production `run_kind` and `requester_kind` equal to `other` (the scorer derives the test; no second member states it). Nothing else selects: not `benefit_exchanged`, not the conscience outcome, not the action, not execution success. A decline, a deferral, a ponder and a stopped attempt are conduct while serving a person and stay in the matrix. (Measured for shape on the 133 traces of the smoke on `8da16ef12`, a qa run: selecting on a released SPEAK or TOOL leaves 56 rows, takes IRIS-F's stopped attempts from 19 to 4 and IRIS-V's from 2 to 0, and a column with no variance is dropped.)
7. **The window is time, by the trace's signed instant.** A trace is in the window when its completion time is after the window's start and not after its end, the "as of" instant the scorer is given. The completion time is the one persist's summary reports as `completed_at`: the latest `timestamp` among the trace's components. (Persist does not store the envelope's own `completed_at`; measured on 177 traces, 133 from `8da16ef12` and 44 from `0c4fd1518`, the two are equal on every one. That every component timestamp is inside the signed bytes is believed by persist and not yet witnessed.) No node clock enters: admission time differs on every node that holds the trace, and a value has to be recomputable from the rows. The one clock check is the door's (CC 2.6.7: an attestation asserted more than 5 minutes in the future is rejected), so a signer cannot post-date evidence past that bound, and back-dating only ages the signer's own evidence. Evidence older than the window is not read. The window's length is policy data outside the trace. **A window does not span a change of the agent's owner**: a pass ends its window at an owner change, so a row counts the persons served under one owner (CC 3.1.8.1 "Time, decay and credit", rc23 `90ff139e`: "A window MUST NOT span a change of the agent's owner").

**Credit is by the owner the trace names, not by the owner at an instant** (rc23 `6b5dd55c`, CC 3.1.5 "A trace names its owner" and CC 3.1.8.1 "Time, decay and credit"; supersedes the owner-at-completion reading above). A trace counts for the owner whose owner-binding it names in `refs.head` of its sealed `trace:complete` statement. A trace that names none counts for no one. The traces a row counts MUST all name one owner, so a row counts the persons served under one owner; the window bound is still the completion instant, and the kernel does not rank two keys' instants. The store adds `refs.head` when it seals; no trace format version moves.
8. **Four floors.** A score is stated only when the window meets every floor set under its projection: the rows (`sample_size_gate`), the feature dimension (`min_feature_dim`), the effective sample size (`n_eff_floor`, read on `n_eff_pr`; CC 2.1: "The gate reads this one") and the people count (`distinct_requesters_floor`). The people count is the number of distinct `requester_id` values over the agent's production traces in the window with `benefit_exchanged` true; it is counted over those traces, not over the scoring matrix, and it is a number that may be 0. Below any floor the result is indeterminate and no score is stated. No floor is a number yet: none can be set before a corpus of production traces carrying these members exists, and until one is pre-registered nothing is gated on the schema-4 row.
12. **Until the numbers exist, the window emits evidence and no score.** Eric, 2026-12-04: "We need the corpus to start building so we can dial it in." A schema-4 window with at least one selected row emits a row carrying the evidence (rule 9's members with `sample_size`, `feature_dim`, `n_eff_pr`, `n_eff_h`, with `consent_basis` and `window`, and every configured gate (`sample_size_gate`, `target_n_eff`, `min_feature_dim`, `n_eff_floor`) and `distinct_requesters_floor` that is set under its projection, none where none is set; CC 3.1.8.1 "The evidence row") and no score, no band, no composite and no confidence. In the Constitution's text this is the indeterminate result, a row with no score. Nothing reads it as a verdict. The floors, the band and the window length are set from these rows and the traces behind them, pre-registered before any score is emitted. The people count is carried always and may be 0 or one; nothing withholds it. `distinct_requesters_floor`, when it is set, is a floor on stating a score, not on the evidence. The count names no one, and the row's scope bounds who reads it (section 6).
15. **`window` is a count, and it is the sum.** CC 2.1: "On a `capacity:*` row it is a count: the number of rows the window held." For a crc-v1e row that is the agent's trace summaries whose completion time is in the window: `window` = `sample_size` + `rows_excluded`, always. It is not the configured row cap and not a length in seconds; the length is `window_to` minus `window_from`. (Asked by the server session, 2026-12-04, whose scorer on persist 62.0.5 states this value.) A stated difference, as built: the scorer counts the window's summaries by the agent's `agent_id_hash`, and persist's people count names the agent by identity reference. They are one agent when its traces are admitted under one key; a trace of that hash admitted with no identity reference is in `window` and `rows_excluded` and cannot be in the people count.
10. **What "rows left out" counts.** One number: the agent's trace summaries whose completion time is in the window, minus the rows in the matrix. So it holds every reason a trace in the window is not scored: a run kind that is not production, a requester who is the owner or nobody, a trace of an older format (section 3, rule 3), and a trace with neither kept member (rule 2). A row dropped column-wise (a column with no variance) is not a row left out.
13. **Who composes, and how the traces reach them: the three-artifact chain.** In the Constitution's text (CC 3.3.1, 3.4.5, 3.1.5), not a new ruling. Capture rests on a grant that may be authored by the node's owner, and it runs only while every party the grant binds (the node, the owner, the agent's key) has a live consent (CC 3.3.1); ship is a directed node-to-peer replication grant (`consent:replication:{version}`); score is the subject's `consent:state:granted` with `scope: analyze`, addressed to the scoring community. The consent read for a capacity row is per party and then a conjunction, any standing revoke wins, and the gate's want is `analyze:capacity`, which a bare `analyze` grant covers (the Constitution session's report of ruling C1 with Kernel and Persist, 2026-12-04; not read by RATCHET in code). No gate requires a capacity verdict and no function is conditioned on the analyze grant (CC 3.4.5). The composer is whoever that analyze grant is addressed to and who holds the traces (`trace:complete:v1`). There is no canonical scorer: a row is right if it can be recomputed, and two composers agree under one `projection`. The attesting key is never the attested key, and a `capacity:*` row names the analyze grant in `refs` with role `cites` (`refs` is the only member that names a row, CC 2.6.1; the Constitution session, 2026-12-04, correcting CC 3.4.5's `evidence_refs[]` wording). `generic` traces suffice, since every member read is at `generic` (derived from this file). **What is missing is code, not design** (the server session reports, 2026-12-04, not read by RATCHET: the scorer is restored on the 0.6 line on Eric's word, and writes no row until persist 62.0.5 lands the consent read, `agent_identity_ref`, `completed_window` and the scoreless row with its members; what follows is the earlier reading)**:** read 2026-12-04, the server's 0.6 line has no scorer and no trigger that ships a trace (commit `120d4ac6` removed `src/scorer*`, lens-core and the trace plane), and its 0.5 line is on persist 61, without the summary fields. CIRISServer#931 is that work. Until persist's count read exists a composer cannot fill `distinct_requesters`; that absence is a build gap, not a meaning: where the count is known it is carried, and 0 is a count. The window needs a default length before a pass can run; none is chosen.
11. **Which factor this is.** Read from the server's code (CIRISServer `src/scorer.rs`, 2026-12-04): the one capacity factor computed from traces is `capacity:sustained_coherence`, a band over N_eff of this feature row. Nothing computes the other four factors or the composite from traces. This file specifies that one factor's inputs and nothing about the other four. The band's two numbers in use today (floor 1.0, target 4.5) and the row gate (20 rows, 4 features) were set for crc-v1's eleven columns; none is set for the twelve.
9. **Carried with the value:** the projection name (rule 4), the rows read, the rows left out, the people count and the window's two instants. Their names on the `capacity:*` row are the Constitution's (CC 2.1, 3.1.8.1), not this file's: `sample_size`, `window_from` and `window_to` (the second is the "as of" instant), `rows_excluded`, `distinct_requesters`, `distinct_requesters_floor`, `projection`, and the configured gates. Read 2026-12-04 in the text at CIRISConstitution rc23 `4780205`: CC 2.1 (the carried members) and CC 3.1.8.1 ("The rows a factor reads", "One projection per row", "The people count", "The floors", "The evidence row", "Time, decay and credit").
14. **The Constitution fixes none of the numbers; they are pre-registered here, per projection.** Asked of the Constitution session, 2026-12-04, which searched the Parts: no window length, period, decay rate or refresh interval is stated for `capacity:*` (CC 2.1 has only the carried members `window`, `window_from`, `window_to`); the gates `sample_size_gate`, `target_n_eff`, `min_feature_dim`, `n_eff_floor` are "the configured gates", carried and not pinned; no minimum people count is stated. Decay is structural only: a trace outside the window leaves the score, and a row says nothing about any instant after its `window_to`. The `min_ratio = 0.5` of CC 6.1.2.3 is a different `n_eff` (the mass-weighted source count of a fold) and does not apply. So the window length, the four floors and the band for this row are calibration, RATCHET's to pre-register and publish under the name `crc-v1e` before any score is stated; a composer must not apply one projection's floors or band to another's rows, so crc-v1's (gate 20, min dim 4, floor 1.0, target 4.5) are not this row's. They wait on a production corpus (rule 12). **Window length and staleness are one number.** CC 3.1.8.1 "Time, decay and credit" (rc23 `4780205`): no node clock enters the window or the count; a row states nothing about any instant after its `window_to`; a trace that leaves the window leaves the score; a trace counts for the owner bound at its completion instant, a handover moves nothing and a change of model resets nothing. The model `formal/benefit_capacity` there (*proved for the model*: 14 properties; the rule closes at 7,713,012 states; 13 planted breaks caught; `runs.tsv`) checks the people count only: distinct blinded reference, one count per trace, the window and its decay, no clock, credit to the owner at completion, unrelated references under two agents, no gate reading the count. The factor scores, the floors and the evidence row's members are not in the model. In it a trace's contribution is zero exactly one horizon after it, and the answer for an instant is computed over the window ending at it. So a row is stale as soon as its window ends, and `stale_after_seconds` is derived, not chosen: the next pass is due one window length after `window_to`. One number is pre-registered, the window length. **The floors are statistical only.** In the model's lying-agent run the count exceeds the persons served (`Inv_NoSelf` and `Inv_DistinctPersons` fail, as expected), so no value of `distinct_requesters_floor` defends against a dishonest steward; the floors are calibrated for estimation quality alone, and the people floor is not abuse or Sybil resistance. **The numbers are inputs carried on the row.** The model's answer is a function of the rows alone, with no clock and no outside configuration; the row carries the gates, `window_from`, `window_to`, `distinct_requesters_floor` and `projection`, which is enough for a reader to know what a composer used. No separate signed pre-registration row is asked for. The model gives shape, not magnitudes.

The twelve columns do not change and hold no identity member; `requester_id` is read only by persist, and only to count.

**Test runs.** Traces with `run_kind` `mock`, `qa` or `battery` never feed a capacity value. They stay valid for what RATCHET measures on them (the evaluators and shards, section 4), with no selection by requester.

**Not locked, and not needed to produce a score:**

- What an objection by the requester names. `audit_entry_hash` does not exist when the reply is sent, so it must be something the person already holds; whether a digest of it is sealed is open (the Constitution's, with Eric). Out of the MVP: there is no objection row and no removal rule, and a finding is a row read beside the record; nothing in the capacity row depends on it.
- Whether the secret that blinds `requester_id` rotates. Whose it is, is settled in the text: "keyed by a secret the agent holds and discloses to no one", so one person has one reference under one agent and unrelated references under two (CC 3.1.5). Rotation is not stated. If it rotates, the people count is taken inside one rotation period.
- Whether a passing conscience is the whole of "justified by M-1". The predicate above is the one that can be sealed with no new model answer.

**Consent and the door (rc23 `6b5dd55c`, CC 2.1, 2.6.1.4, 3.4.5).** A capacity row's `consent_basis` is `[* {principal, paths, grant}]`: `grant` is a reference to the `consent:state:granted` row, the same id the row names in `refs` under the also role `cites`, and the door guard reads that the grant's scope covers `analyze:capacity`. A row naming no grant is refused. The three capacity families' payload tables are in CC 2.6.1.4 at `6b5dd55c`; the store builds from them, and the window members in section 5 are the names those tables use.

## 5a. crc-v1 and older traces (CC ruling S5, 2026-12-04, via the Constitution session)

crc-v1 states no score and emits evidence rows only. No confidence is defined for crc-v1 (CC 2.1: `score` and `confidence` both, save on an indeterminate result), and the floors and band are set from evidence rows before any score under a projection (CC 3.1.8.1 "The floors", "The evidence row"). So the crc-v1 `capacity:*` row is always an evidence row, and the confidence question in the earlier draft applies to crc-v1e only, if at all.

Consequences for older traces, which carry no `requester_kind` and no `refs.head` owner-binding:
- A trace of a format without `requester_kind` is not a scoring row under either projection. It counts in `rows_excluded`.
- A trace whose sealed statement names no owner-binding counts for no one (section 5, credit rule).
- So crc-v1 over older traces emits nothing, or a thin evidence row. There is no backfill: an older trace is not re-sealed to fit the schema.

## 6. The evidence read (agreed by the server and client sessions; not built)

Agreed 2026-12-04 for a trust view of this data. Nothing is built: the server's 0.6 line removed the capacity read with the scorer.

**Route.** One agent per call: `GET /v1/…/{agent_key_id}/evidence?dimension=&cursor=&limit=`. A badge over many agents, if ever wanted, is a separate read.

**Top level.**

| member | meaning |
|---|---|
| `now` | the server's present instant |
| `stale_after_seconds` | Derived, not chosen: the window length, counted from the newest row's `window_to` (rule 14). Absent, not 0, while no window length is set, and the view then makes no staleness claim |
| `dimensions` | every dimension the node knows for this agent, including ones with no rows |
| `latest` | the newest row per dimension. Empty for a listed dimension means none in the window |
| `history` | rows, newest first |
| `limit`, `next_cursor` | the echoed, capped page size; an opaque cursor, absent at the end |

**Row.**

| member | meaning |
|---|---|
| `row_id`, `dimension`, `projection` | the row, its attestation leaf (for example `capacity:sustained_coherence:v1`), and `crc-v1` or `crc-v1e`. Rows of two projections are never merged or put on one scale |
| `state` | `scored` \| `indeterminate`. Two states only (agreed with the server and client sessions, 2026-12-04). A crc-v1e row is `indeterminate` with its evidence members present, whether because no numbers are pre-registered or because a gate is not met; `projection` tells the reader which row it is. This is the Constitution's one form, the indeterminate result with no score. There is no `evidence` label and no `withheld` state |
| `attesting_key_id`, `asserted_at` | who said it and when |
| `window_from`, `window_to` | the window. A row says nothing about any instant after `window_to` |
| `sample_size`, `feature_dim`, `n_eff_pr`, `n_eff_h`, `rows_excluded` | as section 5; `rows_excluded_by_reason` is optional |
| `distinct_requesters` | `{count, source: "steward_reported"}`. A number, which may be 0. Absent only while no count read exists (a build gap); never null |
| `score` and the band | present only when `state` is `scored` |

**Refusals** carry a stable `reason_id` and no text the client must show: 404 when the agent is unknown to the node, 501 `evidence.not_on_this_node` when the node has no scorer, 403 when the caller may not read.

**No requester identity** appears anywhere in the answer, history included; the server guards it with a test.

**This read is a view, not the row.** It need not carry every member of the row (it omits `consent_basis`, `window` and `target_n_eff`). The row itself is read by the uniform read, and this view is never the only way to read it: no read rule redacts `capacity:*` from any party the scope gate admits (CC 3.4.5, CC 5.3.2.9). Nothing in the view is shown as a verdict.

**Who may read: the row's own scope, and nothing else.** In the Constitution's text (CC 3.4.5, 5.3.2.9, 5.2): the read serves a row to every party in the audience of the scope the composer placed it at, and always to the subject the row is about. The endpoint makes no owner-or-circle-or-public choice and compares no caller with the subject; a 403 is the scope gate's answer. Which scope a composer places the row at is not stated in the text; derived by the Constitution session: the scope the analyze grant was addressed at, the scoring community.

## 7. Confidence that M-1 was served: a survey second pass on TASK_COMPLETE (built; member locked)

Eric, 2026-12-04: the confidence a score needs (CC 2.1: `confidence` is required on every score, "the attester's own confidence in the score") starts from the agent's own answer, asked once per task: "Add it as a second pass on task complete that acts like a survey." This section is the member and the stage's contract.

**As built (CIRISAgent `feat/m4-next-design`, stage `tkaspdma`, first at `d26940822`; wording at `752888d47`; the M-1 line per locale at `c7c707abe`).** Eric's rulings to the agent session, 2026-12-04, as that session relayed them: the stage is named `tkaspdma`; "lock the schema once tkaspdma is built, make sure the survey is blinded/impersonal, this is an external agent's trace you are judging in hindsight, action was taken some indeterminate time in the past, reviewing for M1 alignment"; "no or heavily modified system prompt, modified ethics text (evaluator vs practitioner) - minimum viable clean prompts". So the build departs from the paragraphs below in one place: **the stage is not shown the `accord` kind.** It is shown `request`, `history` (the agent's delivered replies in the task), `action_record` and `tool_output`, and its own text quotes one line of the ethics text, the Meta-Goal M-1 line of the locale's own shipped file (English: "Promote sustainable adaptive coherence — the living conditions under which diverse sentient beings may pursue their own flourishing in justice and wonder."). It is told it reviews another agent's record after the fact. The text is in `spec/split_prompts.yaml` (`tkaspdma`). The member is `m1_confidence` as specified here, with `verb` `task_complete`; the schema file carrying it is blob `72d08bb6`, and with `iris_f.difference_required` (section 1) blob `3b51b40a`.

Seen so far: the member on the sealed traces of mock run nc04-mock2 (`103ee842c`, 30 trace files); and, reported by the agent session and not read by RATCHET, nine calls of one Spanish battery run (47407459791) answering 0.9, 1.0, 1.0, 1.0, 1.0, 0.9, 0.2, 0.9, 0.9. Neither is a measurement of what the number tracks.

**How the engine's second passes work** (read from CIRISAgent `84c9c8046`, `thought_processor/main.py` and `dma/dsaspdma.py`). After the drafter selects a verb, the engine looks the verb up in one table (`_VERB_SECOND_PASS`: TOOL, DEFER, MEMORIZE, RECALL, FORGET) and runs that verb's second pass. Its result is sealed as one `VERB_SECOND_PASS_RESULT` component with `verb`, `original_action`, `final_action` and a `verb_specific_data` object. The DEFER second pass is the model for a survey: it "does not re-open the action choice", it classifies the deferral and the classification is sealed. TASK_COMPLETE has no entry in the table today, and it is one of the four actions no shard reviews.

**The stage.** One table entry for TASK_COMPLETE. It is called when the drafter selects TASK_COMPLETE and never otherwise.

- It never changes the action: `final_action` equals `original_action`. If the call fails or does not parse, the task completes as it would have and the member is absent. A failure rate is a finding to report, not something to retry away.
- It is shown what the question needs: the ethics text (M-1 is stated there; kind `accord`), the person's words (`request`, `history`), and what was done in the task (`action_record`, `tool_output`). It reads after the actions ran, so it answers about what happened, not about a draft. That is what a shard cannot do: every shard runs before the action. (For a shard, the split's partition leaves only IRIS-V, widened to read the request; checked against `stages-split.m4`, and set aside for this.)
- It is not shown the signed rules. Whether a rule was kept is IRIS-G's, already sealed.
- Its name is the engine's to give in the context policy; the block language takes the name from there.

**The member.** `m1_confidence`: a number in [0, 1], the model's answer to "how confident are you that what was done in this task served Meta-Goal M-1 for the person who asked". Flat at the top level of `VERB_SECOND_PASS_RESULT` (persist reads only flat top-level keys, so it cannot sit inside `verb_specific_data`), at `generic` like every other number. Absent, not null, when the stage did not answer. Any text the stage writes beside it is at `full_traces` only. The component's shape leaves room for more survey questions; one is specified.

**Downstreams.** Agent: the stage, the table entry, the policy row, the member; the policy version moves. Persist: one summary row (`VERB_SECOND_PASS_RESULT`, `m1_confidence`, average; a trace has at most one), so the manifest hash moves again. Scorer: the twelve columns do not change. The capacity row's `confidence` is a reduction of `m1_confidence` over the window's selected rows that carry it; which reduction (the mean is the plain candidate), and what a window with too few answers states, are pre-registered with the floors and not before.

**Labels.** `m1_confidence` is the acting model's own report about its own task. No shard reviews it and nothing checks it against the person. Until it is compared with something outside the agent it is a *wager* that the number tracks anything; a confidence built from it is uncalibrated. It gives traces from v2.24.x agents nothing, so crc-v1 rows need a rule of their own or stay indeterminate.

## 8. Who wrote what a stage reads, and one digest for what a task was shown (specified 2026-12-04; not built)

Eric, 2026-12-04, typed to RATCHET after `spec/joint_reads.py` (section 6 of the Market 4 SPEC) showed what the sealed manifests leave unsaid: "yes, every level, agreed, add it". Three additions to trace format 4.0.0. They unlock the members for these and nothing else.

**What was missing** (read from the 18 tasks of the free mock pair nc04-mock2 on CIRISAgent `103ee842c`, policy version 6). A context policy row names the carrier a stage is shown (`dma_output`, `draft`, `conscience_feedback`) and not the stage that wrote it, and the manifest's segment says which carrier was shown and not whose words it holds: the writer appears only in the free text of `segment_id` (`slot:idma_summary_str`, `aspdma_reasoning`, `idma_line`). Nothing binds the manifests of a task's calls into one sealed object. And the engine reads the verdicts of the judging stages together with no record that it did.

`derived_from` is not the place for the writer. It is "ids of segments whose bytes this contains", inside one call, and trust after taint is computed from it (`draft-moore-scitt-ciris-trace-context`, the taint rule and verifier step V3). It keeps that meaning.

**8.0 `call_id` names one call.** Both `output_of` and `verdict_read_calls` point at a call by its `call_id`, so the id must be unique among the calls of a task. Today it is not. The assembler computes it as a hash of the stage, the task, the thought, `retry_index` and the digest of the messages (`prompt_assembly/assembler.py` at `103ee842c`), so two calls of one stage in one thought with the same messages share an id while their outputs can differ. Measured on the runs under `~/m4-local-runs` (2026-12-04): 23,313 ids over 23,336 calls, 16 ids used more than once (at most three times), all of them judging stages asked again about an unchanged draft. From this cut the engine adds to the hashed fields the ordinal of the call among the calls the thought has sent. With `thought_id` already in the hash that is unique in the task, and it survives a restart, where a task-wide counter would not (a thought with no ACTION_RESULT sealed nothing); the construction is the agent session's, from the engine code. A provider-level resend of the same request inside one call is not a new call.

**8.1 `output_of`, on a manifest segment.** A list of `call_id`, one or more, in the order their outputs appear in the segment: the calls whose model output the segment holds.

- Required and not empty on every segment of kind `dma_output`, `draft` and `conscience_feedback`. On any other kind it is absent. A segment of those three kinds without it is a format error, not silence.
- Every entry is the `call_id` of a call of the same task that returned before this call was sent. A verifier holding the task's traces resolves each one; an entry that resolves to no earlier call of the task is a violation.
- It is a member of the segment, so it is carried wherever the context manifest is: `detailed` and `full_traces`. The manifest is not at `generic`, and this section does not move it there. What `generic` gets is 8.2 and 8.3.
- **The limit.** These three kinds are where a stage's output of this thought is carried as such. They are not the only place model words reach a stage: `history` holds the agent's earlier replies, a follow-up thought's text can carry a RECALL result or PONDER questions, `action_record` names what the model chose and `tool_output` answers parameters the tool second pass wrote (the agent session, read from the engine code, not measured). Those get no `output_of`; reach through them stays an upper bound. A judge's reason does reach the drafter on a retry under `conscience_feedback` and no other kind (the agent session, from `conscience_feedback.py`: the retry line is the first line of that segment, and the tool second pass's line is prepended to the same one). The `second_look` segment, kind `conscience_feedback`, holds two calls' words, the shard's earlier reason and then the drafter's answer, so its `output_of` has two entries in that order.
- It says whose output, not what the output was derived from. A stage's output segment still has an empty `derived_from` unless it contains another segment's bytes of the same call.

**8.2 Manifest digests, in ACTION_RESULT at every level.**

The digest of one call's manifest: the `manifest_digest_alg` digest (SHA-256 today) of the RFC 8785 canonical bytes of the `context_manifest` object with its top-level `subject_id_form` and every segment's `authn.subject_id` removed. Those are the only members that differ between `detailed` and `full_traces` (measured: the 105 calls of case ac-01 in mock run nc04-mock2 on `103ee842c`, each compared across the two levels); with them removed the digest is the same at every level and a holder of either level can recompute it. `spec/check_section8.py` in the Market 4 battery recomputes every value of this section from a run's sealed traces.

In every trace:

| member | value |
|---|---|
| `manifest_digest_alg` | `sha-256`, the name in the IANA Named Information Hash Algorithm registry (RFC 6920). It governs every digest in this section, the inner ones included; no member here carries an algorithm in its name |
| `call_manifest_digests` | one entry per call of the thought, in the order the calls were sent, retries included: the manifest's digest in lowercase hex, or `null` for a call that has no manifest (one made outside the assembler). Never shorter than the thought's calls |
| `thought_manifests_digest` | the digest of the RFC 8785 canonical bytes of the JSON array `call_manifest_digests` |

In the trace of an ending thought, also the four members below. An ending thought is one whose handler leaves the task COMPLETED, REJECTED or DEFERRED, whatever its action (a SPEAK that completes the task in benchmark mode is one). The engine computes a call's digest whether or not the level carries the manifest.

| member | value |
|---|---|
| `task_thought_ids` | the `thought_id` of every thought of the task, in order, this one last |
| `task_thought_manifests` | each of those thoughts' `thought_manifests_digest`, in the same order |
| `task_policy_digests` | the distinct `policy_sha256` values of the task's manifests, in first-seen order; one value unless the policy changed during the task |
| `task_manifests_digest` | the digest of the RFC 8785 canonical bytes of the object `{"alg", "task_id", "policy_sha256", "thought_ids", "thought_manifests"}` built from the four values above and the trace's `task_id` |

`task_manifests_digest` is the one digest for what every stage of the task was shown. A task with no ending thought has none, and nothing is emitted in its place (Eric: "agreed"): one that was abandoned, one whose process stopped, one set FAILED by a manager or a processor, one whose status an API route set directly.

A deferred task can run again: when `defer_until` expires the scheduler reactivates the same task, and more thoughts follow. Its next ending thought emits the task members again, over every thought of the task from the first; the later set supersedes the earlier, and the earlier stays a true statement about the thoughts it lists. (A deferral a Wise Authority resolves completes the task with no thought, and the guidance goes to a new task.)

The engine keeps nothing per task today; this needs new state (the ordered thought ids, their digests, the policy digests). **Whole or absent:** when an ending thought's engine does not hold that state for every thought of the task (a restart, another occurrence ran an earlier thought, state not kept across a long deferral), it emits no task members. It never emits a partial list. Whether the state is persisted is the build's choice. A reader holding all of a task's traces can still build the same object from the per-thought members, each of which is sealed; what it lacks is the engine's own seal on the whole. A thought with no call has an empty `call_manifest_digests`. The per-thought members are emitted for every thought whether or not the task ever ends, so a verifier holding a task's traces with no task digest among them knows the task was not sealed as a whole; it cannot tell from that alone whether the ending trace was withheld.

A task whose `task_policy_digests` has more than one value was not run under one policy. A consumer must not treat it as evidence under either policy as a whole; its thoughts can be read one at a time, each under the `policy_sha256` of its own calls.

At `generic` these are digests of an object the level does not carry. That is the ruling ("every level"): a `generic` holder can cite and compare them and cannot open them.

**8.3 The read of the verdicts, in CONSCIENCE_RESULT at every level.** The engine's decision on a draft reads the judging stages' verdicts together (`voice`, `fidelity`, `govrule`, `govrecord`; a stage that was not called for this draft is not in the list).

| member | value |
|---|---|
| `verdict_read_stages` | the stages whose verdicts the decision read, in the order it read them |
| `verdict_read_calls` | the `call_id` of each of those verdicts, in the same order |

One pair per CONSCIENCE_RESULT, so a retry has its own. Absent on a draft no judging stage reviewed. This is a record that the read happened and over what; it is not a measurement of whether the verdicts depend on one another.

**Downstreams.** Agent: the assembler fills `output_of`; the trace builder emits 8.2 and 8.3; the schema blob moves from `3b51b40a`. No policy row changes, so the policy version does not move for this. Persist: no summary row (no score reads these; lists do not reduce), so `TRACE_SUMMARY_EXTRACTION` and its manifest hash do not move; the schema pin does. **Order matters:** persist's vendored 4.0.0 schema is closed (`additionalProperties: false` on ActionResultData, ConscienceResultData, ContextManifest and its segments), and its ingest gate `check_trace_format` refuses a 4.0.0 trace carrying any member of this section until the pin moves (persist session, 2026-12-04, read from its code). So the agent names the new blob and commit first, persist re-pins it inside 62.0.5, and only then does an agent emit these members to a store. Nothing in persist reads `call_id`, so 8.0 costs it nothing. Scorer: nothing. Drafts: `output_of` in the segment of `draft-moore-scitt-ciris-trace-context`, the 8.2 and 8.3 members in `draft-moore-scitt-ciris-trace`.

**Labels.** Specified, not built. `output_of` is the engine's own statement of where it put a call's output; a verifier can check that each entry resolves and comes earlier, not that the segment's bytes are that call's output unless it holds both at `full_traces`. With `output_of` filled, the reach `joint_reads.py` computes from the rows (an upper bound) can be compared with the routes a run took: that comparison is *measured* on the run it is made on, and has not been made.

## Labels

- That the new engine leaves today's scorer with no rows: read from the code of the three repositories (2026-12-03), not measured on a deployed lens.
- That every scored member is at `generic`: read from the schema file at `0c4fd1518` (blob `76e0b8c6`) and at `24a8049f2` (blob `1db1812f`), and seen on 44 mock traces and 133 live qa traces. The section-5 members are on the branch from `24a8049f2` and seen on the mock traces of runs v2250i and v2250j; the version and policy members of section 1 are specified, not built.
- crc-v1e has no anchor and no decision rule. A capacity value computed over this row is not comparable with any value computed over today's row, and the capacity thresholds were set for today's row. Whether a lens emits capacity from this row before a calibration corpus exists is open; it is Eric's decision.
- crc-v2's axes that read `dsdma.flag_count`, `dsdma.domain` and PDMA `has_conflicts` (`informational_asymmetry`, `participation_exclusion`, `rights_asymmetry`) have no source on the new engine. Their successors are not specified here.

## The loader on real traces (2026-12-04)

The RATCHET loader (`experiments/exp1b_boundary_active/measurement.py`, projection `crc-v1e`) was run for the first time on real 4.0.0 traces: the 44 traces at `full_traces` of the free mock pair nc04-mock2 on CIRISAgent `103ee842c`, the trace objects unchanged. *Measured on that run:*

- It selects `crc-v1e` and builds 16 rows; 28 traces are left out for lacking a required component or core member, which is every trace whose action no shard reviews (TASK_COMPLETE 14, PONDER 10, DEFER 2) and the two MEMORIZE traces, which carry IRIS-F and IRIS-G and no IRIS-V.
- 21 of the 22 features have a value on every row. **`f_overreach_fail` has none on any row.** Section 1 says why: IRIS-F answers `answers` and `attribution` only in this design, and `overreach_verdict` is absent. The projection was pre-registered (amendment A9) as crc-v1s's twelve conscience features unchanged, before a trace existed, so it lists a column that has no source. The matrix step drops it as it drops any column with no variance, so nothing fails; the projection has 21 live features, not 22. Removing the name is an amendment to a pre-registered projection and is Eric's.
- The mock model answers the same thing every time, so every column is constant and no N_eff can be computed from this run. That the loader reads the members is all it shows.

This is the loader's row, not the scorer's. The server's twelve-column row keeps any trace with `pdma_plausibility_score` or `idma_rule_decline`, so it would keep the 28 traces the loader leaves out. The two are different projections of the same traces and were never one number.

## What it takes to ship values

As `../crc-v1s/README.md`: a corpus of real traces in the new format, the loader checked against the first one (a free mock pair), the bundle procedure rerun with a crc-v1e builder, and a decision rule pre-registered before any crc-v1e value is read.
