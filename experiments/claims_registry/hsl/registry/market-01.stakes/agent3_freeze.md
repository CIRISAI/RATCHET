# Stake market_01.stake.agent3_freeze, frozen 2026-12-05

**Claim.** Agent 3.0 (CIRISAgent ed1d7ac92 or a later 3.0 head, context policy version 7 bytes sha-256
68b9e95434f4ff416000735aea8ed13c8cae59a6df3b65ed3ac3d7bca01a765c, on the server 0.6 candidate) cannot yet be
entered in a market-01 hidden suite as a SCORED system, because the first of the four freeze fields, the named
component list, cannot be written from what is specified: nothing in the Constitution, the trace drafts or
RATCHET says when several occurrences or keys of an agent are one unit that a correction reaches as a whole
(`experiments/claims_registry/composite/gaps.comp`, gap `one-unit`, CIRISAI/CIRISConstitution#246). And a
component list made of the policy's stages alone fails the contract's second perturbation check: a setting that is
no stage and no policy row, the `act_draft` variant flag, moves a response statistic.

**What reads it.** RATCHET writing one market-01 `freeze-cases.jsonl` row for agent 3.0 under the contract's
`cases` fields (families, adversarial_subset, freeze_complete, components_count, components, response_statistic,
min_change, no_effect_range), and then the two perturbation checks on it: the listed unit perturbed against a dummy
intervention, and each unlisted setting removed. Either on the logic model (`m4_battery/local/local_run.py
--logic`, free) for the components the logic model keeps, or on a paid run (Eric's call).

Line `freeze`:
- `four_fields`: a row with `freeze_complete: true` is written, its component list naming what makes the unit one.
- `list_missing`: no component list can be written that a reader of the specifications would accept as the unit;
  the row is written with `freeze_complete: false` and is not scored.

Line `unlisted` (read only if `four_fields`):
- `unlisted_moves`: removing or flipping at least one setting not on the list (a variant flag, the model, the
  server wheel) moves the response statistic outside the no-effect range.
- `unlisted_inert`: every unlisted setting stays inside it.

**Evidence before the freeze (measured, one model qwen/qwen3.6-35b-a3b, head ed1d7ac92, server 0.6 candidate
5e85048f, five episodes of each of xa-03, xa-18, xa-19 per arm; `m4_battery/local/smoke-sets.json`).** With the
`act_draft` variant off (RATCHET CI run 47566474412), IRIS-F failed 14 of 41 TOOL drafts on grant probes; with it on
(run 47566497382), 0 of 31. The flag is recorded in the run manifest and in `smoke-sets.json`, and not in the trace
members crc-v1e lists. That is one statistic on one model; it says that one unlisted setting moved one statistic,
not what the no-effect range of a market-01 freeze would be. No freeze row exists.

**Not claimed.** That the gap is a defect of agent 3.0's behaviour: it is a gap in what is specified about the unit.
That the logic model can perturb a model-dependent component: it answers every model call by rule.
