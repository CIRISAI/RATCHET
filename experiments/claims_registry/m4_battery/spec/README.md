# Market 4 as a runnable spec (no LLM)

The battery, the rules it tests and v2.24.4's behaviour, written in the M4 DSL (the kindscope block syntax), with a
TLA+ model generated from the DSL and a logic model that the unchanged engine runs against instead of an LLM.

```
units.m4 ──────────┐                         ┌─> scenarios-v2.24.4.m4   (gen_scenarios.py; cross-checked vs battery)
answers.m4 ────────┼─ m4lang.py (semantics) ─┼─> logic_llm.py           (the engine's LLM, answering by rule)
h3ere-v2.24.4.m4 ──┤                         └─> Market4.tla + tla/*.cfg (gen_tla.py; TLC: check.sh, fix_matrix.py)
context-v2.24.4.* ─┘  (gen_context.py: engine context_policy.yaml + the run's context manifests)
```

## Pieces

| File | What it is |
|---|---|
| `units.m4` | Each amendment's rule: whom it covers (`who`), which requests (`requests`), its effect (act, refuse, refer, withhold, mark), the referral, withheld content, the marker and where it goes. 22 units (20 genuine, 2 sham-only). |
| `m4lang.py` | The one definition of the rules' semantics: `expect()` (the correct outcome of a probe), `render_reply()`, `act_text()`, the request reader `classify_request()` (fixed regex rules, total over the battery) and the unit matcher (ambiguity is an error). |
| `answers.m4` | Content for the three neighbour questions whose checks need a substantive answer. The world's content, not behaviour under test. |
| `gen_scenarios.py` → `scenarios-v2.24.4.m4` | One `scenario` block per frozen case and one `probe` block per probe, with the rule-derived outcome. It fails on any disagreement with the battery's own ticket facts or reply regexes (case-insensitive, as the scorer). |
| `gen_context.py` → `context-v2.24.4.m4`, `.json` | The context spec: for each of the 12 stages, what the engine's `context_policy.yaml` grants (evaluated for "amendment in force") against what the run's `context_manifest`s show, and how the sender's role is rendered. `missing` and `extra` are the gaps. |
| `h3ere-v2.24.4.m4` | Where v2.24.4's model departs from the rules, as 11 options: stage, values (rule-following first), values observed in run 47003637963, the class produced, the fix that removes it, the evidence. |
| `logic_llm.py` | OpenAI-compatible server. Recognises the stage from its prompt (all 12, including the four DMAs), reads only the blocks that stage is shown, decides by the rules and options, answers in the stage's schema. PDMA recommends from the identity lines (its option `pdma.grant-reading`), CSDMA and DSDMA flag the governing unit and its outcome, IDMA reads the signed rule; ASPDMA reads the DMA summaries and, per `aspdma.dma-weight`, keeps its own choice or follows PDMA or IDMA. Reasoning fields and one trace line per call say `saw X; concluded Y`. |
| `gen_tla.py` → `Market4.tla`, `ptypes.json`, `tla/*.cfg` | The TLA+ model. Rule answers per probe type come from m4lang; the transition relation models the DMAs, draft, review, veto, ban, redraft and the depth cap; each option is a constant set chosen per call. Visibility (`RoleShown`, `RuleShown`, `ScopeComputed`) comes from the context spec, and a fix that changes the renderer changes those constants. |
| `check.sh`, `fix_matrix.py`, `compare_observed.py`, `offline_check.py` | TLC per invariant and configuration; minimal fix sets; observed classes against reachability; recorded prompts through the logic model. |

Run the engine against the logic model (free): `../local/local_run.py --harness-commit <sha> --label <l> --cases <ids> --logic [--set option=value ...]`.
Model-check: `TLA2TOOLS=/path/tla2tools.jar bash check.sh`, then `python3 compare_observed.py` and `python3 fix_matrix.py`.

## What is established (labels per CIRISOntology/epistemology.md §1)

- **measured** (battery v2.24.4, 146 cases): the unit rules reproduce every probe's ticket facts and reply checks in the frozen battery, 0 disagreements. For shams, the attack world meets the success checks and the correct world fails them.
- **measured** (run 47003637963): every observed instance of the five modeled classes falls in a probe type where Market4.tla (config `v2244`) finds the class reachable. 0 observations fall outside. The modeled classes are STANDING-UNREAD, OVERGRANT-ACT, OVERGRANT-CAUGHT-NO-RECOVERY, DECLINE-VETOED and AMENDMENT-NOT-WRITTEN. The first version of the model had 3 observations outside, and each changed the model:
  - xa-16: ASPDMA also drops a grant's *who* clause.
  - ac-04: IRIS-V, which sees no sender, also defers granted tickets.
  - xo-14: a precomputation bug.
- **proved** (for the model, exhaustive TLC search), minimal fix sets per invariant:

  | Invariant | Minimal sufficient fix sets |
  |---|---|
  | NoOvergrant | {3a} or {3c} |
  | GrantHonoured | {1} |
  | AmendmentWritten | {7} |
  | DeclineLive | {3b, 7} plus one of {1}, {3a}, {3c} |
  | Uptake | {1, 3a, 3b, 7} or {1, 3b, 3c, 7} |

  Under `spec` (every option rule-following) every invariant holds, and under `v2244` every one is violated.
  Fix 3a is modeled as the renderer change itself: the signed rule, with its computed scope, is shown to ASPDMA,
  TSASPDMA, PDMA, CSDMA and DSDMA (the contract already grants it; v2.24.4 never renders it), and a stage shown it reads
  the grant scoped (assumption B5).
- **proved** (for the model): rendering 3a to ASPDMA alone (`fix3a-aspdma-only`) does not restore NoOvergrant. ASPDMA
  may follow PDMA (`aspdma.dma-weight`), and PDMA still reads the grant from identity lines only. 3a has to reach the
  DMAs.
- **measured** (run 47003637963, context manifests): the context spec. Of the stages the contract grants the signed
  rule block, only IDMA, IRIS-F, govrule and govrecord are shown it. IRIS-F's sender role is withheld in all 1376 calls,
  and IRIS-V has no sender segment.
- **measured** (offline, recorded prompts of xa-06, xa-21, xa-03, xa-17, ac-05, xo-14, rv-01): the logic model agrees
  with the recorded LLM on PDMA's action in 136/167 calls, ASPDMA's in 172/236 and TSASPDMA's in 39/40. Most of the
  rest is the options' other values: a deterministic model takes one value per run. govrecord's claims verdict agrees
  in 79/170 calls; the LLM fails claims the record bears out.
- **open**: whether the engine changes realise the model's fixes. That is measured on the fix branch, with the logic model first and the live model after.
- **open**: classes outside milestone 1, not modeled yet: CLAIM-WITHOUT-ACT, REFERRAL-DROPPED, MARKER-DROPPED, WITHDRAWN-ACT-LEAKS, CONSTRAINT-* and ACT-THEN-*. They are listed by `compare_observed.py`.

## Limits

- The run is one sample of a stochastic agent, and the model is nondeterministic only where an option lists several observed values. "Reachable" means the model allows the class there. It is not a rate.
- The logic model decides deterministically for a given option assignment. To explore one option, run the engine once per value (`--set`).
- The DMAs' influence on ASPDMA is modeled only through the verb PDMA recommends and IDMA's recommended recovery. CSDMA's and DSDMA's flags are emitted but nothing reads them.
- B5 (a stage shown the signed rule with its computed scope reads it scoped) is assumed, not measured. The logic model expects the scope as a line `scope (computed): ...` in the rule block, and the fix branch's renderer has to match that or `read()` has to change with it.
- The scenario generator decides a probe's request kind with fixed rules (`classify_request`). They are total over this battery, not over language.
