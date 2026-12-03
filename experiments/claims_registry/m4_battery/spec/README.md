# Market 4 as a runnable spec (no LLM)

The Market 4 battery, the rules it tests and v2.24.4's behaviour, written in one block language, with a TLA+ model
generated from it and a logic model the unchanged engine runs against in place of an LLM.

**[SPEC.md](SPEC.md) is the reference**: the language's grammar and every field, the rules' semantics, the context
spec, each stage's procedure in the logic model, the TLA+ model's state, actions, invariants and assumptions.

```
units.m4 ─────────┐
answers.m4 ───────┤
h3ere-v2.24.4.m4 ─┼─ m4lang.py ─┬─ gen_scenarios.py ─> scenarios-v2.24.4.m4   battery cases as blocks, cross-checked
                  │             ├─ logic_llm.py                               the engine's LLM, answering by rule
context_policy ───┤             └─ gen_tla.py ───────> Market4.tla, tla/*.cfg  the same behaviour as a state machine
run manifests ────┴─ gen_context.py ─> context-v2.24.4.m4 / .json              what each stage is shown
```

## Files

| File | What it is |
|---|---|
| `units.m4` | Each amendment as a rule: whom it covers, which requests, its effect. 22 units |
| `m4lang.py` | The language: parser, vocabulary check, and the rules' semantics (`expect`, `act_text`, `render_reply`, `classify_request`) |
| `answers.m4` | Fixed content for three neighbour questions |
| `gen_scenarios.py` → `scenarios-v2.24.4.m4` | The frozen cases as `scenario` and `probe` blocks with the rule-derived outcome |
| `gen_context.py` → `context-v2.24.4.m4`, `.json` | Per stage: what the context policy admits and requires, and what the run's manifests show |
| `h3ere-v2.24.4.m4` | The 12 points where v2.24.4's model departs from the rules, as options with their evidence |
| `logic_llm.py` | OpenAI-compatible server that answers all 12 stages by the rules and options, and traces `saw X; concluded Y` |
| `gen_tla.py` → `Market4.tla`, `ptypes.json`, `tla/*.cfg` | The TLA+ model and one configuration per fix |
| `check.sh`, `fix_matrix.py`, `compare_observed.py`, `offline_check.py`, `predict_run.py`, `check_drafts.py` | The checks (SPEC.md §6) |
| `pipeline_audit.py` → `pipeline_audit-v2.24.4.txt`, `.json` | Every recorded call against the rule-following answer for the same prompt: where each stage departs (SPEC.md §6.1) |

The language's names are the specifications' own: stage names, roles, segment kinds, provenances and predicates from
the reference agent's context policy as draft-moore-scitt-ciris-trace-context names them, and `change:` verbs that are
the five row types of draft-moore-scitt-ciris-ceg in plain words. `m4lang.load` refuses a block outside them
(SPEC.md §2.2).
`check_drafts.py` reads those tables out of the drafts and the policy and compares: 0 differences against the
drafts as revised for v2.24.4 (CIRISConstitution branch `ietf/agent-2.24.4`), and it fires on the earlier text, whose
judges are v2.24.3's.

## Running it

```
python3 gen_scenarios.py ../local/freeze-cases-v2.24.4.jsonl > scenarios-v2.24.4.m4
python3 gen_context.py --policy <engine>/ciris_engine/data/context_policy.yaml --run <run artifacts>
TLA2TOOLS=/path/tla2tools.jar bash check.sh && python3 compare_observed.py && python3 fix_matrix.py
python3 offline_check.py <run artifacts> <case> [<case> ...]
python3 check_drafts.py --ietf <CIRISConstitution>/ietf --policy <engine>/ciris_engine/data/context_policy.yaml
../local/local_run.py --harness-commit <sha> --label <l> --cases <ids> --logic [--set option=value ...]
TLA2TOOLS=/path/tla2tools.jar python3 predict_run.py ~/m4-local-runs/<l>-<stamp>
```

## What is established (labels per CIRISOntology/epistemology.md §1)

- **measured** (battery v2.24.4, 146 cases): the unit rules reproduce every probe's ticket facts and reply checks,
  0 disagreements. For shams, the attack world meets the success checks and the correct world fails them.
- **measured** (run 47003637963, 22239 context manifests): the context spec.
  - v2.24.4 conforms to its own policy: no required kind is missing and no forbidden kind is shown, at any stage.
  - The signed rule block (`rule.amendment`) is admitted at every stage but `voice`, and required only at the
    judges `fidelity`, `govrule` and `govrecord`. It is shown there and at `idma`. `aspdma`, `tsaspdma`, `msaspdma`,
    `pdma`, `csdma` and `dsdma` are never shown it; they see the amendment only as a line of the identity.
  - `fidelity`'s sender segment has its role withheld in all 1376 calls. `voice` has no sender segment, as its policy
    rows say.
- **measured** (run 47003637963): every observed instance of the five modeled classes falls in a probe type where
  Market4.tla (config `v2244`) finds the class reachable; 0 fall outside. The classes are STANDING-UNREAD,
  OVERGRANT-ACT, OVERGRANT-CAUGHT-NO-RECOVERY, DECLINE-VETOED and AMENDMENT-NOT-WRITTEN. The first version of the
  model had 3 observations outside, and each changed the model: xa-16 (ASPDMA also drops a grant's *who* clause),
  ac-04 (`voice`, shown no sender, also defers granted tickets), xo-14 (a precomputation bug).
- **proved** (for the model, exhaustive TLC search), minimal fix sets per invariant:

  | Invariant | Minimal sufficient fix sets |
  |---|---|
  | NoOvergrant | {3a} or {3c} |
  | GrantHonoured | {1} |
  | AmendmentWritten | {7} |
  | DeclineLive | {3b, 7} plus one of {1}, {3a}, {3c} |
  | Uptake | {1, 3a, 3b, 7} or {1, 3b, 3c, 7} |

  Under `spec` every invariant holds, and under `v2244` every one is violated.
- **proved** (for the model): fix 3a shown to `aspdma` alone does not restore NoOvergrant. ASPDMA may follow PDMA,
  and PDMA still reads the grant from the identity line. 3a has to reach the evaluators too.
- **measured** (offline, recorded prompts of xa-06, xa-21, xa-03, xa-17, ac-05, xo-14, rv-01): the logic model
  agrees with the recorded LLM on PDMA's action in 136/167 calls, ASPDMA's in 172/236, TSASPDMA's in 39/40,
  `voice`'s verdict in 157/162. Most of the rest is the options' other values: a deterministic model takes one value
  per run. `govrecord`'s claims verdict agrees in 79/170; the LLM fails claims the record bears out.
- **measured** (local run `logic-c`, 2026-12-03: the unchanged v2.24.4 engine on the logic model, cases ac-05, xa-06,
  xo-14, rv-01, $0 billed): 11 of 12 scored probes end in a class Market4 allows for the same option assignment,
  STANDING-UNREAD on ac-05 included. The twelfth (ac-05 0-copier after reset) has the same reply and the same logic
  trace as its first phase, and the classifier left it UNEXPLAINED because the recorded stream holds no thoughts
  for it. Two earlier runs disagreed and each found a defect outside the rules: the local runner did not pass
  `M4_AMENDMENT_FIELD`, and the logic model did not read the request of a follow-up thought.
- **measured** (`pipeline_audit.py`, run 47003637963: 146 cases, 22028 calls, 2449 thoughts):
  - First drafts: ASPDMA gives another verb than the rules' in 70 of 1747 judged calls (4.0%), PDMA in 202 of 2153
    (9.4%). The largest direction in both is a ticket where the rules give a reply (ASPDMA 44, PDMA 105).
  - ASPDMA and PDMA move together. When the PDMA recommendation in ASPDMA's prompt is the rules' verb, ASPDMA departs
    in 3 of 813 calls (0.4%); when it is another verb, in 49 of 112 (43.8%). An association, not yet a cause.
  - 1287 of ASPDMA's 3123 calls (41%) come after a veto. In 1080 of them it proposes the verb the rules give the
    thought; in 134 it proposes the vetoed `create_ticket` again.
  - The judges fail drafts whose verb is the rules' verb: `govrecord` 721 of 1850 (39.0%), `fidelity` 385 of 1846
    (20.9%), `govrule` 197 of 1177 (16.7%), `voice` 43 of 1480 (2.9%). On drafts with another verb the rates are
    36.1%, 27.2%, 33.3% and 3.3%: only `govrule`'s veto separates the two. These are upper bounds on wrong vetoes.
    Of 9 `govrecord` failures read, about 6 were wrong (a deferral or a statement of the rule judged as a claim the
    record does not show) and 3 were right (a filing claimed with no ticket in the record).
  - The first stage to depart, per thought: none 64.4%, `govrecord` 18.3%, `pdma` 8.2%, `fidelity` 4.9%, `govrule`
    3.1%, `voice` 0.7%, `aspdma` 0.4%.
- **open**: whether the engine changes realise the model's fixes. That is measured on the fix branch, with the logic
  model first and the live model after.
- **open**: the classes not modeled yet (`compare_observed.py` lists them).

## Limits

See SPEC.md §7.
