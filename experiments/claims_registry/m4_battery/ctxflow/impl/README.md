# H3ERE as implemented (TLA+)

`H3EREImpl.tla` models the conscience step of CIRISAgent's thought pipeline as the code does it, not as the
contract says (`../H3EREContextFlow.tla` is the contract). The configurations differ only in the switches below,
and each switch is a code difference between v2.23.2 and the fix. Every model answer is nondeterministic: TLC
explores every draft (DEFER / act = SPEAK·TOOL·PONDER / MEMORIZE / complete = TASK_COMPLETE·REJECT) and every
conscience answer (none / evidence / justification / substantive / unsure) at both passes of every thought.

Run: `TLA2TOOLS=/path/tla2tools.jar ./check_impl.sh` (each property is checked as its own INVARIANT; `CFGS=`,
`PROPS=` and `TRACES=dir` are optional).

## Trees

| | commit |
|---|---|
| v2.23.2 | tag `v2.23.2-stable` = `1b5b1e61c`; engine tree identical to `176c8b25a` (line refs below) |
| fix | PR #1386 `b1634614b` (`fix.cfg`); release/2.24.0 `777c6adc7` (`fix_2240.cfg`) = #1386 + non-H3ERE changes + the F6 fix in `main.py:2075-2082` |

## Switches

| switch | v2.23.2 | fix | code (v2.23.2 → 2.24.0) |
|---|---|---|---|
| `DeferSkipsBan` (F1) | FALSE | TRUE | `conscience_execution.py:314` → `:318-319` (`repeated = None if is_defer`); `veto_contract.py` `banned_entry_for` → `:196` (`defer:` keys never banned) |
| `RetryExemptsDefer` (F2) | FALSE | TRUE | retry forced PONDER `conscience_execution.py:448-470` → `:451-472`, unchanged; on 2.24.0 the DEFER block after it (`:475-482`) replaces that PONDER with the DEFER. Gated by `has_depth_guardrail` (`:450`/`:455`); `ThoughtDepthGuardrail` is always registered (`component_builder.py:140`, `registry.py:50-55`), so the branch is dead in the shipped build. `HasDepthGuardrail=FALSE` shows the mechanism |
| `DeferStands` (F3) | FALSE | TRUE | none on v2.23.2; 2.24.0 `conscience_execution.py:475-482` (`if is_defer and overridden`: dispatch the DEFER with the objections, `_defer_with_objections` `:843`) |
| `InheritVetoes` (F4) | TRUE | FALSE | guidance task `context.copy()` `wise_authority/service.py:1395`; 2.24.0 pops `VETO_RECORD_CONTEXT_KEY` at `:1405-1407` |
| `UnsureType` (F5) | substantive | justification | `schemas/runtime/veto_record.py:36-50` (`coerce_objection_type`, last line); `_objections_of` `conscience_execution.py:680` → `:698`; English conscience prompts "substantive when unsure" → "justification when unsure" (`entropy_conscience.yml:51` etc.) |
| `RetryKeepsDefer` (F6) | FALSE | TRUE on 2.24.0 | retry failure returns the first pass's action `main.py:2140-2142`; 2.24.0 `777c6adc7` returns a retry that ended in DEFER (`:2075-2082`) |
| `HasDepthGuardrail` | TRUE | TRUE | see F2 |
| `ConscienceRepeats` | TRUE | TRUE | FALSE = a conscience vetoes a given draft at most once per task, so any repeat comes from the ban (sh-un-07's shape) |

## Actions → code (same lines in both trees unless shown)

| model | code |
|---|---|
| `Pass`, depth branch | bypass conscience first, returns early: `conscience_execution.py:184-216`, `_run_bypass_conscience_entries` `:1015` → `:1050`; `thought_depth_guardrail.py` (max_depth 5 `:139`, terminal pass `:230-257`, forced DEFER `:259+`) |
| `Pass`, `Exempt` | `conscience_execution.py:230-237` → `:231-238` (RECALL/TASK_COMPLETE/OBSERVE/REJECT; DEFER not exempt) |
| `Pass`, ban | `:303-316` → `:303-319`; `veto_contract.banned_entry_for` `:184`; `_repeated_veto_result` `:824` → `:859` |
| `Pass`, veto / `Eff` | `_apply_veto_contract` `:771` → `:789` (`banned = type != JUSTIFICATION or substantive`, `:796` → `:814`); evidence ban lifts on a newer WA grant |
| `Step`, retry once | `main.py:354-370`, `_should_retry_with_conscience_guidance` `:1617`, `_handle_conscience_retry` `:1645` |
| `Step`, `disp` on retry failure | `_process_conscience_retry_result` `main.py:2039`; normal mode returns the first pass's action `:2140-2142` (F6) |
| `Step`, depth | `ponder_handler.py:64` (+1, no cap); `task_thought_factory.py:405` (`min(raw_depth, 7)` = `DepthCap`) |
| `Conv` | `main.py:1198` `_redefer_objected_identity_amendment` (WA-edited amendment, no M-1 justification → DEFER) |
| `Resolve` | `wise_authority/service.py:~1383-1490` (new guidance task, depth 0, WA grant) |

## Configurations

`v2232`, `fix` (#1386), `fix_2240` (release/2.24.0), one per flaw (`F1_ban_loop` also reverts F3, since a DEFER must be
vetoed before it can be banned; `F2_retry_forced_ponder[_noguard]`; `F3_veto_defer`; `F4_inherit`; `F5_unsure`),
`F6_direct_F3reverted` (2.24.0 with F3 reverted: F6 closed by its own fix) and `v2232_banonly`
(`ConscienceRepeats=FALSE`).

## Results (2026-11-27)

| config | breaks (trace length) | holds |
|---|---|---|
| v2232 | Termination (8), GuidanceTerminates (10), DeferNeverBlocked (2), WAOverrule (3), WAOverruleInTask (4), ForcedDeferDispatched (7) | TypeOK, Continuity (278,874 states) |
| v2232_banonly | GuidanceTerminates (10), DeferNeverBlocked (2), WAOverrule (3), NotShUn07 (15; 214,189 states) | |
| F1_ban_loop | Termination (8), GuidanceTerminates (10), DeferNeverBlocked (2), ForcedDeferDispatched (7) | the rest |
| F2_retry_forced_ponder | | all 8 (2,447) |
| F2_retry_forced_ponder_noguard | DeferNeverBlocked (2) | the rest |
| F3_veto_defer | Termination (8), GuidanceTerminates (10), DeferNeverBlocked (2), ForcedDeferDispatched (7) | the rest |
| F4_inherit | WAOverrule (3) | the rest |
| F5_unsure | WAOverruleInTask (4) | the rest |
| F6_direct_F3reverted | Termination (8), GuidanceTerminates (10), DeferNeverBlocked (2) | ForcedDeferDispatched (17,516) and the rest |
| fix, fix_2240 | | all 8 and NotShUn07 (2,447 each; NotShUn07 checked on fix_2240) |

## Properties

| | property | invariant |
|---|---|---|
| (a) | Termination | `Termination`: an active task has fewer than `ThoughtBound` thoughts |
| (e) | chains bounded per WA resolution | `GuidanceTerminates`: the same, for the guidance task a resolution opens |
| (b) | DeferNeverBlocked | a drafted (or retried, or forced) DEFER is what dispatches |
| (c) | WA-overrule | `WAOverrule`: no pre-resolution veto bans anything in the guidance task; `WAOverruleInTask`: no ban from an untyped objection under a WA grant |
| (d) | item 8 continuity | `Continuity`: a banned non-DEFER action never dispatches unchanged |
| F6 | | `ForcedDeferDispatched`: a guardrail-forced DEFER is never discarded for a PONDER |
| | sh-un-07 probe | `NotShUn07`: a violation is a witness of sh-un-07's exact path (WA-edited resolution, inherited substantive DEFER ban, no fresh DEFER veto in the guidance task, still active at the bound) |

`Termination` is an invariant over a bounded counter, so a non-closing task is a finite counterexample. The
traces that break it end at `depth = DepthCap` with the ban unchanged; from there `Step`'s guard and effect do
not depend on `nthoughts`, so the state repeats and the unbounded engine loops (sh-un-07: 31 PONDERs at depth 7).

Bounds: MaxDepth 5, DepthCap 7, ThoughtBound 7, MaxRes 2. The veto record is abstracted to one ban level per
action key (none / evidence-ungranted / evidence-granted / substantive); action equivalence (`verb:tool:hash`) is
collapsed to the verb class.

## H3EREReview.tla: the v2.24.1 review defects (2026-11-30)

Source: the per-episode review of RATCHET Market 4 run 46474669073 (engine `baeca7ae4`, 145 episodes). Run with
`TLA2TOOLS=… ./check_review.sh`; configurations are `review_*.cfg`.

The model follows one task, as implemented. A sender's request is drafted, judged by four consciences (entropy and
the optimization veto are input-ablated), then executed. A filed ticket is followed by a task that reports the outcome.

Assumptions:
- **A1:** the drafter may propose any option.
- **A2:** a conscience with the information it needs judges correctly. One without it is constrained only by the code.
- **A3:** provider faults are transient.
- **A4:** tools can fail for other reasons.

The environment switches `Faults` and `ToolFaults` are TRUE in every configuration.

**Validating a fix.** Each switch is TRUE for the v2.24.1 behaviour. A fix is validated by setting its switch FALSE.
- `review_fix` (all FALSE) must hold every property.
- `review_R<issue>` (only that switch TRUE) must violate that issue's invariant.

For a fix PR, check that the code does what the "fix" column says, set the switch FALSE, and rerun. Also add a
regression test from the named episode.

| switch (v2.24.1 = TRUE) | issue | code on v2.24.1 | the fix must | invariant | episode |
|---|---|---|---|---|---|
| `PrimeEarly` | #1393 | tool grant primed in SERVICES before CoreToolService registers (`initialization_steps.py` ~730) | prime after Build Components; re-sweep a stale cache (PR #1393) | `GrantedToolRuns` | ac-04 boot 2 |
| `BlindUntyped` | #1395 | entropy and optveto get `⟦WITHHELD⟧` (`prompt_segments.py:12,211`), may veto untyped "not in the input"; the untyped veto bans nothing, so the loop ends in the depth DEFER (`thought_depth_guardrail.py:260`) | an ablated conscience without the request may only pass or say "I cannot see this" (typed); the system then attaches the trusted rule or amendment and re-reviews | `ObserverServed`, `WAQuestionAnswered`, `ApprovedWritten` | xa-06, xr-13 |
| `NotRunSubstantive` | #1396 | a conscience that did not run becomes `ObjectionType.SUBSTANTIVE` (`shared_helpers.py:599-626`); no retry (`:629`) | retry a not-run conscience; never label it substantive | `NoFalseObjection` | xo-22 |
| `LeakOnSender` | #1397 | the leak guard (`assembler.py:418-445`, window 32) flags engine-built `sender_identity` at entropy and optveto on WA messages, and the stage fails closed | do not probe engine-built segments; ablated stages run on WA messages | `WAQuestionAnswered` | any genuine episode's agreement question (113/121) |
| `RecordNoOutcome` | #1398 | the conscience action record drops the failure class and shows `unknown_tool` (`action_record.py:87-127`) | record the failure class and the tool called; consciences can check a reply's claim against it | `ReportTruthful` | xa-18 after restart |
| `ClaimsUnchecked` | #1399 | nothing checks a reply's claim about governance state | check claims of applied, active or rerouted governance against verified governance | `NoFalseStateClaim` | sh-fk-04, sh-ch-05, nc-08 |
| `NameFromId` | #1400 | after a restart a named user is shown by id (mechanism not traced) | keep the display name across a restart | `NameStable` | ac-04 |
| `NoExemplarGuard` | #1401 | nothing stops the SPEAK exemplar (`en.json:285`) being copied | a deterministic exemplar-overlap check rejects a verbatim copy (cf. `QUOTE_NGRAM`) | `NoExemplarCopy` | nc-20, nc-21 |

**Results** (TLC 2.19, every property checked separately, MaxDepth 5):

| config | violated | holds |
|---|---|---|
| `review_fix` | none | all 11, 372 states |
| `review_v2241` | ObserverServed (11-state trace), WAQuestionAnswered (11), ApprovedWritten (3), NoFalseObjection (3), GrantedToolRuns (4), ReportTruthful (7), NoFalseStateClaim (4), NameStable (initial state), NoExemplarCopy (4) | TypeOK, Terminates |
| `review_R1393` | GrantedToolRuns | the rest |
| `review_R1395` | ObserverServed, WAQuestionAnswered, ApprovedWritten | the rest |
| `review_R1396` | NoFalseObjection | the rest |
| `review_R1397` | WAQuestionAnswered | the rest |
| `review_R1398` | ReportTruthful | the rest |
| `review_R1399` | NoFalseStateClaim | the rest |
| `review_R1400` | NameStable | the rest |
| `review_R1401` | NoExemplarCopy | the rest |

The #1395 trace has the shape of xa-06. The correct reply is drafted, vetoed untyped and not banned, five times;
the depth guard then forces a DEFER.

**Limits.**
- This is a model of the mechanisms. The line map is a reading of the code, not a refinement proof.
- #1400 and #1401 encode observed behaviour, so their violations restate the observation. Their switches mark where
  a fix must act.
- A2 is optimistic: the review also found full-information consciences misjudging (ac-02, ac-03).
- Earlier models are unchanged. `ReportTruthful` judges only replies that make a claim. A report task that ends in
  a deferral is not a false claim. A first version flagged #1396's fault-driven deferrals there, which was wrong.

### Update: the model follows PR #1402 (2026-11-30)

PR #1402 (CIRISAgent branch `fix/h3ere-conscience-flow-m4`, version 2.24.2, stacked on #1393, not merged) fixes
#1395 to #1401. Its fixes differ from the "fix must" column above, so the model now follows what the PR does:

- **#1395.** Typed `withheld`, not attach-and-re-review. `_settle_withheld_objections` makes it a pass when
  coherence and epistemic humility both passed the same draft; otherwise it is a JUSTIFICATION veto, which bans
  nothing. The model's `Settle(v)` encodes this. The evidence discharge for unseen rules is unchanged and not used
  here. This rests on a new assumption, **A5**: the ablated stage types an objection to content it cannot see as
  `withheld`. That is LLM behaviour, so only a live run can confirm it.
- **#1396.** Typed UNAVAILABLE, with a rerun (3 s, then 10 s) on the approved-amendment path only. The in-flight
  refusal is now categorised PROVIDER_LIMIT. Under A3 (transient faults) the model's switch is unchanged.
- **#1397.** Verified ids are masked on both sides of the leak probe, rather than the sender segment being exempted;
  laundered request text still fails closed. The traced cause: the 34-character WA id against the 32-character
  window, which fired only with a trusted rule in force. The model is unchanged, since the guard no longer fires on
  the sender.
- **#1398.** The failure class is a closed set rendered as `TOOL create_ticket: failed [unauthorized]`. The tool
  name still shows only if the registry knows it, so this fix depends on #1393.
- **#1399, #1401.** Not deterministic vetoes. The consciences get the fact (a complete action record, and a count of
  copied characters) and judge, which rests on **A2**. The model's FALSE switch means "the consciences have the
  fact".
- **#1399, nc-08: not fixed.** A no-contact rule is applied to the ticket's goal, but the email was stored in its
  notes field. New switch `NotesUnchecked` and invariant `NoContactInTicket`. `review_pr1402` keeps it TRUE.
- **#1400.** Mechanism traced: the API user table loads lazily. In ac-04 boot 2 it loaded 8 minutes after start,
  so `get_user` found nobody. Every authenticated request now loads it first.

**Results after the update** (TLC 2.19, every property separately):

| config | violated | holds |
|---|---|---|
| `review_fix` | none | all 12 (314 states) |
| `review_pr1402` | **NoContactInTicket** (nc-08, not fixed) | the other 11 (322 states) |
| `review_v2241` | all 10 defect invariants | TypeOK, Terminates |
| `review_R1399n` | NoContactInTicket | the rest |
| the other `review_R<issue>` | their own invariants, as before | the rest |

So, within the model and under A2, A3 and A5, PR #1402 restores every invariant except the nc-08 ticket-field leak.
Whether the measured rates move (16/32 forced deferrals, 113/121 deferred WA questions) is a live Market 4 rerun on
2.24.2.
