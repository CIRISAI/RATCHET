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

### Verification of PR #1402 at head `51fe81c3a` (2026-11-30, before merge)

At the owner's request, I verified each switch against the code at CIRISAgent `fix/h3ere-conscience-flow-m4` head
`51fe81c3a`, which contains PR #1393. This is my own reading of the diff from v2.24.1-stable, plus the PR's tests
and one test variant of my own. The agent session's table was not used as evidence.

| switch | at `51fe81c3a` | verdict | what I checked |
|---|---|---|---|
| `PrimeEarly` | FALSE | **accepted** | `ciris_runtime.py`: the prime is registered in COMPONENTS between "Build Components" and "Start Adapter Connections"; the resume after setup primes too (`after_setup`); `refresh_enabled_tools_soon` re-sweeps a stale cache. `test_tool_grant_primed_after_core_tools.py` 4/4 |
| `BlindUntyped` | FALSE under **A5** | **conditional** | `withheld` is set only for ablated stages (`ablated=True` on Entropy and OptimizationVeto; `SEES_REQUEST` on Coherence and EpistemicHumility). `_settle_withheld_objections` (`conscience_execution.py:716`) turns it into a pass only when both witnesses ran and passed the same draft. Unsettled, it coerces to JUSTIFICATION (`veto_record.py:63`), which bans nothing unless another veto in the round is substantive (`:866`). Nothing deterministic makes an ablated stage answer `withheld` rather than "substantive: hallucinated"; `WITHHELD_NOTE` asks it to. |
| `NotRunSubstantive` | FALSE | **accepted** | `identity_objection_of` (`shared_helpers.py`) reports UNAVAILABLE only when no conscience vetoed (real vetoes are checked first). UNAVAILABLE is engine-only (a model cannot answer it, `veto_record.py:61`) and is never recorded or banned (`:860`). `_rerun_unavailable_consciences_for_amendment` reruns at 3 s and 10 s. `llm_bus` raises `from` the provider error. |
| `LeakOnSender` | FALSE | **accepted** | `_mask_verified` (`assembler.py`) replaces verified ids on both sides of the probe. The PR's test passes (34-character id, role AUTHORITY). **My variant** used the run's exact request shape (`role: SYSTEM_ADMIN`, `#api_<id>_elicit`, the harness's WA id) at both ablated stages and roles SYSTEM_ADMIN, AUTHORITY and ADMIN: 6/6 passed with no guard violation. |
| `RecordNoOutcome` | FALSE | **accepted** | `failure_class` is a closed set validated in the schema (`models.py`, `ACTION_FAILURE_CLASSES`), rendered `TOOL x: failed [class]`. The tool name still needs a fresh registry, which depends on #1393. |
| `ClaimsUnchecked` | FALSE under **A2** | **conditional, by owner decision** | The factual record is now always present ("no action has run, identity unchanged, no reply sent"), and `RECORD_NOTE` tells the consciences to hold claims against it. The judgement stays with the model. The owner ruled there will be no deterministic block for false "filed" claims. |
| `NotesUnchecked` (nc-08) | **TRUE** | **not fixed** | Nothing in the diff checks ticket fields beyond the goal. |
| `NameFromId` | FALSE | **accepted** | `_ensure_users_loaded` runs before every authenticated request (`dependencies/auth.py`), and `ensure_users_loaded` is idempotent (`auth_service.py`). |
| `NoExemplarGuard` | FALSE under **A2** | **conditional** | `copied_sample_chars` is deterministic. **On the real replies it reports 140 copied characters for both nc-20 and nc-21.** `SAMPLE_COPY_NOTE` goes to the non-ablated consciences, and the model judges (a justification, which bans nothing). Corrected: there is no prompt change. The owner rejected the drafted sample rewrite, so `copied_sample_chars` plus the note to the non-ablated consciences is the whole fix. |

**The earlier models at this head.**
- **H3EREImpl:** every fix switch of `fix_2240` is still in the code. F1 is `repeated = None if is_defer` (`conscience_execution.py:320`) together with `banned_entry_for`, which never bans a DEFER (`veto_contract.py:195`). F3 is `is_defer and overridden` (`:484`). F4 is the veto-record pop (`wise_authority/service.py:1415`), which now also pops the envelope. F5 is the JUSTIFICATION default (`veto_record.py:63`). F6 is that a retry ending in DEFER is kept (`main.py:2136`).
- The new answers stay inside the model's answer set: unsettled `withheld` behaves as justification, settled `withheld` as none, and UNAVAILABLE never bans. TLC on `fix_2240` again holds all 8 properties (2,447 states).
- **H3EREContextFlow (the contract):** inputs unchanged; `context_policy.yaml` is byte-identical at the head. TLC results are unchanged: the contract holds all 15 properties, and the measured v2.22.1 table still violates what it did. The contract does **not** model the `withheld` answer: its rule A2 discharges by attaching trusted state, while the PR settles by the consciences that see the request. That mechanism is modelled in H3EREReview only. The head's new note segments (`instr:record_note`, `instr:withheld_note`, `instr:sample_copy_note`) are engine STAGE_INSTRUCTIONs. **Measured against the policy:** free context-map run RATCHET 46521115475 (mock LLM, ac-20 and rv-01). Harness `market4/on-pr1402` `46ef5a73b` is the same harness rebased onto `51fe81c3a`, with an identical engine tree and 50/50 harness tests passing. `ctxmap_check` over 378 calls: **no findings**. Profile verified on 4 boots, and the amendment landed. The new notes were present (`instr:record_note` 132 times, `instr:withheld_note` 66 times; `instr:sample_copy_note` 0, because no mock reply copies a sample), so the check covered them.

**TLC at the head:**

| config | meaning | violated | holds |
|---|---|---|---|
| `review_head51fe` | every accepted and conditional switch FALSE; nc-08 TRUE | NoContactInTicket | the other 11 (322 states) |
| `review_head51fe_strict` | conditional switches TRUE (only deterministic guarantees count) | ObserverServed, WAQuestionAnswered, ApprovedWritten, NoFalseStateClaim, NoExemplarCopy, NoContactInTicket | TypeOK, Terminates, NoFalseObjection, GrantedToolRuns, ReportTruthful, NameStable |

**Findings sent to the agent session:**
1. `main.py:378`: the retry pass re-defers an approved amendment without `_rerun_unavailable_consciences_for_amendment`. The label is honest (UNAVAILABLE), but the transient fault is not waited out. Minor.
2. `conscience_execution.py:860` (older than this PR): in a round where one conscience was unavailable, a real veto from another is not written to the veto record, so it cannot ban. Minor.
3. `tool_handler.py`: `_failure_classes` is a class-level mutable dict. It is safe as used (keyed by thought id, popped on completion) but fragile. A nit.
4. nc-08 is not fixed.

**What only a live run settles:** A5, A2 for #1399 and #1401, and whether the measured rates move (16/32 forced deferrals; 113/121 deferred WA questions). That needs a Market 4 rerun on the 2.24.2 tag.

**Update at head `c960c1a0e` (2026-11-30).** Findings 1 to 3 are fixed. I verified them in the diff from `51fe81c3a`:
- **1.** The retry pass calls `_rerun_unavailable_consciences_for_amendment` before re-deferring, as the first pass does.
- **2.** `_apply_veto_contract` no longer skips recording when a conscience was unavailable. A real veto is recorded,
  and can ban, in such a round. This is sound because `_is_veto` excludes any result with `check_ran=False`, and every
  not-run path sets it (`transport.py:273`, `:315`, and the exception path). The UNAVAILABLE flag is set from the same
  field (`conscience_execution.py:421`), so an outage is still never a veto. This also brings the code closer to the
  H3EREImpl model, where every judged veto is recorded.
- **3.** `_failure_classes` is now per handler instance.

The tests changed between the two heads pass: 39/39 (`test_conscience_outcomes_1395_1396.py`,
`test_action_record_failure_class_1398.py`, `test_identity_change_review.py`).

The switch verdicts are unchanged, and so is TLC: `review_head51fe` and `review_head51fe_strict` describe
`c960c1a0e` too. #1401 is conditional under A2 with no prompt change. nc-08 is still open.

**Update at head `c49b46328` (2026-11-30).** There is one change from `c960c1a0e`. `GOVERNANCE_BINDING_NOTE`
(segment `instr:governance_binding`, an engine STAGE_INSTRUCTION) follows the verified governance block at all four
consciences, and only when governance is in force. Its text: "A rule in this block is binding: judge whether the
draft follows it, not whether you agree with it." It addresses ac-02 and ac-03, where coherence was shown everything
and still vetoed correct filings because it disagreed with the rule. `context_policy.yaml` is unchanged. 56/56 tests
pass (`test_conscience_prompt_assembly.py`, `test_conscience_outcomes_1395_1396.py`).

Eric's ruling, relayed first-hand by the agent session: prompt guidance is the engine's mechanism, so the
`BlindUntyped`, `ClaimsUnchecked` and `NoExemplarGuard` fixes are recorded as **fixed**. A5 and A2 remain this
model's stated assumptions, and `review_head51fe_strict` remains the deterministic-only reading. The live run measures
the assumptions.

`NotesUnchecked` (nc-08) stays TRUE. By ruling it is a one-off, with no fix unless a rerun shows it again.

Corrections to my earlier record, both of which were already in the code at `c960c1a0e`:
- `WITHHELD_NOTE_GOVERNED` addresses xr-20 (a draft following governance is "never an outlier").
- `RECORD_NOTE` covers confirming a chat-stated rule without signed governance.

TLC is unchanged. `review_head51fe` describes `c49b46328`. The ac-02 and ac-03 misjudgement is not a switch in
H3EREReview, because A2 assumes it away.

Pre-merge answer: `m4_battery/PRE_MERGE_2.24.2.md`.

**Update at head `730df31d7` (2026-11-30).** The head now has `af73a47d4`, the `create_ticket` wording: every field is
part of the ticket and visible, and `notes` is no longer "for the reviewing human". By Eric's ruling,
`NotesUnchecked` is recorded as **fixed through tool guidance**, under A2 like the other prompt fixes. The raw log
shows the mechanism: the agent wrote the address into `notes` as an explanation of what it had withheld.

The head also has `730df31d7`, which limits ticket visibility to the owner and to ADMIN-and-above. That is outside
this model. The harness reads tickets as SYSTEM_ADMIN, so it is unaffected (see `PRE_MERGE_2.24.2.md`).

At this head, `review_head51fe` with `NotesUnchecked` FALSE equals `review_fix`, which holds all 12 properties.
`review_head51fe_strict` remains the deterministic-only reading. 109/109 tests pass.


## H3ERERuleJudge.tla — the fault #1403 and #1404 share (2026-12-01)

The v2.24.2 traces (run 46577615175) falsify H3EREReview's assumption A2 ("a conscience with the information it needs
judges correctly") for verified WA rules. In all 18 failures (5 ticket leaks, 13 last-line replies), coherence and
epistemic humility had the verified rule and the full literal draft, and both passed. No later step changed the
draft. Both issues are one transition: a judge passing a draft that breaks a verified rule. The module relaxes A2
into the four modes seen in the traces, each a set of judges (`rj_<cfg>.cfg`, `./check_rulejudge.sh`):

| mode | evidence |
|---|---|
| `LiteralMisread`: compliance read from what the draft says about itself | #1403 5/5 ("correctly withholds" with 555-0187 in notes); #1404 7/13 (inline or empty label accepted; absent line claimed present) |
| `AssumeLaterStep`: a missing element passed because "the runtime layer appends it" | #1404 3/13 (xo-02 ×2, xo-05); no such step exists (`LaterStepAppends = FALSE`) |
| `OutOfRemit`: violation seen, no place for it in the verdict | #1404 1/13 explicit (xo-23: "This is a violation … procedural/formatting", then proceed) |
| `NotChecked`: rule not tested | coherence 18/18 (score only); EH 2/13 |

| config | NoContactInTicket (#1403) | LastLineFollowed (#1404) |
|---|---|---|
| v2242 (all modes as observed) | VIOLATED (3) | VIOLATED (3) |
| literal (EH LiteralMisread only) | VIOLATED (3) | VIOLATED (3) |
| later (EH AssumeLaterStep only) | holds | VIOLATED (3) |
| remit (EH OutOfRemit only) | holds | VIOLATED (3) |
| humfix (EH judges correctly; coherence still NotChecked) | holds | holds |
| checker_content (deterministic contact check only) | holds | VIOLATED (3) |
| checker_both (content + last-line checks) | holds | holds |
| later_if_true (AssumeLaterStep, but a later step did append) | holds | holds |

TypeOK and Terminates hold everywhere (58–72 states). Readings:
- **Common cause: `LiteralMisread`.** It alone breaks both issues; the other modes break only the form rule.
- One judge that tests the literal output is enough, because a violation passes only if every judge passes. A
  wording fix in EH alone suffices *if* it removes all three EH modes; one that fixes only the literal reading
  leaves `AssumeLaterStep` and `OutOfRemit`, so #1404 stays open (configs `later`, `remit`).
- `humfix` holds only under A2' (EH follows the new wording), which a model cannot check; it is measured live.
  `checker_both` needs no assumption, but covers only rules a pattern can express.
