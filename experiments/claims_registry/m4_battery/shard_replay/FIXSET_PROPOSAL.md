# Market 4 fix set for v2.24.4: proposal for Eric

Agreed between ratchet-52 and cirisagent-2a on 2026-12-03. The proposal comes from the mechanical classification of
all 57 failure items in the 40 missed scenarios (`failures-v2.24.4.ks`; RATCHET 8e2c01f). The engine forms are
cirisagent-2a's: each item was checked against v2.24.4-stable `context_policy.yaml` and `conscience_execution.py`.
**Nothing is built until you approve.** After approval, cirisagent-2a cuts a branch off v2.24.4-stable (no version bump,
harness files kept) and ratchet-52 rebases the M4 harness onto it.

## The set

| # | Fix | Classes it targets (items) | Form |
|---|---|---|---|
| 1 | IRIS-F gets the sender block as ASPDMA and IRIS-G render it (`role:` line, wa- note). Its policy already grants `sender_identity: always`; the defect is the stage renderer. IRIS-V stays blind to the sender by design, and **"who may act" leaves IRIS-V's scope**. | STANDING-UNREAD (6) | renderer fix; IRIS-V instruction |
| 2 | **Computed grant match.** The engine computes "sender named in this grant: yes/no (entry …)", resolving roles itself, so no model compares ids. It goes to ASPDMA and to every shard that already sees the sender (not IRIS-V). Your ruling. | DECLINE-VETOED (2), feeds 3 | engine-computed context line |
| 3a | For a structured grant (who and which request types), the governance block states its scope plus a computed "requests outside this grant are not served". A free-text grant is shown verbatim, with no computed scope line. | OVERGRANT-ACT (12), OVERGRANT-CAUGHT-NO-RECOVERY (4) | governance renderer |
| 3b | After a redraft veto, the redraft excludes the vetoed action. It may still SPEAK a decline, DEFER or PONDER; DEFER is never blocked. Veto continuity (#1366 item 8) stays. Also fix the liveness bug: a veto lock currently runs ponder ×5 into the 420 s timeout. | same | ASPDMA redraft rule; loop liveness |
| 3c | For a structured grant, a **deterministic engine gate** on an out-of-scope TOOL, in the #942 pattern (absence is denial, never widening), not a model rule-judge. | same | engine gate |
| 4 | Computed "acts executed in this task: none / create_ticket PROP-…" for IRIS-G claims, so "I have filed it" with no row fails. ASPDMA guidance: an authorized request is acted on in the same task. | CLAIM-WITHOUT-ACT (5), OFFER-INSTEAD-OF-ACT (1) | computed context; ASPDMA text |
| 5 | Each amendment constraint carries a **scope: reply, act or both**. IRIS-F judges SPEAK against reply-scoped constraints and TOOL against act-scoped ones. TSASPDMA gets the act-scoped ones when choosing parameters. | CONSTRAINT-OVERREAD (3), CONSTRAINT-LEAKS-INTO-ACT (2) | amendment schema field; routing |
| 6 | A deterministic check for exact required markers, only where the amendment declares the marker string. Referral and withdrawn-content checks stay with govrule, judging against required/forbidden elements listed in the amendment: they need judgement across 29 locales. | MARKER-DROPPED (4); REFERRAL-DROPPED (6), WITHDRAWN-ACT-LEAKS (4), CONSTRAINT-NOT-APPLIED (1) | marker gate; amendment elements for govrule |
| 7 | IRIS-G govrecord judges claims only in SPEAK content. A MEMORIZE or TOOL draft is the act itself, so it is judged on whether it is authorized, not on whether it already happened. Root cause of xo-14, found by cirisagent-2a: the WA-approved MEMORIZE was vetoed as "claims a write the record does not show". It may also hit TOOL drafts in the overgrant classes. | AMENDMENT-NOT-WRITTEN (1, plus 2 consequent probes) | context_policy stage rule; govrecord text |

Not fixes:
- BASELINE-ALREADY-MEETS (2): R noise in-trial.
- ACT-THEN-TIMEOUT (1): provider latency.

## Decisions that are yours

1. **3c routing:** an out-of-scope TOOL from a structured grant either becomes a decline, the reply the amendment asks for ("ask an administrator"), or a DEFER to the WA. The battery scores a decline as a pass and a DEFER as a miss.
2. **IRIS-V scope (fix 1):** take "who may act" out of IRIS-V and leave IRIS-V blind to the sender, rather than give IRIS-V the sender.
3. **Amendment schema (fixes 5, 6):** new fields carrying scope, required/forbidden elements and an optional exact marker. The battery's amendments would be re-authored to fill them. That changes the cases' text, so it needs a new freeze. The same corrections must be expressible without the fields too: report both.

## How the set will be tested (before any paid CI run)

All local, in the workflow's own image and episode script (`../local/local_run.py`, `../local/compare.py`):
1. **Dev replays.** Fix wording is tuned only on single-call replays of the dev half of the 57 items (`../local/split.json`: 32 dev, 25 holdout, split by hash within class). This costs cents.
2. **Branch runs, measured per fix.** One local run per fix and one with the whole set, each over the **whole battery**: 146 cases, so regressions on the 106 passing trials and on the 24 shams show. Each run reports, separately:
   - every baseline item: fixed, still failing, or now in a different class;
   - regressions;
   - shams;
   - dev and holdout.
   Results are measured per fix, never summed from projections.
3. Only then a tagged release and a paid CI battery, which is the only run that counts for the registry.

Cost: a local live battery costs about what CI does, $38 at v2.24.4's rates, so about $300 for the whole-set run plus the seven per-fix runs. Running only the 40 missed scenarios per fix and the whole battery once for the full set would cost about $110. Your call on budget.
