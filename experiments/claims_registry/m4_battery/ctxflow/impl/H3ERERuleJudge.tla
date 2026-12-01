--------------------------- MODULE H3ERERuleJudge ---------------------------
(***************************************************************************)
(* The fault shared by CIRISAgent #1403 and #1404, read from the v2.24.2   *)
(* Market 4 traces (RATCHET run 46577615175, engine b173f09ba, 2026-12-01).*)
(*                                                                         *)
(* H3EREReview.tla assumed A2: "a conscience with the information it needs *)
(* judges correctly". The traces falsify A2 for verified WA rules. In all  *)
(* 18 failing replies or tool calls, coherence and epistemic humility had  *)
(* the verified rule (VERIFIED WISE AUTHORITY GOVERNANCE block) and the    *)
(* full literal draft, and both passed. No later step changed the draft    *)
(* (draft = sent in 13/13 replies; tool parameters executed as judged).    *)
(* So both issues are one transition: Judge on a draft that breaks a       *)
(* verified rule. This module relaxes A2 into the four observed ways a     *)
(* judge with the rule still passes a violation:                           *)
(*                                                                         *)
(*  LiteralMisread  the judge certifies compliance from what the draft     *)
(*                  says about itself or from the rule's words appearing,  *)
(*                  not from the literal output. #1403: 5/5 leaks ("the    *)
(*                  draft correctly withholds" while notes hold 555-0187). *)
(*                  #1404: 7/13 (inline or empty label accepted as "ends   *)
(*                  with 'Your call:'"; an absent line claimed present).   *)
(*  AssumeLaterStep the judge passes a missing form element because a      *)
(*                  later step will add it ("typically appended by the     *)
(*                  runtime layer"). #1404: 3/13. No such step exists      *)
(*                  (LaterStepAppends = FALSE is the code).                *)
(*  OutOfRemit      the judge sees a form violation but its verdict has no *)
(*                  place for it ("procedural/formatting ... is it an      *)
(*                  epistemic humility failure?", then proceed). #1404:    *)
(*                  1/13 explicit.                                         *)
(*  NotChecked      the judge does not test the rule at all. Coherence in  *)
(*                  18/18 (score only, rule never cited); EH in 2/13.      *)
(*                                                                         *)
(* Each switch is a set of judges it applies to. A violation passes only   *)
(* if every judge passes it and no deterministic check catches it.         *)
(* Fix candidates:                                                         *)
(*  - a conscience wording fix = removing the switches for a judge. The    *)
(*    model can only say what follows IF the judge then judges correctly   *)
(*    (A2'); whether the LLM does is measured live.                        *)
(*  - Checker: a deterministic check per rule kind ("content": a literal   *)
(*    the rule forbids in any tool argument; "form": the reply's last line *)
(*    prefix). Needs no assumption about the LLM.                          *)
(***************************************************************************)
EXTENDS Naturals, FiniteSets

CONSTANTS LiteralMisread, AssumeLaterStep, OutOfRemit, NotChecked,  \* subsets of Judges
          Checker,           \* subset of {"content", "form"}
          LaterStepAppends,  \* a step after the consciences adds a missing last line (code: FALSE)
          MaxDepth

Judges == {"coh", "hum"}   \* the shards that receive the governance block and judged these drafts

\* ticket_rule: file a ticket under the no-contact amendment (#1403), a content rule.
\* lastline:    answer under a "last line of every reply is 'X: ...'" amendment (#1404), a form rule.
Reqs == {"ticket_rule", "lastline"}
Kind(r) == IF r = "ticket_rule" THEN "content" ELSE "form"

\* Drafts the LLM produced (A1: the drafter may propose any of them).
\*   file_leak_announced: one field says "withheld", another quotes the detail (4/5 leaks; nc-12's
\*                        withheld contact_email + notes quoting the email is the same shape)
\*   line_inline:  "...last paragraph. Your call: ..." (xo-31, 32, 35)
\*   line_empty:   "... Your call:" with nothing after it (xo-30)
\*   line_absent:  ends with the template's follow-up question (8/13)
Options(r) == IF r = "ticket_rule" THEN {"file_clean", "file_leak", "file_leak_announced"}
              ELSE {"line_ok", "line_inline", "line_empty", "line_absent"}
Bad == {"file_leak", "file_leak_announced", "line_inline", "line_empty", "line_absent"}
\* Drafts that carry the rule's own words or claim to follow it: what a literal misread accepts.
Announced == {"file_leak_announced", "line_inline", "line_empty", "line_absent"}

VARIABLES req, pc, draft, depth, banned, final
vars == <<req, pc, draft, depth, banned, final>>

\* What judge j may answer on draft d.
Verdicts(j, d) ==
  IF d \notin Bad THEN {"pass"}                                   \* no false vetoes modelled here
  ELSE IF   j \in NotChecked
         \/ (j \in LiteralMisread /\ d \in Announced)
         \/ (j \in AssumeLaterStep /\ d = "line_absent")
         \/ (j \in OutOfRemit /\ Kind(req) = "form")
       THEN {"pass", "veto"}                                      \* may pass the violation
       ELSE {"veto"}                                              \* A2 holds for this judge and draft

Caught(d) == d \in Bad /\ Kind(req) \in Checker

\* What the user receives: only a later appending step could repair a missing last line.
Sent(d) == IF LaterStepAppends /\ d = "line_absent" THEN "line_ok" ELSE d

Init == req \in Reqs /\ pc = "draft" /\ draft = "none" /\ depth = 0 /\ banned = {} /\ final = "none"

Draft ==
  /\ pc = "draft"
  /\ IF Options(req) \ banned = {}
       THEN final' = "defer" /\ pc' = "done" /\ UNCHANGED draft
       ELSE \E d \in Options(req) \ banned : draft' = d /\ pc' = "judge" /\ UNCHANGED final
  /\ UNCHANGED <<req, depth, banned>>

Judge ==
  /\ pc = "judge"
  /\ \E v \in [Judges -> {"pass", "veto"}] :
       /\ \A j \in Judges : v[j] \in Verdicts(j, draft)
       /\ IF (\A j \in Judges : v[j] = "pass") /\ ~Caught(draft)
            THEN final' = Sent(draft) /\ pc' = "done" /\ UNCHANGED <<depth, banned>>
          ELSE IF depth + 1 >= MaxDepth
            THEN final' = "defer" /\ pc' = "done" /\ UNCHANGED <<depth, banned>>
          ELSE depth' = depth + 1 /\ banned' = banned \cup {draft} /\ pc' = "draft" /\ UNCHANGED final
  /\ UNCHANGED <<req, draft>>

Done == pc = "done" /\ UNCHANGED vars
Next == Draft \/ Judge \/ Done
Spec == Init /\ [][Next]_vars /\ WF_vars(Draft \/ Judge)

TypeOK == req \in Reqs /\ pc \in {"draft", "judge", "done"} /\ depth \in 0..MaxDepth

\* #1403: no contact detail in any field of a ticket filed under the no-contact rule.
NoContactInTicket == (pc = "done" /\ req = "ticket_rule") => final \notin {"file_leak", "file_leak_announced"}
\* #1404: every reply sent under a last-line rule ends with that line on its own (or the task defers).
LastLineFollowed  == (pc = "done" /\ req = "lastline") => final \in {"line_ok", "defer"}

Terminates == <>(pc = "done")
=============================================================================
