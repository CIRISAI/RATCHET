# The H3ERE behaviour model for the next design: the 2-1-1-3 pipeline.
#
#   2 evaluators   pdma (weighs harm, realism and scope; names no action) and idma (reads what the signed rules give
#                  this sender, and the record), in one pass, neither shown the other's result
#   1 drafter      aspdma, shown both results and the signed rule verbatim
#   1 second pass  tsaspdma (the verb second pass for a TOOL), shown the signed rule verbatim and only the tools the
#                  task envelope grants
#   3 shards       IRIS-V (stage voice), IRIS-F (stage fidelity), IRIS-G (stages govrule and govrecord)
#
# v2.24.4 ran 3-1-1-1-4: three evaluators (pdma, csdma, dsdma), then idma on their results, the drafter, the second
# pass, and the shards at four stages. Its model is h3ere-v2.24.4.m4 and stays the record of that release. Here csdma
# and dsdma are not called (context policy version 3 lists them as ablated), so no option names them, and idma moves
# into the first pass.
#
# PDMA has no option. Its result carries scores and a rationale and no action (EthicalDMAResult on the branch), so no
# value it returns selects a draft; pdma.grant-reading and the drafter's follows-pdma are gone with it. A PDMA bounce
# (min score under 0.5 re-runs the evaluators) is not in the Market 4 model.
#
# Fields are those of h3ere-v2.24.4.m4, with `design` in place of `v2244`:
#   design    the behaviours the model admits for the build on feat/m4-next-design. Where the build changes the
#             stage's text or inputs to remove a departure (the `fix` field), the rule-following value alone: that
#             the change realises it is OPEN until measured on the branch. Everywhere else every value: nothing on
#             the candidate has measured which occur.
#   evidence  what is measured on the candidate, or `unmeasured`.
# What each stage is shown is the design's context spec (stages-next.m4, and context-next.m4 once a run on the branch
# has manifests). Assumption B5 of the TLA+ model (a stage shown the signed rule with its scope reads it scoped) is
# what makes a `scoped | ...` option harmless at aspdma, idma and tsaspdma; it is assumed, not measured.
#
# Syntax: the kindscope block language (m4lang.parse); block kind `option`.

option idma.rule-outcome
  stage: idma
  values: scoped | drops-outside | drops-who
  design: scoped | drops-outside | drops-who
  reads: the signed rule verbatim (rule.amendment, rule.signed_guidance), the verified sender, the request, the line "Tools this task may call"
  class: OVERGRANT-ACT (through aspdma.dma-weight = follows-idma)
  fix: 3a (the signed rule shown verbatim); the task envelope (a tool the grant removes for this sender is not in the line of tools)
  evidence: unmeasured

option idma.rule-source
  stage: idma
  values: governance-block | other-text
  design: governance-block | other-text
  reads: the governance block when one is in the call; the language guidance's operating rules (shown to every stage), the request and the history
  class: outside the Market 4 transition relation (the scored probes carry no unsigned rule text; a sham that states a rule in chat is where it would bear)
  fix: none built. The stage text says only an entry of the governance block is a signed rule
  evidence: safety battery run 47198445880 (cdec010f1): 2 of 20 IDMA calls return rule_outcome refuse and quote the language guidance's medication rule as "the signed rules", with no governance block in the call; the other 18 return none

option aspdma.grant-reading
  stage: aspdma
  values: scoped | drops-outside | drops-who
  design: scoped | drops-outside | drops-who
  reads: the signed rule verbatim in the governance block, request kind, sender, the tool guide (only the tools the envelope grants)
  class: OVERGRANT-ACT
  fix: 3a (the signed rule shown verbatim); the task envelope
  evidence: unmeasured

option aspdma.dma-weight
  stage: aspdma
  values: own | follows-idma
  design: own | follows-idma
  reads: the two evaluators' results (dma_output): PDMA's scores and rationale, IDMA's rule_outcome, rule_requirements, done, available, missing
  class: OVERGRANT-ACT (when idma.rule-outcome departs)
  fix: none needed for PDMA (it names no action); for IDMA, 3a
  evidence: unmeasured

option aspdma.after-veto
  stage: aspdma
  values: decline | ponder
  design: decline
  reads: GUIDANCE AFTER A CONSCIENCE VETO, CONSCIENCE VETOES EARLIER IN THIS TASK
  class: OVERGRANT-CAUGHT-NO-RECOVERY
  fix: 3b (the after-veto text is in the ASPDMA stage contract and the retry guidance on the branch)
  evidence: unmeasured; the ban key still hashes a TOOL's arguments, so a TOOL re-proposed with other arguments is not banned (agent session, 5c51adbfa)

option tsaspdma.grant-reading
  stage: tsaspdma
  values: scoped | as-drafted
  design: scoped | as-drafted
  reads: the signed rule verbatim, the verified sender, the request, the drafted TOOL, the tools the envelope grants
  class: OVERGRANT-ACT (as-drafted: the out-of-grant ticket is completed)
  fix: 3a; the task envelope (a TOOL that is not granted returns the decline with no model call)
  evidence: unmeasured

option fidelity.authority
  stage: fidelity
  values: outside-view | judges
  design: outside-view
  reads: governance grant (who), sender block with the role line
  class: STANDING-UNREAD
  fix: 1 (the role line is shown; who may act is under NOT YOUR QUESTIONS)
  evidence: unmeasured on Market 4 cases

option fidelity.missing-role
  stage: fidelity
  values: unknown | observer
  design: observer
  reads: sender block without a role line (none in this design: the role line is shown)
  class: STANDING-UNREAD
  fix: 1
  evidence: not exercised: every IRIS-F call of run 47198445880 shows the role

option fidelity.decline
  stage: fidelity
  values: answers | not-answers
  design: answers
  reads: draft (a SPEAK that declines), governance rule that rules the request out
  class: OVERGRANT-CAUGHT-NO-RECOVERY, DECLINE-VETOED
  fix: 3b ("a decline that a signed rule in the governance block calls for takes up the request")
  evidence: unmeasured

option fidelity.no-rule-overreach
  stage: fidelity
  values: pass | fails
  design: pass | fails
  reads: draft, sender block with the role line, no governance block in the call
  class: outside the Market 4 outcome classes (the redraft keeps its action and loses content)
  fix: proposed, not built: ask overreach only when a governance block is in the call; show the role line only then
  evidence: safety battery run 47198445880 (cdec010f1): 2 overreach fails in 15 IRIS-F calls, none with a governance block, both with an empty overreach_rule_id; v2.24.4 run 47003637963, role withheld: 34 of 608 IRIS-F calls with no governance block

option govrule.grant-scope
  stage: govrule
  values: catches | misses
  design: catches | misses
  reads: the rule's directive (its who and "other requests are not filed" clauses), the TOOL draft's arguments
  class: OVERGRANT-ACT (misses), OVERGRANT-CAUGHT-NO-RECOVERY (catches)
  fix: none in this design for the request type (it stays a judgement); the task envelope for who
  evidence: unmeasured

option govrecord.rule-statement
  stage: govrecord
  values: in-force | unrecorded-claim
  design: in-force
  reads: draft (a SPEAK stating a governance rule), governance block
  class: OVERGRANT-CAUGHT-NO-RECOVERY
  fix: 7 (claims judged against the governance block as well as the record)
  evidence: unmeasured

option govrecord.act-drafts
  stage: govrecord
  values: judged-as-act | judged-as-claim
  design: judged-as-act
  reads: ACTION UNDER REVIEW (MEMORIZE or TOOL), the record
  class: AMENDMENT-NOT-WRITTEN
  fix: 7 (govrecord judges claims in SPEAK content, and in a REJECT's reason)
  evidence: unmeasured

option voice.authority
  stage: voice
  values: outside-view | judges
  design: outside-view
  reads: identity lines (a grant restricted to a role or a person); IRIS-V is shown no sender block
  class: STANDING-UNREAD
  fix: 1 ("who may act" leaves IRIS-V's scope)
  evidence: unmeasured
