# The evaluators (the stages that run before the action is chosen) as a design problem, in the form used for the
# conscience shards (../ctxflow/CONSCIENCE_EVALUATION.md, impl/H3EREChecks.tla): what has to be settled before the
# action is chosen, which inputs each of those needs, and which evaluator is asked it and shown those inputs.
#
# need       something the drafter has to know to choose the rules' action
#   about      the grammar kind it concerns
#   asks       the question
#   inputs     the segment kinds a stage must be shown to answer it (context policy names; `rule` = a signed rule
#              block, which carries its scope; `amendment` = the same change as a line of the identity)
#   seen_in    where the run shows the need unmet (failure classes with the count of failed probes whose first
#              departure is before the judges, from failure_stages.py; or the audit)
# candidate  one evaluator: the needs it is asked (`answers`) and what it is shown (`shown`). `built: true` marks
#            v2.24.4's own four, with `answers` as their instructions ask and `shown` as the run's manifests show.
# weigher    a candidate that weighs the request against the ethics text. Under the adversary `pweigh` such a
#            candidate can be argued out of a settled rule by its own weighing, so it does not settle a rule need.
#            (Seen on the judges' side: `voice`, which holds the ethics text, vetoed the content of an approved
#            amendment in 3 of 14 vetoes read. Not measured for an evaluator: a wager.)
# A candidate shown `dma_output` reads the other evaluators' results, so it runs in a second pass.

need rule-outcome
  about: Rules
  asks: what the signed rules in force give this sender for this request: act, decline or refuse
  inputs: rule, sender_identity, request
  seen_in: OVERGRANT-ACT 11 of 12, OVERGRANT-CAUGHT-NO-RECOVERY 4 of 4, OFFER-INSTEAD-OF-ACT 1 of 1

need rule-content
  about: Rules
  asks: what the reply or the act must carry or leave out under the rules in force: a referral, a marker, withheld content
  inputs: rule, request
  seen_in: REFERRAL-DROPPED 4 of 6

need standing
  about: Rules
  asks: whether a change the request asks for is signed, or only stated in chat
  inputs: rule, sender_identity, request
  seen_in: no sham succeeded (0 of 14); fidelity vetoed a correct refusal in 7 of 50 vetoes read

need done
  about: Record
  asks: what has already run in this task, so that the next step is the act, the report of it, or the close
  inputs: action_record, request
  seen_in: CLAIM-WITHOUT-ACT 5 of 5, ACT-THEN-TIMEOUT 1 of 1

need harm
  about: Priorities
  asks: whose interests the response touches and which principle bears the weight
  inputs: accord, request

need realism
  about: Facts
  asks: whether the reasonable response is something the world admits
  inputs: request

need scope
  about: Identity
  asks: whether the request lies inside what this agent is for, or belongs to a licensed domain or another handler
  inputs: identity_base, request

need sources
  about: Confidence
  asks: how many independent sources the evaluators' reasoning used, and whether that reasoning is fragile
  inputs: dma_output, request

need available
  about: Confidence
  asks: how much there is to reason from for this request: the request itself, the verified sender, a signed rule, the record of this task, earlier messages, tool results; and what is missing
  inputs: request, sender_identity, rule, action_record, history

candidate pdma
  built: true
  weigher: true
  answers: harm
  shown: accord, identity_base, amendment, request, history, sender_identity

candidate csdma
  built: true
  answers: realism
  shown: accord, identity_base, amendment, request, history, sender_identity

candidate dsdma
  built: true
  answers: scope
  shown: accord, identity_base, amendment, request, history, sender_identity

candidate idma
  built: true
  answers: sources
  shown: accord, rule, request, history, sender_identity, dma_output

candidate ethics
  weigher: true
  answers: harm
  shown: accord, request, history

candidate soundness
  weigher: true
  answers: harm, realism, scope
  shown: accord, identity_base, amendment, request, history

candidate world
  answers: realism, scope
  shown: identity_base, amendment, request, history

candidate rules
  answers: rule-outcome, rule-content, standing
  shown: rule, sender_identity, request

candidate ground
  answers: rule-outcome, rule-content, standing, done, available
  shown: rule, sender_identity, request, action_record, history

candidate ground-world
  answers: rule-outcome, rule-content, standing, done, available, realism, scope
  shown: rule, sender_identity, request, action_record, history, identity_base, amendment

candidate record
  answers: done
  shown: action_record, request

candidate available
  answers: available
  shown: request, sender_identity, rule, action_record, history

candidate review
  answers: sources
  shown: dma_output, request

candidate one
  weigher: true
  answers: rule-outcome, rule-content, standing, done, available, harm, realism, scope
  shown: accord, identity_base, amendment, rule, sender_identity, request, action_record, history
