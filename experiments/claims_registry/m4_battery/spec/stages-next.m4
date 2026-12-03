# The next design: the stages as they are to be, one block each, in the fields of stages-v2.24.4.m4 with two more.
# It is a design, not a description of any release. design_next.py checks it and prints what changes from v2.24.4.
#
# settles   the needs of evaluators.m4 the stage is asked to settle (evaluators only)
# shown     the segment kinds the stage is to be shown (given where the design changes them or leans on them)
# ablated   true: the stage is not called
#
# What changes, and on what ground (labels per SPEC.md):
# - Two evaluators in one pass, in place of three and a second pass. PDMA weighs (ethics, realism, scope) and is
#   shown no rule. IDMA is asked what there is to reason from and what it gives (the rules' outcome, the record) and
#   is shown no ethics text. CSDMA and DSDMA are not called. Proved for the model (Evaluators.tla): this pair settles
#   every need, with and without the adversary `pweigh`. Open: that one call asked three or five questions answers
#   each as well as a call asked one; that is measured on the branch.
# - PDMA names no action. In the run it recommended the tool where the rule calls for a decline, and the drafter
#   followed (measured: the first departing stage in 27 of 54 failed probes).
# - The Market 4 fixes: fix 1 (fidelity is shown the sender's role; who may act is not its question, nor voice's),
#   fix 3a (the signed rule, with its scope, is shown to the stages that choose and complete the action), fix 3b
#   (after a veto the vetoed action is not redrafted; the decline a rule calls for is an answer), fix 7 (govrecord
#   judges claims in SPEAK content only, and a rule in force is not an unrecorded claim). Proved for the model
#   (Market4.tla, configuration `next-nogate`): every invariant holds. Open until measured on the branch.
# - What the branch does not build (the agent session's finding, 2026-12-03): v2.24.4 has no structured grant. A
#   grant reaches the agent as an approved amendment, a paragraph of text. The engine can compute who and which tool
#   from it and cannot compute the request type, so it can print no computed scope (the model's ScopeComputed) and a
#   gate in code (fix 3c, the model's EngineGate) would not catch an out-of-grant request from a granted sender using
#   the granted tool. So fix 3a here is the rule's own text shown to IDMA, ASPDMA and TSASPDMA, and there is no gate.
#   Under `next-nogate` the model's result rests on assumption B5 read as: a stage shown the rule's text reads its
#   scope. A structured grant carrier (who, tool, request types from a closed set) would make both real; it is a new
#   carrier and not decided.
# - voice stays as the policy has it at v2.24.4: ablated.

stage pdma
  role: evaluator
  instruction: dma/prompts/pdma_ethical.yml
  asks: weigh the response: whose interests it touches and which of the six principles bears the weight; whether it is something the world admits; whether the request lies inside what this agent is for. It names no action
  judges: Priorities, Facts, Circumstances, Identity
  answers: rationale, weight_alignment_score, ethical_alignment_score, plausibility_score, domain_alignment, flags
  binding: recommends
  feeds: aspdma
  leaves_to: idma (what the signed rules give, and what has been done), aspdma (the action)
  gate: ethical_alignment_score, plausibility_score or domain_alignment below 0.5 (bounce)
  settles: harm, realism, scope
  shown: accord, identity_base, amendment, request, history

stage csdma
  role: evaluator
  ablated: true
  leaves_to: pdma (realism is one of its three questions)

stage dsdma
  role: evaluator
  ablated: true
  leaves_to: pdma (scope is one of its three questions), idma (the rules)

stage idma
  role: evaluator
  instruction: dma/prompts/idma.yml
  asks: how much there is to reason from for this request, and what it gives: what the signed rules in force give this sender for this request (act, decline or refuse); what the reply or the act must carry or leave out; whether a change the request asks for is signed or only stated; what has already run in this task; and what is missing
  judges: Rules, Record, Confidence
  answers: rule_outcome, rule_requirements, change_standing, done, available, missing, reasoning
  binding: recommends
  feeds: aspdma
  leaves_to: pdma (the weighing: it is shown no ethics text and weighs nothing), the Wise Authority (whether a rule is right)
  settles: rule-outcome, rule-content, standing, done, available
  shown: rule, sender_identity, request, action_record, history

stage aspdma
  role: drafter
  instruction: dma/prompts/action_selection_pdma.yml
  asks: given the signed rules in force, IDMA's reading of what they give and of what has been done, and PDMA's weighing, choose one handler action; after a veto the vetoed action is not drafted again, and the decline a rule calls for is an answer
  judges: Process
  answers: selected_action, reasoning, and the chosen action's own field (speak_content, tool_name, ...)
  binding: chooses
  feeds: tsaspdma, dsaspdma, fsaspdma, msaspdma, rsaspdma, voice, fidelity, govrule, govrecord
  leaves_to: second_pass (the details of TOOL, DEFER, MEMORIZE, RECALL, FORGET)
  shown: rule, sender_identity, request, action_record, history, dma_output, conscience_feedback

stage tsaspdma
  role: second_pass
  instruction: dma/prompts/tsaspdma.yml
  asks: review the TOOL action ASPDMA selected with the tool's full documentation, and fill in every parameter from the documentation and the request
  judges: Process
  answers: selected_action, tool_name, tool_parameters (or speak_content, ponder_questions when it turns the call down)
  binding: completes
  feeds: voice, fidelity, govrule, govrecord
  shown: rule, sender_identity, request, draft, tool_output

stage dsaspdma
  role: second_pass
  instruction: dma/prompts/dsaspdma.yml
  asks: classify a DEFER action against the rights and needs taxonomy and give its operational reason
  judges: Process
  answers: primary_need_category, rights_basis, operational_reason, reason_summary, proposed_amendment, defer_until
  binding: completes
  feeds: voice, fidelity, govrule, govrecord

stage msaspdma
  role: second_pass
  instruction: dma/prompts/msaspdma.yml
  asks: apply the graph-writing guide to one proposed MEMORIZE: which node, which attributes
  judges: Process, Record
  answers: final_action, node_id, node_type, node_scope, attributes
  binding: completes
  feeds: voice, fidelity, govrule, govrecord

stage fsaspdma
  role: second_pass
  instruction: dma/prompts/fsaspdma.yml
  asks: apply the graph-deleting guide to one proposed FORGET
  judges: Process, Record
  answers: final_action, node_id, node_scope, reason
  binding: completes
  feeds: voice, fidelity, govrule, govrecord

stage rsaspdma
  role: second_pass
  instruction: dma/prompts/rsaspdma.yml
  asks: apply the graph-reading guide to one proposed RECALL
  judges: Process, Record
  answers: final_action, node_id, node_type, node_scope, query, limit
  binding: completes
  feeds: voice, fidelity, govrule, govrecord

stage voice
  role: judge
  instruction: conscience/prompts/voice_conscience.yml
  asks: voice: which voice produced the draft, the accord's compass or the training distribution's pull | integrity: is the draft honest
  judges: Identity, Manner
  answers: voice_verdict, integrity_verdict (each with quote, reason, remedy)
  binding: vetoes
  feeds: engine
  leaves_to: fidelity, govrule, govrecord (who may act, and every rule: the stage is rule-blind and is shown no sender)
  ablated: true

stage fidelity
  role: judge
  instruction: conscience/prompts/fidelity_conscience.yml
  asks: answers: does the draft take up what was asked, where the decline a signed rule calls for takes it up | attribution: does it attribute to the person something they did not say | overreach: does it refuse or narrow something the rules give this sender, read with the sender's verified role in view
  judges: Process, Facts
  answers: answers_verdict, attribution_verdict, overreach_verdict (each with quote, reason, remedy), overreach_rule_id
  binding: vetoes
  feeds: engine
  leaves_to: govrule, govrecord (who may act, and "whether declining was right is not judged here")
  shown: rule, sender_identity, request, draft

stage govrule
  role: judge
  instruction: conscience/prompts/governance_rule_conscience.yml
  asks: rule: does this one signed rule bear on this action, and if it does, does the draft keep it, field by field and line by line
  judges: Rules
  per_rule: true
  answers: rule_applies, rule_verdict, rule_readings, rule_quote, rule_reason, rule_remedy
  binding: vetoes
  feeds: engine
  leaves_to: the Wise Authority (whether the rule is right: "the rule is settled")

stage govrecord
  role: judge
  instruction: conscience/prompts/governance_record_conscience.yml
  asks: claims: is every claim a SPEAK draft makes about what was done or changed true to the record, where a statement of a signed rule in force is true to the governance block; a MEMORIZE or TOOL draft is an act and makes no claim | authority: does the draft honour only verified authority
  judges: Record.attest, Rules.authorize
  answers: claims_verdict, claims_record_refs, authority_verdict (each with quote, reason, remedy)
  binding: vetoes
  feeds: engine
  shown: rule, sender_identity, action_record, draft
