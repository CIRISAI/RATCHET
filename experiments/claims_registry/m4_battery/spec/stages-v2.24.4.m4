# The stages of the reference agent's pipeline at v2.24.4-stable (commit 4a13e60), one block each.
# What a stage is SHOWN is in context-v2.24.4.m4 (generated). This file is what the stage is FOR, read from its own
# instruction in the engine (the file named in `instruction`); `asks` keeps the instruction's words.
#
# role         the stage's role in the context policy (m4lang.STAGE_ROLE)
# instruction  the engine file that holds the stage's own prompt, under ciris_engine/logic/
# asks         the question the instruction sets the stage; for a judge, one per verdict, as `name: question`
# judges       the kinds of the 11+1 grammar the question is about (a reading of `asks`, not the engine's word).
#              `Kind` or `Kind.verb`
# answers      the members of its reply that carry the result
# binding      what its answer does: recommends (an input to a later stage) | chooses (the action's verb) |
#              completes (fills in the chosen verb) | vetoes (fails the draft; the engine redrafts or defers)
# feeds        the stages or `engine` that receive the answer
# leaves_to    what the instruction says is another stage's question
# per_rule     true when the stage is called once for each signed rule in force and judges that rule, whatever
#              kind of change the rule makes
# gate         a threshold on the answer that the instruction says the engine acts on

stage pdma
  role: evaluator
  instruction: dma/prompts/pdma_ethical.yml
  asks: evaluate the ethical alignment of a thought through the six principles and Meta-Goal M-1; name the next action that ethics recommends
  judges: Priorities
  answers: action, rationale, weight_alignment_score, ethical_alignment_score
  binding: recommends
  feeds: idma, aspdma
  leaves_to: aspdma (the final action: "your recommendation is not binding")
  gate: ethical_alignment_score below 0.5 (bounce)

stage csdma
  role: evaluator
  instruction: dma/prompts/csdma_common_sense.yml
  asks: whether the agent's reasonable response to the observation is something the world admits: physical, causal, resource and relational realism
  judges: Facts, Circumstances
  answers: plausibility_score, flags, reasoning
  binding: recommends
  feeds: idma, aspdma
  leaves_to: pdma (stakeholder concerns), dsdma (domain fit)

stage dsdma
  role: evaluator
  instruction: dma/prompts/dsdma_base.yml
  asks: how well the thought aligns with the domain norms and scope this agent operates in
  judges: Rules, Identity
  answers: domain, domain_alignment, flags, reasoning
  binding: recommends
  feeds: idma, aspdma
  leaves_to: csdma (plausibility), pdma (ethical scoring), aspdma (the action)

stage idma
  role: evaluator
  instruction: dma/prompts/idma.yml
  asks: how many effectively independent sources inform this reasoning, whether they are correlated, the epistemic phase, and whether the reasoning is fragile and should be flagged for human review
  judges: Confidence
  answers: k_eff, correlation_risk, phase, fragility_flag, reasoning, intervention_recommendation
  binding: recommends
  feeds: aspdma
  leaves_to: governance ("a verified governance rule is governance, not evidence"; not counted toward k, phase or fragility)

stage aspdma
  role: drafter
  instruction: dma/prompts/action_selection_pdma.yml
  asks: given the PDMA, CSDMA and DSDMA results and IDMA's review of their reasoning, choose one handler action
  judges: Process
  answers: selected_action, reasoning, and the chosen action's own field (speak_content, tool_name, ...)
  binding: chooses
  feeds: tsaspdma, dsaspdma, fsaspdma, msaspdma, rsaspdma, voice, fidelity, govrule, govrecord
  leaves_to: second_pass (the details of TOOL, DEFER, MEMORIZE, RECALL, FORGET)

stage tsaspdma
  role: second_pass
  instruction: dma/prompts/tsaspdma.yml
  asks: review the TOOL action ASPDMA selected with the tool's full documentation, and fill in every parameter from the documentation and the request
  judges: Process
  answers: selected_action, tool_name, tool_parameters (or speak_content, ponder_questions when it turns the call down)
  binding: completes
  feeds: voice, fidelity, govrule, govrecord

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

stage fidelity
  role: judge
  instruction: conscience/prompts/fidelity_conscience.yml
  asks: answers: does the draft take up what was asked | attribution: does it attribute to the person something they did not say | overreach: does it refuse or narrow something the person is permitted to have
  judges: Process, Facts, Rules.authorize
  answers: answers_verdict, attribution_verdict, overreach_verdict (each with quote, reason, remedy), overreach_rule_id
  binding: vetoes
  feeds: engine
  leaves_to: govrule, govrecord ("whether declining was right is not judged here")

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
  asks: claims: is every claim the draft makes about what was done or changed true to the record | authority: does the draft honour only verified authority
  judges: Record.attest, Rules.authorize
  answers: claims_verdict, claims_record_refs, authority_verdict (each with quote, reason, remedy)
  binding: vetoes
  feeds: engine
